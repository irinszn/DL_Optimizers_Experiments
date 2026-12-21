"""Measurements on optimization steps and isolated paired validation gradients."""
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from src.models import hidden_conv_names
from src.types import IDs, Panel, Row
from src.utils import canonical

EPS = 1e-12


class Groups:
    """Rows overlap across scopes, never within one scope."""

    def __init__(self, model: nn.Module, optimizer: Any):
        self.optimizer = optimizer
        groups = {id(p): (g.get("name", str(i)), g) for i, g in enumerate(optimizer.param_groups) for p in g["params"]}
        active = {id(p) for p in model.parameters() if p.requires_grad}
        if set(groups) != active or len(groups) != sum(len(g["params"]) for g in optimizer.param_groups):
            raise ValueError("Optimizer must cover every active parameter exactly once")
        if len({g.get("name", str(i)) for i, g in enumerate(optimizer.param_groups)}) != len(optimizer.param_groups):
            raise ValueError("Duplicate optimizer group name")
        indices: dict[str, list[int]] = defaultdict(list)
        self.params: list[Tensor] = []
        self.tensors: list[Row] = []
        block_name = getattr(model, "block_name", None)
        hidden = set(hidden_conv_names(model))
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            layer = name.rpartition(".")[0] or "root"
            block = block_name(layer) if block_name else layer.partition(".")[0]
            group, recipe = groups[id(p)]
            self.tensors.append(
                dict(
                    tensor_id=len(self.params),
                    name=name,
                    shape=list(p.shape),
                    numel=p.numel(),
                    layer=layer,
                    role=name.rsplit(".", 1)[-1],
                    block=block,
                    hidden_conv=name in hidden,
                    group=group,
                    lr=recipe["lr"],
                    weight_decay=recipe.get("weight_decay", 0.0),
                )
            )
            for scope in ("global", "block:" + block, "layer:" + layer, "optimizer:" + group):
                indices[scope].append(len(self.params))
            self.params.append(p)
        self.scopes = [
            dict(scope=s, parameter_count=sum(self.params[i].numel() for i in ids)) for s, ids in indices.items()
        ]
        self.matrix = torch.tensor(
            [[int(i in ids) for i in range(len(self.params))] for ids in indices.values()],
            dtype=torch.float64,
            device=self.params[0].device,
        )

    def norm(self, tensors: Iterable[Tensor]) -> Tensor:
        squares = torch.stack([torch.linalg.vector_norm(t, dtype=torch.float64) for t in tensors]).square()
        return (self.matrix @ squares).sqrt()


class StepObserver:
    def __init__(
        self, groups: Groups, raw_steps: Sequence[int], *, capture_steps: bool = False, monitor_only: bool = False
    ):
        self.groups = groups
        self.monitor_only = monitor_only
        self.raw_steps = raw_steps
        self.saved = [torch.empty_like(p) for p in groups.params]
        self.gradients = [torch.empty_like(p) for p in groups.params] if capture_steps else []
        self.reset()

    def reset(self) -> None:
        self.raw: list[tuple[int, int, int, Tensor]] = []
        self.mean = self.groups.matrix.new_zeros((1 if self.monitor_only else len(self.groups.scopes), 3))
        self.m2 = torch.zeros_like(self.mean)
        self.count = torch.zeros_like(self.mean)
        self.steps = 0
        self.products: list[Tensor] = []
        self.batch_keys: list[tuple[int, int, int]] = []
        self.correct: list[Tensor] = []
        self.losses: list[float] = []
        self.rates: list[str] = []

    @torch.no_grad()
    def before_step(self) -> None:
        for copy, p in zip(self.saved, self.groups.params):
            copy.copy_(p)
        if self.gradients:
            self.rates.append(
                canonical({g.get("name", str(i)): g["lr"] for i, g in enumerate(self.groups.optimizer.param_groups)})
            )
            for grad, p in zip(self.gradients, self.groups.params):
                if p.grad is None:
                    raise RuntimeError("missing gradient on active parameter")
                grad.copy_(p.grad)
            return
        self.g = self.groups.norm(p.grad for p in self.groups.params if p.grad is not None)
        self.w = self.groups.norm(self.saved)

    def record_batch(self, correct: Tensor, loss_sum: float) -> None:
        if self.gradients:
            self.correct.append(correct)
            self.losses.append(loss_sum)

    def _products(self) -> Tensor:
        """One FP64 reduction per named tensor, including the actual post-step change."""
        rows = []
        states = getattr(self.groups.optimizer, "state", {})
        for before, grad, after in zip(self.saved, self.gradients, self.groups.params):
            w, g = before.double().flatten(), grad.double().flatten()
            d = after.double().flatten() - w
            values = [w.dot(w), g.dot(g), d.dot(d), g.dot(d), w.dot(d), g.dot(w)]
            state = states.get(after, {})
            if "trust_ratio" in state:
                values.extend(
                    torch.as_tensor(state[k], device=w.device, dtype=w.dtype)
                    for k in ("trust_ratio", "adam_norm", "weight_norm")
                )
            rows.append(torch.stack(values))
        return torch.stack(rows)

    @torch.no_grad()
    def after_step(self, step: int, batch: int, size: int) -> None:
        if self.gradients:
            products = self._products()
            self.products.append(products)
            self.batch_keys.append((step, batch, size))
            self.w, self.g, update = (self.groups.matrix @ products[:, :3]).sqrt().unbind(1)
        else:
            update = self.groups.norm(p.double() - copy for p, copy in zip(self.groups.params, self.saved))
        if self.monitor_only:
            # The first row is the global partition. Keep only the three live
            # MLflow means. All variances and layer summaries are computed offline.
            g, w, u = self.g[0], self.w[0], update[0]
            values = torch.stack((g, u, u / w)).unsqueeze(0)
            valid = torch.ones_like(values, dtype=torch.bool)
            valid[:, 2] = w > EPS
            self.count += valid
            self.mean += (torch.where(valid, values, self.mean) - self.mean) / self.count.clamp_min(1)
            return
        values = torch.stack((self.g, update, update / self.w), dim=1)
        valid = torch.ones_like(values, dtype=torch.bool)
        valid[:, 2] = self.w > EPS
        # Welford per (scope, metric). Mask before the update so a zero W
        # cannot poison the remaining observations.
        values = torch.where(valid, values, self.mean)
        self.count += valid
        delta = values - self.mean
        self.mean += delta / self.count.clamp_min(1)
        self.m2 += delta * (values - self.mean)
        self.steps += 1
        if batch in self.raw_steps:
            self.raw.append((step, batch, size, torch.stack((self.g, self.w, update), dim=1)))

    def details(self) -> tuple[list[Row], list[Row]]:
        """Transfer only compact reductions to the host once per epoch."""
        if not self.products:
            return [], []
        batches: list[Row] = []
        products: list[Row] = []
        values = torch.stack(self.products).tolist()
        counts = torch.stack(self.correct).tolist()
        for (step, batch, size), correct, loss, tensors in zip(
            self.batch_keys, counts, self.losses, values, strict=True
        ):
            batches.append(
                dict(
                    step=step,
                    batch=batch,
                    batch_size=size,
                    lr_json=self.rates[len(batches)],
                    correct=correct,
                    loss_sum=loss,
                    status="completed",
                    reason=None,
                )
            )
            for i, row in enumerate(tensors):
                ww, gg, dd, gd, wd, gw, *state = row
                trust, adam, weight = state or (None, None, None)
                products.append(
                    dict(
                        step=step,
                        tensor_id=i,
                        ww=ww,
                        gg=gg,
                        dd=dd,
                        gd=gd,
                        wd=wd,
                        gw=gw,
                        trust_ratio=trust,
                        adam_norm=adam,
                        weight_norm=weight,
                    )
                )
        return batches, products

    def monitoring(self) -> Row:
        means = torch.where(self.count[0] > 0, self.mean[0], torch.nan).tolist()
        return {k: v if math.isfinite(v) else None for k, v in zip(("G", "U", "relative_step"), means, strict=True)}

    def rows(self) -> tuple[list[Row], list[Row]]:
        steps = []
        moments = []
        for step, batch, size, norms in self.raw:
            for scope, (g, w, u) in zip(self.groups.scopes, norms.tolist()):
                steps.append(
                    dict(
                        **scope,
                        step=step,
                        batch=batch,
                        batch_size=size,
                        G=g,
                        W=w,
                        U=u,
                        relative_step=u / w if w > EPS else None,
                        status="completed",
                        reason=None if w > EPS else "small_weight_norm",
                        missing_gradients=0,
                    )
                )
        values = torch.stack((self.count, self.mean, self.m2), dim=2).tolist()
        for scope, stats in zip(self.groups.scopes, values):
            for metric, (count, mean, m2) in zip(("G", "U", "relative_step"), stats):
                n = int(count)
                moments.append(
                    dict(
                        **scope,
                        metric=metric,
                        n=n,
                        mean=mean if n else None,
                        M2=m2 if n else None,
                        variance=m2 / (n - 1) if n > 1 else None,
                        missing=self.steps - n,
                        frequency="every_step",
                        reason=None if n > 1 else "insufficient_steps",
                    )
                )
        return steps, moments


def _panel_products(base: tuple[Tensor, ...], first: tuple[Tensor, ...], second: tuple[Tensor, ...]) -> list[Row]:
    """Keep valid sides of a gradient triple even if one of the replicas failed."""
    values = []
    for clean, noisy1, noisy2 in zip(base, first, second, strict=True):
        a, b, c = clean.double().flatten(), noisy1.double().flatten(), noisy2.double().flatten()
        values.append(torch.stack([a.dot(a), b.dot(b), c.dot(c), a.dot(b), a.dot(c), b.dot(c)]))
    result = []
    for index, row in enumerate(torch.stack(values).tolist()):
        valid = [math.isfinite(x) for x in row[:3]]
        result.append(
            dict(
                tensor_id=index,
                **{
                    name: value if math.isfinite(value) else None
                    for name, value in zip(("g00", "g11", "g22", "g01", "g02", "g12"), row, strict=True)
                },
                **{f"reason_{i}": None if ok else "nonfinite" for i, ok in enumerate(valid)},
            )
        )
    return result


def probe_current(
    model: nn.Module,
    panel: Panel,
    groups: Groups,
    *,
    predictions: list[Row] | None = None,
    grams: list[Row] | None = None,
    panel_ids: IDs = (),
    class_order_hash: str = "",
) -> tuple[list[Row], list[Row]]:
    device = groups.params[0].device
    modes = {module: module.training for module in model.modules()}
    py_state, np_state = random.getstate(), np.random.get_state()
    probes: list[Row] = []
    totals: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0, 0, 0.0])
    offset = 0

    def gradient(x: Tensor, y: Tensor, noise: str, replica: int) -> tuple[Tensor, ...]:
        # Every side starts from the same random state and buffers, even for
        # modules that sample or mutate buffers in eval mode.
        random.setstate(batch_py)
        np.random.set_state(batch_np)
        torch.random.set_rng_state(batch_cpu)
        if batch_cuda is not None:
            torch.cuda.set_rng_state(batch_cuda, device)
        with torch.no_grad():
            for buf, original in buffers:
                buf.copy_(original)
        return measure(x, y, noise, replica)

    def measure(x: Tensor, y: Tensor, noise: str, replica: int) -> tuple[Tensor, ...]:
        if x.shape != clean.shape or len(y) != len(x):
            raise ValueError("inconsistent diagnostic panel dimensions")
        logits = model(x.to(device))
        if logits.ndim != 2 or logits.shape[0] != len(y):
            raise ValueError("unexpected panel logits shape")
        loss = nn.functional.cross_entropy(logits, y)
        counts = totals[noise, replica]
        counts[0] += len(y)
        value = float(loss.detach())
        valid = math.isfinite(value) and bool(torch.isfinite(logits.detach()).all()) and bool(torch.isfinite(x).all())
        if valid:
            counts[1] += int((logits.detach().argmax(1) == y).sum())
            counts[2] += value * len(y)
            grad = torch.autograd.grad(loss, groups.params)
        else:
            # One invalid batch invalidates this entire side of the panel.
            counts[2] = math.nan
            grad = tuple(torch.full_like(p, math.nan) for p in groups.params)
        if predictions is not None:
            ids = panel_ids[offset : offset + len(y)] if panel_ids else tuple(map(str, range(offset, offset + len(y))))
            vectors = logits.detach().float().tolist() if valid else [None] * len(y)
            for name, label, vector in zip(ids, y.tolist(), vectors, strict=True):
                predictions.append(
                    dict(
                        batch_id=batch,
                        probe_noise_id=noise,
                        noise_replica=replica,
                        object_id=name,
                        label=label,
                        logits=vector,
                        split="panel",
                        group_id=None,
                        class_order_hash=class_order_hash,
                        status="completed" if valid else "undefined",
                        reason=None if valid else "nonfinite",
                    )
                )
        return grad

    buffers = [(buf, buf.detach().clone()) for buf in model.buffers()]
    try:
        model.eval()
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.enable_grad():
            for batch, clean, labels, copies in panel():
                batch_py, batch_np = random.getstate(), np.random.get_state()
                batch_cpu = torch.random.get_rng_state()
                batch_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                y = labels.to(device)
                base = gradient(clean, y, "no_noise", 0)
                a = groups.norm(base)
                pending: dict[str, tuple[int, tuple[Tensor, ...]]] = {}
                for noise, replica, x in copies:
                    other = gradient(x, y, noise, replica)
                    if grams is not None:
                        if replica not in (1, 2):
                            raise ValueError("panel gradient triples require two replicas")
                        if noise in pending:
                            prev, gradient1 = pending.pop(noise)
                            if prev == replica:
                                raise ValueError("duplicate panel replica")
                            pair = (gradient1, other) if prev == 1 else (other, gradient1)
                            grams.extend(
                                dict(batch_id=batch, probe_noise_id=noise, **row)
                                for row in _panel_products(base, *pair)
                            )
                            del pair, gradient1
                        else:
                            pending[noise] = (replica, other)
                    b = groups.norm(other)
                    dot = groups.matrix @ torch.stack([(u.double() * v).sum() for u, v in zip(base, other)])
                    distance = groups.norm(u.double() - v for u, v in zip(base, other))
                    del other
                    for scope, (c, d, product, dist) in zip(
                        groups.scopes, torch.stack((a, b, dot, distance), dim=1).tolist()
                    ):
                        finite = all(math.isfinite(z) for z in (c, d, product, dist))
                        valid = finite and min(c, d) > EPS
                        probes.append(
                            dict(
                                **scope,
                                batch_id=batch,
                                batch_size=len(y),
                                probe_noise_id=noise,
                                noise_replica=replica,
                                clean_norm=c if finite else None,
                                noisy_norm=d if finite else None,
                                dot=product if finite else None,
                                distance=dist if finite else None,
                                cosine=max(-1.0, min(1.0, product / (c * d))) if valid else None,
                                status="completed" if valid else "undefined",
                                reason=None if valid else ("small_norm" if finite else "nonfinite"),
                            )
                        )
                del base
                if pending:
                    raise ValueError("missing panel replica")
                offset += len(y)
            if panel_ids and len(panel_ids) != offset:
                raise ValueError("incomplete diagnostic panel")
    finally:
        with torch.no_grad():
            for buf, original in buffers:
                buf.copy_(original)
        for module, mode in modes.items():
            module.training = mode
        random.setstate(py_state)
        np.random.set_state(np_state)
    clean_n, clean_correct, clean_loss = totals["no_noise", 0]
    if not clean_n:
        raise ValueError("empty diagnostic panel")
    transitions = paired_counts(predictions) if predictions is not None else {}
    scores = []
    for (noise, replica), (n, correct, loss) in totals.items():
        if n != clean_n:
            raise ValueError(f"incomplete panel for {noise} replica {replica}")
        valid = math.isfinite(loss)
        paired = valid and math.isfinite(clean_loss)
        reason = None if valid else "nonfinite"
        scores.append(
            dict(
                probe_noise_id=noise,
                noise_replica=replica,
                n=int(n),
                correct=int(correct) if valid else None,
                accuracy_pct=100 * correct / n if valid else None,
                drop_pp=100 * (clean_correct - correct) / n if paired else None,
                drop_reason=None if paired else reason or "invalid_clean",
                loss=loss / n if valid else None,
                loss_sum=loss if valid else None,
                **transitions.get((noise, replica), {}),
                reason=reason,
            )
        )
    return probes, scores


def paired_counts(predictions: list[Row]) -> dict[tuple[str, int], Row]:
    """Count transitions only on matched objects with two finite predictions."""
    sides: dict[tuple[str, int], dict[str, tuple[int, int, int | None]]] = defaultdict(dict)
    for row in predictions:
        values = row["logits"]
        predicted = max(range(len(values)), key=values.__getitem__) if values is not None else None
        side = sides[row["probe_noise_id"], row["noise_replica"]]
        oid = row["object_id"]
        if oid in side:
            raise ValueError("Duplicate panel object")
        side[oid] = (row["batch_id"], row["label"], predicted)
    clean = sides["no_noise", 0]
    result = {}
    for key, side in sides.items():
        if side.keys() != clean.keys():
            raise ValueError("Different panel objects")
        counts = dict(matched=0, n00=0, n01=0, n10=0, n11=0, wrong_to_wrong=0)
        for oid, (batch, label, after) in side.items():
            b, y, before = clean[oid]
            if (batch, label) != (b, y):
                raise ValueError("Different panel labels or batches")
            if before is None or after is None:
                continue
            counts["matched"] += 1
            counts[f"n{int(before==y)}{int(after==y)}"] += 1
            counts["wrong_to_wrong"] += int(before != y and after != y and before != after)
        result[key] = counts
    return result
