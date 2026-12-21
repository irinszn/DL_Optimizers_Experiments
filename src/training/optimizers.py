"""Named parameter groups for the early selection methods.

Independent implementations of the update equations, checked against
https://github.com/google/automl/blob/master/lion/lion_pytorch.py (Google Research, Apache-2.0)
and https://github.com/KellerJordan/Muon/blob/64560829f70a216f8263ea8ae0fefeac8b451d36/muon.py .
Only the direction is flattened for Muon. Original gradients remain intact.
"""

import json
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer

from src.models import hidden_conv_names
from src.registry import SEARCH_OPTIMIZERS
from src.types import Candidate


def _muon(direction: Tensor, steps: int) -> Tensor:
    rows = len(direction)
    x = direction.flatten(1).bfloat16()
    ratio = rows / x.size(1)
    if ratio > 1:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        polynomial = (-4.775 * gram) + ((2.0315 * gram) @ gram)
        x = (3.4445 * x) + (polynomial @ x)
    if ratio > 1:
        x = x.T * math.sqrt(ratio)
    return x.reshape_as(direction)


class _MomentumOptimizer(Optimizer):
    """Decoupled decay and one moving average per tensor for Lion or Muon."""

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        for group in self.param_groups:
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["moment"] = torch.zeros_like(param)
                m = state["moment"]
                if group["name"] == "muon":
                    beta = group["momentum"]
                    m.lerp_(grad, 1 - beta)
                    update = _muon(grad.lerp(m, beta) if group["nesterov"] else m, group["ns_steps"])
                else:
                    b1, b2 = group["betas"]
                    update = (b1 * m + (1 - b1) * grad).sign()
                    m.mul_(b2).add_(grad, alpha=1 - b2)
                param.mul_(1 - group["lr"] * group["weight_decay"]).add_(update, alpha=-group["lr"])
        return loss


class Hybrid:
    def __init__(self, muon: Optimizer, adamw: Optimizer):
        self.parts = {"muon": muon, "adamw": adamw}

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [group for part in self.parts.values() for group in part.param_groups]

    def step(self) -> None:
        for part in self.parts.values():
            part.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for part in self.parts.values():
            part.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {key: part.state_dict() for key, part in self.parts.items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for name, part in self.parts.items():
            part.load_state_dict(state_dict[name])


def build_optimizer(model: nn.Module, candidate: Candidate) -> Optimizer | Hybrid:
    options = json.loads(candidate.sampled_json)
    fixed = json.loads(candidate.fixed_json)
    for key, value in options.items():
        if (
            not math.isfinite(value)
            or value < 0
            or (key.endswith("lr") or key == "momentum")
            and value == 0
            or key.startswith("beta")
            and value >= 1
        ):
            raise ValueError(f"invalid {key}: {value}")
    if "beta1" in options:
        options["betas"] = options.pop("beta1"), options.pop("beta2")
    if set(options) & set(fixed):
        raise ValueError("fixed and sampled arguments overlap")

    named = {k: p for k, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    if not named or len(set(named.values())) != len(named):
        raise ValueError("expected unique trainable parameters")

    def group(name: str, keys: list[str]) -> dict[str, Any]:
        return {"name": name, "param_names": keys, "params": [named[k] for k in keys]}

    impl = candidate.implementation
    params = [group("all", list(named))]
    args = options | fixed
    if impl in SEARCH_OPTIMIZERS:
        return SEARCH_OPTIMIZERS[impl](params, **args)
    if impl == "lion_google_reference":
        return _MomentumOptimizer(params, args)
    if impl != "single_device_muon_conv_plus_torch_adamw":
        raise ValueError(f"unknown implementation {impl}")
    groups = json.loads(candidate.groups_json)
    keys = hidden_conv_names(model)
    # Historical candidates stored an explicit list. Keep its order for optimizer state loading.
    requested = groups.get("muon")
    if isinstance(requested, list) and sorted(requested) == sorted(keys):
        keys = requested
    elif requested != "hidden_convs":
        raise ValueError(f"unexpected Muon groups: {groups}")
    if (
        groups.get("adamw") != "complement"
        or not keys
        or len(named) <= len(keys)
        or any(k not in named or named[k].ndim != 4 for k in keys)
    ):
        raise ValueError("missing Muon convolution or AdamW complement")
    if named[keys[0]].is_cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Muon requires bfloat16 support")
    muon = _MomentumOptimizer(
        [group("muon", keys)],
        dict(**fixed["muon"], lr=options["muon_lr"], weight_decay=options["muon_weight_decay"], ns_dtype="bfloat16"),
    )
    fixed["adamw"]["betas"] = tuple(fixed["adamw"]["betas"])
    auxiliary = AdamW(
        [group("adamw", [k for k in named if k not in keys])],
        **fixed["adamw"],
        lr=options["adamw_lr"],
        weight_decay=options["adamw_weight_decay"],
    )
    return Hybrid(muon, auxiliary)
