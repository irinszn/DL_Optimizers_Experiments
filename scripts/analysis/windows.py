"""Per-fit step distributions and paired gradient cosines from signed products."""
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import EarlySelectionConfig
from src.experiment.metrics import _tensor_scopes
from src.experiment.store import StageIndex, StageResults
from src.types import Row


def norm_windows(folder: Path, ranges: list[tuple[int, int]], last_complete: int) -> Iterator[Row]:
    """Inclusive epoch ranges. One equally weighted observation per successful step."""
    if not ranges or any(a < 1 or a > b for a, b in ranges):
        raise ValueError("Expected nonempty inclusive epoch ranges starting at 1 or later")
    tensors, scopes = _tensor_scopes(folder)
    path = folder / "tensor_steps.parquet"
    epochs = np.empty(0, dtype=int)
    products = np.empty((0, len(tensors), 2))
    if path.exists():
        data = pq.ParquetFile(path).read(columns=["epoch", "step", "tensor_id", "gg", "dd"])
        data = data.sort_by([("step", "ascending"), ("tensor_id", "ascending")])
        ids = data["tensor_id"].to_numpy().reshape(-1, len(tensors))
        steps = data["step"].to_numpy().reshape(ids.shape)
        labels = data["epoch"].to_numpy().reshape(ids.shape)
        if not (
            np.all(ids == np.arange(len(tensors)))
            and np.all(steps == np.arange(1, len(ids) + 1)[:, None])
            and np.all(labels == labels[:, :1])
        ):
            raise ValueError("Incomplete tensor steps")
        epochs = labels[:, 0]
        products = np.stack([data[k].to_numpy() for k in ("gg", "dd")], axis=1).reshape(-1, len(tensors), 2)
    for scope, indices in scopes.items():
        if scope != "global" and not scope.startswith("optimizer:"):
            continue
        squares = products[:, indices, :].sum(axis=1)
        norms = np.sqrt(np.where(squares >= 0, squares, np.nan))
        for start, end in dict.fromkeys(ranges):
            selected = norms[(epochs >= start) & (epochs <= end)]
            for metric, sample in zip(("G", "U"), selected.T):
                values = sample[np.isfinite(sample)]
                yield dict(
                    scope=scope,
                    metric=metric,
                    start_epoch=start,
                    end_epoch=end,
                    complete=end <= last_complete,
                    n=len(values),
                    invalid=len(sample) - len(values),
                    ddof=1,
                    mean=float(values.mean()) if len(values) else None,
                    variance=float(values.var(ddof=1)) if len(values) > 1 else None,
                    reason=None if len(values) > 1 else "insufficient_steps",
                )


def paired_cosines(folder: Path, epsilon: float = 1e-12) -> Iterator[Row]:
    """Aggregate a tensor partition before normalizing. Invalid sides affect only incident pairs."""
    path = folder / "panel_grams.parquet"
    if not path.exists():
        return
    tensors, scopes = _tensor_scopes(folder)
    keys = ["epoch", "batch_id", "probe_noise_id"]
    fields = ["g00", "g11", "g22", "g01", "g02", "g12"]
    frame = pq.ParquetFile(path).read(columns=[*keys, "tensor_id", *fields]).to_pandas()
    for (epoch, batch, noise), group in frame.groupby(keys):
        ordered = group.sort_values("tensor_id")
        if not np.array_equal(ordered["tensor_id"], np.arange(len(tensors))):
            raise ValueError("Incomplete panel gradient triple")
        grams = ordered[fields].to_numpy(dtype=float)
        for scope, indices in scopes.items():
            totals = grams[indices].sum(axis=0)
            for i, j, k in ((0, 1, 3), (0, 2, 4), (1, 2, 5)):
                a, b, dot = totals[[i, j, k]]
                reason = None
                if not np.isfinite([a, b, dot]).all() or min(a, b) < 0:
                    reason = "nonfinite"
                elif min(np.sqrt(a), np.sqrt(b)) <= epsilon:
                    reason = "small_norm"
                yield dict(
                    epoch=int(epoch),
                    batch_id=int(batch),
                    probe_noise_id=noise,
                    scope=scope,
                    pair=f"{i}{j}",
                    reason=reason,
                    cosine=None if reason else float(np.clip(dot / np.sqrt(a) / np.sqrt(b), -1, 1)),
                )


def write_windows(
    root: Path, output: Path, index: StageIndex, records: StageResults, cfg: EarlySelectionConfig
) -> None:
    schema = pa.schema(
        [
            (k, kind)
            for kind, fields in (
                (pa.string(), ("fit_id", "attempt_id", "scope", "metric", "reason")),
                (pa.int64(), ("seed", "start_epoch", "end_epoch", "n", "invalid", "ddof")),
                (pa.bool_(), ("complete",)),
                (pa.float64(), ("mean", "variance")),
            )
            for k in fields
        ]
    )
    results = {r.fit_id: r for r in records.results}
    with pq.ParquetWriter(output / "norm_windows.parquet", schema, compression="zstd") as writer:
        for spec in index.specs:
            if spec.execution.get("measurement_schema", 1) < 3:
                continue
            result = results[spec.fit_id]
            folder = root / "fits" / spec.fit_id / result.attempt_id
            ranges = [(i, i) for i in range(1, (result.failed_epoch or spec.epochs) + 1)]
            ranges.extend((1, h) for h in [*cfg.experiment.selection.horizons(spec.epochs), spec.epochs])
            rows = [
                dict(fit_id=spec.fit_id, attempt_id=result.attempt_id, seed=spec.seed, **row)
                for row in norm_windows(folder, ranges, result.last_complete_epoch)
            ]
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
