"""One local writer. Only accepted markers publish complete attempts."""

import json
import logging
import math
from array import array
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Iterator
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock, Timeout
from pydantic import TypeAdapter

from src.experiment.journal import percent
from src.types import Assignment, Candidate, EpochRow, Evaluation, FitResult, FitSpec, Row, Selection, Snapshot
from src.utils import canonical, checksum, digest

if TYPE_CHECKING:
    from src.experiment.mlflow_logger import Tracking

MEASUREMENT_SCHEMA = 4
logger = logging.getLogger(__name__)


@contextmanager
def writer(root: Path) -> Iterator[None]:
    """Allows one process at a time to publish results for this series."""
    root.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(root / ".writer", timeout=0):
            yield
    except Timeout as exc:
        raise RuntimeError(f"Another writer holds {root}") from exc


def save_json(path: Path, value: Any) -> None:
    """Publishes a complete JSON file by atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(canonical(value), encoding="utf8")
    temp.replace(path)


def read_json(path: Path) -> Any:
    """Reads a local JSON record."""
    return json.loads(path.read_text(encoding="utf8"))


def write_table(path: Path, rows: list[Row], csv: bool = False) -> None:
    """Writes a Parquet table and optionally its CSV representation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys(k for row in rows for k in row)
    # Infer nullable scalar types across the entire table. A dense C² column can
    # exceed Arrow's list offsets or CSV string limit, so only build a batch at a time.
    matrices = {"train_confusion", "val_confusion", "confusion"}.intersection(keys)
    columns = {
        k: pa.array([row.get(k) for row in rows], type=pa.list_(pa.float32()) if k == "logits" else None)
        for k in keys
        if k not in matrices
    }
    schema = pa.schema([(k, pa.list_(pa.int64()) if k in matrices else columns[k].type) for k in keys])
    temp, csv_temp = path.with_suffix(".tmp"), path.with_suffix(".csv.tmp")
    batch_size = 512 if matrices else max(1, len(rows))
    with ExitStack() as stack:
        parquet = stack.enter_context(pq.ParquetWriter(temp, schema, compression="zstd"))
        if csv and rows:
            from pyarrow.csv import CSVWriter

            csv_schema = pa.schema(
                [(k, pa.string() if pa.types.is_nested(t) else t) for k, t in zip(keys, schema.types)]
            )
            writer = stack.enter_context(CSVWriter(str(csv_temp), csv_schema))
        for start in range(0, len(rows), batch_size):
            data = pa.table(
                {
                    k: pa.array([row.get(k) for row in rows[start : start + batch_size]], type=schema.field(k).type)
                    if k in matrices
                    else columns[k].slice(start, batch_size)
                    for k in keys
                }
            )
            parquet.write_table(data)
            if csv:
                for i, column in enumerate(data):
                    if pa.types.is_nested(column.type):
                        name = data.column_names[i]
                        values = [canonical(row.get(name)) for row in rows[start : start + batch_size]]
                        data = data.set_column(i, name, pa.array(values))
                writer.write_table(data)
    temp.replace(path)
    if csv and rows:
        csv_temp.replace(path.with_suffix(".csv"))
    elif csv:
        # A rebuilt report may have no remaining failures after recovery.
        path.with_suffix(".csv").unlink(missing_ok=True)


def fit_inputs(spec: FitSpec) -> Row:
    """Returns the inputs that determine the training trajectory."""
    d = asdict(spec)
    for key in ("fit_id", "requested_horizons", "candidate"):
        d.pop(key)
    return dict(d, params_hash=spec.candidate.params_hash)


def validate(spec: FitSpec, result: FitResult, epochs: list[EpochRow], shots: list[Snapshot]) -> None:
    """Checks epoch continuity, sample counts and the first maximum for every snapshot."""
    n = result.last_complete_epoch
    if (
        result.fit_id != spec.fit_id
        or not (
            result.status == "completed"
            and n == spec.epochs
            or result.status == "diverged"
            and 0 <= n < spec.epochs
            and result.failed_epoch == n + 1
            and result.reason
        )
        or len(epochs) != n
    ):
        raise ValueError(f"Invalid result {result}")
    for i, e in enumerate(epochs, 1):
        if not (
            e.fit_id == spec.fit_id
            and e.attempt_id == result.attempt_id
            and e.status == "completed"
            and e.epoch == i
            and e.train_n == spec.recipe.get("train_size", e.train_n) > 0
            and e.val_n == spec.recipe.get("val_size", e.val_n) > 0
            and 0 <= e.val_correct <= e.val_n
            and math.isclose(e.val_accuracy_pct, 100 * e.val_correct / e.val_n)
            and math.isfinite(e.train_loss)
            and math.isfinite(e.val_loss)
        ):
            raise ValueError(f"Invalid epoch {e}")
    required = {h for h in spec.requested_horizons if h <= n}
    if not required.issubset({s.requested_horizon for s in shots}):
        raise ValueError("Missing requested snapshots")
    if spec.execution.get("measurement_schema", 1) >= 4:
        if len({s.requested_horizon for s in shots}) != len(shots) or any(
            spec.phase in ("screen", "recheck")
            or not 1 <= s.requested_horizon <= n
            or s.path != f"{s.best_epoch}.pt"
            or s.checkpoint_id
            != digest([result.artifact_refs.get("checkpoint_fit_id", spec.fit_id), s.best_epoch, s.checksum])
            for s in shots
        ):
            raise ValueError("Invalid snapshot identity or horizon")
    for shot in shots:
        best = max(epochs[: shot.requested_horizon], key=lambda e: e.val_correct)
        if shot.fit_id != spec.fit_id or shot.best_epoch != best.epoch or shot.best_accuracy != best.val_accuracy_pct:
            raise ValueError(f"Incorrect snapshot {shot}")


_STREAMS = (
    "training_steps",
    "norm_moments",
    "probes",
    "batches",
    "tensor_steps",
    "validation_predictions",
    "panel_predictions",
    "panel_grams",
)
_MEASUREMENTS = ("epochs", "timings", "paired_validation", "tensors", *_STREAMS)


def accepted_metadata(root: Path, fit_id: str, attempt_id: str | None = None) -> Row | None:
    """Resolves the current marker or a published historical attempt."""
    marker = root / "fits" / fit_id / "accepted.json"
    if not marker.exists():
        return None
    meta = read_json(marker)
    if attempt_id is not None and meta["attempt_id"] != attempt_id:
        archived = marker.parent / attempt_id / "accepted.json"
        if not archived.is_file():
            return None
        meta = read_json(archived)
        if meta["attempt_id"] != attempt_id:
            raise ValueError(f"Wrong attempt {archived}")
    return meta


def measurement_coverage(root: Path, spec: FitSpec, result: FitResult) -> Row:
    """Counts published rows without treating legacy measurements as verified."""
    folder = root / "fits" / spec.fit_id / result.attempt_id
    meta = accepted_metadata(root, spec.fit_id, result.attempt_id)
    if meta is None:
        raise ValueError(f"Unpublished attempt {folder}")
    schema = spec.execution.get("measurement_schema", 1)
    status = "verified_prefix" if result.status == "diverged" else "verified"
    coverage = dict(
        fit_id=spec.fit_id,
        attempt_id=result.attempt_id,
        measurement_schema=schema,
        measurement_status=status if schema >= 2 else "legacy_unverified",
    )
    coverage["unavailable"] = (
        ""
        if schema >= 3
        else "tensor_steps,batches,validation_predictions,panel_predictions,panel_grams,epoch_confusion"
    )
    coverage.update(finalize_s=meta.get("finalize_s"), disk_bytes=meta.get("disk_bytes"))
    for name in _MEASUREMENTS:
        path = folder / f"{name}.parquet"
        coverage[f"{name}_rows"] = pq.ParquetFile(path).metadata.num_rows if path.name in meta["files"] else 0
    return coverage


def _check_measurements(
    folder: Path, files: dict[str, str], spec: FitSpec, result: FitResult, epochs: list[EpochRow]
) -> None:
    """Checks the actual serialized prefix on both sides of publication."""
    schema = spec.execution.get("measurement_schema", 1)
    if schema == 1:
        return
    if schema not in (2, 3, MEASUREMENT_SCHEMA):
        raise ValueError(f"Unknown measurement schema {schema}")

    def check(name: str, fields: tuple[str, ...], expected: set[tuple], metrics: tuple[str, ...]) -> Iterator[Row]:
        path = folder / f"{name}.parquet"
        if path.name in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    key = tuple(row.get(field) for field in fields)
                    if (
                        row.get("fit_id") != spec.fit_id
                        or row.get("attempt_id") != result.attempt_id
                        or key not in expected
                    ):
                        raise ValueError(f"{name}: invalid or duplicate key {key}")
                    expected.remove(key)
                    for metric in metrics:
                        reason = row.get("drop_reason" if metric == "drop_pp" else "reason")
                        if (
                            metric not in row
                            or (row[metric] is None and not reason)
                            or (row[metric] is not None and not math.isfinite(row[metric]))
                        ):
                            raise ValueError(f"{name}: invalid {metric} for {key}")
                    yield row
        if expected:
            raise ValueError(f"{name}: missing {len(expected)} rows, e.g. {next(iter(expected))}")

    diag = spec.diagnostics
    steps = {0: 0}
    for e in epochs:
        steps[e.epoch] = steps[e.epoch - 1] + math.ceil(e.train_n / spec.batch_size)
        if e.step != steps[e.epoch]:
            raise ValueError(f"epochs: invalid step at {e.epoch}")
    points = [p for p in diag.get("probe_epochs", []) if p in steps]
    for row in check(
        "timings",
        (),
        {()},
        (
            "duration_s",
            "train_s",
            "val_s",
            "probe_s",
            "prepare_s",
            "write_s",
            "steps",
            "train_n",
            "probes",
            "initial_allocated_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        ),
    ):
        if (
            row["probes"] != len(points)
            or any(row[k] != result.timings.get(k) for k in row if k not in ("fit_id", "attempt_id"))
            or row["steps"] < steps[result.last_complete_epoch]
            or result.status == "completed"
            and (row["steps"] != steps[result.last_complete_epoch] or row["train_n"] != sum(e.train_n for e in epochs))
        ):
            raise ValueError("timings: inconsistent counters")

    if schema >= 3:
        _check_full(folder, files, spec, result, epochs, points)

    scopes = result.artifact_refs.get("measurement_scopes", {}) if diag else {}
    if diag and (
        "global" not in scopes
        or any(n <= 0 for n in scopes.values())
        or any(
            sum(n for scope, n in scopes.items() if scope.startswith(prefix)) != scopes["global"]
            for prefix in ("block:", "layer:", "optimizer:")
        )
    ):
        raise ValueError("Missing measurement scopes")
    raw = {
        (e.epoch, b, steps[e.epoch - 1] + b, min(spec.batch_size, e.train_n - (b - 1) * spec.batch_size), s, n)
        for e in epochs
        for b in (diag.get("raw_steps", []) if schema < 4 else [])
        for s, n in scopes.items()
    }
    for row in check(
        "training_steps",
        ("epoch", "batch", "step", "batch_size", "scope", "parameter_count"),
        raw,
        ("G", "W", "U", "relative_step"),
    ):
        if any(row[k] is None for k in ("G", "W", "U")):
            raise ValueError("training_steps: missing norm")
        if row.get("status") != "completed" or not row.get("lr_json"):
            raise ValueError("training_steps: invalid status or learning rate")

    moments = {(e.epoch, s, n, m) for e in epochs for s, n in scopes.items() for m in ("G", "U", "relative_step")}
    if schema >= 4:
        moments.clear()
    for row in check(
        "norm_moments",
        ("epoch", "scope", "parameter_count", "metric"),
        moments,
        ("n", "missing", "mean", "M2", "variance"),
    ):
        epoch = row["epoch"]
        if (
            row["n"] is None
            or row["missing"] is None
            or (row["n"] > 0 and (row["mean"] is None or row["M2"] is None))
            or (row["variance"] is not None) != (row["n"] > 1)
            or row["n"] + row["missing"] != steps[epoch] - steps[epoch - 1]
        ):
            raise ValueError("norm_moments: inconsistent step count")

    panel = diag.get("panel", {})
    size, batches = panel.get("batch_size", 0), panel.get("batches", 0)
    if points and (
        not size or not batches or not panel.get("noise_replicas") or "no_noise" not in diag.get("scenarios", [])
    ):
        raise ValueError("probes: missing panel settings")
    copies = [
        (q, i)
        for q in diag.get("scenarios", [])
        if q != "no_noise"
        for i in range(1, panel.get("noise_replicas", 0) + 1)
    ]
    panel_id = diag.get("panel_id") or digest([spec.split_id, diag])
    common = ("epoch", "step", "panel_id", "probe_noise_id", "noise_replica")
    pairs = {
        (e, steps[e], panel_id, q, i, b, size, s, n)
        for e in points
        for q, i in copies
        for b in range(1, batches + 1)
        for s, n in scopes.items()
    }
    for row in check(
        "probes",
        common + ("batch_id", "batch_size", "scope", "parameter_count"),
        pairs,
        ("clean_norm", "noisy_norm", "dot", "distance", "cosine"),
    ):
        observed = (row["clean_norm"], row["noisy_norm"], row["dot"], row["distance"])
        if row.get("reason") == "nonfinite":
            if any(v is not None for v in observed) or row["cosine"] is not None:
                raise ValueError("probes: invalid nonfinite observation")
        elif any(v is None for v in observed):
            raise ValueError("probes: missing raw gradient measurement")
        elif row.get("reason") != ("small_norm" if row["cosine"] is None else None):
            raise ValueError("probes: inconsistent reason")
        if row.get("status") != ("undefined" if row["cosine"] is None else "completed"):
            raise ValueError("probes: inconsistent status")

    quality = {(e, steps[e], panel_id, q, i, size * batches) for e in points for q, i in [("no_noise", 0), *copies]}
    for row in check("paired_validation", common + ("n",), quality, ("correct", "accuracy_pct", "loss", "drop_pp")):
        if any((row[field] is None) != bool(row.get("reason")) for field in ("correct", "accuracy_pct", "loss")):
            raise ValueError("paired_validation: inconsistent reason")
        if schema >= 4:
            if (row["loss_sum"] is None) != bool(row["reason"]) or (
                row["loss_sum"] is not None and not math.isclose(row["loss_sum"], row["loss"] * row["n"])
            ):
                raise ValueError("paired_validation: invalid loss sum")
            if row["probe_noise_id"] != "no_noise":
                if sum(row[k] for k in ("n00", "n01", "n10", "n11")) != row["matched"] or not (
                    0 <= row["wrong_to_wrong"] <= row["n00"] <= row["matched"] <= row["n"]
                ):
                    raise ValueError("paired_validation: invalid paired counts")
        if row["correct"] is not None and (
            not 0 <= row["correct"] <= row["n"] or row["accuracy_pct"] != 100 * row["correct"] / row["n"]
        ):
            raise ValueError("paired_validation: inconsistent accuracy")


class Attempt:
    """Buffers one fit until its rows and snapshots can be published together."""

    def __init__(self, root: Path, spec: FitSpec, tracking: "Tracking | None" = None):
        self.tracking = tracking
        self.spec = spec
        self.attempt_id = uuid4().hex
        self.final = root / "fits" / spec.fit_id / self.attempt_id
        self.path = self.final.with_suffix(".partial")
        self.path.mkdir(parents=True)
        save_json(self.path / "spec.json", spec)
        self.rows: dict[str, list[Row]] = {}
        self.shots: list[Snapshot] = []
        self.streams: dict[str, pq.ParquetWriter] = {}

    def write(self, table: str, rows: list[Row]) -> None:
        if table == "epochs" and self.spec.phase != "timing_only":
            for row in rows:
                logger.info(
                    "Epoch %d/%d | Train Loss: %.4f | Train Acc: %s | Val Loss: %.4f | Val Acc: %.2f%% | Val F1: %s",
                    row["epoch"],
                    self.spec.epochs,
                    row["train_loss"],
                    percent(row.get("train_accuracy_pct")),
                    row["val_loss"],
                    row["val_accuracy_pct"],
                    percent(row.get("val_macro_f1_pct")),
                    extra={"details": f" | Train: {row['train_s']:.2f}s | Val: {row['val_s']:.2f}s"},
                )
        if self.tracking and rows:
            self.tracking.write(self.spec, self.attempt_id, table, rows)
        batch = self.rows.setdefault(table, [])
        batch.extend(rows)
        if table in _STREAMS and len(batch) >= 512:
            self._flush(table)

    def _flush(self, name: str) -> None:
        batch = self.rows[name]
        if not batch:
            return
        # Nullable numeric columns can first appear as entirely missing.
        if name not in self.streams:
            inferred = pa.Table.from_pylist(batch).schema
            schema = pa.schema(
                [
                    (
                        f.name,
                        pa.list_(pa.float32())
                        if f.name == "logits"
                        else pa.string()
                        if f.name.startswith("reason") or f.name == "group_id"
                        else pa.float64()
                        if pa.types.is_null(f.type)
                        else f.type,
                    )
                    for f in inferred
                ]
            )
            self.streams[name] = pq.ParquetWriter(self.path / f"{name}.parquet", schema, compression="zstd")
        stream = self.streams[name]
        stream.write_table(pa.Table.from_pylist(batch, schema=stream.schema))
        batch.clear()

    def interrupt(self) -> None:
        """Best effort preservation for inspection. Never publish partial data."""
        try:
            for name, rows in self.rows.items():
                if rows:
                    if name in _STREAMS:
                        self._flush(name)
                    else:
                        write_table(self.path / f"{name}.parquet", rows)
        finally:
            self.close()

    def close(self) -> None:
        for stream in self.streams.values():
            stream.close()

    def snapshot(self, horizon: int, best_epoch: int, best_accuracy: float, state_dict: dict[str, Any]) -> Snapshot:
        import torch

        path = self.path / f"{best_epoch}.pt"
        if not path.exists():
            torch.save(state_dict, path)
            logger.info(
                "Saved checkpoint %s (best epoch %d of %d, Val Acc: %.2f%%)",
                path.name,
                best_epoch,
                horizon,
                best_accuracy,
            )
        sha = checksum(path)
        cid = digest([self.spec.fit_id, best_epoch, sha])
        shot = Snapshot(self.spec.fit_id, horizon, best_epoch, cid, path.name, sha, best_accuracy)
        self.shots.append(shot)
        return shot

    def finish(self, result: FitResult) -> None:
        started = perf_counter()
        if result.attempt_id != self.attempt_id:
            raise ValueError("Wrong attempt")
        epochs = [EpochRow(**e) for e in self.rows.get("epochs", [])]
        validate(self.spec, result, epochs, self.shots)
        if self.shots:
            self.write("snapshots", [asdict(s) for s in self.shots])
        for name in _STREAMS:
            if name in self.rows and (name in self.streams or self.spec.execution.get("measurement_schema", 1) >= 3):
                self._flush(name)
        self.close()
        for name, rows in self.rows.items():
            if rows:
                write_table(self.path / f"{name}.parquet", rows)
        save_json(self.path / "result.json", result)
        hashes = {p.name: checksum(p) for p in self.path.iterdir()}
        _check_measurements(self.path, hashes, self.spec, result, epochs)
        self.path.rename(self.final)
        marker = self.final.parent / "accepted.json"
        if marker.exists():
            # A new horizon may require another fit. Older reports still point to the original attempt.
            previous = read_json(marker)
            save_json(marker.parent / previous["attempt_id"] / "accepted.json", previous)
        save_json(
            marker,
            dict(
                attempt_id=self.attempt_id,
                files=hashes,
                inputs=fit_inputs(self.spec),
                finalize_s=perf_counter() - started,
                disk_bytes=sum((self.final / name).stat().st_size for name in hashes),
            ),
        )
        if result.status == "diverged":
            logger.warning(
                "Training diverged during %s at epoch %s: %s",
                result.artifact_refs.get("failed_operation"),
                result.failed_epoch,
                result.reason,
            )


def load_accepted_fit(
    root: Path, spec: FitSpec, *, weights: bool = True, attempt_id: str | None = None
) -> tuple[FitResult, list[EpochRow], list[Snapshot]] | None:
    """Checks a published attempt and returns its result, curve and snapshots."""
    meta = accepted_metadata(root, spec.fit_id, attempt_id)
    if meta is None:
        return None
    marker = root / "fits" / spec.fit_id / "accepted.json"
    if canonical(meta["inputs"]) != canonical(fit_inputs(spec)):
        raise ValueError(f"Input mismatch {marker}")
    path = marker.parent / meta["attempt_id"]
    if not {"result.json", "spec.json"}.issubset(meta["files"]):
        raise ValueError(f"Unverified attempt metadata {path}")
    for table in (*_MEASUREMENTS, "snapshots"):
        filename = f"{table}.parquet"
        if filename not in meta["files"] and (path / filename).exists():
            raise ValueError(f"Unverified measurement file {path/filename}")
    for name, sha in meta["files"].items():
        if not weights and name.endswith(".pt"):
            continue
        if checksum(path / name) != sha:
            raise ValueError(f"Checksum mismatch {path/name}")
    result = FitResult(**read_json(path / "result.json"))
    if result.attempt_id != path.name:
        raise ValueError(f"Wrong attempt {path}")

    def rows(name: str) -> list[Row]:
        return pq.ParquetFile(path / name).read().to_pylist() if name in meta["files"] else []

    epochs = [EpochRow(**e) for e in rows("epochs.parquet")]
    shots = [Snapshot(**s) for s in rows("snapshots.parquet")]
    if any(meta["files"].get(s.path) != s.checksum for s in shots):
        raise ValueError(f"Invalid checkpoint {path}")
    if any(
        h <= result.last_complete_epoch and h not in {s.requested_horizon for s in shots}
        for h in spec.requested_horizons
    ):
        return None
    validate(spec, result, epochs, shots)
    _check_measurements(path, meta["files"], spec, result, epochs)

    # Accepted curves live across all stages, including on resume. Pack verified
    # nonnegative counts without narrowing the persistent Parquet representation.
    def packed(values: Sequence[int] | None) -> Sequence[int] | None:
        if not values:
            return values
        return array("H" if max(values) < 2**16 else "Q", values)

    epochs = [
        replace(e, train_confusion=packed(e.train_confusion), val_confusion=packed(e.val_confusion)) for e in epochs
    ]
    return result, epochs, shots


def evaluation_id(checkpoint_id: str, test_set_id: str) -> str:
    """Identifies a test call by weights, test data and metric definition."""
    return digest([checkpoint_id, test_set_id, "all_classes_macro_v3"])


def evaluation(root: Path, cid: str, eid: str, value: Evaluation | None = None) -> Evaluation | None:
    """Stores or retrieves one test result for a checkpoint and test set."""
    path = root / "tests" / cid / f"{eid}.parquet"
    marker = path.with_suffix(".json")
    if value is not None:
        _validate_evaluation(path, cid, eid, value)
        write_table(path, [asdict(value)])
        save_json(marker, checksum(path))
    if not marker.exists() or not path.exists():
        return None
    if checksum(path) != read_json(marker):
        raise ValueError(f"Checksum mismatch {path}")
    data = pq.ParquetFile(path).read()
    if data.num_rows != 1:
        raise ValueError(f"Expected one evaluation {path}")
    row = Evaluation(**data.to_pylist()[0])
    if row.prediction_hash and not path.with_suffix(".predictions.parquet").is_file():
        return None
    _validate_evaluation(path, cid, eid, row)
    return row


@dataclass
class StageIndex:
    """Records the accepted attempts and decisions used by one plan."""

    candidates: list[Candidate]
    specs: list[FitSpec] = field(default_factory=list)
    shortlists: list[Selection] = field(default_factory=list)
    selections: list[Selection] = field(default_factory=list)
    assignments: list[Assignment] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    tests: list[tuple[str, str]] = field(default_factory=list)
    attempts: dict[str, str] = field(default_factory=dict)


@dataclass
class StageResults:
    """Holds the verified rows needed to compute the next stage and its summary."""

    results: list[FitResult] = field(default_factory=list)
    curves: dict[str, list[EpochRow]] = field(default_factory=dict)
    shots: list[Snapshot] = field(default_factory=list)
    tests: list[Evaluation] = field(default_factory=list)

    def add(self, result: FitResult, epochs: list[EpochRow], shots: list[Snapshot]) -> None:
        self.results.append(result)
        self.curves[result.fit_id] = epochs
        self.shots.extend(shots)


def save_index(folder: Path, index: StageIndex, records: StageResults) -> None:
    """Commit a stage without materializing any research tables."""
    fits = {}
    root = folder.parents[1]
    for result in records.results:
        meta = accepted_metadata(root, result.fit_id, result.attempt_id)
        if not meta:
            raise ValueError(f"Missing accepted attempt {result.fit_id}")
        fits[result.fit_id] = dict(
            status=result.status,
            reason=result.reason,
            epochs=result.last_complete_epoch,
            steps=result.timings.get("steps"),
            files_hash=digest(meta["files"]),
        )
    tests = {
        t.evaluation_id: dict(
            status=t.status,
            reason=t.reason,
            sha256=read_json(root / "tests" / t.checkpoint_id / f"{t.evaluation_id}.json"),
        )
        for t in records.tests
    }
    summary = dict(
        version=1,
        plan_id=folder.name,
        measurement_schema=read_json(folder / "resolved_plan.json")["measurement_schema"],
        fits=fits,
        evaluations=tests,
        roles=len(index.assignments),
        snapshots=len({s.checkpoint_id for s in records.shots}),
        pairs_sha256=checksum(folder / "pairs.json")
        if "recheck" in index.completed and (folder / "pairs.json").exists()
        else None,
    )
    sha = digest(index)
    save_json(
        folder / "index.json",
        dict(index=index, checksum=sha, coverage=summary, coverage_checksum=digest([sha, summary])),
    )


def checked_index(path: Path) -> StageIndex:
    """Never use the stage count or a previous attempt before checking the pinned index."""
    payload = read_json(path)
    index = TypeAdapter(StageIndex).validate_python(payload["index"])
    if "coverage" in payload:
        summary = payload["coverage"]
        if summary["version"] != 1 or digest([payload["checksum"], summary]) != payload["coverage_checksum"]:
            raise ValueError(f"Coverage checksum mismatch {path}")
        if summary["plan_id"] != path.parent.name:
            raise ValueError(f"Wrong plan for {path}")
        if summary.get("pairs_sha256") and checksum(path.parent / "pairs.json") != summary["pairs_sha256"]:
            raise ValueError(f"Wrong pretest decisions for {path}")
        for fid, aid in index.attempts.items():
            meta = accepted_metadata(path.parents[2], fid, aid)
            if meta is None or digest(meta["files"]) != summary["fits"][fid]["files_hash"]:
                raise ValueError(f"Wrong measurement manifest {fid}/{aid}")
    if digest(index) != payload["checksum"]:
        raise ValueError(f"StageIndex checksum mismatch {path}")
    return index


def _validate_evaluation(path: Path, cid: str, eid: str, row: Evaluation) -> None:
    if row.evaluation_id != eid or row.checkpoint_id != cid or row.n < 0:
        raise ValueError(f"Wrong evaluation {path}")
    if not math.isfinite(row.duration_s) or row.duration_s < 0:
        raise ValueError(f"Invalid test duration {path}")
    metrics = (row.accuracy_pct, row.macro_f1_pct, row.precision_pct, row.recall_pct)
    if row.device is not None and eid != evaluation_id(cid, row.test_set_id):
        raise ValueError(f"Inconsistent test identity {path}")
    if row.status == "diverged":
        if not row.reason or any(
            x is not None for x in (*metrics, row.correct, row.prediction_hash, row.confusion, row.loss_sum)
        ):
            raise ValueError(f"Invalid failed evaluation {path}")
        return
    if (
        row.status != "completed"
        or row.reason
        or not row.n
        or row.correct is None
        or not 0 <= row.correct <= row.n
        or row.accuracy_pct is None
        or not math.isclose(row.accuracy_pct, 100 * row.correct / row.n)
        or row.macro_f1_pct is None
        or any(v is not None and not 0 <= v <= 100 for v in metrics)
    ):
        raise ValueError(f"Invalid test counters or metrics {path}")
    if row.prediction_hash or eid == evaluation_id(cid, row.test_set_id):
        predictions = path.with_suffix(".predictions.parquet")
        if not row.prediction_hash or checksum(predictions) != row.prediction_hash:
            raise ValueError(f"Checksum mismatch {predictions}")
        if (
            row.loss_sum is None
            or not math.isfinite(row.loss_sum)
            or row.loss_sum < 0
            or any(v is None for v in metrics)
        ):
            raise ValueError(f"Incomplete evaluation {path}")
        if not row.confusion or sum(row.confusion) != row.n or min(row.confusion) < 0:
            raise ValueError(f"Invalid confusion matrix {path}")
        reader = pq.ParquetFile(predictions)
        if "predicted_class" in reader.schema_arrow.names:
            classes = math.isqrt(len(row.confusion))
            actual = [0] * len(row.confusion)
            ids: set[str] = set()
            for chunk in reader.iter_batches(batch_size=1024):
                for item in chunk.to_pylist():
                    logits = item["logits"]
                    oid = item["object_id"]
                    label = item["label"]
                    if (
                        item["evaluation_id"] != eid
                        or item["checkpoint_id"] != cid
                        or item["test_scenario"] != row.test_scenario
                        or item["split"] != "test"
                        or not oid
                        or oid in ids
                        or not 0 <= label < classes
                        or len(logits) != classes
                        or not all(map(math.isfinite, logits))
                        or item["predicted_class"] != max(range(classes), key=logits.__getitem__)
                    ):
                        raise ValueError(f"Invalid test predictions {path}")
                    ids.add(oid)
                    actual[label * classes + item["predicted_class"]] += 1
            if actual != row.confusion or sum(actual[:: classes + 1]) != row.correct:
                raise ValueError(f"Inconsistent test confusion {path}")
        if reader.metadata.num_rows != row.n:
            raise ValueError(f"Incomplete test predictions {path}")


def _check_full(
    folder: Path, files: dict[str, str], spec: FitSpec, result: FitResult, epochs: list[EpochRow], points: list[int]
) -> None:
    """Check one trajectory using one byte per expected tensor step and one index per split."""
    refs, diag = result.artifact_refs, spec.diagnostics
    steps = result.timings["steps"]
    tensors = refs.get("tensor_count", 0)
    classes = spec.recipe["num_classes"]
    per_epoch = math.ceil(spec.recipe["train_size"] / spec.batch_size)
    last = spec.recipe["train_size"] - (per_epoch - 1) * spec.batch_size
    modern = spec.execution["measurement_schema"] >= 4
    if modern and digest(refs.get("class_order")) != refs.get("class_order_hash"):
        raise ValueError("Missing or inconsistent class order")
    if not tensors or not refs.get("initial_hash") or not refs.get("class_order_hash"):
        raise ValueError("Missing tensor or dataset metadata")

    def blocks(name: str) -> Iterator[Any]:
        path = folder / f"{name}.parquet"
        if path.name in files:
            for block in pq.ParquetFile(path).iter_batches(batch_size=8192):
                for key, expected in (("fit_id", spec.fit_id), ("attempt_id", result.attempt_id)):
                    if block.column(key).unique().to_pylist() != [expected]:
                        raise ValueError(f"{name}: wrong {key}")
                yield block

    def rows(name: str) -> Iterator[Row]:
        for block in blocks(name):
            yield from block.to_pylist()

    names = list(rows("tensors"))
    if (
        len(names) != tensors
        or {r["tensor_id"] for r in names} != set(range(tensors))
        or len({r["name"] for r in names}) != tensors
        or sum(r["numel"] for r in names) != refs["measurement_scopes"]["global"]
        or any(math.prod(r["shape"]) != r["numel"] or not r["group"] for r in names)
    ):
        raise ValueError("Invalid tensor map")

    groups = {r["group"] for r in names}
    if modern:
        for field in ("group", "layer", "block"):
            for value in {r[field] for r in names}:
                scope = ("optimizer" if field == "group" else field) + ":" + value
                if sum(t["numel"] for t in names if t[field] == value) != refs["measurement_scopes"].get(scope):
                    raise ValueError(f"Inconsistent scope {scope}")

    counters: dict[int, list[float]] = {}
    seen = bytearray(steps + 2)
    failed = refs.get("failed_operation") == "train"
    for r in rows("batches"):
        step = r["step"]
        epoch, b = divmod(step - 1, per_epoch)
        if (
            not 1 <= step <= steps + int(failed)
            or seen[step]
            or r["epoch"] != epoch + 1
            or r["batch"] != b + 1
            or r["batch_size"] != (last if b + 1 == per_epoch else spec.batch_size)
        ):
            raise ValueError("batches: invalid or duplicate key")
        seen[step] = 1
        if modern:
            rates = json.loads(r["lr_json"])
            if set(rates) != groups or not all(math.isfinite(v) and v >= 0 for v in rates.values()):
                raise ValueError("batches: invalid learning rate")
            if b == 0 and epoch < len(epochs) and r["lr_json"] != epochs[epoch].lr_json:
                raise ValueError("epochs: wrong initial learning rate")
        if step > steps:
            if r["status"] != "diverged" or not r["reason"]:
                raise ValueError("batches: missing failure")
            continue
        if r["status"] != "completed" or not 0 <= r["correct"] <= r["batch_size"] or not math.isfinite(r["loss_sum"]):
            raise ValueError("batches: invalid measurement")
        counts = counters.setdefault(epoch + 1, [0.0, 0.0, 0.0])
        for i, k in enumerate(("batch_size", "correct", "loss_sum")):
            counts[i] += r[k]
    if sum(seen) != steps + failed or sum(c[0] for c in counters.values()) != result.timings["train_n"]:
        raise ValueError("batches: incomplete")
    previous = 0.0
    for e in epochs:
        if (
            not e.order_hash
            or e.last_batch_size != last
            or e.cumulative_s is None
            or not previous <= e.cumulative_s < math.inf
            or e.train_loss_sum is None
            or e.val_loss_sum is None
            or e.train_correct is None
            or not np.allclose(counters[e.epoch], [e.train_n, e.train_correct, e.train_loss_sum], rtol=1e-5)
            or not math.isclose(e.train_loss * e.train_n, e.train_loss_sum, rel_tol=1e-5)
            or not math.isclose(e.val_loss * e.val_n, e.val_loss_sum, rel_tol=1e-5)
        ):
            raise ValueError("epochs: invalid clock or counts")
        previous = e.cumulative_s
        for split in ("train", "val"):
            confusion = getattr(e, split + "_confusion")
            if (
                not confusion
                or len(confusion) != classes**2
                or min(confusion) < 0
                or sum(confusion) != getattr(e, split + "_n")
                or sum(confusion[:: classes + 1]) != getattr(e, split + "_correct")
            ):
                raise ValueError(f"epochs: invalid {split} confusion")
            for key in ("accuracy_pct", "macro_f1_pct", "precision_pct", "recall_pct"):
                v = getattr(e, f"{split}_{key}")
                if v is None or not 0 <= v <= 100:
                    raise ValueError(f"epochs: invalid {key}")

    covered = np.zeros(steps * tensors, dtype=bool)
    for block in blocks("tensor_steps"):
        ids = block.column("tensor_id").to_numpy()
        step_ids = block.column("step").to_numpy() - 1
        slots = step_ids * tensors + ids
        if (
            np.any(ids < 0)
            or np.any(ids >= tensors)
            or np.any(step_ids < 0)
            or np.any(step_ids >= steps)
            or np.any(block.column("epoch").to_numpy() != step_ids // per_epoch + 1)
            or len(np.unique(slots)) != len(slots)
            or covered[slots].any()
        ):
            raise ValueError("tensor_steps: wrong or duplicate key")
        covered[slots] = True
        keys = ["ww", "gg", "dd", "gd", "wd", "gw"]
        if spec.triple.optimizer == "lamb":
            keys.extend(["trust_ratio", "adam_norm", "weight_norm"])
        for k in keys:
            col = block.column(k)
            if col.null_count or not np.isfinite(col.to_numpy()).all():
                raise ValueError(f"tensor_steps: invalid {k}")
    if not covered.all():
        raise ValueError("tensor_steps: missing rows")

    batches = diag["panel"]["batches"]
    size = diag["panel"]["batch_size"]
    conditions = [q for q in diag["scenarios"] if q != "no_noise"]
    gram_keys = {
        (e, b, q, t) for e in points for b in range(1, batches + 1) for q in conditions for t in range(tensors)
    }
    for r in rows("panel_grams"):
        gram_key = (r["epoch"], r["batch_id"], r["probe_noise_id"], r["tensor_id"])
        if gram_key not in gram_keys or r["panel_id"] != diag["panel_id"]:
            raise ValueError("panel_grams: invalid or duplicate key")
        gram_keys.remove(gram_key)
        for k in ("g00", "g01", "g02", "g11", "g12", "g22"):
            invalid = any(r.get("reason_" + i) for i in k[1:])
            if (r[k] is None) != invalid or r[k] is not None and not math.isfinite(r[k]):
                raise ValueError(f"panel_grams: invalid {k}")
    if gram_keys:
        raise ValueError("panel_grams: incomplete")

    def predictions(name: str, expected: set[tuple], count: int, id_hash: str) -> None:
        panel = name == "panel"
        labels: dict[str, tuple[int, int]] = {}
        # The bit for each expected epoch/replica detects omissions and duplicates even after reordering.
        masks: dict[str, int] = {}
        codes = {key: 1 << i for i, key in enumerate(sorted(expected))}
        panel_rows: dict[int, list[Row]] = {}
        for row in rows(name + "_predictions"):
            key = (row["epoch"], row["probe_noise_id"], row["noise_replica"]) if panel else (row["epoch"],)
            bit = codes.get(key, 0)
            oid = row["object_id"]
            batch = row["batch_id"] if panel else 0
            label = (row["label"], batch)
            if (
                not bit
                or masks.get(oid, 0) & bit
                or labels.setdefault(oid, label) != label
                or not 0 <= row["label"] < classes
                or row["class_order_hash"] != refs["class_order_hash"]
                or panel
                and (row["panel_id"] != diag["panel_id"] or not 1 <= batch <= batches)
            ):
                raise ValueError(f"{name}_predictions: invalid object, label, class order or duplicate")
            masks[oid] = masks.get(oid, 0) | bit
            logits = row["logits"]
            if panel and modern:
                panel_rows.setdefault(row["epoch"], []).append(row)
                if (row["status"], row["reason"]) != (
                    ("undefined", "nonfinite") if logits is None else ("completed", None)
                ):
                    raise ValueError("Invalid panel prediction status")
            if panel and row.get("reason") and logits is None:
                continue
            if logits is None or len(logits) != classes or not all(map(math.isfinite, logits)):
                raise ValueError(f"{name}_predictions: invalid logits")
        if expected and (
            len(labels) != count
            or digest(sorted(labels)) != refs[id_hash]
            or any(v != (1 << len(codes)) - 1 for v in masks.values())
        ):
            raise ValueError(f"{name}_predictions: incomplete coverage")
        if panel and modern:
            from src.training.diagnostics import paired_counts

            counts = {e: paired_counts(items) for e, items in panel_rows.items()}
            for item in rows("paired_validation"):
                observed = counts[item["epoch"]][item["probe_noise_id"], item["noise_replica"]]
                if any(item[k] != v for k, v in observed.items()):
                    raise ValueError("paired_validation: transitions disagree with predictions")
                if (
                    item["correct"] is not None
                    and observed["matched"] == item["n"]
                    and (item["correct"] != observed["n01"] + observed["n11"])
                ):
                    raise ValueError("paired_validation: counts disagree with predictions")

    if spec.execution.get("capture_predictions", True):
        predictions("validation", {(e.epoch,) for e in epochs}, spec.recipe["val_size"], "validation_ids_hash")
        sides = [("no_noise", 0), *((q, i) for q in conditions for i in (1, 2))]
        predictions("panel", {(e, q, i) for e in points for q, i in sides}, size * batches, "panel_ids_hash")
