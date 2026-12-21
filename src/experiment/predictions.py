"""Reconstruct quality and clean/noisy transitions from local measurements only."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from math import isclose
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from src.experiment.store import StageIndex, StageResults
from src.training.evaluate import classification_stats
from src.types import EpochRow, Evaluation, FitResult, FitSpec, Row, Tables
from src.utils import checksum, digest


def _quality(matrix: np.ndarray, total: float, source: Evaluation | EpochRow, split: str) -> Row:
    """Check all stored aggregates against the recomputed confusion matrix and summed loss."""
    metrics = asdict(classification_stats(torch.from_numpy(matrix), total))
    prefix = {"train": "train_", "validation": "val_", "test": ""}[split]
    for key, value in metrics.items():
        if split == "test" and key == "loss":
            continue
        saved = getattr(source, prefix + key)
        if key in ("loss", "loss_sum"):
            # FP32 cross-entropy is reduced batch-wise during training. Replay uses FP64 logsumexp.
            atol = 1e-6 * (metrics["n"] if key == "loss_sum" else 1)
            valid = saved is not None and isclose(value, saved, rel_tol=1e-5, abs_tol=atol)
        elif key == "confusion":
            valid = saved is not None and value == list(saved)
        elif key.endswith("_pct"):
            valid = saved is not None and isclose(value, saved, abs_tol=1e-8)
        else:
            valid = value == saved
        if not valid:
            raise ValueError(f"{split} {key} disagrees with saved measurements")
    # Keep one canonical copy of the full confusion matrix in epochs/evaluations.
    metrics.pop("confusion")
    return dict(metrics, status="completed", split=split, nll=metrics["loss"])


def _predictions(
    table: pa.Table,
    source: Evaluation | EpochRow,
    spec: FitSpec,
    result: FitResult,
    identities: dict[tuple[str, str, str], str],
) -> tuple[Row, np.ndarray, np.ndarray]:
    """Align predictions by object ID and check the same labeled population across all fits of a split."""
    classes = spec.recipe["num_classes"]
    if isinstance(source, EpochRow):
        split = "validation"
        expected = dict(fit_id=spec.fit_id, attempt_id=result.attempt_id, epoch=source.epoch)
    else:
        split = "test"
        expected = dict(evaluation_id=source.evaluation_id)
        if spec.execution.get("measurement_schema", 1) >= 4:
            expected.update(checkpoint_id=source.checkpoint_id, test_scenario=source.test_scenario)
    expected.update(split=split, class_order_hash=result.artifact_refs["class_order_hash"])
    for column, value in expected.items():
        if table[column].unique().to_pylist() != [value]:
            raise ValueError(f"Incorrect {split} {column}")
    table = table.sort_by("object_id")
    ids = table["object_id"].to_pylist()
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Empty or duplicate {split} object IDs")
    if split == "validation" and digest(ids) != result.artifact_refs["validation_ids_hash"]:
        raise ValueError("Wrong validation IDs")
    y = table["label"].to_numpy()
    if y.dtype.kind not in "iu" or np.any((y < 0) | (y >= classes)):
        raise ValueError(f"Invalid {split} labels")
    key = spec.triple.dataset, spec.split_id, split
    population = digest([expected["class_order_hash"], ids, y.tolist()])
    if identities.setdefault(key, population) != population:
        raise ValueError(f"Different {split} object IDs, labels or class order")
    vectors = table["logits"].combine_chunks()
    if vectors.null_count or not pc.all(pc.equal(pc.list_value_length(vectors), classes)).as_py():
        raise ValueError(f"Invalid {split} logits shape")
    logits = vectors.flatten().to_numpy().astype(np.float64).reshape(len(ids), classes)
    if not np.isfinite(logits).all():
        raise ValueError(f"Nonfinite {split} logits")
    prediction = logits.argmax(axis=1)
    if split == "test" and spec.execution.get("measurement_schema", 1) >= 4:
        if not np.array_equal(table["predicted_class"].to_numpy(), prediction):
            raise ValueError("Wrong predicted test class")
    matrix = np.bincount(y * classes + prediction, minlength=classes**2).reshape(classes, classes)
    logits -= logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    denominator = probability.sum(axis=1)
    target = np.arange(len(y)), y
    total = float(np.sum(np.log(denominator) - logits[target]))
    metrics = _quality(matrix, total, source, split)
    probability /= denominator[:, None]
    probability[target] -= 1
    metrics["brier"] = float(np.mean(probability**2))
    return metrics, y, prediction


def _train_metrics(path: Path, epochs: list[EpochRow], classes: int) -> Iterator[Row]:
    batches = pq.ParquetFile(path).read(columns=["epoch", "loss_sum", "status"])
    completed = batches.filter(pc.equal(batches["status"], "completed"))
    sums = completed.group_by("epoch").aggregate([("loss_sum", "sum")])
    totals = dict(zip(sums["epoch"].to_pylist(), sums["loss_sum_sum"].to_pylist()))
    for epoch in epochs:
        if epoch.epoch not in totals:
            raise ValueError("Missing train batch losses")
        matrix = np.asarray(epoch.train_confusion, dtype=np.int64).reshape(classes, classes)
        yield _quality(matrix, totals[epoch.epoch], epoch, "train")


def _changes(y: np.ndarray, clean: np.ndarray, noisy: np.ndarray) -> Row:
    """A prediction can change even when both answers are wrong."""
    before, after = clean == y, noisy == y
    changed = int((clean != noisy).sum())
    n10, n01 = int((before & ~after).sum()), int((~before & after).sum())
    return dict(
        status="completed",
        n=len(y),
        n11=int((before & after).sum()),
        n00=int((~before & ~after).sum()),
        n10=n10,
        n01=n01,
        changed=changed,
        wrong_to_wrong=changed - n10 - n01,
        changed_pct=100 * changed / len(y),
        input_drop_pp=100 * (n10 - n01) / len(y),
    )


def prediction_tables(root: Path, index: StageIndex, records: StageResults) -> Tables:
    """Read one validation epoch or test condition at a time, retaining one clean prediction vector."""
    tables: Tables = {"prediction_metrics": [], "prediction_changes": []}
    metrics, changes = tables["prediction_metrics"], tables["prediction_changes"]
    specs = {spec.fit_id: spec for spec in index.specs}
    results = {r.fit_id: r for r in records.results}
    identities: dict[tuple[str, str, str], str] = {}
    for result in records.results:
        spec = specs[result.fit_id]
        base: Row = dict(
            **asdict(spec.triple),
            train_scenario=spec.train_scenario,
            fit_id=spec.fit_id,
            attempt_id=result.attempt_id,
            phase=spec.phase,
        )
        if spec.execution.get("measurement_schema", 1) < 3:
            for split in ("train", "validation"):
                metrics.append(dict(**base, split=split, status="unavailable", reason="legacy_no_predictions"))
            continue
        epochs = records.curves[result.fit_id]
        if not epochs:
            continue
        folder = root / "fits" / spec.fit_id / result.attempt_id
        train = _train_metrics(folder / "batches.parquet", epochs, spec.recipe["num_classes"])
        for epoch, train_row in zip(epochs, train, strict=True):
            table = pq.read_table(
                folder / "validation_predictions.parquet", filters=[("epoch", "=", epoch.epoch)], partitioning=None
            )
            val, _, _ = _predictions(table, epoch, spec, result, identities)
            for row in (train_row, val):
                metrics.append(dict(**base, epoch=epoch.epoch, **row))

    snapshots = {shot.checkpoint_id: shot for shot in records.shots}
    by_checkpoint: dict[str, list[Evaluation]] = defaultdict(list)
    for test in records.tests:
        by_checkpoint[test.checkpoint_id].append(test)
    for cid, tests in by_checkpoint.items():
        shot = snapshots[cid]
        spec, result = specs[shot.fit_id], results[shot.fit_id]
        clean = None
        seen: set[str] = set()
        for test in sorted(tests, key=lambda t: (t.test_scenario != "no_noise", t.test_scenario)):
            if test.test_scenario in seen:
                raise ValueError("Duplicate checkpoint and test scenario")
            seen.add(test.test_scenario)
            base = dict(
                **asdict(spec.triple),
                train_scenario=spec.train_scenario,
                fit_id=shot.fit_id,
                attempt_id=result.attempt_id,
                phase="evaluate",
                checkpoint_id=cid,
                epoch=shot.best_epoch,
                evaluation_id=test.evaluation_id,
                test_scenario=test.test_scenario,
            )
            if test.status != "completed" or not test.prediction_hash:
                if test.status == "completed" and spec.execution.get("measurement_schema", 1) >= 3:
                    raise ValueError(f"Missing test predictions {test.evaluation_id}")
                absent = dict(**base, status="unavailable", reason=test.reason or "legacy_no_predictions")
                metrics.append(dict(**absent, split="test"))
                changes.append(absent)
                continue
            path = root / "tests" / cid / f"{test.evaluation_id}.predictions.parquet"
            if checksum(path) != test.prediction_hash:
                raise ValueError(f"Checksum mismatch {path}")
            score, labels, pred = _predictions(pq.ParquetFile(path).read(), test, spec, result, identities)
            metrics.append(base | score)
            if test.test_scenario == "no_noise":
                clean = pred
            if clean is None:
                changes.append(dict(**base, status="unavailable", reason="missing_clean_predictions"))
            else:
                changes.append(base | _changes(labels, clean, pred))
    return tables
