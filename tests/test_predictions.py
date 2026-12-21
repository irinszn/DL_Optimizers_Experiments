"""Offline recovery from saved rows, without a model, data loader or training device."""

import math
from dataclasses import replace
from shutil import copytree

import pyarrow.parquet as pq
import pytest
import torch

from src.experiment.predictions import prediction_tables
from src.experiment.store import StageIndex, StageResults, write_table
from src.training.evaluate import classification_stats
from src.types import Candidate, EpochRow, Evaluation, FitResult, FitSpec, Snapshot, Triple
from src.utils import checksum, digest


def quality(logits):
    labels = torch.tensor([0, 0, 1, 1])
    matrix = torch.bincount(labels * 3 + logits.argmax(dim=1), minlength=9).reshape(3, 3)
    return classification_stats(matrix, torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item())


def make_archive(root):
    triple = Triple("synthetic", "simplecnn", "adamw")
    c = Candidate(triple, "list", 1, "c", 777, "{}", "{}", "c")
    spec = FitSpec(
        "fit", "confirm", triple, c, "q", "split", "data", 1, 1, 3, dict(num_classes=3), dict(measurement_schema=3), {}
    )
    idx = StageIndex([c], specs=[spec])
    ids = ["z", "a", "b", "k"]
    folder = root / "fits" / "fit" / "try"
    class_hash = digest(["red", "orange", "green"])
    result = FitResult(
        "fit",
        "try",
        "completed",
        1,
        None,
        None,
        {},
        dict(class_order_hash=class_hash, validation_ids_hash=digest(sorted(ids))),
    )
    shot = Snapshot("fit", 1, 1, "cid", "missing.pt", "sha")
    val = torch.zeros(4, 3)
    scores = quality(val)
    metadata = dict(
        correct=scores.correct,
        confusion=scores.confusion,
        accuracy_pct=scores.accuracy_pct,
        loss_sum=scores.loss_sum,
        macro_f1_pct=scores.macro_f1_pct,
        precision_pct=scores.precision_pct,
        recall_pct=scores.recall_pct,
    )
    kwargs = {prefix + k: v for prefix in ("train_", "val_") for k, v in metadata.items()}
    epoch = EpochRow(
        fit_id="fit",
        attempt_id="try",
        epoch=1,
        train_n=4,
        val_n=4,
        train_loss=scores.loss,
        val_loss=scores.loss,
        duration_s=1.0,
        status="completed",
        **kwargs,
    )
    records = StageResults([result], {"fit": [epoch]}, [shot])

    def predictions(logits, **extra):
        return [
            dict(object_id=i, label=y, logits=vector, class_order_hash=class_hash, **extra)
            for i, y, vector in zip(ids, [0, 0, 1, 1], logits.tolist())
        ]

    write_table(
        folder / "batches.parquet",
        [dict(epoch=1, loss_sum=scores.loss_sum * w, status="completed") for w in (0.25, 0.75)],
    )
    rows = predictions(val, split="validation", fit_id="fit", attempt_id="try", epoch=1)
    write_table(folder / "validation_predictions.parquet", rows[::-1])

    for q, classes in (("noise", [0, 2, 1, 2]), ("no_noise", [0, 0, 0, 0])):
        logits = torch.nn.functional.one_hot(torch.tensor(classes), 3).float() * 1000
        test = quality(logits)
        rows = predictions(logits, split="test", evaluation_id=q)
        path = root / "tests" / "cid" / f"{q}.predictions.parquet"
        write_table(path, rows[::-1] if q == "noise" else rows)
        records.tests.append(
            Evaluation(
                q,
                "cid",
                q,
                q,
                test.correct,
                4,
                test.accuracy_pct,
                test.macro_f1_pct,
                0.5,
                "completed",
                test.precision_pct,
                test.recall_pct,
                loss_sum=test.loss_sum,
                confusion=test.confusion,
                prediction_hash=checksum(path),
            )
        )
    return idx, records


def test_recover_metrics_and_changes(tmp_path):
    idx, records = make_archive(tmp_path / "origin")
    root = copytree(tmp_path / "origin", tmp_path / "copied")
    tables = prediction_tables(root, idx, records)
    train, val, clean, noisy = tables["prediction_metrics"]
    for row in tables["prediction_metrics"] + tables["prediction_changes"]:
        assert (row["dataset"], row["model"], row["optimizer"], row["train_scenario"]) == (
            "synthetic",
            "simplecnn",
            "adamw",
            "q",
        )
    assert val["brier"] == pytest.approx(2 / 9)
    for row in (train, val):
        assert row["nll"] == pytest.approx(math.log(3))
        assert row["precision_pct"] == pytest.approx(100 / 6)
        assert row["recall_pct"] == pytest.approx(100 / 3)
        assert row["macro_f1_pct"] == pytest.approx(200 / 9)
    assert clean["loss"] == noisy["loss"] == 500
    assert clean["accuracy_pct"] == noisy["accuracy_pct"] == 50
    same, changed = tables["prediction_changes"]
    assert same["changed"] == 0 and changed["changed"] == 3
    assert changed["changed_pct"] == 75 and changed["wrong_to_wrong"] == 1
    assert changed["input_drop_pp"] == 0
    assert all(changed[k] == 1 for k in ("n11", "n10", "n01", "n00"))
    path = root / "tests" / "cid" / "noise.predictions.parquet"
    write_table(path, pq.read_table(path).to_pylist()[::-1])
    records.tests[0] = replace(records.tests[0], prediction_hash=checksum(path))
    assert prediction_tables(root, idx, records) == tables


@pytest.mark.parametrize(
    "key,wrong,reason",
    [
        ("object_id", "b", "duplicate"),
        ("object_id", "m", "object IDs"),
        ("label", 2, "labels"),
        ("class_order_hash", "bad", "class_order"),
        ("logits", [1.0, float("nan"), 0.0], "Nonfinite"),
        ("logits", [1.0, 2.0], "shape"),
        ("evaluation_id", "wrong", "evaluation_id"),
    ],
)
def test_bad_prediction_even_with_valid_hash(tmp_path, key, wrong, reason):
    idx, records = make_archive(tmp_path)
    path = tmp_path / "tests" / "cid" / "noise.predictions.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0][key] = wrong
    write_table(path, rows)
    records.tests[0] = replace(records.tests[0], prediction_hash=checksum(path))
    with pytest.raises(ValueError, match=reason):
        prediction_tables(tmp_path, idx, records)


def test_disagreement_and_legacy(tmp_path):
    idx, records = make_archive(tmp_path)
    clean = records.tests.pop()
    assert prediction_tables(tmp_path, idx, records)["prediction_changes"][0]["reason"] == "missing_clean_predictions"
    records.tests.append(replace(clean, macro_f1_pct=0.0))
    with pytest.raises(ValueError, match="macro_f1_pct"):
        prediction_tables(tmp_path, idx, records)
    records.tests = [replace(clean, prediction_hash=None)]
    with pytest.raises(ValueError, match="Missing test predictions"):
        prediction_tables(tmp_path, idx, records)
    idx.specs = [replace(idx.specs[0], execution=dict(measurement_schema=2))]
    tables = prediction_tables(tmp_path / "nonexistent", idx, records)
    assert all(r["reason"] == "legacy_no_predictions" for r in tables["prediction_metrics"])
