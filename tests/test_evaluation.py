from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_early_selection
from src.experiment.robustness import evaluate_checkpoint, evaluate_snapshots, evaluation_id
from src.experiment.store import (
    Attempt,
    StageIndex,
    StageResults,
    evaluation,
    load_accepted_fit,
    save_json,
    write_table,
)
from src.models.simple_cnn import SimpleCNN
from src.training.evaluate import evaluate_model, validate
from src.training.single_run import fit_trajectory
from src.types import Assignment, Candidate, FitSpec, Snapshot, Triple
from src.utils import checksum, digest


def test_confusion_all_classes_one_pass():
    x = torch.tensor([[3.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    y = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    model = nn.Identity()
    calls = []
    model.register_forward_hook(lambda *args: calls.append(1))
    device = torch.device("cpu")
    stats = validate(model, loader, device, 3)
    assert len(calls) == 2
    assert stats.correct == 2 and stats.n == 3
    assert stats.loss == pytest.approx(float(nn.functional.cross_entropy(x, y)))
    old = evaluate_model(model, loader, device)
    assert stats.accuracy_pct == pytest.approx(old["accuracy"])
    assert stats.macro_f1_pct == pytest.approx(400 / 9)
    assert stats.precision_pct == stats.recall_pct == 50.0
    assert stats.macro_f1_pct == pytest.approx(old["f1_score"] * 2 / 3)


def test_incremental_test_and_checksum(tmp_path):
    path = tmp_path / "1.pt"
    torch.save(SimpleCNN(2).state_dict(), path)
    shot = Snapshot("fit", 2, 1, "checkpoint", str(path), checksum(path))
    calls = []

    def provider(name):
        calls.append(name)
        return DataLoader(TensorDataset(torch.zeros(2, 3, 32, 32), torch.tensor([0, 1])))

    targets = {"clean": "a", "noise": "b"}
    iterator = evaluate_checkpoint(shot, targets, provider, "cpu", num_classes=2)
    assert next(iterator).accuracy_pct == 50 and calls == ["clean"]
    assert next(iterator).test_set_id == "b"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        next(evaluate_checkpoint(shot, targets, provider, "cpu", num_classes=2))


@pytest.mark.parametrize("value", [-torch.inf, torch.inf, torch.nan])
def test_nonfinite_logit_in_unselected_class(value):
    loader = DataLoader(TensorDataset(torch.zeros(2, 1), torch.tensor([0, 1])), batch_size=2)

    class Scores(nn.Module):
        def forward(self, x):
            return torch.tensor([[2.0, value], [1.0, 0.0]])

    with pytest.raises(FloatingPointError, match="nonfinite_logits"):
        validate(Scores(), loader, torch.device("cpu"), 2)


def test_validation_failure_keeps_completed_prefix(tmp_path):
    triple = Triple("synthetic", "simplecnn", "sgd_nesterov")
    candidate = Candidate(
        triple, "list", 0, "candidate", 123, "{}", '{"lr":0.001}', "hash", implementation="torch.optim.SGD"
    )
    spec = FitSpec(
        "fit",
        "screen",
        triple,
        candidate,
        "no_noise",
        "split",
        "data",
        42,
        3,
        2,
        {"num_classes": 2},
        {"device": "cpu"},
        {},
    )
    loader = DataLoader(TensorDataset(torch.zeros(2, 1), torch.tensor([0, 1])), batch_size=2)
    data = SimpleNamespace(
        train=lambda *args: loader, validation=lambda *args: loader, first_batches=lambda *args: (("a", "b"),)
    )

    class Model(nn.Linear):
        validations = 0

        def forward(self, x):
            y = super().forward(x)
            if not self.training:
                self.validations += 1
                if self.validations == 2:
                    y[0, 1] = -torch.inf
            return y

    sink = Attempt(tmp_path, spec)
    result = fit_trajectory(spec, data, sink, model_factory=lambda n: Model(1, n))
    assert (result.status, result.failed_epoch, result.reason) == ("diverged", 2, "nonfinite_logits")
    sink.finish(result)
    _, epochs, _ = load_accepted_fit(tmp_path, spec)
    assert [row.epoch for row in epochs] == [1]


def test_checkpoint_failure_is_local_and_terminal(tmp_path, monkeypatch, caplog):
    cfg = load_early_selection("configs/example_config.yaml")
    cfg.components.datasets["synthetic"] = cfg.components.datasets["cifar10"].model_copy(
        update={"classes": 2, "test_size": 2}
    )
    path = tmp_path / "fits/fit/attempt/model.pt"
    path.parent.mkdir(parents=True)
    torch.save(SimpleCNN(2).state_dict(), path)
    shot = Snapshot("fit", 2, 1, "checkpoint", path.name, checksum(path))
    role = Assignment("choice", "clean", "no_noise", "no_noise", "full_full", 2, 1, 2, 1, "candidate", "fit")
    index = StageIndex([], assignments=[role], attempts={"fit": "attempt"})
    calls = []
    bad = "gaussian_0.08"

    def provider(name):
        calls.append(name)
        x = torch.full((2, 3, 32, 32), float(name == bad))
        return DataLoader(TensorDataset(x, torch.tensor([0, 1])), batch_size=1)

    def forward(self, x):
        return x.new_tensor([[1.0, torch.nan if x[0, 0, 0, 0] else 0.0]])

    monkeypatch.setattr(SimpleCNN, "forward", forward)
    data = SimpleNamespace(test=provider, test_set_id=lambda q: q, manifest=SimpleNamespace(dataset="synthetic"))
    first = StageResults(shots=[shot])
    evaluate_snapshots(cfg, tmp_path, data, index, first)
    assert f"Test diverged checkpoint=checkpoint scenario={bad} reason=nonfinite_logits" in caplog.text
    assert len(index.tests) == len(first.tests) == 7
    (failed,) = [e for e in first.tests if e.status == "diverged"]
    assert (failed.test_scenario, failed.reason, failed.n) == (bad, "nonfinite_logits", 1)
    assert (
        failed.correct
        is failed.accuracy_pct
        is failed.macro_f1_pct
        is failed.precision_pct
        is failed.recall_pct
        is None
    )
    assert sum(e.status == "completed" and e.accuracy_pct == 50 for e in first.tests) == 6
    resumed = StageResults(shots=[shot])
    evaluate_snapshots(cfg, tmp_path, data, index, resumed)
    assert resumed.tests == first.tests
    assert calls == list(cfg.experiment.scenarios)


@pytest.mark.parametrize("error", [OSError, torch.OutOfMemoryError, FloatingPointError])
def test_provider_failures_are_technical(tmp_path, error):
    path = tmp_path / "model.pt"
    torch.save(SimpleCNN(2).state_dict(), path)
    shot = Snapshot("fit", 2, 1, "checkpoint", str(path), checksum(path))

    def provider(name):
        # Raise from iteration, inside the validation loop rather than during loader construction.
        return DataLoader(
            TensorDataset(torch.zeros(1, 3, 32, 32), torch.zeros(1, dtype=torch.long)), collate_fn=broken_batch
        )

    def broken_batch(samples):
        raise error("loader")

    with pytest.raises(error, match="loader"):
        list(evaluate_checkpoint(shot, {"clean": "a"}, provider, "cpu", num_classes=2))


@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
def test_nonfinite_inputs_are_technical(value):
    loader = DataLoader(TensorDataset(torch.tensor([[value, 1.0]]), torch.tensor([1])))
    with pytest.raises(ValueError, match="input"):
        validate(nn.Identity(), loader, torch.device("cpu"), 2)


def test_legacy_evaluation_is_readable_but_has_distinct_id(tmp_path):
    old_id = digest(["checkpoint", "test", "all_classes_macro_v1"])
    path = tmp_path / "tests" / "checkpoint" / (old_id + ".parquet")
    write_table(
        path,
        [
            dict(
                evaluation_id=old_id,
                checkpoint_id="checkpoint",
                test_set_id="test",
                test_scenario="no_noise",
                correct=1,
                n=2,
                accuracy_pct=50.0,
                macro_f1_pct=40.0,
                duration_s=1.0,
                status="completed",
            )
        ],
    )
    save_json(path.with_suffix(".json"), checksum(path))
    old = evaluation(tmp_path, "checkpoint", old_id)
    assert old.accuracy_pct == 50
    assert evaluation_id("checkpoint", "test") != old_id
    assert old.reason is None


def test_overflow_with_finite_logits():
    largest = torch.finfo(torch.float32).max
    loader = DataLoader(TensorDataset(torch.tensor([[-largest, largest]]), torch.tensor([0])))
    with pytest.raises(FloatingPointError, match="nonfinite_loss"):
        validate(nn.Identity(), loader, torch.device("cpu"), 2)


def test_invalid_label_is_technical():
    loader = DataLoader(TensorDataset(torch.ones(1, 2), torch.tensor([2])))
    with pytest.raises(ValueError, match="labels"):
        validate(nn.Identity(), loader, torch.device("cpu"), 2)


def test_id_order_and_fp32_logits_from_single_pass():
    x = torch.tensor([[3.0, 0.0], [2.0, 1.0], [0.0, 3.0]])
    y = torch.tensor([0, 1, 1])
    dataset = TensorDataset(x, y)
    dataset.ids = ("i2", "i1", "i0")
    loader = DataLoader(dataset, batch_size=2)
    records = []
    stats = validate(nn.Identity(), loader, torch.device("cpu"), 2, records=records)
    assert stats.confusion == [1, 0, 1, 1]
    assert stats.loss_sum == pytest.approx(float(nn.functional.cross_entropy(x, y, reduction="sum")))
    assert tuple(r["object_id"] for r in records) == dataset.ids
    assert [r["logits"] for r in records] == x.tolist()
    with pytest.raises(ValueError, match="sequential"):
        validate(nn.Identity(), DataLoader(dataset, shuffle=True), torch.device("cpu"), 2, records=[])
    dataset.ids = ("i0", "i0", "i1")
    with pytest.raises(ValueError, match="duplicate"):
        validate(nn.Identity(), loader, torch.device("cpu"), 2, records=[])


def test_saved_test_predictions_and_counters(tmp_path):
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "weights.pt"
    torch.save(SimpleCNN(2).state_dict(), path)
    shot = Snapshot("fit", 2, 1, "cid", str(path), checksum(path))
    x, y = torch.zeros(3, 3, 32, 32), torch.tensor([0, 1, 1])

    def provider(name):
        return DataLoader(TensorDataset(x, y), batch_size=2)

    output = tmp_path / "tests" / "cid"
    (result,) = evaluate_checkpoint(shot, {"no_noise": "t"}, provider, "cpu", num_classes=2, output=output)
    key = result.evaluation_id
    assert evaluation(tmp_path, "cid", key, result) == result
    assert result.n == 3 and result.device == "cpu"
    records = output / f"{key}.predictions.parquet"
    table = pq.read_table(records)
    assert table["logits"].type.value_type == pa.float32()
    rows = sorted(table.to_pylist(), key=lambda r: r["object_id"])
    assert [r["label"] for r in rows] == y.tolist()
    logits = torch.tensor([r["logits"] for r in rows])
    assert result.loss_sum == pytest.approx(nn.functional.cross_entropy(logits, y, reduction="sum").item())
    assert result.correct == int((logits.argmax(dim=1) == y).sum())
    for bad in [replace(result, correct=9, accuracy_pct=300.0), replace(result, loss_sum=float("nan"))]:
        with pytest.raises(ValueError):
            evaluation(tmp_path, "cid", key, bad)
    assert evaluation(tmp_path, "cid", key) == result
    records.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum"):
        evaluation(tmp_path, "cid", key)
    records.unlink()
    assert evaluation(tmp_path, "cid", key) is None
