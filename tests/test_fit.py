import copy
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.experiment.store import Attempt, load_accepted_fit
from src.models.simple_cnn import SimpleCNN
from src.training.evaluate import EvalStats
from src.training.single_run import fit_trajectory
from src.training.train import Divergence, train_epoch, train_one_epoch
from src.types import Candidate, FitSpec, Triple


class Inputs:
    def __init__(self):
        self.x = torch.randn(5, 3, 32, 32)
        self.y = torch.arange(5) % 2

    def train(self, scenario, seed, epoch):
        return DataLoader(
            TensorDataset(self.x, self.y),
            batch_size=3,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )

    def first_batches(self, *args):
        return (("a", "b", "c"), ("d", "e"))

    def validation(self, scenario):
        return DataLoader(TensorDataset(self.x, self.y), batch_size=3)

    def panel(self):
        yield 1, self.x, self.y, [("same", 1, self.x)]


def spec():
    triple = Triple("synthetic", "simplecnn", "sgd_nesterov")
    candidate = Candidate(
        triple, "list", 0, "candidate", 123, "{}", '{"lr":0.001}', "hash", implementation="torch.optim.SGD"
    )
    return FitSpec(
        "fit",
        "confirm",
        triple,
        candidate,
        "no_noise",
        "split",
        "data",
        42,
        2,
        3,
        {"num_classes": 2},
        {"device": "cpu"},
        {},
        (1, 2),
    )


def test_epoch_weighting_and_nonfinite():
    model = nn.Linear(1, 2, bias=False)
    model.weight.data.copy_(torch.tensor([[2.0], [-1.0]]))
    x = torch.ones(3, 1)
    y = torch.tensor([0, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    device = torch.device("cpu")
    old = train_one_epoch(model, optimizer, criterion, loader, device)
    stats = train_epoch(model, optimizer, criterion, loader, device)
    loss = nn.functional.cross_entropy(model(x), y, reduction="none")
    assert old == pytest.approx(float(loss.detach()[::2].mean()))
    assert stats.n == 3 and stats.steps == 2
    assert stats.loss == pytest.approx(float(loss.detach().mean()))
    x[-1] = torch.nan
    with pytest.raises(Divergence) as err:
        train_epoch(model, optimizer, criterion, loader, device)
    assert err.value.steps == 1 and err.value.n == 2


def test_confirm_rng_and_checkpoint_tie(tmp_path, monkeypatch):
    data = Inputs()
    models = []
    opts = []

    def factory(n):
        model = SimpleCNN(n)
        models.append(model)
        return model

    def optimizer(model, candidate):
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        opts.append(opt)
        return opt

    states = []

    def validate(model, *args):
        states.append(copy.deepcopy(model.state_dict()))
        return EvalStats(5, 2, 1.0, 40.0, 1.0, 1.0, 1.0)

    monkeypatch.setattr("src.training.single_run.validate", validate)
    rng = []
    for i, diag in enumerate([{}, dict(raw_steps=[1, 2], probe_epochs=[0, 1, 2])]):
        run = replace(spec(), diagnostics=diag)
        root = tmp_path / str(i)
        sink = Attempt(root, run)
        result = fit_trajectory(run, data, sink, panel=data.panel, model_factory=factory, optimizer_factory=optimizer)
        rng.append(torch.random.get_rng_state())
        sink.finish(result)
        assert result.timings["steps"] == 4
        _, epochs, shots = load_accepted_fit(root, run)
        assert [e.train_n for e in epochs] == [5, 5]
        assert shots[0].checkpoint_id == shots[1].checkpoint_id
        assert shots[1].best_epoch == 1
        assert list(sink.final.glob("*.pt")) == [sink.final / "1.pt"]
        snapshot = torch.load(sink.final / shots[1].path, weights_only=True)
        for k, tensor in snapshot.items():
            assert torch.equal(tensor, states[0][k])
        assert snapshot["features.2.num_batches_tracked"].item() == 2
    assert torch.equal(rng[0], rng[1])
    for key, value in states[1].items():
        assert torch.equal(value, states[3][key])
    for p, q in zip(models[0].parameters(), models[1].parameters()):
        assert torch.equal(p.grad, q.grad)
        assert torch.equal(opts[0].state[p]["momentum_buffer"], opts[1].state[q]["momentum_buffer"])
    assert {r["batch_size"] for r in sink.rows["training_steps"]} == {2, 3}
    assert len(sink.rows["paired_validation"]) == 6


def test_divergence_preserves_prefix_and_technical_failures_propagate(tmp_path, monkeypatch, caplog):
    data = Inputs()
    train = data.train

    def corrupted(scenario, seed, epoch):
        if epoch == 2:
            data.x.fill_(float("nan"))
        return train(scenario, seed, epoch)

    monkeypatch.setattr(data, "train", corrupted)
    run = spec()
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink)
    assert (result.status, result.failed_epoch, result.last_complete_epoch) == ("diverged", 2, 1)
    sink.finish(result)
    assert "Training diverged during train at epoch 2: nonfinite train input" in caplog.text
    assert len(load_accepted_fit(tmp_path, run)[2]) == 1

    def fail(*args):
        raise RuntimeError("partial step")

    monkeypatch.setattr(torch.optim.SGD, "step", fail)
    with pytest.raises(RuntimeError, match="partial step"):
        fit_trajectory(run, Inputs(), Attempt(tmp_path, run))


def test_profile_reports_cost_without_test_quality(tmp_path):
    from types import SimpleNamespace

    import pyarrow.parquet as pq

    from src.config import load_early_selection
    from src.experiment.profile import profile

    config = load_early_selection("configs/example_config.yaml")
    config.experiment.matrix.optimizers = ["sgd_nesterov"]
    exp = config.experiment
    exp.seeds.timing_only = [1101]
    exp.training.batch_size = 3
    exp.diagnostics.raw_steps = [1, 2]
    exp.diagnostics.panel.batches = 1
    exp.diagnostics.panel.batch_size = 5
    exp.scenarios = {k: exp.scenarios[k] for k in ["no_noise", "gaussian_0.04"]}
    config.components.datasets["synthetic"] = config.components.datasets["cifar10"].model_copy(
        update={"classes": 2, "train_size": 5}
    )

    class ProfileInputs(Inputs):
        manifest = SimpleNamespace(split_id="split", data_id="data")
        panel_id = "panel"
        test = Inputs.validation

        def panel(self):
            bad = torch.full_like(self.x, float("nan"))
            valid = self.x if self.scenario == "no_noise" else bad
            yield 1, self.x, self.y, [("gaussian_0.04", 1, valid), ("gaussian_0.04", 2, bad)]

        def train(self, scenario, seed, epoch):
            self.scenario = scenario
            return super().train(scenario, seed, epoch)

    timings = profile(config, [spec().candidate], ProfileInputs(), tmp_path)
    assert [r["variant"] for r in timings] == ["warmup", "A", "B", "C", "C"]
    assert timings[3]["probes"] == 3 and timings[1]["probes"] == 0
    tests = pq.read_table(tmp_path / "test_timings.parquet")
    assert len(tests) == 4 and "accuracy_pct" not in tests.column_names
    panel = pq.read_table(tmp_path / "panel.parquet").to_pylist()
    assert len(panel) == 4
    partial, empty = [r for r in panel if r["probe_noise_id"] == "gaussian_0.04"]
    assert partial["n_valid_pairs"] == 1 and partial["drop_pp"] == 0
    assert empty["accuracy_pct"] is empty["drop_pp"] is None
    assert empty["n_valid_pairs"] == empty["n_seeds"] == 0
    assert empty["reason"] == "no_valid_values"
    estimates = pq.read_table(tmp_path / "estimated_fit.parquet").to_pylist()
    assert estimates[0]["test_columns"] == 0 and estimates[1]["test_columns"] == 2


def test_cosine_averaging_order(tmp_path):
    from src.experiment.metrics import diagnostic_summary
    from src.experiment.store import write_table
    from src.types import FitResult

    runs = []
    results = []
    for i, cosines in enumerate([[1, None, 0, 0], [1, 1, 1, 1]]):
        run = replace(spec(), fit_id=str(i), seed=i, diagnostics={"raw_steps": [1]})
        runs.append(run)
        results.append(FitResult(run.fit_id, "attempt", "completed", 2, None, None, {}, {}))
        path = tmp_path / "fits" / run.fit_id / "attempt" / "probes.parquet"
        write_table(
            path,
            [
                dict(
                    epoch=0, scope="global", probe_noise_id="q", batch_id=j // 2 + 1, noise_replica=j % 2 + 1, cosine=c
                )
                for j, c in enumerate(cosines)
            ],
        )
    (row,) = diagnostic_summary(tmp_path, runs + runs, results)
    assert row["n_seeds"] == 2
    assert row["mean"] == 0.75


@pytest.mark.parametrize("legacy", [True, False])
def test_panel_summary_reads_old_and_new_signs(tmp_path, legacy):
    from src.experiment.metrics import diagnostic_summary
    from src.experiment.store import write_table
    from src.types import FitResult

    run = replace(spec(), diagnostics={"probe_epochs": [0, 1, 2, 3, 4]})
    result = FitResult(run.fit_id, "attempt", "completed", 2, None, None, {}, {})
    path = tmp_path / "fits" / run.fit_id / "attempt" / "paired_validation.parquet"
    rows = []
    for epoch, (clean, noisy) in enumerate([(100.0, 50.0), (50.0, 100.0), (50.0, 50.0), (None, 100.0), (100.0, None)]):
        for noise, replica, accuracy in [
            ("no_noise", 0, clean),
            ("q", 1, noisy),
            ("q", 2, None),
            ("q", 3, float("nan")),
            ("q", 4, None),
        ]:
            invalid = accuracy is None
            value = 75.0 if invalid and legacy else accuracy
            row = dict(
                epoch=epoch,
                probe_noise_id=noise,
                noise_replica=replica,
                accuracy_pct=value,
                reason="nonfinite" if invalid and replica != 4 else None,
                loss=None if invalid else 0.1,
            )
            if legacy:
                row["delta_pp"] = value - (75.0 if clean is None else clean)
            else:
                row["drop_pp"] = clean - accuracy if clean is not None and accuracy is not None else None
            rows.append(row)
    write_table(path, rows)
    original = path.read_bytes()
    summary = diagnostic_summary(tmp_path, [run], [result])
    assert path.read_bytes() == original
    lookup = {(r["metric"], r["epoch"]): r for r in summary if r["probe_noise_id"] == "q"}
    for epoch, expected in enumerate([50.0, -50.0, 0.0, None, None]):
        drop = lookup["drop_pp", epoch]
        assert drop["mean"] == expected
        assert drop["n_valid_pairs"] == int(expected is not None)
    assert lookup["accuracy_pct", 3]["mean"] == 100
    assert lookup["accuracy_pct", 4]["mean"] is None
    assert lookup["accuracy_pct", 4]["n_seeds"] == 0
    assert lookup["accuracy_pct", 4]["reason"] == "no_valid_values"


def measured_spec():
    return replace(
        spec(),
        execution={"device": "cpu", "measurement_schema": 2},
        diagnostics={
            "raw_steps": [1, 2],
            "probe_epochs": [0, 1, 2],
            "scenarios": ["no_noise", "same"],
            "panel_id": "panel",
            "panel": {"batches": 1, "batch_size": 5, "noise_replicas": 1},
        },
    )


@pytest.mark.parametrize("table", ["training_steps", "norm_moments", "probes", "paired_validation", "timings"])
@pytest.mark.parametrize("fault", ["absent", "duplicate", "missing_row"])
def test_failed_measurements_not_published(tmp_path, table, fault):
    run = measured_spec()
    data = Inputs()
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink, panel=data.panel)
    if fault == "absent":
        del sink.rows[table]
    elif fault == "duplicate":
        sink.rows[table].append(sink.rows[table][0])
    else:
        sink.rows[table].pop()
    with pytest.raises(ValueError, match=table):
        sink.finish(result)
    assert load_accepted_fit(tmp_path, run) is None


@pytest.mark.parametrize(
    "fault", ["scope", "key", "table", "unexplained", "wrong_attempt", "missing_row", "missing_dot"]
)
def test_measurement_keys_verified_after_rehash(tmp_path, fault):
    import pyarrow.parquet as pq

    from src.experiment.store import read_json, save_json, write_table
    from src.utils import checksum

    run = measured_spec()
    data = Inputs()
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink, panel=data.panel)
    sink.finish(result)
    marker = sink.final.parent / "accepted.json"
    files = read_json(marker)
    path = sink.final / "probes.parquet"
    rows = pq.read_table(path).to_pylist()
    if fault == "table":
        del files["files"][path.name]
    else:
        if fault == "scope":
            rows = [row for row in rows if row["scope"] != "global"]
        elif fault == "key":
            rows[1] = rows[0]
        elif fault == "missing_row":
            rows.pop()
        elif fault == "missing_dot":
            rows[0].update(cosine=None, status="undefined", reason="small_norm", clean_norm=0.0, dot=None)
        elif fault == "wrong_attempt":
            rows[0]["attempt_id"] = "foreign"
        else:
            rows[0].update(cosine=None, reason=None)
        write_table(path, rows)
        files["files"][path.name] = checksum(path)
    save_json(marker, files)
    with pytest.raises(ValueError, match="probes"):
        load_accepted_fit(tmp_path, run, weights=False)


@pytest.mark.parametrize("last", [0, 1, 2])
def test_measurements_verified_for_complete_prefix(tmp_path, last):
    data = Inputs()
    train = data.train

    def corrupt(scenario, seed, epoch):
        if epoch > last:
            data.x.fill_(float("nan"))
        return train(scenario, seed, epoch)

    data.train = corrupt
    run = measured_spec()
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink, panel=data.panel)
    sink.rows["probes"][0].update(cosine=None, status="undefined", reason="small_norm", clean_norm=0.0)
    assert result.last_complete_epoch == last
    sink.finish(result)
    assert load_accepted_fit(tmp_path, run)[0].attempt_id == result.attempt_id
    assert {row["epoch"] for row in sink.rows["paired_validation"]} == set(range(last + 1))


def test_measurements_without_panel(tmp_path):
    run = measured_spec()
    run.diagnostics["probe_epochs"] = []
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, Inputs(), sink)
    sink.finish(result)
    assert load_accepted_fit(tmp_path, run)[0].attempt_id == result.attempt_id


def test_validation_provider_errors_are_technical(tmp_path, monkeypatch):
    def fail(*args):
        raise FloatingPointError("provider")

    data = Inputs()
    monkeypatch.setattr(data, "validation", fail)
    run = spec()
    with pytest.raises(FloatingPointError, match="provider"):
        fit_trajectory(run, data, Attempt(tmp_path, run))


def test_measurement_counts_from_protocol(tmp_path):
    from src.config import load_early_selection
    from src.experiment.store import measurement_coverage

    exp = load_early_selection("configs/example_config.yaml").experiment
    diag = exp.diagnostics.model_dump()
    diag["scenarios"] = list(exp.scenarios)
    diag["panel"]["batch_size"] = 1
    diag["raw_steps"] = [1, 2]
    data = Inputs()

    def panel():
        for i in range(1, 5):
            x = data.x[i : i + 1]
            yield i, x, data.y[i : i + 1], [
                (noise, r, x) for noise in exp.scenarios if noise != "no_noise" for r in (1, 2)
            ]

    run = replace(measured_spec(), diagnostics=diag, epochs=30, requested_horizons=(30,))
    sink = Attempt(tmp_path, run)
    result = fit_trajectory(
        run, data, sink, panel=panel, model_factory=lambda n: nn.Sequential(nn.Flatten(), nn.Linear(3072, n))
    )
    sink.finish(result)
    found = load_accepted_fit(tmp_path, run)
    coverage = measurement_coverage(tmp_path, run, found[0])
    assert coverage["measurement_status"] == "verified"
    assert coverage["probes_rows"] == 384 * len(result.artifact_refs["measurement_scopes"])
    assert coverage["paired_validation_rows"] == 104
    assert result.timings["probes"] == 8


def _full_measurements(tmp_path, method="adamw"):
    from src.config import load_early_selection
    from src.data.processing import prepare_data
    from src.experiment.plan import build_fit_spec
    from src.experiment.profile import build_smoke_config
    from src.training.tuner import draw_candidates

    cfg = build_smoke_config(load_early_selection("configs/example_config.yaml"), tmp_path)
    cfg.experiment.scenarios = {k: v for k, v in cfg.experiment.scenarios.items() if k in ("no_noise", "gaussian_0.04")}
    data = prepare_data(cfg, tmp_path / "data", True)
    triple = Triple("synthetic", "simplecnn", method)
    candidate = draw_candidates(cfg, triple)[0]
    run = build_fit_spec(cfg, data, {"device": "cpu"}, "screen", candidate, "no_noise", 901)
    assert run.execution["measurement_schema"] == 4 and not run.requested_horizons
    return run, data


@pytest.mark.parametrize("method", ["sgd_nesterov", "adamw", "lamb", "lion", "muon_adamw"])
def test_observation_preserves_trajectory_and_partial_batches(tmp_path, method):
    import pyarrow as pa
    import pyarrow.parquet as pq

    run, data = _full_measurements(tmp_path, method)
    models, random_states, inputs = [], [], []

    def make_model(classes):
        model = SimpleCNN(classes)
        models.append(model)
        seen = []
        model.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()) if module.training else None)
        inputs.append(seen)
        return model

    baseline = replace(run, diagnostics={}, execution={"device": "cpu"})
    for root, job in ((tmp_path / "baseline", baseline), (tmp_path / "full", run)):
        sink = Attempt(root, job)
        result = fit_trajectory(job, data, sink, panel=data.panel, model_factory=make_model)
        random_states.append(torch.random.get_rng_state())
        sink.finish(result)
    assert torch.equal(*random_states)
    assert len(inputs[0]) == len(inputs[1]) == 4
    for a, b in zip(*inputs):
        assert torch.equal(a, b)
    for k, t in models[0].state_dict().items():
        assert torch.equal(t, models[1].state_dict()[k])
    epochs = load_accepted_fit(tmp_path / "full", run)[1]
    reference = load_accepted_fit(tmp_path / "baseline", baseline)[1]
    for e, b in zip(epochs, reference):
        assert e.train_loss == b.train_loss and e.val_loss == b.val_loss
        assert e.train_confusion == b.train_confusion and e.val_confusion == b.val_confusion
        assert e.last_batch_size == 2 and e.order_hash
        assert e.train_n == sum(e.train_confusion) == 5
        assert e.val_n == sum(e.val_confusion) == 3
        assert e.G > 0 and e.U > 0 and e.relative_step > 0
    assert epochs[1].cumulative_s > epochs[0].cumulative_s > 0
    steps = pq.read_table(sink.final / "tensor_steps.parquet")
    assert len(steps) == 16 * 4
    assert steps["gw"].type == pa.float64()
    assert steps["trust_ratio"].null_count == (0 if method == "lamb" else len(steps))
    panel = pq.read_table(sink.final / "panel_predictions.parquet")
    assert len(panel) == 3 * 2 * 3 and panel["logits"].type.value_type == pa.float32()
    val = pq.read_table(sink.final / "validation_predictions.parquet")
    assert len(val) == 6 and val["logits"].type.value_type == pa.float32()
    assert len(pq.read_table(sink.final / "panel_grams.parquet")) == 3 * 16
    assert len(pq.read_table(sink.final / "tensors.parquet")) == 16


def test_saved_panel_with_one_invalid_replica(tmp_path):
    import pyarrow.parquet as pq

    run, data = _full_measurements(tmp_path)

    def panel():
        for batch, x, y, copies in data.panel():
            yield batch, x, y, [(name, r, img if r == 1 else img.fill_(torch.nan)) for name, r, img in copies]

    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink, panel=panel)
    sink.finish(result)
    loaded = load_accepted_fit(tmp_path, run)
    assert loaded[0].status == "completed" and loaded[0].last_complete_epoch == 2
    grams = pq.read_table(sink.final / "panel_grams.parquet").to_pylist()
    assert len(grams) == 3 * 16
    for row in grams:
        assert row["reason_2"] == "nonfinite"
        assert row["g02"] is row["g12"] is row["g22"] is None
        assert all(row[k] is not None for k in ("g00", "g01", "g11"))
    for row in pq.read_table(sink.final / "panel_predictions.parquet").to_pylist():
        assert (row["noise_replica"] == 2) == (row["logits"] is None)
        assert bool(row["reason"]) == (row["logits"] is None)


@pytest.mark.parametrize("fail_at", ["train", "validation"])
def test_failed_epoch_preserves_successful_steps(tmp_path, fail_at):
    import pyarrow.parquet as pq

    run, data = _full_measurements(tmp_path)

    class Scores(SimpleCNN):
        batches = 0

        def forward(self, x):
            logits = super().forward(x)
            if self.training:
                self.batches += 1
            if self.batches == 4 and (
                self.training if fail_at == "train" else not self.training and not torch.is_grad_enabled()
            ):
                logits[:, 0] = -torch.inf
            return logits

    sink = Attempt(tmp_path, run)
    result = fit_trajectory(run, data, sink, panel=data.panel, model_factory=Scores)
    sink.finish(result)
    accepted, epochs, shots = load_accepted_fit(tmp_path, run)
    assert accepted.status == "diverged" and not shots
    assert accepted.last_complete_epoch == len(epochs) == 1
    assert accepted.artifact_refs["failed_operation"] == fail_at
    steps = 3 if fail_at == "train" else 4
    assert accepted.timings["steps"] == steps
    from scripts.analysis.windows import norm_windows

    window = next(norm_windows(sink.final, [(1, 2)], accepted.last_complete_epoch))
    assert window["n"] == steps and not window["complete"]
    batches = pq.read_table(sink.final / "batches.parquet").to_pylist()
    assert len(batches) == 4
    assert [r["step"] for r in batches if r["status"] == "completed"] == list(range(1, steps + 1))
    assert len(pq.read_table(sink.final / "tensor_steps.parquet")) == steps * 16
    assert len(pq.read_table(sink.final / "validation_predictions.parquet")) == 3


@pytest.mark.parametrize(
    "table", ["batches", "tensor_steps", "tensors", "panel_grams", "validation_predictions", "panel_predictions"]
)
def test_missing_record_rejected_despite_matching_checksum(tmp_path, table):
    import pyarrow.parquet as pq

    from src.experiment.store import read_json, save_json
    from src.utils import checksum

    run, data = _full_measurements(tmp_path)
    sink = Attempt(tmp_path, run)
    sink.finish(fit_trajectory(run, data, sink, panel=data.panel))
    marker = sink.final.parent / "accepted.json"
    meta = read_json(marker)
    path = sink.final / f"{table}.parquet"
    rows = pq.read_table(path)
    pq.write_table(rows.slice(1), path)
    meta["files"][path.name] = checksum(path)
    save_json(marker, meta)
    with pytest.raises(ValueError):
        load_accepted_fit(tmp_path, run)


def test_full_measurement_counts_without_training():
    from math import ceil

    from src.config import load_early_selection

    cfg = load_early_selection("configs/example_config.yaml")
    exp, ds = cfg.experiment, cfg.components.datasets["cifar10"]
    epochs = cfg.components.models["simplecnn"].epochs
    steps = epochs * ceil(ds.train_size / exp.training.batch_size)
    assert steps == 10560 and ds.train_size % exp.training.batch_size == 72
    assert steps * len(list(SimpleCNN(ds.classes).parameters())) == 168960
    assert epochs * ds.val_size == 142320
    panel = exp.diagnostics.panel
    triples = len(exp.diagnostics.probe_epochs) * panel.batches * (len(exp.scenarios) - 1)
    assert triples == 192
    assert (
        triples * panel.noise_replicas + len(exp.diagnostics.probe_epochs) * panel.batches
    ) * panel.batch_size == 26624


@pytest.mark.parametrize("method", ["sgd_nesterov", "adamw", "lamb", "lion", "muon_adamw"])
def test_products_and_windows_match_direct_updates(tmp_path, method):
    import numpy as np
    import pyarrow.parquet as pq

    from scripts.analysis.windows import norm_windows
    from src.training.optimizers import build_optimizer

    run, data = _full_measurements(tmp_path, method)
    expected = {}

    def factory(model, candidate):
        optimizer = build_optimizer(model, candidate)
        step = optimizer.step

        def measured():
            groups = {"optimizer:" + g["name"]: g["params"] for g in optimizer.param_groups}
            groups["global"] = list(model.parameters())

            def vector(params, grad=False):
                return torch.cat([(p.grad if grad else p.detach()).double().flatten() for p in params])

            initial = {k: (vector(v), vector(v, True)) for k, v in groups.items()}
            step()
            for k, params in groups.items():
                w, g = initial[k]
                d = vector(params) - w
                expected.setdefault(k, []).append([float(x) for x in (w @ w, g @ g, d @ d, g @ d, w @ d, g @ w)])

        optimizer.step = measured
        return optimizer

    sink = Attempt(tmp_path, run)
    sink.finish(fit_trajectory(run, data, sink, panel=data.panel, optimizer_factory=factory))
    assert not any((sink.final / f"{name}.parquet").exists() for name in ("training_steps", "norm_moments"))
    tensors = pq.read_table(sink.final / "tensors.parquet").to_pylist()
    steps = pq.read_table(sink.final / "tensor_steps.parquet").to_pylist()
    if method == "muon_adamw":
        assert set(expected) == {"optimizer:muon", "optimizer:adamw", "global"}
    for scope, rows in expected.items():
        observed = np.zeros((4, 6))
        for r in steps:
            if scope in ("global", "optimizer:" + tensors[r["tensor_id"]]["group"]):
                observed[r["step"] - 1] += [r[k] for k in ("ww", "gg", "dd", "gd", "wd", "gw")]
        np.testing.assert_allclose(observed, rows, rtol=1e-10, atol=1e-12)
    windows = list(norm_windows(sink.final, [(1, 1), (2, 2), (1, 2)], 2))
    assert len(windows) == len(expected) * 6
    for row in windows:
        a, b = (row["start_epoch"] - 1) * 2, row["end_epoch"] * 2
        observations = np.sqrt(np.array(expected[row["scope"]])[a:b, 1 if row["metric"] == "G" else 2])
        assert row["n"] == b - a and row["complete"] and row["invalid"] == 0
        assert row["variance"] == pytest.approx(observations.var(ddof=1), rel=1e-9, abs=1e-16)


def test_interrupted_step_preserved(tmp_path):
    import pyarrow.parquet as pq

    run, data = _full_measurements(tmp_path)

    class Stop(SimpleCNN):
        calls = 0

        def forward(self, x):
            if self.training:
                self.calls += 1
                if self.calls == 2:
                    raise KeyboardInterrupt
            return super().forward(x)

    sink = Attempt(tmp_path, run)
    with pytest.raises(KeyboardInterrupt):
        fit_trajectory(run, data, sink, panel=data.panel, model_factory=Stop)
    sink.interrupt()
    assert pq.read_table(sink.path / "batches.parquet")["step"].to_pylist() == [1]
    assert len(pq.read_table(sink.path / "tensor_steps.parquet")) == 16
    assert load_accepted_fit(tmp_path, run) is None
