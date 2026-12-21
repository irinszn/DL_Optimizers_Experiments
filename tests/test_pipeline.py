"""Small real PNG queue. No external services or original CIFAR images."""
import subprocess
import sys
from pathlib import Path
from shutil import copytree

import pyarrow.parquet as pq
import pytest
import torch
import yaml

from src.config import load_early_selection
from src.data.processing import prepare_data
from src.experiment import robustness as evaluation
from src.experiment.plan import ROOT, prepare_candidates, save_plan
from src.experiment.profile import build_smoke_config
from src.experiment.report import report
from src.experiment.runner import run_early_selection, run_stages
from src.experiment.store import read_json, writer
from src.training import single_run as fit
from tests.series import write_series

CONFIG = Path("configs/example_config.yaml")


@pytest.fixture
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_queue_resume_and_report(tmp_path, monkeypatch, single_thread):
    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    cfg.experiment.matrix.optimizers = ["adamw"]
    items = prepare_candidates(cfg, tmp_path, True)
    data = prepare_data(cfg, tmp_path / "data", True)
    folder = save_plan(cfg, CONFIG, tmp_path, items, {}, data.manifest.data_id)

    def start(only=None):
        assert run_stages(cfg, folder, items, data, {"device": cfg.machine.device}, only) == folder
        return report(tmp_path, folder.name)

    with pytest.raises(ValueError, match="missing screen"):
        start("confirm")
    with monkeypatch.context() as patch:
        patch.setattr(type(data), "test", lambda *_: pytest.fail("test leakage"))
        first = cfg.model_copy(deep=True)
        first.experiment.stages = ["screen", "analysis"]
        first_plan = save_plan(first, CONFIG, tmp_path, items, {}, data.manifest.data_id)
        assert first_plan != folder
        screen = run_stages(first, first_plan, items, data, {"device": cfg.machine.device})
        assert screen == first_plan and not (tmp_path / "exports").exists()
        screen = report(tmp_path, first_plan.name)
        summary = pq.read_table(screen / "stage_summary.parquet").to_pylist()
        assert [row["status"] for row in summary] == ["completed"] + ["unavailable"] * 3
        assert (screen / "rank_curves.parquet").exists()
        before = read_json(first_plan / "index.json")["index"]["attempts"]
        start("screen")
        assert read_json(folder / "index.json")["index"]["attempts"] == before
        with pytest.raises(ValueError, match="missing recheck"):
            start("confirm")
        start("recheck")
        assert (folder / "pairs.json").is_file()
        out = start("confirm")

    def rows(name):
        return pq.ParquetFile(out / f"{name}.parquet").read().to_pylist()

    jobs = rows("runs")
    assert [sum(j["phase"] == p for j in jobs) for p in ["screen", "recheck"]] == [35, 105]
    assert all(j["status"] == "completed" for j in jobs)
    roles = rows("assignments")
    assert len({(r["parameter_source"], r["comparison"]) for r in roles}) == 6
    assert len({r["fit_id"] for r in roles}) == len(jobs) - 140
    assert len(rows("epochs")) == 2 * len(jobs)
    assert pq.ParquetFile(out / "diagnostic_summary.parquet").metadata.num_rows > 0
    monkeypatch.setattr(fit, "fit_trajectory", lambda *_a, **_k: pytest.fail("unexpected training"))
    out = start("evaluate")
    assert out.parent.name == folder.name
    assert len(rows("pair_summary")) == 98
    assert (out / "pair_loss.svg").is_file()
    assert (out / "rank_curves.svg").is_file()
    complete = out
    original_manifest = (out / "manifest.json").read_bytes()
    tests = rows("evaluations")
    assert len(tests) == 7 * len({r["checkpoint_id"] for r in roles})
    assert len(rows("matrix")) == 49 * 8
    checkpoint = tests[0]["checkpoint_id"]
    path = tmp_path / "tests" / checkpoint / (tests[0]["evaluation_id"] + ".parquet")
    original = path.read_bytes()
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum"):
        report(tmp_path, folder.name)
    path.write_bytes(original)
    path.unlink()
    calls = []
    evaluate = evaluation.evaluate_checkpoint

    def counted(shot, targets, *a, **kw):
        calls.extend(targets)
        return evaluate(shot, targets, *a, **kw)

    monkeypatch.setattr(evaluation, "evaluate_checkpoint", counted)
    out = report(tmp_path, folder.name)
    incomplete = out
    assert out != complete
    assert (complete / "manifest.json").read_bytes() == original_manifest
    assert not calls
    summary = next(r for r in rows("stage_summary") if r["phase"] == "evaluate")
    assert summary["status"] == "incomplete" and summary["reason"] == "missing_evaluation"
    assert (summary["expected"], summary["received"], summary["missing"]) == (len(tests), len(tests) - 1, 1)
    assert summary["failed"] == 1
    assert len(rows("evaluations")) == len(tests) - 1
    assert sum(r["status"] == "missing_evaluation" for r in rows("matrix")) == sum(
        r["checkpoint_id"] == checkpoint for r in roles
    )
    assert [r["evaluation_id"] for r in rows("failures")] == [tests[0]["evaluation_id"]]
    out = start("evaluate")
    assert out != incomplete and (incomplete / "failures.csv").is_file()
    assert calls == [tests[0]["test_scenario"]]
    assert start("evaluate") == out
    assert len(calls) == 1
    summary = next(r for r in rows("stage_summary") if r["phase"] == "evaluate")
    assert summary["status"] == "completed" and summary["missing"] == 0
    assert not (out / "failures.csv").exists()
    for path in [p for p in (tmp_path / "tests" / checkpoint).glob("*.parquet") if ".predictions." not in p.name][:3]:
        path.unlink()
    calls.clear()
    out = start()
    assert len(calls) == 3
    assert start() == out
    assert len(calls) == 3
    # Fail one actual model prediction while recovering a whole test row.
    for path in (tmp_path / "tests" / checkpoint).glob("*.parquet"):
        path.unlink()
    calls.clear()
    from src.models.simple_cnn import SimpleCNN

    forward = SimpleCNN.forward

    def fail_once(model, batch):
        logits = forward(model, batch)
        monkeypatch.setattr(SimpleCNN, "forward", forward)
        return logits.fill_(torch.nan)

    monkeypatch.setattr(SimpleCNN, "forward", fail_once)
    out = start()
    assert len(calls) == 7
    assert start() == out and len(calls) == 7
    assert len(rows("evaluations")) == len(tests)
    assert [r["reason"] for r in rows("failures")] == ["nonfinite_logits"]
    failed = [r for r in rows("matrix") if r["status"] == "diverged"]
    assert len(failed) == sum(r["checkpoint_id"] == checkpoint for r in roles)
    assert all(r["accuracy_pct"] is None for r in failed)
    calls.clear()
    before = read_json(out / "manifest.json")
    (tmp_path / "data").rename(tmp_path / "offline")
    for path in (tmp_path / "fits").glob("*/*/*.pt"):
        path.rename(path.with_suffix(".offline"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.experiment.report import report; from pathlib import Path; import sys; "
            "report(Path(sys.argv[1]), sys.argv[2])",
            str(tmp_path),
            folder.name,
        ],
        check=True,
    )
    assert report(tmp_path, folder.name) == out
    alternate = report(tmp_path, folder.name, epsilon=1e30)
    assert alternate != out and report(tmp_path, folder.name, epsilon=1e30) == alternate
    assert all(
        r["mean"] is None
        for r in pq.read_table(alternate / "diagnostic_summary.parquet").to_pylist()
        if r["metric"] == "cosine"
    )
    assert any(r["mean"] is not None for r in rows("diagnostic_summary") if r["metric"] == "cosine")
    assert read_json(out / "manifest.json") == before
    from src.utils import checksum

    assert all(checksum(out / name) == sha for name, sha in before["sha256"].items())
    assert not calls
    from scripts.analysis.__main__ import analyze_series

    assert analyze_series(alternate) == alternate
    # Change only the offline analysis source. The immutable earlier export must remain readable.
    from scripts.analysis import early_selection as reports

    with monkeypatch.context() as patch:
        copytree(ROOT / "src", tmp_path / "src")
        patch.setattr(reports, "ROOT", tmp_path)
        metrics = tmp_path / "src/experiment/metrics.py"
        metrics.write_text(metrics.read_text() + "\n# revised analysis\n")
        version = report(tmp_path, folder.name)
        assert version != out and version != alternate
        assert read_json(version / "manifest.json")["inputs"]["results"] == before["inputs"]["results"]
        assert read_json(out / "manifest.json") == before
    with pytest.raises(ValueError, match="--plan-id"):
        report(tmp_path)
    next((tmp_path / "fits").glob("*/*/epochs.parquet")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum"):
        report(tmp_path, folder.name)


def _temporary_series(tmp_path, monkeypatch):
    monkeypatch.setattr("src.experiment.runner.ROOT", tmp_path)
    return write_series(tmp_path / "yaml")


def test_loader_overrides_reach_all_loaders(tmp_path, monkeypatch):
    config = _temporary_series(tmp_path, monkeypatch)
    settings = yaml.safe_load(config.read_text())
    settings["data"].update(num_workers=1, pin_memory=False)
    config.write_text(yaml.safe_dump(settings, sort_keys=False))
    cfg = build_smoke_config(load_early_selection(config), tmp_path)
    data = prepare_data(cfg, tmp_path / "data", True)
    for loader in (data.train("no_noise", 123, 1), data.validation("no_noise"), data.test("no_noise")):
        assert loader.num_workers == 1
        assert loader.pin_memory is False


def test_plan_and_automatic_device(tmp_path, monkeypatch):
    config = _temporary_series(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: pytest.fail("plan should not allocate GPU"))
    folder = run_early_selection(config, mode="plan")
    plan = read_json(folder / "resolved_plan.json")
    assert set(plan["sha256"]) == {"experiment", "components"}
    assert sorted(p.name for p in folder.glob("*.yaml")) == ["components.yaml", "experiment.yaml"]
    assert plan["config"]["machine"]["raw_root"] == str(tmp_path / "datasets/cifar-10")
    assert plan["config"]["experiment"]["seeds"] == load_early_selection(config).experiment.seeds.model_dump()
    sources = plan["versions"]["sources"]
    assert {
        "training/train",
        "training/optimizers",
        "training/single_run",
        "data/processing",
        "data/cache",
    } <= sources.keys()
    assert (plan["screen"], plan["screen_epochs"], plan["recheck_max"]) == (175, 5250, 525)
    assert plan["config"]["machine"]["device"] == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu = run_early_selection(config, mode="plan")
    assert read_json(cpu / "resolved_plan.json")["config"]["machine"]["device"] == "cpu"
    assert read_json(cpu / "resolved_plan.json")["candidates"] == plan["candidates"]
    old = plan["config"]
    old["experiment"].update(
        schema_version=2, stages=["screen", "analysis"], trusted_manifest="references/trusted.json"
    )
    config.write_text(yaml.safe_dump(old["experiment"]))
    config.with_name("components.yaml").write_text(yaml.safe_dump(old["components"]))
    assert build_smoke_config(load_early_selection(config), tmp_path).machine.trusted_manifest is None
    with pytest.raises(ValueError, match="enabled"):
        run_early_selection(config, only="confirm")
    with writer(tmp_path):
        with pytest.raises(RuntimeError, match="writer"):
            with writer(tmp_path):
                pass


@pytest.mark.parametrize("use_sample", [True, False])
def test_coursework_cli(monkeypatch, sample_config_path, use_sample):
    import run

    config = sample_config_path if use_sample else "configs/cifar10_config.yaml"
    assert run.load_config(config).model.name == "SimpleCNN"
    calls = []
    monkeypatch.setattr(run, "setup_logging", lambda: None)
    for name in ("run_generate", "run_experiments", "run_robustness"):
        monkeypatch.setattr(run, name, lambda path, name=name: calls.append((name, path)))
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", config, "--mode", "all"])
    run.main()
    assert calls == [("run_generate", config), ("run_experiments", config), ("run_robustness", config)]
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", config, "--mode", "plan"])
    with pytest.raises(SystemExit, match="2"):
        run.main()


def test_staged_cli(monkeypatch):
    import run

    calls = []
    monkeypatch.setattr(run, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(run, "run_early_selection", lambda path, **kwargs: calls.append((path, kwargs)))
    args = ["run.py", "--config", str(CONFIG)]
    for option in ("--machine", "--device"):
        monkeypatch.setattr(sys, "argv", args + [option, "cpu"])
        with pytest.raises(SystemExit, match="2"):
            run.main()
    assert not calls
    for flag in (
        ["--mode", "plan"],
        ["--mode", "report"],
        ["--mode", "check-data"],
        ["--mode", "profile"],
        ["--only", "screen"],
        ["--publish"],
        ["--plan-id", "x"],
        ["--prepare-missing"],
    ):
        monkeypatch.setattr(sys, "argv", args + flag)
        with pytest.raises(SystemExit, match="2"):
            run.main()
    assert not calls
    monkeypatch.setattr(sys, "argv", args)
    run.main()
    assert calls[0][0] == CONFIG
    assert calls[0][1]["mode"] == "experiments"
    assert "only" not in calls[0][1]
    monkeypatch.setattr(sys, "argv", args + ["--mode", "robustness"])
    with pytest.raises(SystemExit, match="2"):
        run.main()
    assert len(calls) == 1


def test_staged_cli_leaves_coursework_log_alone(tmp_path, monkeypatch, capsys):
    import logging

    import run

    config = CONFIG.resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(config)])
    monkeypatch.setattr(run, "run_early_selection", lambda *args, **kwargs: Path("results/test"))
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    path = tmp_path / "experiment.log"
    path.write_text("previous run\n", encoding="utf-8")
    try:
        run.main()
    finally:
        for handler in root.handlers:
            handler.close()
    log = path.read_text(encoding="utf-8")
    assert log == "previous run\n"
    assert "Output " in capsys.readouterr().err


def test_active_fit_dependencies(tmp_path, monkeypatch):
    from copy import deepcopy
    from shutil import copyfile, ignore_patterns

    from src.experiment import plan
    from src.experiment.plan import build_fit_spec, collect_versions

    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    data = prepare_data(cfg, tmp_path / "data", True)
    candidate = prepare_candidates(cfg, tmp_path, True)[0]
    execution = dict(device="cpu", precision="fp32", versions=collect_versions())

    def keys(context, inputs=data):
        return [
            build_fit_spec(cfg, inputs, context, phase, candidate, "no_noise", 123).fit_id
            for phase in ("screen", "recheck", "confirm")
        ]

    original = keys(execution)

    with monkeypatch.context() as patch:
        copytree(ROOT / "src", tmp_path / "src", ignore=ignore_patterns("__pycache__"))
        copyfile(ROOT / "uv.lock", tmp_path / "uv.lock")
        patch.setattr(plan, "ROOT", tmp_path)
        (tmp_path / "src/data/svhn.py").write_text("# independent adapter")
        assert keys(dict(execution, versions=collect_versions())) == original
    panel_cfg = cfg.model_copy(deep=True)
    for seed in range(10):
        panel_cfg.experiment.seeds.panel = seed
        other = prepare_data(panel_cfg, tmp_path / "data", True)
        if set(other.manifest.panel_ids) != set(data.manifest.panel_ids):
            break
    assert other.manifest.split_id != data.manifest.split_id
    assert all(a != b for a, b in zip(original, keys(execution, other)))
    changed = deepcopy(execution)
    changed["versions"]["sources"]["training/diagnostics"] = "new"
    assert all(a != b for a, b in zip(keys(changed), original))
    assert keys(changed)[2] != original[2]
    for name in ("training/train", "models/simple_cnn", "training/optimizers", "training/evaluate", "data/processing"):
        changed = deepcopy(execution)
        changed["versions"]["sources"][name] = "changed"
        assert all(a != b for a, b in zip(original, keys(changed)))
    assert all(a != b for a, b in zip(original, keys(dict(execution, precision="different"))))
    cfg.components.datasets["synthetic"].normalization.mean[0] = 0.3
    normalized = prepare_data(cfg, tmp_path / "data", True)
    assert all(a != b for a, b in zip(original, keys(execution, normalized)))
    cfg.experiment.diagnostics.probe_epochs.remove(1)
    assert all(a != b for a, b in zip(keys(execution), original))
    assert keys(execution)[2] != original[2]


def test_experiments_cli_resume_and_offline_analysis(tmp_path, monkeypatch, single_thread, caplog):
    import logging

    import run

    base = load_early_selection(CONFIG)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    # Use tiny PNGs and dimensions without a user-supplied stage list.
    cfg = build_smoke_config(base, tmp_path)
    config = _temporary_series(tmp_path, monkeypatch)
    recipe = yaml.safe_load(config.read_text())
    recipe["data"]["datasets"] = ["synthetic"]
    recipe["data"]["root"] = str(tmp_path)
    recipe["models"][0]["epochs"] = 2
    recipe["training"].update(batch_size=3, num_runs=1)
    recipe["optimizers"] = ["adamw"]
    recipe["selection"]["early_percent"] = [50]
    config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    components = config.with_name("components.yaml")
    catalog = yaml.safe_load(components.read_text())
    catalog["datasets"]["synthetic"] = dict(cfg.components.datasets["synthetic"].model_dump(), raw_directory="inputs")
    components.write_text(yaml.safe_dump(catalog))
    root = tmp_path / "results" / recipe["experiment_name"] / "synthetic"
    assert not (root / "data").exists()
    monkeypatch.setattr(run, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(config), "--mode", "experiments"])
    caplog.set_level(logging.INFO)
    train = fit.fit_trajectory
    calls = []

    def interrupted(spec, *a, **kw):
        if len(calls) == 2:
            raise OSError("test interruption")
        calls.append(spec.fit_id)
        return train(spec, *a, **kw)

    monkeypatch.setattr(fit, "fit_trajectory", interrupted)
    with pytest.raises(SystemExit, match="2"):
        run.main()
    assert "Training stopped for adamw_" in caplog.text and "(OSError)" in caplog.text
    assert "failure.json" in caplog.text and "Run failed config=" in caplog.text
    assert "Saved grid for adamw: 5 settings" in caplog.text
    assert "Verified synthetic | Classes: 2 | Train: 5 | Validation: 3 | Panel: 2 | Test: 4" in caplog.text
    assert "[1/35] Running adamw_no_noise_run_1 (screen, config 1) | synthetic / simplecnn" in caplog.text
    assert "Parameters: " in caplog.text and "lr=" in caplog.text
    assert "Epoch 1/2 | Train Loss:" in caplog.text and "Val Acc:" in caplog.text
    log = root / "experiment.log"
    interrupted_log = log.read_text()
    assert " | INFO | src.experiment.runner | STAGE: SCREEN" in interrupted_log
    assert "Training stopped" in interrupted_log and "attempt_id=" not in interrupted_log
    (failed_invocation,) = (root / "plans").glob("*/invocations/*.json")
    assert read_json(failed_invocation)["status"] == "failed"
    accepted = {p.parent.name: read_json(p)["attempt_id"] for p in (root / "fits").glob("*/accepted.json")}
    assert set(accepted) == set(calls) and len(accepted) == 2

    def counted(spec, *a, **kw):
        assert spec.fit_id not in calls
        calls.append(spec.fit_id)
        return train(spec, *a, **kw)

    monkeypatch.setattr(fit, "fit_trajectory", counted)
    run.main()
    assert "Reused grid for adamw" in caplog.text
    assert "Training runs: 2 ready, 33 new" in caplog.text
    assert "Validation selection: synthetic" in caplog.text
    assert "Training completed" in caplog.text and "Best Val Acc:" in caplog.text
    assert "Saved checkpoint" in caplog.text and "Test Accuracy (no_noise):" in caplog.text
    assert "EVALUATE completed" in caplog.text
    text = log.read_text()
    assert text.startswith(interrupted_log) and "Testing adamw_" in text
    assert "fit=" not in text and "train_id=" not in text and "attempt_id=" not in text
    assert "Train Acc:" in text and "Val F1:" in text and "Best epoch:" in text
    (index_file,) = (root / "plans").glob("*/index.json")
    index = read_json(index_file)["index"]
    assert index["completed"] == ["screen", "recheck", "confirm", "evaluate"]
    assert accepted.items() <= index["attempts"].items()
    assert len(calls) == len(index["attempts"]) >= 147
    assert len(index["tests"]) >= 49
    assert not (root / "exports").exists()
    assert f"python -m scripts.analysis --results {index_file.parent}" in caplog.text
    assert len(list((root / "logs").glob("*.log"))) == 2
    for invocation in index_file.parent.glob("invocations/*.json"):
        timing = read_json(invocation)
        assert timing["invocation_id"] == invocation.stem
        details = (root / timing["log"]).read_text()
        assert invocation.stem in details
        assert "train_id=" in details and "attempt_id=" in details
        assert "draw_index=" in details and "params=" in details
    _verify_sqlite(root, index)
    with monkeypatch.context() as patch:

        def plot_error(*args):
            raise RuntimeError("chart unavailable")

        patch.setattr("scripts.analysis.early_selection._pair_chart", plot_error)
        with pytest.raises(RuntimeError, match="chart unavailable"):
            report(root)
    assert read_json(index_file)["index"] == index
    assert not list((root / "exports").glob("*/*/manifest.json"))
    out = report(root)
    rows = pq.read_table(out / "measurement_coverage.parquet").to_pylist()
    assert len(rows) == len(calls) and all(r["measurement_status"] == "verified" for r in rows)
    assert all(r["epochs_rows"] == 2 and r["timings_rows"] == 1 for r in rows)
    assert len(pq.read_table(out / "matrix.parquet")) == 392
    assert len(pq.read_table(out / "prediction_changes.parquet")) == len(index["tests"])
    assert len(pq.read_table(out / "prediction_metrics.parquet")) == 4 * len(calls) + len(index["tests"])
    assert set(pq.read_table(out / "diagnostic_summary.parquet", columns=["phase"])["phase"].unique().to_pylist()) == {
        "screen",
        "recheck",
        "confirm",
    }
    assert all(
        r["tensor_steps_rows"] == 64 and r["validation_predictions_rows"] == 6 and r["panel_predictions_rows"] == 78
        for r in rows
    )
    assert all(r["roles_missing"] == 0 for r in pq.read_table(out / "stage_summary.parquet").to_pylist())

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected training or inference")

    monkeypatch.setattr(fit, "fit_trajectory", forbidden)
    monkeypatch.setattr(evaluation, "evaluate_checkpoint", forbidden)
    caplog.clear()
    run.main()
    assert "Training runs: 35 ready, 0 new" in caplog.text
    assert "Epoch 1/2 | Train Loss:" not in caplog.text
    assert "Testing adamw_" not in caplog.text
    assert read_json(index_file)["index"] == index
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(root / "tracking.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE state!='sent'").fetchone()[0] == 0
    with closing(sqlite3.connect(root / "mlflow.db")) as db:
        logged = db.execute("SELECT run_uuid,key,value FROM params WHERE key IN ('phase','seed','sampler_seed')")
        params = {}
        for run_id, key, value in logged:
            params.setdefault(run_id, {})[key] = value
        # The deliberate interruption leaves its own failed attempt alongside the successful retry.
        statuses = dict(db.execute("SELECT run_uuid, status FROM runs"))
        names = [r[0] for r in db.execute("SELECT name FROM runs WHERE status='FINISHED'")]
        assert len(names) == len(set(names))
        assert "adamw_no_noise_run_1 (screen, config 1)" in names
        assert "adamw_no_noise_run_2 (recheck, config 1)" in names
        attempts = dict(db.execute("SELECT run_uuid, value FROM tags WHERE key='attempt_id'"))
        assert {attempts[rid] for rid in params if statuses[rid] == "FINISHED"} == set(index["attempts"].values())
        assert len(params) == len(calls) + 1
        assert sum(statuses[rid] == "FAILED" for rid in params) == 1
        assert {int(p["sampler_seed"]) for p in params.values()} == {712}
        planned = read_json(index_file.parent / "resolved_plan.json")["config"]["experiment"]["seeds"]
        for phase in ("screen", "recheck", "confirm"):
            assert {int(p["seed"]) for p in params.values() if p["phase"] == phase} == set(planned[phase])
        for name in ("train_loss", "val_accuracy_pct", "train_macro_f1_pct", "val_precision_pct", "G", "U", "lr/all"):
            points = db.execute("SELECT run_uuid, step FROM metrics WHERE key=?", (name,)).fetchall()
            assert len(points) == len(set(points)) == 2 * len(calls)
            assert {step for _, step in points} == {1, 2}
    assert report(root) == out
    before = (out / "manifest.json").read_bytes()
    (tmp_path / "inputs").rename(tmp_path / "hidden_inputs")
    (root / "data").rename(root / "hidden_data")
    for path in (root / "fits").glob("*/*/*.pt"):
        path.rename(path.with_suffix(".offline"))
    for source in (out, index_file.parent, root):
        cmd = [sys.executable, "-m", "scripts.analysis", "--results", str(source), "--epsilon", "0.5"]
        subprocess.run(cmd, check=True)
    alternate = report(root, epsilon=0.5)
    assert alternate != out and (out / "manifest.json").read_bytes() == before
    assert (alternate / "rank_curves.svg").is_file()
    # Copy just the self-contained records. All training and prediction paths must be relative.
    from scripts.analysis.__main__ import analyze_series

    relocated = tmp_path / "copy"
    for name in ("plans", "fits", "tests"):
        copytree(root / name, relocated / name)
    other = analyze_series(relocated / "plans" / index_file.parent.name, 0.5)
    assert other.name == alternate.name
    assert read_json(other / "manifest.json")["sha256"] == read_json(alternate / "manifest.json")["sha256"]
    assert len(list(out.parent.glob("*/manifest.json"))) == 2


def test_reuse_search_across_diagnostic_versions(tmp_path, monkeypatch, single_thread):
    from src.experiment.plan import collect_versions

    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    cfg.experiment.matrix.optimizers = ["adamw"]
    cfg.experiment.schema_version = 2
    cfg.experiment.diagnostics.phases = ["confirm"]
    cfg.experiment.stages = ["screen", "recheck"]
    items = prepare_candidates(cfg, tmp_path, True)
    data = prepare_data(cfg, tmp_path / "data", True)

    def start(version):
        env = collect_versions()
        env["sources"]["training/diagnostics"] = version
        folder = save_plan(cfg, CONFIG, tmp_path, items, env, data.manifest.data_id)
        run_stages(cfg, folder, items, data, dict(device=cfg.machine.device, versions=env))
        return folder, read_json(folder / "index.json")["index"]["attempts"]

    first, attempts = start("v1")
    monkeypatch.setattr(fit, "fit_trajectory", lambda *a, **kw: pytest.fail("repeated search"))
    second, reused = start("v2")
    assert first != second and reused == attempts and len(attempts) == 140


def test_legacy_search_preflight(tmp_path, monkeypatch, single_thread):
    from dataclasses import replace

    from src.experiment.plan import build_fit_spec, collect_versions
    from src.experiment.store import Attempt, fit_inputs
    from src.utils import digest

    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    cfg.experiment.schema_version = 2
    cfg.experiment.diagnostics.phases = ["confirm"]
    cfg.experiment.stages = ["screen"]
    cfg.experiment.scenarios = {"no_noise": cfg.experiment.scenarios["no_noise"]}
    cfg.experiment.matrix.optimizers = ["adamw"]
    items = prepare_candidates(cfg, tmp_path, True)
    data = prepare_data(cfg, tmp_path / "data", True)
    execution = dict(device=cfg.machine.device, versions=collect_versions())
    for item in items:
        spec = build_fit_spec(cfg, data, execution, "screen", item, "no_noise", cfg.experiment.seeds.screen[0])
        legacy = replace(spec, execution=execution)
        legacy = replace(legacy, fit_id=digest(fit_inputs(legacy)))
        sink = Attempt(tmp_path, legacy)
        sink.finish(fit.fit_trajectory(legacy, data, sink))
    before = {p.parent.name: p.read_bytes() for p in (tmp_path / "fits").glob("*/accepted.json")}
    monkeypatch.setattr(fit, "fit_trajectory", lambda *a, **kw: pytest.fail("unexpected retraining"))
    env = collect_versions()
    env["sources"]["training/diagnostics"] = "changed"
    folder = save_plan(cfg, CONFIG, tmp_path, items, env, data.manifest.data_id)
    out = run_stages(cfg, folder, items, data, dict(device=cfg.machine.device, versions=env))
    assert out == folder
    out = report(tmp_path, folder.name)
    assert set(read_json(folder / "index.json")["index"]["attempts"]) == set(before)
    assert all(
        r["measurement_status"] == "legacy_unverified"
        for r in pq.read_table(out / "measurement_coverage.parquet").to_pylist()
    )
    env["sources"]["training/evaluate"] = "new validation"
    with pytest.raises(ValueError, match="Incompatible legacy screen.*execution"):
        run_stages(cfg, folder, items, data, dict(device=cfg.machine.device, versions=env))
    assert before == {p.parent.name: p.read_bytes() for p in (tmp_path / "fits").glob("*/accepted.json")}


def test_new_probe_uses_exact_state_or_retrains_only_confirm(tmp_path, single_thread, monkeypatch):
    from functools import partial

    from src.experiment.plan import build_fit_spec
    from src.experiment.runner import _run_fits
    from src.experiment.store import StageIndex, StageResults
    from src.utils import checksum

    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    cfg.experiment.matrix.optimizers = ["adamw"]
    items = prepare_candidates(cfg, tmp_path, True)
    data = prepare_data(cfg, tmp_path / "data", True)
    factory = partial(build_fit_spec, cfg, data, {"device": cfg.machine.device}, "confirm", items[0], "no_noise", 123)
    from dataclasses import replace

    def execute(points):
        cfg.experiment.diagnostics.probe_epochs = points
        spec = replace(factory(), requested_horizons=(1,))
        records = StageResults()
        _run_fits(tmp_path, "confirm", [spec], data, StageIndex(items), records, None)
        return records

    first = execute([0])
    original = {p: checksum(p) for p in (tmp_path / "fits").rglob("*") if p.is_file()}
    with monkeypatch.context() as patch:
        patch.setattr(fit, "fit_trajectory", lambda *a, **kw: pytest.fail("epoch 1 was saved"))
        updated = execute([0, 1])
        assert updated.shots[0].checkpoint_id == first.shots[0].checkpoint_id
        assert updated.results[0].timings["probes"] == 2
        assert execute([0, 1]).results == updated.results
    assert all(checksum(p) == sha for p, sha in original.items())
    # No snapshot of the actual weights at epoch 2.
    trained = execute([0, 1, 2])
    assert trained.results[0].timings["probes"] == 3
    assert "source_attempt_id" not in trained.results[0].artifact_refs


@pytest.mark.parametrize("cuda", [False, True])
def test_device_propagates_to_queue(tmp_path, monkeypatch, cuda):
    """Simulate discovery only. No tensors are sent to an emulated GPU."""
    from types import SimpleNamespace

    from src.experiment import runner
    from src.experiment.plan import build_fit_spec

    config = _temporary_series(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    # CUDA builds of PyTorch probe physical GPUs when reading the cuDNN version.
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91100)
    data = SimpleNamespace(
        manifest=SimpleNamespace(
            data_id="dataset",
            split_id="split",
            class_to_idx={"a": 0, "b": 1},
            train_ids=("a", "b"),
            val_ids=("c",),
            panel_ids=("d",),
            test_ids=("e",),
        ),
        roots={"no_noise": tmp_path},
        train_data_id=lambda q: q,
        panel_id="panel",
    )
    monkeypatch.setattr(runner, "prepare_data", lambda *args: data)

    def capture(cfg, folder, items, inputs, execution, only, tracking=None):
        expected = "cuda" if cuda else "cpu"
        assert cfg.machine.device == execution["device"] == expected
        assert execution["workers"] == (4 if cuda else 0)
        assert execution["pin_memory"] is cuda
        assert cfg.machine.tracking == "mlflow"
        assert folder.parents[2] == tmp_path / "results"
        assert inputs is data and only is None
        versions = read_json(folder / "versions.json")
        assert versions.get("gpu") == ("test GPU" if cuda else None)
        assert versions.get("cudnn") == (91100 if cuda else None)
        for phase in ("screen", "recheck", "confirm"):
            job = build_fit_spec(cfg, data, execution, phase, items[0], "no_noise", 1)
            assert job.execution["device"] == expected
        return folder

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(runner, "run_stages", capture)
    assert run_early_selection(config).is_dir()


def test_muon_preflight_never_silently_switches_device(tmp_path, monkeypatch):
    from src.experiment import runner

    config = _temporary_series(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner, "prepare_data", lambda *args: pytest.fail("unexpected data access"))
    with pytest.raises(RuntimeError, match="Muon requires bfloat16"):
        run_early_selection(config)


def test_actual_device_across_pipeline(tmp_path, monkeypatch, single_thread):
    """On a CUDA host this exercises real GPU kernels for all five methods and all stages."""
    from torch.optim.optimizer import register_optimizer_step_post_hook

    from src.models.simple_cnn import SimpleCNN
    from src.training.diagnostics import Groups

    config = _temporary_series(tmp_path, monkeypatch)
    recipe = yaml.safe_load(config.read_text())
    recipe["noise"] = {"clean": True, "gaussian": [0.04]}
    config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    expected = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    observed = set()
    methods = set()
    forward = SimpleCNN.forward
    loss = torch.nn.functional.cross_entropy
    norm = Groups.norm
    validate = evaluation.validate

    def checked_forward(model, inputs):
        assert inputs.device == expected
        assert all(t.device == expected for t in (*model.parameters(), *model.buffers()))
        observed.add("train" if model.training else "probe" if torch.is_grad_enabled() else "validation")
        logits = forward(model, inputs)
        assert logits.device == expected
        return logits

    def checked_loss(logits, targets, *args, **kwargs):
        assert logits.device == targets.device == expected
        return loss(logits, targets, *args, **kwargs)

    def checked_norm(groups, tensors):
        assert groups.matrix.device == expected
        values = tuple(tensors)
        assert values and all(value.device == expected for value in values)
        observed.add("norms")
        return norm(groups, values)

    def checked_step(optimizer, args, kwargs):
        for group in optimizer.param_groups:
            methods.add((type(optimizer).__name__, group["name"]))
            for parameter in group["params"]:
                assert parameter.device == parameter.grad.device == expected
                for state in optimizer.state[parameter].values():
                    if torch.is_tensor(state) and state.ndim:
                        assert state.device == expected

    def checked_test(model, loader, device, classes, **kwargs):
        observed.add("test")
        assert next(model.parameters()).device == expected
        return validate(model, loader, device, classes, **kwargs)

    monkeypatch.setattr(SimpleCNN, "forward", checked_forward)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", checked_loss)
    monkeypatch.setattr(Groups, "norm", checked_norm)
    monkeypatch.setattr(evaluation, "validate", checked_test)
    with register_optimizer_step_post_hook(checked_step):
        out = run_early_selection(config, mode="smoke")

    assert observed == {"train", "probe", "norms", "validation", "test"}
    assert {
        ("SGD", "all"),
        ("AdamW", "all"),
        ("Lamb", "all"),
        ("_MomentumOptimizer", "all"),
        ("_MomentumOptimizer", "muon"),
        ("AdamW", "adamw"),
    } <= methods
    index = read_json(out / "index.json")["index"]
    assert index["completed"] == ["screen", "recheck", "confirm", "evaluate"]
    assert {s["execution"]["device"] for s in index["specs"]} == {expected.type}
    assert not (out.parents[1] / "exports").exists()
    peaks = pq.read_table(report(out.parents[1], out.name) / "timings.parquet")["peak_allocated_bytes"].to_pylist()
    assert peaks and all((p > 0) == (expected.type == "cuda") for p in peaks)
    if expected.type == "cuda":
        assert read_json(out / "versions.json")["gpu"] == torch.cuda.get_device_name()


def test_pinned_confirm_and_index_integrity(tmp_path, monkeypatch, single_thread):
    from src.experiment.store import save_json

    cfg = build_smoke_config(load_early_selection(CONFIG), tmp_path)
    exp = cfg.experiment
    exp.matrix.optimizers = ["adamw"]
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    exp.search.candidates_per_triple = exp.selection.recheck_top = 1
    exp.selection.early_shortlist_sizes = [1]
    items = prepare_candidates(cfg, tmp_path, True)
    data = prepare_data(cfg, tmp_path / "data", True)

    def start(role):
        exp.evaluation.comparisons = [role]
        folder = save_plan(cfg, CONFIG, tmp_path, items, {}, data.manifest.data_id)
        return run_stages(cfg, folder, items, data, {"device": cfg.machine.device})

    early = start("early_early")
    full = start("full_full")
    assert early != full
    monkeypatch.setattr(fit, "fit_trajectory", lambda *a, **kw: pytest.fail("lost pinned attempt"))
    monkeypatch.setattr(evaluation, "evaluate_checkpoint", lambda *a, **kw: pytest.fail("unnecessary inference"))
    assert start("early_early") == early
    path = early / "index.json"
    payload = read_json(path)
    payload["index"]["completed"].append("analysis")
    save_json(path, payload)
    with pytest.raises(ValueError, match="StageIndex checksum"):
        start("early_early")
    with pytest.raises(ValueError, match="StageIndex checksum"):
        report(tmp_path, early.name)
    assert read_json(path) == payload


def test_v3_default_protocol_and_help(monkeypatch, capsys):
    import run

    raw = yaml.safe_load(CONFIG.read_text())
    assert not raw.keys() & {"stages", "environment", "tracking", "device"}
    assert "a40" not in raw["experiment_name"]
    cfg = load_early_selection(CONFIG)
    assert cfg.experiment.diagnostics.phases == ["screen", "recheck", "confirm"]
    monkeypatch.setattr(sys, "argv", ["run.py", "--help"])
    with pytest.raises(SystemExit, match="0"):
        run.main()
    help_text = capsys.readouterr().out
    assert "smoke" in help_text
    for command in ("--only", "--plan-id", "--prepare-missing", "--publish", "check-data", "profile", "report"):
        assert command not in help_text


def _verify_sqlite(root, index):
    import json
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(root / "mlflow.db")) as db:
        runs = dict(db.execute("SELECT value,run_uuid FROM tags WHERE key='attempt_id'"))
        points = db.execute("SELECT run_uuid,key,step,value FROM metrics").fetchall()
    observed = {(rid, key, step): v for rid, key, step, v in points}
    assert len(observed) == len(points)
    expected = {}
    shots = {}
    for fid, aid in index["attempts"].items():
        folder = root / "fits" / fid / aid
        rid = runs[aid]
        if (folder / "snapshots.parquet").exists():
            for shot in pq.read_table(folder / "snapshots.parquet").to_pylist():
                shots[shot["checkpoint_id"]] = (rid, shot["best_epoch"])
        for row in pq.read_table(folder / "epochs.parquet").to_pylist():
            for split in ("train", "val"):
                for suffix in (
                    "loss",
                    "loss_sum",
                    "n",
                    "accuracy_pct",
                    "precision_pct",
                    "recall_pct",
                    "macro_f1_pct",
                    "s",
                ):
                    key = f"{split}_{suffix}"
                    expected[rid, key, row["epoch"]] = row[key]
            for group, rate in json.loads(row["lr_json"]).items():
                expected[rid, f"lr/{group}", row["epoch"]] = rate
    for cid, eid in index["tests"]:
        rid, step = shots[cid]
        (row,) = pq.read_table(root / "tests" / cid / f"{eid}.parquet").to_pylist()
        prefix = f"test/{row['test_scenario']}/{row['test_set_id'][:12]}/"
        for field in ("accuracy_pct", "macro_f1_pct", "precision_pct", "recall_pct", "duration_s", "n", "loss_sum"):
            expected[rid, prefix + field, step] = row[field]
        expected[rid, prefix + "loss", step] = row["loss_sum"] / row["n"]
    required = {key for rid, key, step in expected}
    assert {k: v for k, v in observed.items() if k[1] in required} == expected


def test_log_redaction(tmp_path, caplog):
    import logging

    from src.experiment.journal import journal, redact

    message = "https://alice:badpass@host/path?token=TOKEN secret=SECRET password='two words' Authorization: Bearer ABC"
    with journal(tmp_path, "series", CONFIG) as path:
        logging.warning("failure %s", message)
    text = path.read_text() + (tmp_path / "experiment.log").read_text() + caplog.text + redact(message)
    for value in ("badpass", "TOKEN", "SECRET", "two words", "ABC"):
        assert value not in text
