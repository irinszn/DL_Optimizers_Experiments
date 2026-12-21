import numpy as np
import pytest
import torch
import yaml

from src.config import STAGES, load_early_selection
from tests.series import EXAMPLE, write_series


@pytest.fixture
def series(tmp_path):
    return write_series(tmp_path / "series")


@pytest.fixture
def archived(series):
    cfg = load_early_selection(series)
    series.write_text(yaml.safe_dump(cfg.experiment.model_dump(exclude_none=True)))
    series.with_name("components.yaml").write_text(yaml.safe_dump(cfg.components.model_dump(exclude_none=True)))
    return series


def change(file, path, value):
    data = yaml.safe_load(file.read_text())
    obj = data
    *keys, field = path.split(".")
    for key in keys:
        obj = obj.setdefault(key, {})
    obj[field] = value
    file.write_text(yaml.safe_dump(data, sort_keys=False))


def test_automatic_device_and_relative_references(series, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu = load_early_selection(series)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    gpu = load_early_selection("series/experiment.yaml")
    assert (cpu.machine.device, cpu.machine.workers, cpu.machine.pin_memory) == ("cpu", 0, False)
    assert (gpu.machine.device, gpu.machine.workers, gpu.machine.pin_memory) == ("cuda", 4, True)
    automatic = {"device", "workers", "pin_memory"}
    assert cpu.machine.model_dump(exclude=automatic) == gpu.machine.model_dump(exclude=automatic)
    assert cpu.experiment == gpu.experiment
    assert cpu.components == gpu.components
    assert cpu.experiment.stages == list(STAGES)
    assert cpu.experiment.selection.horizons(cpu.components.models["simplecnn"].epochs) == [2, 3, 6, 9, 15]
    assert (
        len(cpu.experiment.matrix.optimizers)
        * cpu.experiment.search.candidates_per_triple
        * len(cpu.experiment.scenarios)
        == 175
    )


def test_full_cycle_includes_both_sources_and_all_comparisons(series):
    experiment = load_early_selection(series).experiment
    assert experiment.selection.parameter_source == ["clean", "per_scenario"]
    assert experiment.evaluation.comparisons == ["early_early", "full_full", "early_full"]


def test_archived_sources_and_comparisons_can_be_selected_independently(archived):
    series = archived
    change(series, "selection.parameter_source", ["per_scenario"])
    change(series, "evaluation.comparisons", ["early_full"])
    experiment = load_early_selection(series).experiment
    assert experiment.selection.parameter_source == ["per_scenario"]
    assert experiment.evaluation.comparisons == ["early_full"]


def test_unused_components_do_not_enter_matrix(series):
    change(series, "optimizers", ["adamw"])
    result = load_early_selection(series)
    assert result.experiment.matrix.optimizers == ["adamw"]
    assert len(result.components.optimizers) == 5


@pytest.mark.parametrize("axis", ["models", "optimizers", "datasets"])
def test_missing_reference(series, axis):
    path = "data.datasets" if axis == "datasets" else axis
    change(series, path, [{"name": "missing", "epochs": 30}] if axis == "models" else ["missing"])
    with pytest.raises(ValueError, match=rf"matrix.{axis}.*missing.*components.{axis}"):
        load_early_selection(series)


@pytest.mark.parametrize("stages", [list(STAGES), ["analysis"], ["screen"], ["screen", "recheck", "analysis"]])
def test_valid_stages(archived, stages):
    series = archived
    change(series, "schema_version", 2)
    change(series, "stages", stages)
    assert load_early_selection(series).experiment.stages == stages


@pytest.mark.parametrize(
    ("file", "key", "value", "error"),
    [
        ("experiment", "matrix.models", [], "models"),
        ("experiment", "matrix.optimizers", ["adamw", "adamw"], "duplicates"),
        ("experiment", "stages", [], "stages"),
        ("experiment", "stages", ["screen", "confirm"], "stages"),
        ("experiment", "stages", ["screen", "analysis", "recheck"], "stages"),
        ("experiment", "stages", ["screen", "recheck", "recheck"], "stages"),
        ("experiment", "stages", ["evaluate"], "stages"),
        ("experiment", "stages", ["screen", "unknown"], "stages"),
        ("experiment", "components", "absent.yaml", "absent.yaml"),
        ("experiment", "seeds.confirm", [2740136252], "training seeds"),
        ("experiment", "search.candidates_per_triple", 4, "recheck_top"),
        ("experiment", "selection.early_percent", [5, 6], "early_percent"),
        ("experiment", "selection.parameter_source", [], "parameter_source"),
        ("experiment", "evaluation.comparisons", [], "comparisons"),
        ("experiment", "diagnostics.panel.batches", 3, "panel_size"),
        ("experiment", "training.batch_size", 256, "raw_steps"),
        ("experiment", "training.epochs", 99, "epochs"),
        ("components", "datasets.cifar10.train_size", 45001, "train_size|train/val"),
        ("components", "models.simplecnn.epochs", 29, "probe_epochs"),
        ("components", "optimizers.lion.draw_order", ["lr"], "draw_order"),
        ("components", "optimizers.adamw.space.lr", ["uniform", 1, 0], "space.lr"),
        ("components", "optimizers.adamw.fixed.typo", 10, "typo"),
        ("components", "optimizers.sgd_nesterov.fixed", {"dampening": 0}, "fixed"),
        ("experiment", "device", "cpu", "device"),
        ("experiment", "device", "cuda", "device"),
        ("experiment", "workers", 3, "workers"),
        ("experiment", "data.num_workers", -1, "num_workers"),
        ("experiment", "data.num_workers", True, "num_workers"),
        ("experiment", "data.pin_memory", "false", "pin_memory"),
        ("experiment", "tracking", "invalid", "tracking"),
    ],
)
def test_inconsistent_archived_settings(archived, file, key, value, error):
    series = archived
    change(series.with_name(f"{file}.yaml"), key, value)
    with pytest.raises(ValueError, match=error):
        load_early_selection(series)


def test_duplicate_key_cannot_overwrite_stages(series):
    change(series, "stages", ["screen"])
    with series.open("a") as out:
        out.write("\nstages: [analysis]\n")
    with pytest.raises(ValueError, match="duplicate key.*stages"):
        load_early_selection(series)


def test_archived_machine_is_metadata_only(series, monkeypatch):
    cfg = load_early_selection(series)
    archived = cfg.model_dump(exclude_none=True)
    for key in archived["machine"]:
        archived["experiment"].pop(key, None)
    archived["experiment"].pop("data")
    archived["experiment"]["environment"] = "missing.yaml"
    archived.update(machine_name="a40")
    archived["machine"].update(device="cuda", workers=4, pin_memory=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("archive should not probe hardware"))
    assert type(cfg).model_validate(archived).machine.device == "cuda"


@pytest.mark.parametrize(
    ("cuda", "options", "workers", "pin"),
    [
        (True, {"num_workers": 0}, 0, True),
        (True, {"pin_memory": False}, 4, False),
        (False, {"num_workers": 2}, 2, False),
        (False, {"pin_memory": True}, 0, True),
        (False, {"num_workers": 1, "pin_memory": True}, 1, True),
    ],
)
def test_optional_loader_settings(series, monkeypatch, cuda, options, workers, pin):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    for name, value in options.items():
        change(series, f"data.{name}", value)
    cfg = load_early_selection(series)
    assert cfg.machine.device == ("cuda" if cuda else "cpu")
    assert (cfg.machine.workers, cfg.machine.pin_memory) == (workers, pin)


def test_generated_seeds_have_independent_stable_prefixes(series):
    from src.utils import SPLIT_RANDOM_STATE

    original = load_early_selection(series).experiment.seeds
    assert original.confirm == np.random.default_rng(SPLIT_RANDOM_STATE).integers(0, 2**32 - 1, size=3).tolist()
    assert original == load_early_selection(series).experiment.seeds
    change(series, "training.num_runs", 30)
    change(series, "search.recheck_runs", 7)
    change(series, "optimizers", ["lion", "adamw"])
    change(series, "noise.gaussian", [0.07])
    expanded = load_early_selection(series).experiment.seeds
    assert expanded.screen == original.screen and expanded.timing_only == original.timing_only
    assert expanded.confirm[:3] == original.confirm
    assert expanded.recheck[:3] == original.recheck
    seeds = expanded.screen + expanded.recheck + expanded.confirm + expanded.timing_only
    assert len(set(seeds)) == len(seeds) == 1 + 7 + 30 + 3


def test_compact_settings_and_scenario_names(series):
    cfg = load_early_selection(series)
    exp = cfg.experiment
    assert exp.series == "cifar10_simplecnn"
    assert (cfg.machine.source_root, cfg.machine.raw_root) == ("datasets/preprocessed", "datasets/cifar-10")
    assert list(exp.scenarios) == [
        "no_noise",
        "gaussian_0.04",
        "gaussian_0.08",
        "gaussian_0.10",
        "salt_pepper_0.01",
        "salt_pepper_0.03",
        "salt_pepper_0.07",
    ]
    assert exp.diagnostics.raw_steps == [1, 118, 235, 352]
    assert exp.diagnostics.probe_epochs == [0, 1, 2, 3, 6, 9, 15, 30]
    change(series, "data.root", "/example")
    change(series.with_name("components.yaml"), "datasets.cifar10.trusted_manifest", "references/manifest.json")
    change(series, "noise", {"clean": True, "gaussian": [0.001, 0.1]})
    change(series, "search", {"n_trials": 50, "top_k": 4, "recheck_runs": 1})
    change(series, "selection.parameter_source", ["clean"])
    cfg = load_early_selection(series)
    exp = cfg.experiment
    assert (cfg.machine.source_root, cfg.machine.raw_root) == ("/example/preprocessed", "/example/cifar-10")
    assert cfg.machine.trusted_manifest == "references/manifest.json"
    assert list(exp.scenarios) == ["no_noise", "gaussian_0.001", "gaussian_0.10"]
    assert exp.search.candidates_per_triple == 50 and exp.selection.recheck_top == 4
    assert len(exp.seeds.recheck) == 1
    assert exp.selection.parameter_source == ["clean"]


@pytest.mark.parametrize("batch_size,expected", [(256, [1, 59, 118, 176]), (20000, [1, 2, 3]), (50000, [1])])
def test_diagnostics_follow_epochs_and_batches(series, batch_size, expected):
    change(series, "training.batch_size", batch_size)
    change(series, "models", [{"name": "simplecnn", "epochs": 100}])
    diag = load_early_selection(series).experiment.diagnostics
    assert diag.probe_epochs == [0, 1, 5, 10, 20, 30, 50, 100]
    assert diag.raw_steps == expected
    change(series, "selection.early_percent", [1, 11])
    assert load_early_selection(series).experiment.diagnostics.probe_epochs == [0, 1, 11, 100]


@pytest.mark.parametrize(
    "key,value",
    [
        ("seeds.screen", [123]),
        ("stages", list(STAGES)),
        ("results_root", "elsewhere"),
        ("tracking", "disabled"),
        ("search.sampler_version", "4.8.0"),
        ("diagnostics.raw_steps", [1]),
        ("selection.rounding", "ceil"),
        ("training.num_runs", 0),
        ("training.num_runs", True),
        ("training.batch_size", 0),
        ("search.recheck_runs", 0),
        ("search.top_k", 2),
        ("search.top_k", 6),
        ("search.n_trials", 0),
        ("noise.gaussian", [0.1, 0.10]),
        ("noise.gaussian", [-1]),
        ("noise.salt_pepper", [1.1]),
        ("noise.clean", False),
        ("selection.early_percent", [5, 6]),
        ("models", []),
        ("optimizers", ["adamw", "adamw"]),
        ("data.datasets", []),
        ("device", "cpu"),
        ("data.num_workers", True),
        ("data.pin_memory", "false"),
    ],
)
def test_invalid_compact_config(series, key, value):
    change(series, key, value)
    with pytest.raises(ValueError, match=key.split(".")[-1]):
        load_early_selection(series)


def test_standalone_example_and_plan_snapshot(tmp_path, monkeypatch):
    from src.experiment.runner import run_early_selection
    from src.experiment.store import read_json

    monkeypatch.setattr("src.experiment.runner.ROOT", tmp_path)
    source = tmp_path / "standalone.yaml"
    source.write_bytes(EXAMPLE.read_bytes())
    folder = run_early_selection(source, mode="plan")
    assert set(read_json(folder / "resolved_plan.json")["sha256"]) == {"experiment"}
    snapshot = folder / "experiment.yaml"
    assert snapshot.read_bytes() == source.read_bytes()
    assert load_early_selection(snapshot).components == load_early_selection(source).components
    change(source, "components", None)
    with pytest.raises(ValueError, match="components must be a mapping"):
        load_early_selection(source)
