"""Small checks through the existing series runner, including offline replay."""
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from PIL import Image

from src.config import load_early_selection
from src.data.datasets import DATASET_REGISTRY, DatasetHandler
from src.experiment.report import report
from src.experiment.runner import run_early_selection
from src.experiment.store import read_json
from tests.series import write_series

DATASETS = ["cifar10", "cifar100", "svhn", "gtsrb"]
MODELS = ["simplecnn", "resnet18"]


def matrix(tmp_path, monkeypatch, names=DATASETS, epochs=(30, 100)):
    monkeypatch.setattr("src.experiment.runner.ROOT", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    path = write_series(tmp_path / "cfg")
    settings = yaml.safe_load(path.read_text())
    settings["data"]["datasets"] = names
    settings["models"] = [dict(name=m, epochs=e) for m, e in zip(MODELS, epochs)]
    settings["experiment_name"] = "matrix"
    path.write_text(yaml.safe_dump(settings))
    return path


def test_plan_matrix_without_reading_images(tmp_path, monkeypatch):
    path = matrix(tmp_path, monkeypatch)
    cfg = load_early_selection(path)
    folder = run_early_selection(path, mode="plan")
    plan = read_json(folder / "resolved_plan.json")
    assert (plan["screen"], plan["screen_epochs"], plan["recheck_max"]) == (1400, 91000, 4200)
    assert plan["horizons"] == {"simplecnn": [2, 3, 6, 9, 15, 30], "resnet18": [5, 10, 20, 30, 50, 100]}
    rows = plan["candidates"]
    assert len({c["candidate_id"] for c in rows}) == 200
    assert len({c["list_id"] for c in rows}) == 5
    assert len({c["params_hash"] for c in rows}) == 25
    for ds, model in product(DATASETS, MODELS):
        local = cfg.for_dataset(ds)
        data = local.components.datasets[ds]
        assert Path(local.machine.raw_root) == Path("datasets") / data.raw_directory
        diag = plan["diagnostics_by_pair"][ds][model]
        assert diag["raw_steps"][-1] == (data.train_size + 127) // 128
        assert diag["probe_epochs"][-1] == cfg.components.models[model].epochs
        assert diag["panel"]["batch_size"] <= 64
        assert diag["panel"]["batch_size"] * diag["panel"]["batches"] == data.panel_size
    assert not (tmp_path / "datasets").exists()


def test_mixed_series_round_trip(tmp_path, monkeypatch):
    names = ["small", "larger"]
    path = matrix(tmp_path, monkeypatch, names, (2, 3))
    settings = yaml.safe_load(path.read_text())
    settings.update(optimizers=["adamw"], noise={"clean": True}, search=dict(n_trials=3, top_k=3, recheck_runs=1))
    settings["selection"].update(early_percent=[50], parameter_source=["per_scenario"])
    settings["training"].update(batch_size=4, num_runs=1)
    settings["data"]["num_workers"] = 0
    path.write_text(yaml.safe_dump(settings))
    catalog_path = path.with_name("components.yaml")
    catalog = yaml.safe_load(catalog_path.read_text())
    rng = np.random.default_rng(42)
    for k, name in enumerate(names, 2):
        monkeypatch.setitem(DATASET_REGISTRY, name, DatasetHandler((), 0, 0))
        catalog["datasets"][name] = dict(
            catalog["datasets"]["cifar10"],
            raw_directory=name,
            directory_template=name + "_{scenario_name}",
            classes=k,
            train_size=2 * k,
            val_size=k,
            panel_size=k,
            test_size=k,
        )
        for split, n in [("train", 4 * k), ("test", k)]:
            for i in range(n):
                png = tmp_path / "datasets" / name / split / str(i % k) / f"{i}.png"
                png.parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(png)
    catalog_path.write_text(yaml.safe_dump(catalog))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        folder = run_early_selection(path)
        out = report(folder.parents[1], folder.name)
        root = tmp_path / "results/matrix"
        plan = read_json(root / "plans" / out.parent.name / "resolved_plan.json")
        assert set(plan["data_id"]) == set(names)
        runs = pq.read_table(out / "runs.parquet").to_pylist()
        assert {(r["dataset"], r["model"]) for r in runs} == set(product(names, MODELS))
        assert all(r["status"] == "completed" for r in runs)
        tests = pq.read_table(out / "evaluations.parquet").to_pylist()
        assert {t["n"] for t in tests} == {2, 3}
        assert report(root, out.parent.name) == out

        def forbidden(*args, **kwargs):
            pytest.fail("unexpected training or inference during resume")

        monkeypatch.setattr("src.training.single_run.fit_trajectory", forbidden)
        monkeypatch.setattr("src.experiment.robustness.evaluate_checkpoint", forbidden)
        assert run_early_selection(path) == folder
    finally:
        torch.set_num_threads(threads)
