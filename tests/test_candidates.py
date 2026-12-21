import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from src.config import load_early_selection
from src.experiment import plan
from src.experiment.store import write_table
from src.training.tuner import draw_candidates
from src.types import Triple
from tests.series import write_series

ROOT = Path(__file__).parents[1]
PATH = ROOT / "configs/example_config.yaml"


def test_reproducible_sampling_independent_of_matrix_and_process():
    cfg = load_early_selection(PATH)
    results = [
        row
        for method in cfg.experiment.matrix.optimizers
        for row in draw_candidates(cfg, Triple("cifar10", "simplecnn", method))
    ]
    assert len({c.candidate_id for c in results}) == len({c.params_hash for c in results}) == 25
    # Fixed independent reference for the first draw from each stream.
    expected = [
        0.008927864349544224,
        0.0010141264257040481,
        0.0877880109849983,
        3.5578929912643217e-05,
        0.004676069080955184,
    ]
    for c, lr in zip(results[::5], expected):
        key = "muon_lr" if c.triple.optimizer == "muon_adamw" else "lr"
        assert json.loads(c.sampled_json)[key] == 10 ** json.loads(c.raw_json)[key] == lr
    script = """
from src.training.tuner import draw_candidates
from src.config import load_early_selection
from src.types import Triple
cfg=load_early_selection('configs/example_config.yaml')
cfg.experiment.matrix.optimizers=['adamw']
method=cfg.components.optimizers['adamw']
method.space=dict(reversed(method.space.items()))
for row in draw_candidates(cfg,Triple('cifar10','simplecnn','adamw')):
    print(row.candidate_id,row.params_hash)
"""
    assert subprocess.check_output([sys.executable, "-c", script], text=True, cwd=ROOT).splitlines() == [
        f"{c.candidate_id} {c.params_hash}" for c in results[5:10]
    ]


def test_example_and_pilot_use_the_first_five_settings_of_full_grid(expanded_series, tmp_path):
    pilot = load_early_selection(write_series(tmp_path / "pilot"))
    full = load_early_selection(expanded_series)
    example = load_early_selection(ROOT / "configs/example_config.yaml")
    assert len({c.experiment.series for c in (example, pilot, full)}) == 3
    for cfg in (example, pilot):
        assert cfg.experiment.matrix.datasets == ["cifar10"]
        assert cfg.experiment.matrix.models == ["simplecnn"]
        assert len(cfg.experiment.seeds.confirm) == 3
        assert cfg.experiment.matrix.optimizers == full.experiment.matrix.optimizers
        assert cfg.experiment.scenarios == full.experiment.scenarios
        assert cfg.components.optimizers == full.components.optimizers
    assert full.experiment.matrix.datasets == ["cifar10", "cifar100", "svhn", "gtsrb"]
    assert full.experiment.matrix.models == ["simplecnn", "resnet18"]
    assert full.experiment.matrix.optimizers == ["sgd_nesterov", "adamw", "lamb", "lion", "muon_adamw"]
    assert len(full.experiment.seeds.confirm) == 30
    assert len(full.experiment.scenarios) == 7
    for method in full.experiment.matrix.optimizers:
        small = draw_candidates(pilot, Triple("cifar10", "simplecnn", method))
        large = draw_candidates(full, Triple("gtsrb", "resnet18", method))
        assert len(small) == 5 and len(large) == 50
        assert [c.params_hash for c in small] == [c.params_hash for c in large[:5]]


@pytest.mark.parametrize("budget", [5, 50])
def test_one_persisted_grid_per_optimizer_before_matrix(tmp_path, monkeypatch, budget, expanded_series):
    cfg = load_early_selection(expanded_series)
    cfg.experiment.search.candidates_per_triple = budget
    matrix = cfg.experiment.matrix
    calls = []
    draw = plan.draw_grid
    build = plan.build_model

    def track_draw(cfg, name):
        calls.append(name)
        return draw(cfg, name)

    def check_model(*args):
        assert calls == matrix.optimizers
        return build(*args)

    monkeypatch.setattr(plan, "draw_grid", track_draw)
    monkeypatch.setattr(plan, "build_model", check_model)
    candidates = plan.prepare_candidates(cfg, tmp_path)
    assert len(calls) == 5
    paths = list((tmp_path / "candidates").glob("*.parquet"))
    assert len(paths) == 5
    pairs = list(product(matrix.datasets, matrix.models))
    assert len(pairs) == 8
    assert len({c.candidate_id for c in candidates}) == len(candidates) == 40 * budget
    for name in matrix.optimizers:
        grids = [[c for c in candidates if c.triple == Triple(ds, model, name)] for ds, model in pairs]
        for grid in grids:
            assert len({c.params_hash for c in grid}) == budget
            assert [c.draw_index for c in grid] == list(range(budget))
            assert all(c.sampler_seed == cfg.components.optimizers[name].seed for c in grid)
            for current, reference in zip(grid, grids[0], strict=True):
                assert current == replace(reference, triple=current.triple, candidate_id=current.candidate_id)

    def forbidden(*args, **kwargs):
        pytest.fail("resume must read the persisted grid without sampling")

    monkeypatch.setattr(plan, "draw_grid", forbidden)
    monkeypatch.setattr(plan, "build_model", build)
    matrix.datasets.reverse()
    matrix.models.reverse()
    matrix.optimizers.reverse()
    cfg.experiment.selection.early_percent = [10]
    cfg.experiment.scenarios = {"no_noise": cfg.experiment.scenarios["no_noise"]}
    resumed = plan.prepare_candidates(cfg, tmp_path)
    assert {c.candidate_id: c for c in resumed} == {c.candidate_id: c for c in candidates}
    rows = pq.read_table(paths[0]).to_pylist()
    write_table(paths[0], rows[::-1])
    with pytest.raises(ValueError, match="Candidate grid mismatch"):
        plan.prepare_candidates(cfg, tmp_path)


def test_shared_values_still_give_distinct_physical_fit_ids(tmp_path, expanded_series):
    cfg = load_early_selection(expanded_series)
    items = plan.prepare_candidates(cfg, tmp_path)
    # Even identical data identifiers must not merge two dataset/model contexts.
    data = SimpleNamespace(
        manifest=SimpleNamespace(split_id="split"), panel_id="panel", train_data_id=lambda q: "train"
    )
    ids = {
        plan.build_fit_spec(cfg, data, {}, "screen", candidate, scenario, cfg.experiment.seeds.screen[0]).fit_id
        for candidate, scenario in product(items, cfg.experiment.scenarios)
    }
    assert len(ids) == 8 * 5 * 50 * 7
