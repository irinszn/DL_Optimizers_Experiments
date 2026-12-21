"""Opt-in CPU check on real data. Run explicitly with pytest tests/real_matrix.py."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import yaml

from src.config import Diagnostics, load_early_selection
from src.data.processing import prepare_data
from src.experiment.plan import build_fit_spec
from src.experiment.robustness import evaluate_checkpoint
from src.experiment.store import Attempt, load_accepted_fit
from src.training.single_run import fit_trajectory
from src.training.tuner import draw_candidates
from src.types import Triple


@pytest.fixture(scope="module", params=["cifar10", "cifar100", "svhn", "gtsrb"])
def source(request):
    """Use the production split before reducing each partition independently."""
    project = Path(__file__).parents[1]
    settings = yaml.safe_load((project / "configs/example_config.yaml").read_text())
    settings["data"] = dict(root=str(project / "datasets"), datasets=[request.param], num_workers=0)
    settings["models"] = [dict(name=m, epochs=2) for m in ("simplecnn", "resnet18")]
    settings["training"]["batch_size"] = 3
    settings["selection"]["early_percent"] = [50]
    settings["noise"] = dict(clean=True)
    with TemporaryDirectory() as work:
        root = Path(work)
        path = root / "experiment.yaml"
        path.write_text(yaml.safe_dump(settings))
        cfg = load_early_selection(path)
        # Reuse prepared PNGs in place. Otherwise convert local archives in temporary storage.
        raw = Path(cfg.machine.raw_root)
        if not raw.exists() and not (Path(cfg.machine.source_root) / f"{request.param.upper()}_no_noise").exists():
            for item in raw.parent.iterdir():
                if item.suffix in {".gz", ".zip", ".mat"} or item.name in {
                    "cifar-100-python",
                    "cifar-10-batches-py",
                    "gtsrb",
                    "GTSRB",
                    "GT-final_test.csv",
                }:
                    (root / item.name).symlink_to(item)
            cfg.machine.raw_root = str(root / raw.name)
        data = prepare_data(cfg, root / "data", True)
        m = data.manifest
        ds = cfg.components.datasets[m.dataset]
        ds.train_size, ds.val_size, ds.panel_size, ds.test_size = 5, 3, 2, 4
        data.manifest = replace(
            m, train_ids=m.train_ids[:5], val_ids=m.val_ids[:3], panel_ids=m.panel_ids[:2], test_ids=m.test_ids[:4]
        )
        cfg.experiment.diagnostics = Diagnostics.for_training(2, 2, [1], 2)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield root, cfg, data
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("model", ["simplecnn", "resnet18"])
@pytest.mark.parametrize("method", ["adamw", "sgd_nesterov", "lamb", "lion", "muon_adamw"])
def test_real_checkpoint(source, model, method):
    root, cfg, data = source
    triple = Triple(data.manifest.dataset, model, method)
    classes = cfg.components.datasets[triple.dataset].classes
    x, y = next(iter(data.train("no_noise", 42, 1)))
    assert x.dtype == torch.float32 and x.shape == (3, 3, 32, 32) and -1 <= x.min() <= x.max() <= 1
    assert y.dtype == torch.int64 and 0 <= y.min() <= y.max() < classes
    candidate = draw_candidates(cfg, triple)[0]
    spec = build_fit_spec(cfg, data, {"device": "cpu"}, "confirm", candidate, "no_noise", 42)
    spec = replace(spec, requested_horizons=(2,))
    sink = Attempt(root, spec)
    result = fit_trajectory(spec, data, sink, panel=data.panel)
    sink.finish(result)
    fit, epochs, (shot,) = load_accepted_fit(root, spec)
    assert fit.status == "completed" and len(epochs) == 2
    assert all(len(e.val_confusion) == classes**2 and sum(e.val_confusion) == 3 for e in epochs)
    shot = replace(shot, path=str(sink.final / shot.path))
    (test,) = evaluate_checkpoint(
        shot,
        data.test_hashes,
        data.test,
        "cpu",
        num_classes=classes,
        recipe=spec.recipe,
        test_ids=data.manifest.test_ids,
        output=root / "tests" / spec.fit_id,
    )
    assert test.n == 4 and test.status == "completed" and len(test.confusion) == classes**2 and test.prediction_hash
