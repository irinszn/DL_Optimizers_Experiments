import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import load_early_selection
from src.data.processing import prepare_data


def tiny(tmp_path):
    cfg = load_early_selection(Path(__file__).parents[1] / "configs/example_config.yaml")
    cfg.machine.raw_root = str(tmp_path / "raw")
    cfg.machine.source_root = str(tmp_path / "source")
    cfg.experiment.matrix.datasets = ["synthetic"]
    cfg.experiment.training.batch_size = 3
    cfg.experiment.diagnostics.panel.batches = 2
    cfg.experiment.diagnostics.panel.batch_size = 2
    cfg.components.datasets["synthetic"] = cfg.components.datasets["cifar10"].model_copy(
        update=dict(train_size=5, val_size=5, panel_size=4, test_size=4, classes=2)
    )
    rng = np.random.default_rng(42)
    for split, n in [("train", 14), ("test", 4)]:
        for i in range(n):
            path = tmp_path / "raw" / split / str(i % 2) / f"{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(10, 245, (32, 32, 3), dtype=np.uint8)).save(path)
    return cfg


def test_reproducible_batches_and_paired_panel(tmp_path):
    cfg = tiny(tmp_path)
    state = torch.random.get_rng_state()
    data = prepare_data(cfg, tmp_path / "data", True)
    m = data.manifest
    assert len(set(m.train_ids + m.val_ids + m.panel_ids + m.test_ids)) == 18
    assert m == prepare_data(cfg, tmp_path / "data").manifest
    train, held = torch.utils.data.random_split(
        sorted(m.train_ids + m.val_ids + m.panel_ids), [5, 9], generator=torch.Generator().manual_seed(42)
    )
    assert tuple(train) == m.train_ids and set(held) == set(m.val_ids + m.panel_ids)
    assert data.first_batches("no_noise", 1, 1) == data.first_batches("gaussian_0.04", 1, 1)
    first = list(data.train("no_noise", 1, 1))
    list(data.train("gaussian_0.04", 2, 3))
    assert [len(y) for x, y in first] == [3, 2]
    for (x, y), (xx, yy) in zip(first, data.train("no_noise", 1, 1)):
        assert torch.equal(x, xx) and torch.equal(y, yy)
    for _, clean, y, copies in data.panel():
        fields = {(q, r): x for q, r, x in copies}
        assert len(fields) == 12
        assert not torch.equal(fields["gaussian_0.04", 1], fields["gaussian_0.04", 2])
        assert ((fields["salt_pepper_0.07", 1] != clean).any(1).sum((1, 2)) == 71).all()
    assert torch.equal(state, torch.random.get_rng_state())


def test_import_validation_and_repair(tmp_path):
    cfg = tiny(tmp_path)
    cfg.experiment.scenarios = {k: v for k, v in cfg.experiment.scenarios.items() if k in ["no_noise", "gaussian_0.04"]}
    with pytest.raises(ValueError, match="prepare-missing"):
        prepare_data(cfg, tmp_path / "data")
    original = prepare_data(cfg, tmp_path / "data", True)
    for q, root in original.roots.items():
        shutil.copytree(root, tmp_path / "source" / f"CIFAR10_{q}")
    output = tmp_path / "new"
    imported = prepare_data(cfg, output)
    assert (
        json.loads((output / imported.manifest.data_id / "manifest.json").read_text())["origins"]["no_noise"]["seeds"]
        is None
    )
    target = imported.roots["gaussian_0.04"] / "test/0/0.png"
    target.rename(target.parents[1] / "1/0.png")
    with pytest.raises(ValueError, match="mismatched"):
        prepare_data(cfg, output)
    (target.parents[1] / "1/0.png").rename(target)
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="invalid PNG"):
        prepare_data(cfg, output)
    Image.new("RGB", (31, 32)).save(target)
    with pytest.raises(ValueError, match="32x32"):
        prepare_data(cfg, output)
    target.unlink()
    with pytest.raises(ValueError, match="expected 4"):
        prepare_data(cfg, output)
    repaired = prepare_data(cfg, output, True)
    assert repaired.manifest.scenario_hashes == original.manifest.scenario_hashes
    assert not target.exists()


def test_only_test_identity_changes_and_corruption_is_detected(tmp_path):
    cfg = tiny(tmp_path)
    output = tmp_path / "data"
    original = prepare_data(cfg, output, True)
    with Image.open(tmp_path / "raw/test/0/0.png") as img:
        Image.fromarray(255 - np.asarray(img)).save(tmp_path / "raw/test/0/0.png")
    revised = prepare_data(cfg, output, True)
    assert original.panel_id == revised.panel_id
    assert original.train_hashes == revised.train_hashes
    assert original.test_set_id("no_noise") != revised.test_set_id("no_noise")
    target = revised.roots["gaussian_0.04"] / "train/0/0.png"
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="invalid PNG"):
        prepare_data(cfg, output)
    repaired = prepare_data(cfg, output, True)
    assert repaired.manifest.data_id != revised.manifest.data_id
    assert repaired.manifest.scenario_hashes == revised.manifest.scenario_hashes
    assert target.read_bytes() == b"corrupt"
    assert repaired.roots["gaussian_0.04"] != revised.roots["gaussian_0.04"]
    assert prepare_data(cfg, output).manifest == repaired.manifest


def gaussian_inputs(tmp_path):
    cfg = tiny(tmp_path)
    cfg.experiment.scenarios = {
        key: value
        for key, value in cfg.experiment.scenarios.items()
        if key in {"no_noise", "gaussian_0.08", "gaussian_0.10"}
    }
    return cfg


@pytest.mark.parametrize("both_levels", [True, False], ids=["duplicate", "mislabeled_only"])
def test_gaussian_import_rejects_wrong_level(tmp_path, both_levels):
    cfg = gaussian_inputs(tmp_path)
    original = prepare_data(cfg, tmp_path / "original", True)
    if not both_levels:
        del cfg.experiment.scenarios["gaussian_0.08"]
    for name in cfg.experiment.scenarios:
        actual = "gaussian_0.08" if name == "gaussian_0.10" else name
        shutil.copytree(original.roots[actual], tmp_path / "source" / f"CIFAR10_{name}")
    with pytest.raises(ValueError, match=r"gaussian_0\.10"):
        prepare_data(cfg, tmp_path / "import")


def test_gaussian_import_accounts_for_clipped_pixels(tmp_path):
    cfg = gaussian_inputs(tmp_path)
    # Clipping eliminates about half of the squared error for saturated pixels.
    for path in (tmp_path / "raw").rglob("*.png"):
        Image.new("RGB", (32, 32), (0, 255, 0)).save(path)
    original = prepare_data(cfg, tmp_path / "original", True)
    for name, root in original.roots.items():
        shutil.copytree(root, tmp_path / "source" / f"CIFAR10_{name}")
    imported = prepare_data(cfg, tmp_path / "import")
    assert imported.manifest.scenario_hashes == original.manifest.scenario_hashes


@pytest.mark.parametrize("flat", [True, False], ids=["summary", "manifest"])
def test_trusted_manifest_checks_scenario_bytes(tmp_path, flat):
    cfg = gaussian_inputs(tmp_path)
    original = prepare_data(cfg, tmp_path / "original", True)
    reference = tmp_path / "original" / original.manifest.data_id / "manifest.json"
    if flat:
        payload = json.loads(reference.read_text())
        payload.update(payload.pop("manifest"))
        reference = tmp_path / "summary.json"
        reference.write_text(json.dumps(payload))
    # A new seed is valid for a new generation but must not pass as an exact transfer.
    cfg.experiment.seeds.corruption_if_generated += 1
    other = prepare_data(cfg, tmp_path / "other", True)
    name = "gaussian_0.10"
    assert original.manifest.scenario_hashes[name] != other.manifest.scenario_hashes[name]
    for key, root in original.roots.items():
        shutil.copytree(root, tmp_path / "source" / f"CIFAR10_{key}")
    cfg.machine.trusted_manifest = str(reference)
    imported = prepare_data(cfg, tmp_path / "import")
    assert imported.manifest.scenario_hashes == original.manifest.scenario_hashes
    target = imported.roots[name] / "test/0/0.png"
    target.write_bytes((other.roots[name] / "test/0/0.png").read_bytes())
    before = target.read_bytes(), reference.read_bytes()
    with pytest.raises(ValueError, match=r"gaussian_0\.10.*(checksum|hash)"):
        prepare_data(cfg, tmp_path / "import", True)
    assert (target.read_bytes(), reference.read_bytes()) == before


@pytest.mark.parametrize("key", ["split_id", "transform_id", "scenario_hashes"])
def test_trusted_manifest_rejects_mismatched_metadata(tmp_path, key):
    cfg = gaussian_inputs(tmp_path)
    output = tmp_path / "data"
    original = prepare_data(cfg, output, True)
    manifest = json.loads((output / original.manifest.data_id / "manifest.json").read_text())["manifest"]
    if key == "scenario_hashes":
        del manifest[key]["gaussian_0.10"]
    else:
        manifest[key] = "incorrect"
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(manifest))
    cfg.machine.trusted_manifest = str(reference)
    with pytest.raises(ValueError, match=key if key != "scenario_hashes" else r"gaussian_0\.10"):
        prepare_data(cfg, output)


def test_trusted_manifest_prefers_import_over_local_generation(tmp_path):
    cfg = gaussian_inputs(tmp_path)
    output = tmp_path / "data"
    original = prepare_data(cfg, output, True)
    cfg.machine.trusted_manifest = str(output / original.manifest.data_id / "manifest.json")
    for name in original.roots:
        actual = "gaussian_0.08" if name == "gaussian_0.10" else name
        shutil.copytree(original.roots[actual], tmp_path / "source" / f"CIFAR10_{name}")
    with pytest.raises(ValueError, match=r"gaussian_0\.10"):
        prepare_data(cfg, output)


def test_gaussian_import_rejects_duplicate_even_for_close_levels(tmp_path):
    cfg = gaussian_inputs(tmp_path)
    original = prepare_data(cfg, tmp_path / "original", True)
    # This difference is too small to detect by aggregate MSE alone.
    cfg.experiment.scenarios["gaussian_0.08001"] = cfg.experiment.scenarios.pop("gaussian_0.10").model_copy(
        update={"std": 0.08001}
    )
    for name in cfg.experiment.scenarios:
        actual = "no_noise" if name == "no_noise" else "gaussian_0.08"
        shutil.copytree(original.roots[actual], tmp_path / "source" / f"CIFAR10_{name}")
    with pytest.raises(ValueError, match=r"gaussian_0\.08001.*duplicate"):
        prepare_data(cfg, tmp_path / "import")


def test_shared_noise_and_panel_reuse_from_clean_import(tmp_path, monkeypatch):
    from src.data import cache
    from src.data.datasets import DATASET_REGISTRY, DatasetHandler

    cfg = tiny(tmp_path)
    name = "fixture"
    monkeypatch.setitem(DATASET_REGISTRY, name, DatasetHandler((), 0, 0))
    cfg.experiment.matrix.datasets = [name]
    cfg.components.datasets[name] = cfg.components.datasets.pop("synthetic")
    clean = tmp_path / "source/CIFAR10_no_noise"
    clean.parent.mkdir()
    Path(cfg.machine.raw_root).rename(clean)
    first = prepare_data(cfg, tmp_path / "run", True)
    assert first.roots["no_noise"] == clean
    assert not Path(cfg.machine.raw_root).exists()

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected regeneration during resume")

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_generate", forbidden)
        resumed = prepare_data(cfg, tmp_path / "run", True)
        assert first.manifest == resumed.manifest and first.fields == resumed.fields
    generate = {k: v for k, v in first.roots.items() if k != "no_noise"}
    assert all(p.is_relative_to(clean.parent / ".generated") for p in generate.values())
    other = tmp_path / "other"
    second = prepare_data(cfg, other, False)
    assert second.roots == first.roots
    assert second.manifest == first.manifest


def test_raw_png_serves_clean_without_duplication(tmp_path):
    cfg = tiny(tmp_path)
    data = prepare_data(cfg, tmp_path / "run", True)
    assert data.roots["no_noise"] == Path(cfg.machine.raw_root)
    path = next(iter(data.fields.values())) / data.manifest.panel_ids[0]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="panel checksum mismatch"):
        prepare_data(cfg, tmp_path / "run")
