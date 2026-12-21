"""Small offline fixtures for the official source layouts."""

import hashlib
import io
import zipfile
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.io import savemat
from torchvision.datasets import SVHN

from src.components import Dataset
from src.data import datasets
from src.data.cache import index
from src.data.datasets import DATASET_REGISTRY
from src.utils import checksum


def recipe(handler, *, panel, val):
    return Dataset(
        classes=len(handler.labels),
        input_channels=3,
        image_size=32,
        train_size=handler.train_size - panel - val,
        panel_size=panel,
        val_size=val,
        test_size=handler.test_size,
        normalization={"mean": [0.5] * 3, "std": [0.5] * 3},
        data_source="png_v1_checked",
        directory_template="Tiny_{scenario_name}",
        augmentations=[],
    )


def check_partitions(handler, path, config):
    handler.check_recipe(config)
    ids, labels = index(path, config)
    handler.validate(ids, labels, config)
    assert list(labels) == list(handler.labels)
    state = torch.random.get_rng_state()
    partitions = handler.split(ids, config, 42, 1711)
    assert partitions == handler.split(ids, config, 42, 1711)
    assert torch.equal(state, torch.random.get_rng_state())
    train, val, panel, test = partitions
    assert len(set(train + val + panel + test)) == len(ids) == len(train + val + panel + test)
    assert test == tuple(k for k in ids if k.startswith("test/"))
    assert [len(x) for x in partitions] == [config.train_size, config.val_size, config.panel_size, config.test_size]
    assert set(train + val + panel + test) == set(ids)
    return partitions


@pytest.mark.parametrize("name", ["cifar10", "cifar100"])
def test_cifar_export_and_stratification(name, monkeypatch, tmp_path):
    original = DATASET_REGISTRY[name]
    n = len(original.labels)
    handler = replace(original, train_size=6 * n, test_size=n)
    config = recipe(handler, panel=n, val=n)
    calls = []

    def fixture(self, root, train, download):
        assert root == tmp_path and download
        calls.append(train)
        self.transform = self.target_transform = None
        self.targets = list(range(n)) * (6 if train else 1)
        self.data = np.zeros((len(self.targets), 32, 32, 3), dtype=np.uint8)

    monkeypatch.setattr(handler.source, "__init__", fixture)
    path = tmp_path / "prepared"
    if name == "cifar10":
        monkeypatch.setitem(DATASET_REGISTRY, name, handler)
        datasets.prepare_cifar10(target_path=str(path))
    else:
        handler.prepare(path, config)
    handler.prepare(path, config)
    assert calls == [True, False]
    train, val, panel, _ = check_partitions(handler, path, config)
    if name == "cifar100":
        for keys, count in [(train, 4), (val, 1), (panel, 1)]:
            assert Counter(k.split("/")[1] for k in keys) == dict.fromkeys(handler.labels, count)
    else:
        expected = torch.randperm(n * 6, generator=torch.Generator().manual_seed(42))
        pool = sorted(train + val + panel)
        assert train == tuple(pool[i] for i in expected[: n * 4])
    ids, labels = index(path, config)
    with pytest.raises(ValueError, match="duplicate sample"):
        handler.validate((ids[1], *ids[1:]), labels, config)
    with pytest.raises(ValueError, match="train_size"):
        handler.check_recipe(config.model_copy(update={"train_size": 5}))


@pytest.mark.parametrize("local", [True, False])
def test_svhn_mat_zero_label_and_no_extra(monkeypatch, tmp_path, local):
    handler = replace(DATASET_REGISTRY["svhn"], train_size=60, test_size=10)
    path = tmp_path / "svhn-png"
    config = recipe(handler, panel=10, val=10)
    files = {}
    for split, count in [("train", 60), ("test", 10)]:
        stream = io.BytesIO()
        labels = np.tile(np.arange(1, 11, dtype=np.uint8), count // 10)
        savemat(stream, {"X": np.zeros((32, 32, 3, count), dtype=np.uint8), "y": labels[:, None]})
        data = stream.getvalue()
        url, filename, _ = SVHN.split_list[split]
        files[filename] = data
        monkeypatch.setitem(SVHN.split_list, split, [url, filename, hashlib.md5(data).hexdigest()])
        if local:
            (tmp_path / filename).write_bytes(data)

    def download(url, root, name, md5):
        assert not local and url.startswith("https://")
        (root / name).write_bytes(files[name])

    monkeypatch.setattr(datasets, "download_url", download)
    handler.prepare(path, config)
    assert (path / "train/0/00009.png").exists()
    assert (path / "test/1/00000.png").exists()
    _, _, panel, _ = check_partitions(handler, path, config)
    assert {key.split("/")[1] for key in panel} == set(handler.labels)


def gtsrb_fixture(root, monkeypatch, extracted):
    handler = replace(DATASET_REGISTRY["gtsrb"], labels=("00000", "00001"), train_size=239, test_size=2)
    raw = io.BytesIO()
    Image.new("RGB", (43, 19), (1, 2, 3)).save(raw, format="PPM")
    paths = {
        f"GTSRB/Final_Training/Images/{label}/{track:05d}_{frame:05d}.ppm": raw.getvalue()
        for label in handler.labels
        for track in range(4)
        for frame in range(30)
        if (label, track, frame) != ("00001", 3, 29)
    }
    test = {f"GTSRB/Final_Test/Images/{i:05d}.ppm": raw.getvalue() for i in range(2)}
    gt = {"GT-final_test.csv": b"Filename;ClassId\n00001.ppm;0\n00000.ppm;1\n"}
    for part, files in [("Training_Images", paths), ("Test_Images", test), ("Test_GT", gt)]:
        if extracted:
            for name, data in files.items():
                (root / name).parent.mkdir(exist_ok=True, parents=True)
                (root / name).write_bytes(data)
        else:
            archive = root / f"GTSRB_Final_{part}.zip"
            with zipfile.ZipFile(archive, "w") as out:
                for name, data in files.items():
                    out.writestr(name, data)
            monkeypatch.setitem(datasets._GTSRB_HASHES, part, checksum(archive))
    return handler


@pytest.mark.parametrize("extracted", [True, False])
def test_gtsrb_official_layout_and_disjoint_tracks(tmp_path, monkeypatch, extracted):
    handler = gtsrb_fixture(tmp_path, monkeypatch, extracted)
    path = tmp_path / "gtsrb-png"
    config = recipe(handler, panel=60, val=90)
    handler.prepare(path, config)
    train, val, panel, test = check_partitions(handler, path, config)
    assert test == ("test/00000/00001.png", "test/00001/00000.png")
    with Image.open(path / test[0]) as image:
        assert image.mode == "RGB" and image.size == (32, 32)
        assert image.getpixel((0, 0)) == (1, 2, 3)
    tracks = [{k.rsplit("_", 1)[0] for k in keys} for keys in (train, val, panel)]
    assert sum(map(len, tracks)) == len(set.union(*tracks)) == 8
    assert "train/00001/00003" in tracks[0]
    assert Counter(k.split("/")[1] for k in panel) == dict.fromkeys(handler.labels, 30)
    assert len({k.split("/")[1] for k in val}) == 2


def test_gtsrb_reject_corrupt_archive_before_publish(tmp_path, monkeypatch):
    handler = gtsrb_fixture(tmp_path, monkeypatch, False)
    path = tmp_path / "gtsrb-png"
    (tmp_path / "GTSRB_Final_Test_GT.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        handler.prepare(path, recipe(handler, panel=60, val=90))
    assert not path.exists()
