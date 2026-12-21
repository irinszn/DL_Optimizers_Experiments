"""Dataset-specific imports and partitions, upstream of the shared PNG/noise cache."""

import csv
import logging
import random
import re
import urllib.error
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import datasets
from torchvision.datasets.utils import download_url

from src.components import Dataset as Recipe
from src.types import IDs
from src.utils import checksum

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def _split_indices(size: int, first_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Use the same permutation for ImageFolder subsets and checked PNG sample IDs."""
    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[:first_size], indices[first_size:]


def _balanced_panel(held: IDs, size: int, panel_seed: int) -> tuple[IDs, IDs]:
    """Preserve the original pilot's round-robin sampling from the held-out split."""
    if not 0 < size < len(held):
        raise ValueError("the held-out split must contain both panel and validation samples")
    buckets: dict[str, list[str]] = defaultdict(list)
    for key in held:
        buckets[key.split("/")[1]].append(key)
    rng = random.Random(panel_seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    labels = sorted(buckets)
    rng.shuffle(labels)
    panel: list[str] = []
    while len(panel) < size:
        for label in labels:
            if buckets[label]:
                panel.append(buckets[label].pop())
            if len(panel) == size:
                break
    excluded = set(panel)
    return tuple(k for k in held if k not in excluded), tuple(panel)


@dataclass(frozen=True)
class DatasetHandler:
    labels: tuple[str, ...]
    train_size: int
    test_size: int

    def check_recipe(self, recipe: Recipe) -> None:
        if recipe.input_channels != 3 or recipe.image_size != 32:
            raise ValueError("expected 32x32 RGB images")
        if self.labels and recipe.classes != len(self.labels):
            raise ValueError(f"expected {len(self.labels)} classes")
        if self.train_size and recipe.train_size + recipe.val_size + recipe.panel_size != self.train_size:
            raise ValueError(f"train_size + val_size + panel_size must equal {self.train_size}")
        if self.test_size and recipe.test_size != self.test_size:
            raise ValueError(f"expected test_size={self.test_size}")

    def validate(self, ids: IDs, labels: dict[str, int], recipe: Recipe | None = None) -> None:
        """Check class numbering and the official split-local index independent of the label."""
        if not self.labels:  # Existing synthetic ImageFolder tests provide their own label names.
            return
        if labels != {label: i for i, label in enumerate(self.labels)}:
            raise ValueError(f"unexpected class labels {list(labels)}")
        n_test = recipe.test_size if recipe else self.test_size
        for split, keys in (("train", ids[:-n_test]), ("test", ids[-n_test:])):
            if any(not key.startswith(f"{split}/") for key in keys):
                raise ValueError(f"unexpected sample in {split}")
            if {k.split("/")[1] for k in keys} != set(labels):
                raise ValueError("missing class in official partition")
            self._check_ids(keys)

    def _check_ids(self, keys: IDs) -> None:
        if {key.split("/")[2] for key in keys} != {f"{i:05d}.png" for i in range(len(keys))}:
            raise ValueError("missing or duplicate sample index in official partition")

    def _samples(self, root: Path, split: str) -> Iterator[tuple[str, int, Image.Image]]:
        raise ValueError("supply the synthetic PNG partitions locally")

    def prepare(self, raw: Path, recipe: Recipe | None = None) -> None:
        """Publish both partitions together. Existing user directories are never overwritten."""
        if raw.exists():
            return
        size = recipe.image_size if recipe else 32
        raw.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=raw.parent) as temp:
            stage = Path(temp)
            ids: list[str] = []
            for split, expected in (("train", self.train_size), ("test", self.test_size)):
                logger.info("Preparing %s/%s", raw, split)
                for label in self.labels:
                    (stage / split / label).mkdir(parents=True)
                offset = len(ids)
                for stem, target, image in self._samples(raw.parent, split):
                    if not 0 <= target < len(self.labels):
                        raise ValueError(f"{split}/{stem}: invalid target {target}")
                    if image.size != (size, size) or image.mode != "RGB":
                        raise ValueError(f"{split}/{stem}: unexpected size or image mode")
                    key = f"{split}/{self.labels[target]}/{stem}.png"
                    image.save(stage / key)
                    ids.append(key)
                if len(ids) - offset != expected:
                    raise ValueError(f"{split}: expected {expected} examples, got {len(ids) - offset}")
            self.validate(tuple(ids), {label: i for i, label in enumerate(self.labels)}, recipe)
            stage.rename(raw)

    def split(self, ids: IDs, recipe: Recipe, split_seed: int, panel_seed: int) -> tuple[IDs, IDs, IDs, IDs]:
        train, held = _split_indices(len(ids) - recipe.test_size, recipe.train_size, split_seed)
        val, panel = _balanced_panel(tuple(ids[i] for i in held), recipe.panel_size, panel_seed)
        return tuple(ids[i] for i in train), val, panel, ids[-recipe.test_size :]


@dataclass(frozen=True)
class TorchvisionHandler(DatasetHandler):
    source: type[datasets.CIFAR10] | type[datasets.SVHN]

    def _samples(self, root: Path, split: str) -> Iterator[tuple[str, int, Image.Image]]:
        if self.source is datasets.SVHN:
            url, filename, md5 = datasets.SVHN.split_list[split]
            if not (root / filename).exists():
                download_url(url.replace("http://", "https://"), root, filename, md5)
            data = datasets.SVHN(root, split=split, download=False)
        else:
            data = self.source(root, train=split == "train", download=True)
        for i in range(len(data)):
            image, label = data[i]
            yield f"{i:05d}", label, image

    def _check_ids(self, keys: IDs) -> None:
        super()._check_ids(keys)
        if self.source is not datasets.SVHN:
            counts = Counter(k.split("/")[1] for k in keys)
            if len(set(counts.values())) != 1:
                raise ValueError("unbalanced official CIFAR partition")

    def split(self, ids: IDs, recipe: Recipe, split_seed: int, panel_seed: int) -> tuple[IDs, IDs, IDs, IDs]:
        if self.source is datasets.CIFAR10:
            return super().split(ids, recipe, split_seed, panel_seed)
        pool = ids[: -recipe.test_size]
        train, held = train_test_split(
            pool, train_size=recipe.train_size, random_state=split_seed, stratify=[k.split("/")[1] for k in pool]
        )
        val, panel = _balanced_panel(tuple(held), recipe.panel_size, panel_seed)
        return tuple(train), val, panel, ids[-recipe.test_size :]


# torchvision's GTSRB downloads the older IJCNN training set. Use the official final release.
_GTSRB_BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
_GTSRB_HASHES = {
    "Training_Images": "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c",
    "Test_Images": "48ba6fab7e877eb64eaf8de99035b0aaecfbc279bee23e35deca4ac1d0a837fa",
    "Test_GT": "f94e5a7614d75845c74c04ddb26b8796b9e483f43541dd95dd5b726504e16d6d",
}


@contextmanager
def _gtsrb_source(root: Path, part: str, member: str) -> Iterator[Path | zipfile.Path]:
    """Read extracted files or stream a checked ZIP without making an extra PPM copy."""
    name = f"GTSRB_Final_{part}.zip"
    locations = (root, root / "gtsrb")
    for folder in locations:
        if (folder / member).exists():
            yield folder / member
            return
    archive = next((p / name for p in locations if (p / name).is_file()), root / name)
    if not archive.exists():
        download_url(_GTSRB_BASE + name, root)
    if checksum(archive) != _GTSRB_HASHES[part]:
        raise ValueError(f"{archive}: official GTSRB SHA-256 mismatch")
    with zipfile.ZipFile(archive) as source:
        yield zipfile.Path(source) / member


class GTSRBHandler(DatasetHandler):
    def check_recipe(self, recipe: Recipe) -> None:
        super().check_recipe(recipe)
        if recipe.panel_size != 30 * recipe.classes or recipe.val_size % 30 or recipe.val_size < recipe.panel_size:
            raise ValueError("GTSRB needs one full track per class in panel and whole tracks in validation")

    def _samples(self, root: Path, split: str) -> Iterator[tuple[str, int, Image.Image]]:
        part = "Training" if split == "train" else "Test"
        with _gtsrb_source(root, f"{part}_Images", f"GTSRB/Final_{part}/Images") as images:
            if split == "train":
                for label in self.labels:
                    for path in (images / label).iterdir():
                        if path.suffix == ".ppm":
                            with path.open("rb") as stream, Image.open(stream) as image:
                                yield path.stem, int(label), image.resize((32, 32), Image.Resampling.BILINEAR)
            else:
                with _gtsrb_source(root, "Test_GT", "GT-final_test.csv") as gt, gt.open("r") as annotations:
                    rows = csv.DictReader(annotations, delimiter=";")
                    if not {"Filename", "ClassId"}.issubset(rows.fieldnames or []):
                        raise ValueError("GTSRB test annotations require Filename and ClassId")
                    for row in rows:
                        name = row["Filename"]
                        if not re.fullmatch(r"[0-9]{5}\.ppm", name):
                            raise ValueError(f"unexpected GTSRB test filename {name}")
                        with (images / name).open("rb") as ppm, Image.open(ppm) as image:
                            yield name[:-4], int(row["ClassId"]), image.resize((32, 32), Image.Resampling.BILINEAR)

    def _check_ids(self, keys: IDs) -> None:
        if keys[0].startswith("test/"):
            super()._check_ids(keys)
        elif any(not re.fullmatch(r"train/[0-9]{5}/[0-9]{5}_[0-9]{5}\.png", k) for k in keys):
            raise ValueError("GTSRB train IDs require class/track_frame.png")

    def split(self, ids: IDs, recipe: Recipe, split_seed: int, panel_seed: int) -> tuple[IDs, IDs, IDs, IDs]:
        """Reserve entire tracks. The same track number can occur in multiple classes."""
        tracks: dict[str, list[str]] = defaultdict(list)
        for key in ids[: -recipe.test_size]:
            tracks[key.rsplit("_", 1)[0]].append(key)
        by_class: dict[str, list[str]] = defaultdict(list)
        for track, frames in tracks.items():
            if len(frames) == 30:
                by_class[track.split("/")[1]].append(track)

        # Require one validation and one panel track per class. Allocate the remaining
        # validation places to the classes furthest below their proportional quotas.
        n = recipe.val_size // 30
        counts = {label: len(by_class[label]) for label in self.labels}
        if min(counts.values()) < 3 or sum(counts.values()) < n + 2 * len(counts):
            raise ValueError("not enough complete GTSRB tracks for train, validation and panel")
        total = sum(counts.values())
        quota = dict.fromkeys(counts, 1)
        for _ in range(n - len(counts)):
            available = (k for k in counts if quota[k] < counts[k] - 2)
            label = max(available, key=lambda k: n * counts[k] - quota[k] * total)
            quota[label] += 1

        rng, panel_rng = random.Random(split_seed), random.Random(panel_seed)
        val: list[str] = []
        panel: list[str] = []
        for label, amount in quota.items():
            rng.shuffle(by_class[label])
            held = by_class[label][: amount + 1]
            panel.extend(tracks[held.pop(panel_rng.randrange(len(held)))])
            for track in held:
                val.extend(tracks[track])
        panel_rng.shuffle(panel)
        excluded = set(panel + val)
        train = tuple(k for k in ids[: -recipe.test_size] if k not in excluded)
        return train, tuple(val), tuple(panel), ids[-recipe.test_size :]


DATASET_REGISTRY: dict[str, DatasetHandler] = {
    "cifar10": TorchvisionHandler(tuple(CIFAR10_CLASSES), 50000, 10000, datasets.CIFAR10),
    "cifar100": TorchvisionHandler(tuple(f"{i:02d}" for i in range(100)), 50000, 10000, datasets.CIFAR100),
    "svhn": TorchvisionHandler(tuple(str(i) for i in range(10)), 73257, 26032, datasets.SVHN),
    "gtsrb": GTSRBHandler(tuple(f"{i:05d}" for i in range(43)), 39209, 12630),
    "synthetic": DatasetHandler((), 0, 0),
}


def prepare_cifar10(target_path: str) -> None:
    """Keep the original coursework entry point and ImageFolder layout."""
    try:
        DATASET_REGISTRY["cifar10"].prepare(Path(target_path))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download CIFAR-10: {exc}") from exc
