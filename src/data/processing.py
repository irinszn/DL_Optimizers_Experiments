import logging
import os
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from filelock import FileLock
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from tqdm import tqdm

from src.config import EarlySelectionConfig, Gaussian, SaltPepper, load_config
from src.data import cache
from src.data.cache import seed_for
from src.data.datasets import DATASET_REGISTRY, _split_indices
from src.data.datasets import prepare_cifar10 as prepare_cifar10
from src.registry import NOISE_REGISTRY
from src.types import Batch, Copies, DataManifest, IDs, NoiseRegistry, NoiseTransform

logger = logging.getLogger(__name__)


def _has_split_subdirs(path: str) -> bool:
    """Checks if the dataset directory has train/ and test/ subdirectories."""
    return os.path.isdir(os.path.join(path, "train")) and os.path.isdir(os.path.join(path, "test"))


def _png_transform(image_size: int, noise_transforms: list[NoiseTransform]) -> transforms.Compose:
    """Apply noise in [0, 1] before quantizing the result to RGB PNG."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            *noise_transforms,
            transforms.ToPILImage(),
        ]
    )


def _process_imagefolder(
    source_path: str,
    target_path: str,
    transform_pipeline: transforms.Compose,
    desc: str,
) -> None:
    """Applies a transform pipeline to every image in an ImageFolder and saves results as PNG."""
    clean_data = torchvision.datasets.ImageFolder(root=source_path)
    os.makedirs(target_path, exist_ok=True)

    for img_path, label_idx in tqdm(clean_data.imgs, desc=desc):
        try:
            img = Image.open(img_path).convert("RGB")
            processed_img = transform_pipeline(img)

            class_name = clean_data.classes[label_idx]
            class_path = os.path.join(target_path, class_name)
            os.makedirs(class_path, exist_ok=True)

            img_name = os.path.splitext(os.path.basename(img_path))[0] + ".png"
            processed_img.save(os.path.join(class_path, img_name))

        except Exception as e:
            logger.warning("Failed to process file %s: %s", img_path, e)


def generate_noisy_datasets(
    source_path: str,
    target_root_path: str,
    noise_scenarios: dict,
    noise_registry: NoiseRegistry,
    folder_template: str,
    image_size: int = 128,
) -> None:
    """
    Generates noisy datasets from a clean image folder and saves them to disk.
    Skips scenarios that already exist. Platform-agnostic: local, server, or Colab.

    If source_path contains train/ and test/ subdirectories (e.g. CIFAR-10),
    each split is processed separately and the structure is preserved in the output.

    Args:
        source_path: Path to the clean dataset (ImageFolder format, or with train/test subdirs).
        target_root_path: Root directory where noisy datasets will be saved.
        noise_scenarios: Scenario configs, e.g. {'gaussian_0.05': [{'name': 'GaussianNoiseAdder', 'params': {...}}]}.
        noise_registry: Dict mapping noise class names to their classes.
        folder_template: Format string for subfolder names, e.g. 'Animals10_{scenario_name}'.
        image_size: Target size for resizing images (square).
    """
    has_splits = _has_split_subdirs(source_path)
    logger.info("Loading clean dataset from: %s (split subdirs: %s)", source_path, has_splits)

    os.makedirs(target_root_path, exist_ok=True)
    logger.info("Generating datasets in: %s", target_root_path)

    for scenario_name, noise_config in noise_scenarios.items():
        scenario_folder_name = folder_template.format(scenario_name=scenario_name)
        target_path = os.path.join(target_root_path, scenario_folder_name)

        if os.path.exists(target_path):
            logger.info("Dataset for '%s' already exists. Skipping.", scenario_name)
            continue

        logger.info("Generating dataset '%s' in '%s'...", scenario_name, target_path)

        noise_transforms = [noise_registry[n.name](**n.params) for n in noise_config]
        transform_pipeline = _png_transform(image_size, noise_transforms)

        if has_splits:
            for split in ("train", "test"):
                _process_imagefolder(
                    source_path=os.path.join(source_path, split),
                    target_path=os.path.join(target_path, split),
                    transform_pipeline=transform_pipeline,
                    desc=f"  {scenario_name}/{split}",
                )
        else:
            _process_imagefolder(
                source_path=source_path,
                target_path=target_path,
                transform_pipeline=transform_pipeline,
                desc=f"  Scenario {scenario_name}",
            )

        logger.info("Done: %s", target_path)

    logger.info("Dataset generation completed.")


def generate_datasets_on_drive(config_path: str, noise_registry: NoiseRegistry) -> None:
    """
    Colab + Google Drive wrapper around generate_noisy_datasets.
    Generates each scenario locally in /content/tmp_* first (fast SSD),
    then copies to Drive and waits for Drive to sync before proceeding.

    If source has train/test subdirectories, each split is processed separately.

    Args:
        config_path: Path to the YAML configuration file.
        noise_registry: Dict mapping noise class names to their classes.
    """
    config = load_config(config_path)

    source_path = config.data.clean_data_path
    root_path = config.data.preprocessed_root_path
    folder_template = config.data.scenario_folder_template
    noise_scenarios = config.grid_search.noise_scenarios
    image_size = config.data.image_size
    has_splits = _has_split_subdirs(source_path)

    logger.info("Loading clean dataset from: %s (split subdirs: %s)", source_path, has_splits)

    os.makedirs(root_path, exist_ok=True)
    logger.info("Check and generate datasets in Drive path: %s", root_path)

    for scenario_name, noise_config in noise_scenarios.items():
        scenario_folder_name = folder_template.format(scenario_name=scenario_name)
        target_path = os.path.join(root_path, scenario_folder_name)

        if os.path.exists(target_path):
            logger.info("Dataset for '%s' already exists on Drive. Skipping.", scenario_name)
            continue

        local_temp = f"/content/tmp_{scenario_folder_name}"
        if os.path.exists(local_temp):
            shutil.rmtree(local_temp)
        os.makedirs(local_temp, exist_ok=True)

        logger.info("Generating dataset '%s' locally in '%s'...", scenario_name, local_temp)

        noise_transforms = [noise_registry[n.name](**n.params) for n in noise_config]
        transform_pipeline = _png_transform(image_size, noise_transforms)

        if has_splits:
            for split in ("train", "test"):
                _process_imagefolder(
                    source_path=os.path.join(source_path, split),
                    target_path=os.path.join(local_temp, split),
                    transform_pipeline=transform_pipeline,
                    desc=f"  {scenario_name}/{split}",
                )
        else:
            _process_imagefolder(
                source_path=source_path,
                target_path=local_temp,
                transform_pipeline=transform_pipeline,
                desc=f"  Scenario {scenario_name}",
            )

        logger.info("Uploading scenario '%s' to Google Drive...", scenario_name)
        shutil.copytree(local_temp, target_path)
        logger.info("Uploaded: %s", target_path)

        sync_seconds = 900
        logger.info("Waiting %d minutes for Google Drive to sync...", sync_seconds // 60)
        for _ in tqdm(range(sync_seconds), desc="Google Drive syncing"):
            time.sleep(1)

        logger.info("Synchronization completed. Proceeding to next scenario.")
        shutil.rmtree(local_temp)

    logger.info("Dataset verification and generation completed.")


def _worker_init_fn(worker_id: int) -> None:
    """Initializes each DataLoader worker with a unique deterministic seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _normalize(mean: list[float], std: list[float]) -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])


def _make_loader(
    data: Dataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    *,
    seed: int | None = None,
    shuffle: bool = False,
) -> DataLoader:
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        worker_init_fn=_worker_init_fn,
    )


def get_dataloaders(
    preprocessed_root_path: str,
    scenario_folder_template: str,
    scenario_name: str,
    random_state: int,
    batch_size: int,
    num_workers: int = 2,
    pin_memory: bool = False,
    subset_size: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Loads a preprocessed dataset from disk, splits into train/val/test, returns DataLoaders.
    The split is reproducible via random_state — all optimizers see identical data partitions.

    If the scenario folder contains train/ and test/ subdirectories (e.g. CIFAR-10),
    the official test set is used as-is and only the train set is split into train+val (90/10).
    Otherwise (e.g. Animals-10), the full dataset is split 80/20 into train_val/test,
    then train_val is split 85/15 into train/val.

    Args:
        preprocessed_root_path: Root directory with all preprocessed datasets.
        scenario_folder_template: Format string for the subfolder name, e.g. 'Animals10_{scenario_name}'.
        scenario_name: Scenario to load, e.g. 'gaussian_0.03'.
        random_state: Seed for reproducible train/val/test splits.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes for data loading.
        pin_memory: If true, tensors are pinned to GPU memory for faster transfer.
        subset_size: If set, use a random subset of this size instead of the full dataset.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).

    Raises:
        FileNotFoundError: If the scenario directory does not exist.
    """
    scenario_folder_name = scenario_folder_template.format(scenario_name=scenario_name)
    data_path = os.path.join(preprocessed_root_path, scenario_folder_name)

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Directory for scenario '{scenario_name}' not found at the expected path: {data_path}\n"
            f"Please ensure you have run the preprocessing script to generate this dataset."
        )

    logger.info("Loading data from: %s", data_path)

    transform = _normalize([0.5] * 3, [0.5] * 3)

    if _has_split_subdirs(data_path):
        train_data, val_data, test_data = _load_presplit_dataset(data_path, transform, random_state, subset_size)
    else:
        train_data, val_data, test_data = _load_and_split_dataset(data_path, transform, random_state, subset_size)

    return (
        _make_loader(train_data, batch_size, num_workers, pin_memory, seed=random_state, shuffle=True),
        _make_loader(val_data, batch_size, num_workers, pin_memory),
        _make_loader(test_data, batch_size, num_workers, pin_memory),
    )


def _load_presplit_dataset(
    data_path: str,
    transform: transforms.Compose,
    random_state: int,
    subset_size: int | None,
) -> tuple:
    """Loads a dataset with official train/test split. Splits train into train+val (90/10)."""
    train_full = torchvision.datasets.ImageFolder(root=os.path.join(data_path, "train"), transform=transform)
    test_data = torchvision.datasets.ImageFolder(root=os.path.join(data_path, "test"), transform=transform)

    if subset_size:
        total = len(train_full) + len(test_data)
        logger.info("DEBUG MODE: Running on a slice of %d / %d samples", subset_size, total)
        train_subset_size = int(subset_size * len(train_full) / total)
        test_subset_size = subset_size - train_subset_size
        rng = np.random.default_rng(random_state)
        train_full = Subset(train_full, rng.choice(len(train_full), size=train_subset_size, replace=False).tolist())
        test_data = Subset(test_data, rng.choice(len(test_data), size=test_subset_size, replace=False).tolist())

    train_size = int(0.9 * len(train_full))
    train_ids, val_ids = _split_indices(len(train_full), train_size, random_state)
    train_data, val_data = Subset(train_full, train_ids), Subset(train_full, val_ids)

    logger.info("Pre-split dataset: train=%d, val=%d, test=%d", len(train_data), len(val_data), len(test_data))
    return train_data, val_data, test_data


def _load_and_split_dataset(
    data_path: str,
    transform: transforms.Compose,
    random_state: int,
    subset_size: int | None,
) -> tuple:
    """Loads a flat ImageFolder dataset and splits into train/val/test (80/20, then 85/15)."""
    full_dataset = torchvision.datasets.ImageFolder(root=data_path, transform=transform)

    if subset_size:
        logger.info("DEBUG MODE: Running on a slice of %d / %d samples", subset_size, len(full_dataset))
        subset_size = min(subset_size, len(full_dataset))
        rng = np.random.default_rng(random_state)
        indices = rng.choice(len(full_dataset), size=subset_size, replace=False).tolist()
        full_dataset = Subset(full_dataset, indices)

    train_val_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_val_size
    train_val_data, test_data = random_split(
        full_dataset, [train_val_size, test_size], generator=torch.Generator().manual_seed(random_state)
    )

    train_size = int(0.85 * len(train_val_data))
    val_size = len(train_val_data) - train_size
    train_data, val_data = random_split(
        train_val_data, [train_size, val_size], generator=torch.Generator().manual_seed(random_state)
    )

    logger.info("Random-split dataset: train=%d, val=%d, test=%d", len(train_data), len(val_data), len(test_data))
    return train_data, val_data, test_data


@dataclass
class _Images(Dataset[Batch]):
    root: Path
    ids: IDs
    labels: dict[str, int]
    transform: transforms.Compose

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> Batch:
        key = self.ids[index]
        with Image.open(self.root / key) as image:
            return self.transform(image), torch.tensor(self.labels[key.split("/")[1]])


@dataclass
class ScenarioData:
    """Create independent loaders for selected partitions, epochs and noise scenarios."""

    manifest: DataManifest
    panel_id: str
    cfg: EarlySelectionConfig
    roots: dict[str, Path]
    fields: dict[tuple[str, int], Path]
    train_hashes: dict[str, str]
    test_hashes: dict[str, str]
    transform: transforms.Compose

    def train_data_id(self, scenario: str) -> str:
        return self.train_hashes[scenario]

    def test_set_id(self, scenario: str) -> str:
        return self.test_hashes[scenario]

    def _loader(self, scenario: str, ids: IDs, seed: int) -> DataLoader:
        return _make_loader(
            _Images(self.roots[scenario], ids, self.manifest.class_to_idx, self.transform),
            batch_size=self.cfg.experiment.training.batch_size,
            num_workers=self.cfg.machine.workers,
            pin_memory=self.cfg.machine.pin_memory,
            seed=seed,
        )

    def _order(self, seed: int, epoch: int) -> IDs:
        ids = self.manifest.train_ids
        permutation = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed_for(seed, epoch))).tolist()
        return tuple(ids[i] for i in permutation)

    def first_batches(self, scenario: str, seed: int, epoch: int) -> tuple[IDs, ...]:
        order = self._order(seed, epoch)
        size = self.cfg.experiment.training.batch_size
        return tuple(order[i : i + size] for i in range(0, min(2 * size, len(order)), size))

    def train(self, scenario: str, seed: int, epoch: int) -> DataLoader:
        return self._loader(scenario, self._order(seed, epoch), seed_for("train", seed, epoch))

    def validation(self, scenario: str) -> DataLoader:
        return self._loader(scenario, self.manifest.val_ids, seed_for("validation"))

    def test(self, scenario: str) -> DataLoader:
        return self._loader(scenario, self.manifest.test_ids, seed_for("test"))

    def _panel_batch(self, root: Path, ids: IDs) -> Batch:
        images = _Images(root, ids, self.manifest.class_to_idx, self.transform)
        x, y = zip(*(images[i] for i in range(len(images))))
        return torch.stack(x), torch.stack(y)

    def _copies(self, ids: IDs) -> Copies:
        for (scenario, replica), path in self.fields.items():
            yield scenario, replica, self._panel_batch(path, ids)[0]

    def panel(self) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, Copies]]:
        size = self.cfg.experiment.diagnostics.panel.batch_size
        ids = self.manifest.panel_ids
        for i in range(0, len(ids), size):
            batch = ids[i : i + size]
            yield i // size + 1, *self._panel_batch(self.roots["no_noise"], batch), self._copies(batch)


def prepare_data(cfg: EarlySelectionConfig, output: Path, prepare_missing: bool = False) -> ScenarioData:
    """Verify all image variants, publish their manifest and bind lazy loaders."""
    exp = cfg.experiment
    (dataset,) = exp.matrix.datasets
    recipe = cfg.components.datasets[dataset]
    size = recipe.image_size
    raw = Path(cfg.machine.raw_root)
    cached = Path(cfg.machine.source_root)
    paths = {q: cached / recipe.directory_template.format(scenario_name=q) for q in exp.scenarios}
    handler = DATASET_REGISTRY[dataset]
    handler.check_recipe(recipe)
    if prepare_missing and not raw.exists() and not paths["no_noise"].exists() and not cfg.machine.trusted_manifest:
        raw.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(raw.with_suffix(".prepare.lock")):
            handler.prepare(raw, recipe)
    reference = raw if raw.is_dir() else paths["no_noise"]
    ids, labels = cache.index(reference, recipe)
    handler.validate(ids, labels, recipe)
    train, val, panel, test = handler.split(ids, recipe, exp.seeds.split, exp.seeds.panel)
    if (
        tuple(map(len, (train, val, panel, test)))
        != (recipe.train_size, recipe.val_size, recipe.panel_size, recipe.test_size)
        or test != ids[-recipe.test_size :]
        or set(train + val + panel) != set(ids[: -recipe.test_size])
    ):
        raise ValueError(f"{dataset}: overlapping or incomplete partitions")
    transforms_by_scenario = {}
    for name, scenario in exp.scenarios.items():
        noise: list[NoiseTransform] = []
        if isinstance(scenario, Gaussian):
            noise.append(NOISE_REGISTRY["GaussianNoiseAdder"](std=scenario.std))
        elif isinstance(scenario, SaltPepper):
            noise.append(NOISE_REGISTRY["SaltAndPepperNoiseAdder"](amount=scenario.amount))
        transforms_by_scenario[name] = _png_transform(size, noise)
    manifest, panel_id, roots, fields, train_hashes, test_hashes = cache.prepare(
        cfg, output, prepare_missing, ids, labels, (train, val, panel, test), paths, transforms_by_scenario
    )
    norm = recipe.normalization
    return ScenarioData(
        manifest, panel_id, cfg, roots, fields, train_hashes, test_hashes, _normalize(norm.mean, norm.std)
    )


DataSources = ScenarioData | dict[str, ScenarioData]


def data_for(sources: DataSources, dataset: str) -> ScenarioData:
    """Route each fit and its test checkpoints to the same checked partitions."""
    data = sources[dataset] if isinstance(sources, dict) else sources
    if getattr(data.manifest, "dataset", dataset) != dataset:
        raise ValueError(f"Incorrect data supplied for {dataset}")
    return data
