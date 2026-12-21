"""Checked PNG inputs. The official partition is part of every sample ID."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.special import ndtr
from torchvision import transforms

from src.components import Dataset as Recipe
from src.config import Clean, EarlySelectionConfig, Gaussian, SaltPepper
from src.data import noises
from src.types import DataManifest, IDs
from src.utils import canonical, checksum, digest

Scenario = Clean | Gaussian | SaltPepper


def seed_for(*values: Any) -> int:
    return int(digest(values)[:8], 16)


def index(root: Path, recipe: Recipe) -> tuple[IDs, dict[str, int]]:
    ids = []
    labels: dict[str, int] = {}
    for split, size in [("train", recipe.train_size + recipe.val_size + recipe.panel_size), ("test", recipe.test_size)]:
        path = root / split
        if not path.is_dir():
            raise ValueError(f"{path}: missing PNG partition, supply the cache or use check-data --prepare-missing")
        classes = sorted(p.name for p in path.iterdir() if p.is_dir())
        if len(classes) != recipe.classes or (labels and classes != list(labels)):
            raise ValueError(f"{path}: unexpected classes {classes}")
        labels = {name: i for i, name in enumerate(classes)}
        samples = sorted(p.relative_to(root).as_posix() for p in path.glob("*/*.png"))
        if len(samples) != size:
            raise ValueError(f"{path}: expected {size} PNGs, got {len(samples)}")
        ids.extend(samples)
    return tuple(ids), labels


def _read(path: Path, size: int) -> tuple[Image.Image, str]:
    data = path.read_bytes()
    try:
        image = Image.open(io.BytesIO(data))
        if image.format != "PNG" or image.mode != "RGB" or image.size != (size, size):
            raise ValueError(f"{path}: expected {size}x{size} RGB PNG")
        image.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except OSError as e:
        raise ValueError(f"{path}: invalid PNG") from e
    return image, hashlib.sha256(data).hexdigest()


def _generate(src: Path, dest: Path, ids: IDs, transform: transforms.Compose, seeds: dict[str, int]) -> None:
    with torch.random.fork_rng(devices=[]):
        split = ""
        for key in ids:
            partition = key.split("/")[0]
            if partition != split:
                split = partition
                torch.random.default_generator.manual_seed(seeds[split])
            target = dest / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src / key) as image:
                transform(image).save(target)


def _check_gaussian(path: Path, std: float, counts: np.ndarray, rmse: float) -> None:
    """Test aggregate squared error, conditional on the actual clean RGB intensities.

    The probability of output < j is Phi((j-i)/(255*std)) for clean byte i and
    j=1..255. The outer bins absorb clipping and interior bins include truncation.
    Six standard errors allow sampling variation under independent Gaussian draws.
    This cannot identify a realization or distinguish laws with similar second moments.
    """
    levels = np.arange(256, dtype=float)
    offsets = levels[None, :] - levels[:, None]
    cdf = ndtr(offsets[:, 1:] / (255 * std))
    probabilities = np.diff(cdf, axis=1, prepend=0.0, append=1.0)
    squared = (offsets / 255) ** 2
    means = (probabilities * squared).sum(axis=1)
    variances = (probabilities * (squared - means[:, None]) ** 2).sum(axis=1)
    n = counts.sum()
    expected = counts @ means / n
    tolerance = 6 * np.sqrt(counts @ variances) / n
    if abs(rmse**2 - expected) > tolerance:
        raise ValueError(f"{path}: inconsistent Gaussian std={std}, RMSE={rmse}, expected about {np.sqrt(expected)}")


def _trusted_hashes(cfg: EarlySelectionConfig, dataset: str, split_id: str, transform_id: str) -> dict[str, str]:
    """Read an explicit transfer reference, either a full manifest or a flat summary."""
    reference = cfg.machine.trusted_manifest
    if reference is None:
        return {}
    payload = json.loads(Path(reference).read_text(encoding="utf-8"))
    manifest = payload.get("manifest", payload) if isinstance(payload, dict) else None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("scenario_hashes"), dict):
        raise ValueError(f"{reference}: expected trusted scenario_hashes")
    for key, actual in (("dataset", dataset), ("split_id", split_id), ("transform_id", transform_id)):
        if key in manifest and manifest[key] != actual:
            raise ValueError(f"{reference}: trusted {key} mismatch")
    hashes = manifest["scenario_hashes"]
    for name in cfg.experiment.scenarios:
        if not isinstance(hashes.get(name), str):
            raise ValueError(f"{reference}: {name} missing from trusted scenario_hashes")
    return hashes


def _inspect(
    root: Path, ids: IDs, size: int, scenario: Scenario, clean: Path | None
) -> tuple[list[str], dict[str, float]]:
    hashes = []
    errors: dict[str, list[float]] = defaultdict(list)
    histograms: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    for key in ids:
        path = root / key
        image, sha = _read(path, size)
        hashes.append(sha)
        if clean is None:
            continue
        split = key.split("/")[0]
        with Image.open(clean / key) as baseline:
            pixels = np.asarray(image)
            source = np.asarray(baseline)
            delta = pixels.astype(np.float32) - source
        if isinstance(scenario, Gaussian):
            histograms[split] += np.bincount(source.ravel(), minlength=256)
        if isinstance(scenario, Clean) and delta.any():
            raise ValueError(f"{path}: clean image differs from raw data")
        if isinstance(scenario, SaltPepper):
            changed = pixels[(delta != 0).any(axis=-1)]
            n = int(scenario.amount * size * size)
            white = int((changed == 255).all(axis=1).sum())
            black = int((changed == 0).all(axis=1).sum())
            if (
                white + black != len(changed)
                or white > n // 2
                or black > n - n // 2
                or (pixels == 255).all(axis=-1).sum() < n // 2
                or (pixels == 0).all(axis=-1).sum() < n - n // 2
            ):
                raise ValueError(f"{path}: invalid salt and pepper field")
        errors[split].append(float(np.mean(delta**2)))
    rmse = {s: float(np.sqrt(np.mean(values)) / 255) for s, values in errors.items()}
    for split, error in rmse.items():
        if isinstance(scenario, Gaussian):
            _check_gaussian(root / split, scenario.std, histograms[split], error)
        if isinstance(scenario, SaltPepper) and int(scenario.amount * size * size) >= 2 and not error:
            raise ValueError(f"{root/split}: unchanged salt and pepper field")
    return hashes, rmse


def prepare(
    cfg: EarlySelectionConfig,
    output: Path,
    prepare_missing: bool,
    ids: IDs,
    labels: dict[str, int],
    partitions: tuple[IDs, IDs, IDs, IDs],
    paths: dict[str, Path],
    transforms_by_scenario: dict[str, transforms.Compose],
) -> tuple[DataManifest, str, dict[str, Path], dict[tuple[str, int], Path], dict[str, str], dict[str, str]]:
    """Validate all scenarios and atomically publish a content-addressed PNG index."""
    exp = cfg.experiment
    (dataset,) = exp.matrix.datasets
    recipe = cfg.components.datasets[dataset]
    size = recipe.image_size
    raw = Path(cfg.machine.raw_root)
    train, val, panel, test = partitions
    split_id = digest((train, val, panel, labels))
    partition = {k: p for p, keys in zip(("train", "validation", "panel", "test"), partitions) for k in keys}
    transform_id = digest((recipe.normalization.model_dump(), size, "PNG-RGB-v1"))
    trusted = _trusted_hashes(cfg, dataset, split_id, transform_id)
    noise_version = checksum(Path(noises.__file__))
    raw_checks = _inspect(raw, ids, size, Clean(kind="clean"), None)[0] if raw.is_dir() else None
    raw_hash = digest(raw_checks) if raw_checks else None
    # Keep shared derivatives out of the user's imported scenario folders.
    shared = Path(cfg.machine.source_root) / ".generated" / dataset
    roots: dict[str, Path] = {}
    clean_panel: list[str] = []
    origins: dict[str, dict[str, Any]] = {}
    train_hashes = {}
    test_hashes = {}
    hashes: dict[str, str] = {}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        with pq.ParquetWriter(
            stage / "index.parquet",
            pa.schema(
                [
                    ("sample_id", pa.string()),
                    ("split", pa.string()),
                    ("partition", pa.string()),
                    ("label", pa.int64()),
                    ("scenario", pa.string()),
                    ("relative_path", pa.string()),
                    ("checksum", pa.string()),
                ]
            ),
        ) as writer:
            for q in ["no_noise", *(k for k in exp.scenarios if k != "no_noise")]:
                scenario = exp.scenarios[q]
                seeds = {s: seed_for(exp.seeds.corruption_if_generated, s, q) for s in ("train", "test")}
                source_hash = raw_hash or hashes.get("no_noise")
                key = digest((source_hash, q, seeds, scenario.model_dump(), noise_version))
                legacy = output / "generated" / key
                generation = legacy if dataset == "synthetic" or legacy.exists() else shared / key
                # A repair publishes another immutable generation, retaining the old cache.
                versions = sorted(generation.glob("v[0-9]*")) if generation.exists() else []
                # With a reference, a local generation must not mask a supplied transfer.
                use_generation = bool(versions) and not (trusted and paths[q].exists())
                path = versions[-1] if use_generation else paths[q]
                clean = roots.get("no_noise", raw if raw.is_dir() else None)
                errors: dict[str, float]
                if isinstance(scenario, Clean) and raw_checks and not path.exists():
                    path = raw
                try:
                    other, _ = index(path, recipe)
                    if other != ids:
                        raise ValueError(f"{path}: mismatched sample {min(set(other)^set(ids))}")
                    if path == raw and raw_checks:
                        checks, errors = raw_checks, {}
                    else:
                        checks, errors = _inspect(path, ids, size, scenario, clean)
                    if use_generation and digest(checks) != (path / "sha256").read_text():
                        raise ValueError(f"{path}: generated cache checksum mismatch")
                except (ValueError, OSError) as exc:
                    if trusted:
                        raise ValueError(f"{q}: invalid trusted transfer: {exc}") from exc
                    if not prepare_missing or clean is None:
                        raise
                    if isinstance(scenario, Clean) and raw_checks:
                        path, checks, errors = raw, raw_checks, {}
                    else:
                        generation.mkdir(parents=True, exist_ok=True)
                        with TemporaryDirectory(dir=generation) as staging:
                            staged = Path(staging) / "generated"
                            _generate(clean, staged, ids, transforms_by_scenario[q], seeds)
                            if index(staged, recipe)[0] != ids:
                                raise ValueError(f"incomplete generation: {staged}")
                            checks, errors = _inspect(staged, ids, size, scenario, clean)
                            (staged / "sha256").write_text(digest(checks))
                            number = int(versions[-1].name[1:]) + 1 if versions else 1
                            path = generation / f"v{number:08d}"
                            try:
                                staged.rename(path)
                            except OSError:
                                # Another series may have just published the identical derivative.
                                if not path.is_dir() or (path / "sha256").read_text() != digest(checks):
                                    raise
                roots[q] = path
                origins[q] = dict(
                    origin="raw" if path == raw else "generated" if path != paths[q] else "imported",
                    seeds=seeds if path not in (paths[q], raw) else None,
                    generation=path.name if path not in (paths[q], raw) else None,
                    rmse=errors,
                    root=str(path),
                    scenario=scenario.model_dump(),
                )
                scenario_hash = digest(checks)
                if trusted and scenario_hash != trusted[q]:
                    raise ValueError(f"{q}: checksum mismatch against {cfg.machine.trusted_manifest}")
                if isinstance(scenario, Gaussian):
                    for other_name, other_hash in hashes.items():
                        if scenario_hash == other_hash:
                            raise ValueError(f"{q}: duplicate image checksums for {other_name}")
                hashes[q] = scenario_hash
                indexed = dict(zip(ids, checks))
                if q == "no_noise":
                    clean_panel = [indexed[k] for k in panel]
                train_hashes[q] = digest((q, split_id, transform_id, [indexed[k] for k in train + val]))
                test_hashes[q] = digest((q, transform_id, labels, test, checks[-len(test) :]))
                writer.write_table(
                    pa.table(
                        {
                            "sample_id": ids,
                            "split": [k.split("/")[0] for k in ids],
                            "partition": [partition[k] for k in ids],
                            "label": [labels[k.split("/")[1]] for k in ids],
                            "scenario": [q] * len(ids),
                            "relative_path": ids,
                            "checksum": checks,
                        }
                    )
                )
        # A panel field depends on clean panel pixels only. Changing test data must
        # neither change a training identity nor force resampling of panel replicas.
        fields = {}
        field_info = {}
        for q, scenario in sorted(exp.scenarios.items()):
            if q == "no_noise":
                continue
            for replica in range(1, exp.diagnostics.panel.noise_replicas + 1):
                relative = Path("panel") / q / str(replica)
                seed = seed_for(exp.seeds.panel, q, replica)
                field_key = digest((dataset, panel, clean_panel, scenario.model_dump(), seed, noise_version))
                field = output / "panels" / field_key
                if not field.exists():
                    field.parent.mkdir(parents=True, exist_ok=True)
                    staged = stage / "field"
                    _generate(roots["no_noise"], staged, panel, transforms_by_scenario[q], {"train": seed})
                    checks, _ = _inspect(staged, panel, size, scenario, roots["no_noise"])
                    (staged / "sha256").write_text(digest(checks))
                    staged.rename(field)
                else:
                    checks = [checksum(field / k) for k in panel]
                    if digest(checks) != (field / "sha256").read_text():
                        raise ValueError(f"{field}: panel checksum mismatch")
                field_info[str(relative)] = {"seed": seed, "checksums": checks}
                fields[q, replica] = field
        panel_id = digest(
            (panel, clean_panel, exp.diagnostics.panel.batch_size, field_info, noise_version, transform_id)
        )
        data_id = digest(
            (
                dataset,
                hashes,
                split_id,
                transform_id,
                panel_id,
                {k: (v["origin"], v["generation"], v["seeds"]) for k, v in origins.items()},
            )
        )
        manifest = DataManifest(dataset, data_id, split_id, transform_id, train, val, panel, test, hashes, labels)
        destination = output / data_id
        metadata = {
            "manifest": manifest,
            "train_data_ids": train_hashes,
            "test_set_ids": test_hashes,
            "origins": origins,
            "noise_version": noise_version,
            "raw_hash": raw_hash,
            "panel_id": panel_id,
            "fields": field_info,
            "field_roots": {f"panel/{q}/{r}": str(folder) for (q, r), folder in fields.items()},
            "panel_batch_size": exp.diagnostics.panel.batch_size,
            "index_sha256": checksum(stage / "index.parquet"),
        }
        (stage / "manifest.json").write_text(canonical(metadata))
        if not destination.exists():
            stage.rename(destination)
        else:
            saved = json.loads((destination / "manifest.json").read_text())
            if canonical(saved["manifest"]) != canonical(manifest) or saved["fields"] != field_info:
                raise ValueError(f"{destination}: data manifest mismatch")
            if checksum(destination / "index.parquet") != saved["index_sha256"]:
                raise ValueError(f"{destination}: index checksum mismatch")
    return manifest, panel_id, roots, fields, train_hashes, test_hashes
