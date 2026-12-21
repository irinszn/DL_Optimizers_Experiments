"""
Integration tests — verify the project runs end-to-end on synthetic data.

These tests create a tiny ImageFolder dataset on disk, run noise generation,
training, and the full ExperimentRunner pipeline to make sure everything
connects without errors. MLflow uses a file-based tracking URI in tmp_path
so nothing leaks into a real experiment store.
"""

import os
import shutil

import mlflow
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from PIL import Image
from torch_optimizer import Lamb

from src.config import load_config
from src.data.noises import GaussianNoiseAdder, SaltAndPepperNoiseAdder
from src.data.processing import generate_noisy_datasets, get_dataloaders
from src.experiment.runner import ExperimentRunner
from src.models.simple_cnn import SimpleCNN
from src.training.evaluate import evaluate_model
from src.training.single_run import train_single_run

NUM_CLASSES = 3
IMAGES_PER_CLASS = 12
IMAGE_SIZE = 32

MODEL_REGISTRY = {"SimpleCNN": SimpleCNN}
NOISE_REGISTRY = {
    "GaussianNoiseAdder": GaussianNoiseAdder,
    "SaltAndPepperNoiseAdder": SaltAndPepperNoiseAdder,
}
OPTIMIZER_REGISTRY = {
    "SGD": optim.SGD,
    "Adam": optim.Adam,
    "LAMB": Lamb,
}


def _create_synthetic_image_folder(root: str, class_names: list[str], images_per_class: int) -> None:
    """Creates a minimal ImageFolder structure with random JPEG images."""
    for cls in class_names:
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(images_per_class):
            arr = np.random.randint(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(os.path.join(cls_dir, f"img_{i:03d}.jpg"))


@pytest.fixture()
def synthetic_dataset(tmp_path):
    """Creates a tiny clean dataset and returns its path."""
    clean_path = tmp_path / "clean_data"
    class_names = [f"class_{i}" for i in range(NUM_CLASSES)]
    _create_synthetic_image_folder(str(clean_path), class_names, IMAGES_PER_CLASS)
    return str(clean_path)


@pytest.fixture()
def preprocessed_root(tmp_path):
    """Returns the path for preprocessed (noisy) datasets."""
    return str(tmp_path / "preprocessed")


@pytest.fixture()
def integration_config_path(tmp_path, synthetic_dataset, preprocessed_root):
    """Creates a minimal YAML config suitable for integration tests."""
    config = {
        "mlflow": {"experiment_name": "integration_test_{model_name}_{dataset_name}"},
        "data": {
            "dataset_name": "SyntheticTest",
            "clean_data_path": synthetic_dataset,
            "preprocessed_root_path": preprocessed_root,
            "scenario_folder_template": "Synthetic_{scenario_name}",
            "num_classes": NUM_CLASSES,
            "num_workers": 0,
            "pin_memory": False,
            "debug_subset_size": None,
        },
        "model": {"name": "SimpleCNN", "params": {"num_classes": NUM_CLASSES}},
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "target_loss": 10.0,
            "criterion": "CrossEntropyLoss",
            "num_runs": 2,
            "save_model_mode": "best",
            "early_stopping_patience": 0,
            "early_stopping_metric": "accuracy",
            "use_tuner": False,
        },
        "robustness": {"trained_on_scenario": "no_noise"},
        "grid_search": {
            "optimizers": [
                {"name": "SGD", "params": {"lr": 0.01, "momentum": 0.9}, "search_space": {}},
                {"name": "Adam", "params": {"lr": 0.001}, "search_space": {}},
            ],
            "noise_scenarios": {
                "no_noise": [],
                "gaussian_0.05": [{"name": "GaussianNoiseAdder", "params": {"mean": 0.0, "std": 0.05}}],
            },
        },
    }
    config_file = tmp_path / "integration_config.yaml"
    with open(config_file, "w") as f:
        yaml.dump(config, f)
    return str(config_file)


@pytest.fixture()
def mlflow_tmp(tmp_path, monkeypatch):
    """Redirects MLflow to a temp directory so tests don't pollute real tracking."""
    import mlflow.tracking.fluent as fluent

    original_uri = mlflow.get_tracking_uri()
    original_experiment_id = getattr(fluent, "_active_experiment_id", None)
    original_env_experiment_id = os.environ.get("MLFLOW_EXPERIMENT_ID")

    tracking_uri = f"file://{tmp_path / 'mlruns'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    # Also chdir to tmp_path so experiment_summary.csv lands there, not in CWD
    monkeypatch.chdir(tmp_path)
    yield tracking_uri
    # cleanup: end any active runs that might have leaked
    while mlflow.active_run():
        mlflow.end_run()
    # Restore MLflow state fully — clear cached experiment ID + tracking URI + env vars
    fluent._active_experiment_id = original_experiment_id
    mlflow.set_tracking_uri(original_uri)
    # MLflow's set_experiment() sets MLFLOW_EXPERIMENT_ID in os.environ directly;
    # monkeypatch won't catch it, so we must clean it up manually
    if original_env_experiment_id is None:
        os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    else:
        os.environ["MLFLOW_EXPERIMENT_ID"] = original_env_experiment_id


# ---------------------------------------------------------------------------
# 1. Noise generation pipeline
# ---------------------------------------------------------------------------


class TestGenerateNoisyDatasets:
    """Integration test for the full noise-generation pipeline on disk."""

    def test_generates_all_scenarios(self, synthetic_dataset, preprocessed_root):
        noise_scenarios = {
            "no_noise": [],
            "gaussian_0.05": [
                GaussianNoiseAdder.__name__,
            ],
        }
        # Use the config-style dict format
        from src.config import NoiseTransformConfig

        scenarios_config: dict = {
            "no_noise": [],
            "gaussian_0.05": [NoiseTransformConfig(name="GaussianNoiseAdder", params={"mean": 0.0, "std": 0.05})],
            "salt_pepper_0.02": [NoiseTransformConfig(name="SaltAndPepperNoiseAdder", params={"amount": 0.02})],
        }

        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios=scenarios_config,
            noise_registry=NOISE_REGISTRY,
            folder_template="Synthetic_{scenario_name}",
        )

        for scenario_name in scenarios_config:
            folder = os.path.join(preprocessed_root, f"Synthetic_{scenario_name}")
            assert os.path.isdir(folder), f"Missing folder for scenario {scenario_name}"
            # Check that each class subfolder has images
            for cls_dir in os.listdir(folder):
                cls_path = os.path.join(folder, cls_dir)
                assert len(os.listdir(cls_path)) == IMAGES_PER_CLASS

    def test_idempotent_skip(self, synthetic_dataset, preprocessed_root):
        """Running generate twice should skip already-existing scenarios."""
        from src.config import NoiseTransformConfig

        scenarios = {"no_noise": []}

        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios=scenarios,
            noise_registry=NOISE_REGISTRY,
            folder_template="Synthetic_{scenario_name}",
        )

        folder = os.path.join(preprocessed_root, "Synthetic_no_noise")
        mtime_before = os.path.getmtime(folder)

        # Run again — should skip
        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios=scenarios,
            noise_registry=NOISE_REGISTRY,
            folder_template="Synthetic_{scenario_name}",
        )

        mtime_after = os.path.getmtime(folder)
        assert mtime_before == mtime_after, "Folder was modified on second run — should have been skipped"


# ---------------------------------------------------------------------------
# 2. Data loading pipeline
# ---------------------------------------------------------------------------


class TestDataLoadingPipeline:
    """Integration test: generate data → load with get_dataloaders."""

    @pytest.fixture(autouse=True)
    def _prepare_data(self, synthetic_dataset, preprocessed_root):
        """Generate a no_noise dataset so get_dataloaders can find it."""
        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios={"no_noise": []},
            noise_registry=NOISE_REGISTRY,
            folder_template="Synthetic_{scenario_name}",
        )
        self.preprocessed_root = preprocessed_root

    def test_returns_three_loaders(self):
        train_loader, val_loader, test_loader = get_dataloaders(
            preprocessed_root_path=self.preprocessed_root,
            scenario_folder_template="Synthetic_{scenario_name}",
            scenario_name="no_noise",
            random_state=42,
            batch_size=4,
            num_workers=0,
        )
        assert len(train_loader) > 0
        assert len(val_loader) > 0
        assert len(test_loader) > 0

    def test_batches_have_correct_shape(self):
        train_loader, _, _ = get_dataloaders(
            preprocessed_root_path=self.preprocessed_root,
            scenario_folder_template="Synthetic_{scenario_name}",
            scenario_name="no_noise",
            random_state=42,
            batch_size=4,
            num_workers=0,
        )
        images, labels = next(iter(train_loader))
        assert images.ndim == 4  # (B, C, H, W)
        assert images.shape[1] == 3  # RGB
        assert labels.ndim == 1

    def test_total_samples_match(self):
        total = NUM_CLASSES * IMAGES_PER_CLASS
        train_loader, val_loader, test_loader = get_dataloaders(
            preprocessed_root_path=self.preprocessed_root,
            scenario_folder_template="Synthetic_{scenario_name}",
            scenario_name="no_noise",
            random_state=42,
            batch_size=4,
            num_workers=0,
        )
        loaded = (
            sum(len(b[1]) for b in train_loader)
            + sum(len(b[1]) for b in val_loader)
            + sum(len(b[1]) for b in test_loader)
        )
        assert loaded == total


# ---------------------------------------------------------------------------
# 3. Training pipeline (single run, no MLflow)
# ---------------------------------------------------------------------------


class TestTrainingSingleRun:
    """Integration test: generate data → load → train a model for a few epochs."""

    @pytest.fixture(autouse=True)
    def _prepare(self, synthetic_dataset, preprocessed_root):
        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios={"no_noise": []},
            noise_registry=NOISE_REGISTRY,
            folder_template="Synthetic_{scenario_name}",
        )
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            preprocessed_root_path=preprocessed_root,
            scenario_folder_template="Synthetic_{scenario_name}",
            scenario_name="no_noise",
            random_state=42,
            batch_size=4,
            num_workers=0,
        )

    def test_train_single_run_completes(self, training_config, device):
        model = SimpleCNN(num_classes=NUM_CLASSES).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        result = train_single_run(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            training_config=training_config,
            device=device,
        )

        assert len(result.epoch_losses) > 0
        assert len(result.val_metrics_history) > 0
        assert result.best_val_accuracy >= 0.0
        assert result.best_epoch >= 0
        assert result.best_model_state is not None

    def test_model_can_evaluate_after_training(self, training_config, device):
        model = SimpleCNN(num_classes=NUM_CLASSES).to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        result = train_single_run(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            training_config=training_config,
            device=device,
        )

        # Load best weights and evaluate on test set
        if result.best_model_state is not None:
            model.load_state_dict(result.best_model_state)

        test_metrics = evaluate_model(model, self.test_loader, device)
        assert "accuracy" in test_metrics
        assert "f1_score" in test_metrics
        assert "precision" in test_metrics
        assert "recall" in test_metrics
        assert all(0.0 <= v <= 100.0 for v in test_metrics.values())

    def test_all_three_optimizers_train(self, training_config, device):
        """Verify SGD, Adam, and LAMB all work through the training loop."""
        criterion = nn.CrossEntropyLoss()
        for opt_name, opt_cls in OPTIMIZER_REGISTRY.items():
            model = SimpleCNN(num_classes=NUM_CLASSES).to(device)
            optimizer = opt_cls(model.parameters(), lr=0.001)

            result = train_single_run(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                training_config=training_config,
                device=device,
            )
            assert len(result.epoch_losses) > 0, f"{opt_name} produced no epoch losses"


# ---------------------------------------------------------------------------
# 4. Full ExperimentRunner pipeline
# ---------------------------------------------------------------------------


class TestExperimentRunnerIntegration:
    """
    End-to-end test: generate noisy data → run ExperimentRunner.run() once
    → verify MLflow state and artifacts.

    A single runner.run() call is shared across all checks to avoid
    running the full grid 4 times and to prevent MLflow state conflicts.
    """

    def test_full_pipeline(self, synthetic_dataset, preprocessed_root, integration_config_path, mlflow_tmp):
        """Run the full experiment grid once, then verify all outcomes."""
        config = load_config(integration_config_path)
        generate_noisy_datasets(
            source_path=synthetic_dataset,
            target_root_path=preprocessed_root,
            noise_scenarios=config.grid_search.noise_scenarios,
            noise_registry=NOISE_REGISTRY,
            folder_template=config.data.scenario_folder_template,
        )

        runner = ExperimentRunner(
            config_path=integration_config_path,
            model_registry=MODEL_REGISTRY,
            optimizer_registry=OPTIMIZER_REGISTRY,
        )
        runner.run()

        # --- Check 1: MLflow experiment exists ---
        experiment_name = config.mlflow.experiment_name.format(
            model_name=config.model.name,
            dataset_name=config.data.dataset_name,
        )
        experiment = mlflow.get_experiment_by_name(experiment_name)
        assert experiment is not None, f"MLflow experiment '{experiment_name}' not found"

        # --- Check 2: correct number of MLflow runs (parent + child) ---
        all_runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        num_optimizers = len(config.grid_search.optimizers)
        num_scenarios = len(config.grid_search.noise_scenarios)
        num_seeds = config.training.num_runs
        expected_total = num_optimizers * num_scenarios * (1 + num_seeds)
        assert len(all_runs) >= expected_total, f"Expected at least {expected_total} MLflow runs, got {len(all_runs)}"

        # --- Check 3: all runs finished successfully ---
        assert (
            all_runs["status"] == "FINISHED"
        ).all(), f"Some MLflow runs are not FINISHED: {all_runs[['run_id', 'status']]}"

        # --- Check 4: experiment_summary.csv was created ---
        assert os.path.exists("experiment_summary.csv"), "experiment_summary.csv was not created"


# ---------------------------------------------------------------------------
# 5. Config loading integration
# ---------------------------------------------------------------------------


class TestConfigLoadingIntegration:
    """Verify the real cifar10_config.yaml can be loaded without errors."""

    def test_cifar10_config_loads(self):
        """The shipped cifar10_config.yaml must parse into a valid ExperimentConfig."""
        config = load_config("configs/cifar10_config.yaml")
        assert config.model.name == "SimpleCNN"
        assert len(config.grid_search.optimizers) == 3
        assert "no_noise" in config.grid_search.noise_scenarios
        assert config.data.num_classes == 10
