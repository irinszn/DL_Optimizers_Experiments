"""Factories shared by the experiment runner and hyperparameter search."""
from typing import TYPE_CHECKING, Any

import torch.optim as optim
from torch import nn
from torch_optimizer import Lamb

from src.data.noises import GaussianNoiseAdder, SaltAndPepperNoiseAdder
from src.models.resnet18 import ResNet18
from src.models.simple_cnn import SimpleCNN
from src.types import ModelFactory

if TYPE_CHECKING:
    from src.config import EarlySelectionConfig

MODEL_REGISTRY: dict[str, ModelFactory] = {
    "SimpleCNN": SimpleCNN,
    "ResNet18": ResNet18,
}


def model_from_recipe(recipe: dict[str, Any]) -> nn.Module:
    """Rebuild the architecture from a fit, including historical RGB SimpleCNN fits."""
    implementation = recipe.get("implementation", "SimpleCNN")
    if implementation not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model implementation {implementation}")
    return MODEL_REGISTRY[implementation](
        num_classes=recipe["num_classes"], input_channels=recipe.get("input_channels", 3)
    )


def model_recipe(cfg: "EarlySelectionConfig", dataset: str, model: str) -> dict[str, Any]:
    data = cfg.components.datasets[dataset]
    return dict(
        implementation=cfg.components.models[model].implementation,
        num_classes=data.classes,
        input_channels=data.input_channels,
    )


def build_model(cfg: "EarlySelectionConfig", dataset: str, model: str) -> nn.Module:
    return model_from_recipe(model_recipe(cfg, dataset, model))


NOISE_REGISTRY = {
    "GaussianNoiseAdder": GaussianNoiseAdder,
    "SaltAndPepperNoiseAdder": SaltAndPepperNoiseAdder,
}

OPTIMIZER_REGISTRY = {
    "SGD": optim.SGD,
    "Adam": optim.Adam,
    "LAMB": Lamb,
}


SEARCH_OPTIMIZERS = {
    "torch.optim.SGD": OPTIMIZER_REGISTRY["SGD"],
    "torch.optim.AdamW": optim.AdamW,
    "torch_optimizer.Lamb": OPTIMIZER_REGISTRY["LAMB"],
}


OPTIMIZER_IMPLEMENTATIONS = {
    "sgd_nesterov": "torch.optim.SGD",
    "adamw": "torch.optim.AdamW",
    "lamb": "torch_optimizer.Lamb",
    "lion": "lion_google_reference",
    "muon_adamw": "single_device_muon_conv_plus_torch_adamw",
}
