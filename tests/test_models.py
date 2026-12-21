from dataclasses import replace

import pytest
import torch
import yaml
from torch import nn

from src.config import load_early_selection
from src.models import hidden_conv_names
from src.models.resnet18 import ResNet18
from src.models.simple_cnn import SimpleCNN
from src.registry import build_model, model_from_recipe, model_recipe
from src.training.optimizers import _muon, build_optimizer
from src.training.tuner import draw_candidates
from src.types import Triple
from tests.series import write_series


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    path = write_series(tmp_path_factory.mktemp("models"))
    payload = yaml.safe_load(path.read_text())
    payload["data"]["datasets"] = ["cifar10", "cifar100", "svhn", "gtsrb"]
    payload["models"] = [{"name": "simplecnn", "epochs": 30}, {"name": "resnet18", "epochs": 100}]
    path.write_text(yaml.safe_dump(payload))
    return load_early_selection(path)


@pytest.mark.parametrize("dataset, classes", [("cifar10", 10), ("cifar100", 100), ("svhn", 10), ("gtsrb", 43)])
@pytest.mark.parametrize("model", ["simplecnn", "resnet18"])
def test_model_recipe_round_trip(config, dataset, classes, model):
    recipe = model_recipe(config, dataset, model)
    torch.manual_seed(42)
    first = build_model(config, dataset, model)
    torch.manual_seed(42)
    restored = model_from_recipe(recipe)
    assert all(torch.equal(p, q) for p, q in zip(first.parameters(), restored.parameters(), strict=True))
    inputs = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        first(inputs)  # updates BatchNorm buffers
        output = first.eval()(inputs)
        assert output.shape == (2, classes)
        restored.load_state_dict(first.state_dict())
        assert torch.equal(restored.eval()(inputs), output)


@pytest.mark.parametrize("implementation", ["SimpleCNN", "ResNet18"])
def test_single_channel_input(implementation):
    net = model_from_recipe(dict(implementation=implementation, num_classes=7, input_channels=1))
    assert net(torch.rand(1, 1, 32, 32)).shape == (1, 7)


def test_resnet_resolutions_and_groups():
    model = ResNet18(10)
    assert model.conv1.kernel_size == (3, 3) and model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, nn.Identity)
    assert model.fc.in_features == 512
    with torch.no_grad():
        x = model.relu(model.bn1(model.conv1(torch.rand(1, 3, 32, 32))))
        for stage, size in enumerate([32, 16, 8, 4], start=1):
            blocks = getattr(model, f"layer{stage}")
            assert len(blocks) == 2
            x = blocks(x)
            assert x.shape[-2:] == (size, size)
    expected = {f"layer{i}.{block}.conv{j}.weight" for i in range(1, 5) for block in (0, 1) for j in (1, 2)} | {
        f"layer{i}.0.downsample.0.weight" for i in (2, 3, 4)
    }
    assert set(hidden_conv_names(model)) == expected


def test_legacy_recipe_and_explicit_groups(config):
    model = model_from_recipe({"num_classes": 10})
    assert isinstance(model, SimpleCNN)
    candidate = draw_candidates(config, Triple("cifar10", "simplecnn", "muon_adamw"))[0]
    legacy = replace(candidate, groups_json='{"muon":["features.4.weight","features.8.weight"],"adamw":"complement"}')
    assert build_optimizer(model, legacy).param_groups[0]["param_names"] == hidden_conv_names(model)
    with pytest.raises(ValueError, match="groups"):
        build_optimizer(ResNet18(10), legacy)


def test_projection_update_transposes_scales_and_preserves_shape():
    # Residual shortcut (128, 64, 1, 1) has more output channels than flattened inputs.
    direction = torch.randn(128, 64, 1, 1, generator=torch.Generator().manual_seed(7))
    original = direction.clone()
    wide = _muon(direction.transpose(0, 1), steps=5)
    tall = _muon(direction, steps=5)
    assert torch.equal(tall, wide.transpose(0, 1) * (2**0.5))
    assert torch.equal(direction, original)


@pytest.mark.parametrize("method", ["sgd_nesterov", "adamw", "lamb", "lion", "muon_adamw"])
@pytest.mark.parametrize("model", ["simplecnn", "resnet18"])
def test_real_optimizer_step(config, model, method):
    torch.manual_seed(42)
    network = build_model(config, "cifar10", model)
    candidate = draw_candidates(config, Triple("cifar10", model, method))[0]
    optimizer = build_optimizer(network, candidate)
    groups = optimizer.param_groups
    assigned = [p for group in groups for p in group["params"]]
    assert len(assigned) == len(set(assigned)) and set(assigned) == set(network.parameters())
    if method == "muon_adamw":
        assert groups[0]["param_names"] == hidden_conv_names(network)
        expected = [23040, 530698] if model == "simplecnn" else [11157504, 16458]
        assert [sum(p.numel() for p in g["params"]) for g in groups] == expected
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(network(torch.randn(2, 3, 32, 32)), torch.tensor([2, 9]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in assigned)
    before = [g["params"][0].detach().clone() for g in groups]
    optimizer.step()
    for group, previous in zip(groups, before, strict=True):
        assert not torch.equal(group["params"][0], previous)
    assert all(torch.isfinite(p).all() for p in assigned)
    restored = build_optimizer(network, candidate)
    restored.load_state_dict(optimizer.state_dict())
    assert [g["param_names"] for g in restored.param_groups] == [g["param_names"] for g in groups]
