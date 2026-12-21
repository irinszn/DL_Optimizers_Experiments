import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import load_early_selection
from src.models.simple_cnn import SimpleCNN
from src.training.optimizers import build_optimizer
from src.training.tuner import draw_candidates
from src.types import Triple


def candidate(method):
    cfg = load_early_selection(Path(__file__).parents[1] / "configs/example_config.yaml")
    return draw_candidates(cfg, Triple("cifar10", "simplecnn", method))[0]


@pytest.mark.parametrize("method", ["sgd_nesterov", "adamw", "lamb", "lion", "muon_adamw"])
@pytest.mark.parametrize("decay", [0.0, 0.1])
def test_two_steps_every_parameter(method, decay):
    c = candidate(method)
    opts = json.loads(c.sampled_json)
    opts.update({k: decay for k in opts if k.endswith("weight_decay")})
    c = replace(c, sampled_json=json.dumps(opts))
    model = SimpleCNN(10)
    optimizer = build_optimizer(model, c)
    groups = optimizer.param_groups
    names = [key for g in groups for key in g["param_names"]]
    assert len(names) == len(set(names)) == len(list(model.parameters()))
    if method == "muon_adamw":
        assert [sum(p.numel() for p in g["params"]) for g in groups] == [23040, 530698]
        assert groups[0]["ns_dtype"] == "bfloat16"
    for sign in [1, -1]:
        optimizer.zero_grad()
        before = {p: p.detach().clone() for p in model.parameters()}
        for p in model.parameters():
            p.grad = torch.full_like(p, sign)
        optimizer.step()
        for g in optimizer.param_groups:
            assert g["lr"] == opts[("" if g["name"] == "all" else g["name"] + "_") + "lr"]
            assert g["weight_decay"] == decay
            assert all(torch.isfinite(p).all() and not torch.equal(before[p], p) for p in g["params"])
    optimizer.load_state_dict(optimizer.state_dict())


def test_lion_sign_memory():
    model = torch.nn.Linear(2, 1, bias=False)
    opt = build_optimizer(model, candidate("lion"))
    g = opt.param_groups[0]
    b1, b2 = g["betas"]
    p = model.weight
    weight = p.detach().clone()
    m = torch.zeros_like(p)
    for grad in [torch.tensor([[2.0, -1.0]]), torch.tensor([[0.0, 3.0]])]:
        p.grad = grad
        weight = weight * (1 - g["lr"] * g["weight_decay"]) - g["lr"] * (b1 * m + (1 - b1) * grad).sign()
        m = b2 * m + (1 - b2) * grad
        opt.step()
        torch.testing.assert_close(p, weight)
        torch.testing.assert_close(opt.state[p]["moment"], m)


def test_muon_rank_one_reduces_to_scalar_iteration():
    model = SimpleCNN(10)
    c = candidate("muon_adamw")
    with pytest.raises(ValueError, match="groups"):
        build_optimizer(model, replace(c, groups_json='{"muon":[]}'))
    opt = build_optimizer(model, c)
    group = opt.param_groups[0]
    p = group["params"][0]
    expected = p.detach().clone()
    momentum = 0.0
    for grad in [1.0, 0.0]:
        p.grad = torch.zeros_like(p)
        p.grad[0, 0, 0, 0] = grad
        momentum = 0.95 * momentum + 0.05 * grad
        # Both directions have a single positive component. Its normalized magnitude is one in BF16.
        x = torch.tensor(1.0, dtype=torch.bfloat16)
        for _ in range(5):
            square = x * x
            x = 3.4445 * x + (-4.775 * square + 2.0315 * square * square) * x
        expected *= 1 - group["lr"] * group["weight_decay"]
        expected[0, 0, 0, 0] -= float(x) * group["lr"]
        opt.step()
        torch.testing.assert_close(p, expected, rtol=1e-5, atol=1e-6)
        assert opt.parts["muon"].state[p]["moment"][0, 0, 0, 0].item() == pytest.approx(momentum)
