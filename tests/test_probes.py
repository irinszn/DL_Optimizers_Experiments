import random

import numpy as np
import pytest
import torch
from torch import nn

from src.training.diagnostics import Groups, StepObserver, probe_current


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_actual_update_and_variance(momentum):
    model = nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.25, momentum=momentum)
    observer = StepObserver(Groups(model, opt), [1, 2, 3])
    for i in [1, 2, 3]:
        model.weight.grad = torch.full_like(model.weight, float(i))
        before = model.weight.detach().clone()
        observer.before_step()
        opt.step()
        model.weight.grad.zero_()
        observer.after_step(i, i, 1)
        raw, moments = observer.rows()
        step = [r for r in raw if r["scope"] == "global"][-1]
        assert step["G"] == i
        assert step["U"] == float((before - model.weight.detach()).norm())
        if not momentum:
            assert step["U"] == 0.25 * i
        if i == 1:
            assert step["relative_step"] is None
            assert moments[0]["variance"] is None
    assert moments[0]["variance"] == 1 and moments[0]["mean"] == 2


def test_zero_norm_and_isolated_exception():
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Dropout())
    model[1].eval()
    groups = Groups(model, torch.optim.SGD(model.parameters(), lr=0.1))

    def panel():
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        yield 1, x, torch.tensor([0, 1]), [("same", 1, x), ("zero", 1, x * 0)]

    pairs, quality = probe_current(model, panel, groups)
    assert all(p.grad is None for p in model.parameters())
    assert quality[1]["drop_pp"] == 0.0
    assert quality[2]["accuracy_pct"] == 50 and quality[2]["reason"] is None
    for p in pairs:
        if p["probe_noise_id"] == "same":
            assert p["cosine"] == pytest.approx(1) and p["distance"] == 0
        else:
            assert p["cosine"] is None and p["reason"] == "small_norm"

    def broken():
        random.random()
        torch.rand(3)
        np.random.rand()
        raise RuntimeError("bad panel")

    before = (random.getstate(), torch.random.get_rng_state(), np.random.get_state())
    with pytest.raises(RuntimeError, match="bad panel"):
        probe_current(model, broken, groups)
    assert model.training and not model[1].training
    assert random.getstate() == before[0]
    assert torch.equal(torch.random.get_rng_state(), before[1])
    np.testing.assert_equal(np.random.get_state(), before[2])


def _panel_scores(clean, *noisy):
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    groups = Groups(model, torch.optim.SGD(model.parameters(), lr=0.1))

    def panel():
        yield 1, clean, torch.arange(2), [("q", i, x) for i, x in enumerate(noisy, 1)]

    return probe_current(model, panel, groups)[1]


@pytest.mark.parametrize("clean,noisy,expected", [(True, False, 50.0), (False, True, -50.0), (False, False, 0.0)])
def test_panel_drop_sign(clean, noisy, expected):
    perfect, half = torch.eye(2), torch.zeros(2, 2)
    _, row = _panel_scores(perfect if clean else half, perfect if noisy else half)
    assert row["drop_pp"] == expected
    assert "delta_pp" not in row
    assert row["accuracy_pct"] == (100 if noisy else 50)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("bad_clean", [True, False])
def test_panel_nonfinite_side(bad, bad_clean):
    valid, invalid = torch.eye(2), torch.full((2, 2), bad)
    clean, first, second = _panel_scores(invalid if bad_clean else valid, invalid, valid)
    assert first["accuracy_pct"] is first["loss"] is first["correct"] is None
    assert first["reason"] == "nonfinite"
    assert first["drop_pp"] is None
    assert second["accuracy_pct"] == 100
    if bad_clean:
        assert clean["accuracy_pct"] is second["drop_pp"] is None
        assert second["drop_reason"] == "invalid_clean"
    else:
        assert second["drop_pp"] == 0


def test_step_gram_uses_original_gradient_and_actual_update():
    model = nn.Linear(3, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.5)
    before = torch.tensor([[2.0, 0.0, -4.0]])
    grad = torch.tensor([[0.5, 3.0, -1.0]])
    model.weight.data.copy_(before)
    model.weight.grad = grad.clone()
    observer = StepObserver(Groups(model, opt), [1], capture_steps=True)
    observer.before_step()
    opt.step()
    model.weight.grad.zero_()
    observer.after_step(7, 1, 2)
    observer.record_batch(torch.tensor(1), 0.25)
    batches, (row,) = observer.details()
    assert batches[0]["step"] == 7 and batches[0]["correct"] == 1
    w, g = before.double().flatten(), grad.double().flatten()
    d = model.weight.detach().double().flatten() - w
    for name, value in zip(("ww", "gg", "dd", "gd", "wd", "gw"), (w @ w, g @ g, d @ d, g @ d, w @ d, g @ w)):
        assert row[name] == value.item()
    assert row["trust_ratio"] is None


@pytest.mark.parametrize("invalid", [False, True])
def test_gradient_triples_and_panel_predictions(invalid):
    model = nn.Linear(2, 2, bias=False)
    model.weight.data.copy_(torch.eye(2))
    clean, labels = torch.eye(2), torch.tensor([0, 1])
    first, second = clean * 0.25, clean.flip(0)
    if invalid:
        first.fill_(torch.nan)

    def gradient(x):
        loss = nn.functional.cross_entropy(model(x), labels)
        return torch.autograd.grad(loss, model.weight)[0].double().flatten()

    def panel():
        yield 1, clean, labels, [("q", 2, second), ("q", 1, first)]

    model.weight.grad = torch.ones_like(model.weight)
    groups = Groups(model, torch.optim.SGD(model.parameters(), lr=0.1))
    grams, predictions = [], []
    probe_current(model, panel, groups, predictions=predictions, grams=grams, panel_ids=("x", "y"))
    assert torch.equal(model.weight.grad, torch.ones_like(model.weight))
    assert len(predictions) == 6 and {r["object_id"] for r in predictions} == {"x", "y"}
    (row,) = grams
    assert row["g02"] == pytest.approx((gradient(clean) @ gradient(second)).item())
    if invalid:
        assert row["reason_1"] == "nonfinite"
        assert row["g11"] is row["g01"] is row["g12"] is None
        assert [r["noise_replica"] for r in predictions if r["logits"] is None] == [1, 1]
    else:
        assert row["g11"] + row["g22"] - 2 * row["g12"] == pytest.approx(
            float((gradient(first) - gradient(second)).square().sum()), abs=1e-12
        )


@pytest.mark.parametrize(
    "implementation,count,blocks",
    [
        ("SimpleCNN", 2, {"features1", "features2", "features3", "classifier"}),
        ("ResNet18", 19, {"stem", "layer1", "layer2", "layer3", "layer4", "classifier"}),
    ],
)
def test_model_scopes_recoverable_across_optimizers(tmp_path, implementation, count, blocks):
    from src.experiment.metrics import _tensor_scopes
    from src.experiment.store import write_table
    from src.registry import MODEL_REGISTRY

    model = MODEL_REGISTRY[implementation](num_classes=43)
    groups = Groups(model, torch.optim.AdamW(model.parameters()))
    assert {t["block"] for t in groups.tensors} == blocks
    assert sum(t["numel"] for t in groups.tensors) == sum(p.numel() for p in model.parameters())
    write_table(tmp_path / "tensors.parquet", groups.tensors)
    tensors, scopes = _tensor_scopes(tmp_path)
    filters = {name for name in scopes if name.startswith("tensor:")}
    assert len(filters) == count
    assert all(t["hidden_conv"] == ("tensor:" + t["name"] in filters) for t in tensors)
    if implementation == "ResNet18":
        assert "tensor:layer2.0.downsample.0.weight" in filters
        assert "tensor:conv1.weight" not in filters
    else:
        for t in tensors:
            del t["hidden_conv"]
        write_table(tmp_path / "tensors.parquet", tensors)
        assert _tensor_scopes(tmp_path)[1] == scopes


def test_group_partition():
    from types import SimpleNamespace

    model = nn.Linear(2, 2)
    for params in ([model.weight], [model.weight, model.bias, model.bias]):
        with pytest.raises(ValueError, match="exactly once"):
            Groups(model, SimpleNamespace(param_groups=[dict(params=params)]))


@pytest.mark.parametrize("invalid", [False, True])
def test_three_cosines_rng_and_buffers(tmp_path, invalid):
    import copy

    from scripts.analysis.windows import paired_cosines
    from src.experiment.store import write_table
    from src.training.diagnostics import paired_counts

    class Stochastic(nn.Module):
        def forward(self, x):
            return x + torch.rand_like(x) * 0.1 + random.random() * 0.1 + np.random.rand() * 0.1

    model = nn.Sequential(nn.BatchNorm1d(2), Stochastic(), nn.Linear(2, 3))
    opt = torch.optim.AdamW(
        [{"name": "a", "params": model[0].parameters()}, {"name": "b", "params": model[2].parameters()}]
    )
    clean = torch.eye(2)
    noisy = clean.flip(0)
    y = torch.tensor([1, 0])
    model(clean).sum().backward()
    opt.step()
    model[1].eval()
    groups = Groups(model, opt)
    initial = copy.deepcopy(model.state_dict())
    gradients = [p.grad.clone() for p in model.parameters()]
    state = copy.deepcopy(opt.state_dict())
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()

    def panel():
        yield 1, clean, y, [("q", 1, noisy), ("q", 2, clean * torch.nan if invalid else clean)]

    grams, predictions = [], []
    probe_current(model, panel, groups, grams=grams, predictions=predictions)
    assert model.training and not model[1].training
    assert random.getstate() == rng[0] and torch.equal(torch.get_rng_state(), rng[2])
    np.testing.assert_equal(np.random.get_state(), rng[1])
    torch.testing.assert_close(initial, model.state_dict(), rtol=0, atol=0)
    assert state["param_groups"] == opt.state_dict()["param_groups"]
    torch.testing.assert_close(state["state"], opt.state_dict()["state"], rtol=0, atol=0)
    for p, g in zip(model.parameters(), gradients):
        assert torch.equal(p.grad, g)
    model.eval()

    def direct(x):
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        loss = nn.functional.cross_entropy(model(x), y)
        return torch.cat([p.double().flatten() for p in torch.autograd.grad(loss, groups.params)])

    a, b = direct(clean), direct(noisy)
    cosine = float(a @ b / (a.norm() * b.norm()))
    write_table(tmp_path / "tensors.parquet", groups.tensors)
    write_table(tmp_path / "panel_grams.parquet", [dict(epoch=0, **g) for g in grams])
    pairs = {r["pair"]: r for r in paired_cosines(tmp_path) if r["scope"] == "global"}
    assert pairs["01"]["cosine"] == pytest.approx(cosine)
    counts = paired_counts(predictions)
    assert counts["q", 1]["matched"] == 2
    if invalid:
        assert pairs["02"]["reason"] == pairs["12"]["reason"] == "nonfinite"
        assert pairs["12"]["cosine"] is None and counts["q", 2]["matched"] == 0
    else:
        assert pairs["02"]["cosine"] == pytest.approx(1.0)
        assert pairs["12"]["cosine"] == pytest.approx(cosine)
        assert all(r["reason"] == "small_norm" for r in paired_cosines(tmp_path, 1e30))
    predictions[-1]["label"] = 2
    with pytest.raises(ValueError, match="labels"):
        paired_counts(predictions)
