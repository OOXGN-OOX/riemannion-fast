"""Check parameter grouping and the optimizer boundary."""

from copy import deepcopy

import pytest
import torch

from riemannion import Riemannion, init_manifold_, lora_spectra
from riemannion_fast import RiemannionFast, riemannion_for_peft


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"custom": torch.nn.Linear(32, 4, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"custom": torch.nn.Linear(4, 24, bias=False)})
        self.scaling = {"custom": 2.0}
        self.bias = torch.nn.Parameter(torch.zeros(24))
        self.lora_B["custom"].weight.detach().zero_()


def test_factory_selection_and_scaled_spectrum():
    layer = Adapter()
    with pytest.raises(ValueError):
        riemannion_for_peft(layer, verbose=False)
    opt = riemannion_for_peft(layer, adapter="custom", init_scale=0.1, seed=7, verbose=False)
    pair, dense = opt.param_groups
    assert pair["lora_pair"] and not dense["lora_pair"]
    assert dense["params"] == [layer.bias]
    a, b = pair["params"]
    assert a is layer.lora_A["custom"].weight
    assert b is layer.lora_B["custom"].weight
    torch.testing.assert_close(lora_spectra(layer, "custom")[""], torch.full((4,), 0.2))
    before = b.detach().clone()
    riemannion_for_peft(layer, adapter="custom", seed=10, verbose=False)
    torch.testing.assert_close(b, before, atol=0, rtol=0)


@pytest.mark.parametrize("cls", [Riemannion, RiemannionFast])
@pytest.mark.parametrize(
    "kwargs", [{"lr": 0.0}, {"momentum": 1.0}, {"sigma_floor": 0}, {"weight_decay": -0.5}]
)
def test_bad_hyperparameters(cls, kwargs):
    with pytest.raises(ValueError):
        cls([torch.nn.Parameter(torch.ones(2))], **kwargs)


@pytest.mark.parametrize("shapes", [[(2, 8)], [(2, 8), (8, 3)], [(4, 7), (9, 4)]])
def test_invalid_pair(shapes):
    with pytest.raises(ValueError):
        RiemannionFast(
            [{"params": [torch.nn.Parameter(torch.ones(s)) for s in shapes], "lora_pair": True}]
        )


@pytest.mark.parametrize("batched", [False, True])
def test_zero_gradient_and_closure(monkeypatch, batched):
    monkeypatch.setattr(RiemannionFast, "_can_batch", lambda self: batched)
    a = torch.nn.Parameter(torch.randn(4, 32))
    b = torch.nn.Parameter(torch.empty(24, 4))
    init_manifold_(a, b, init_scale=0.2)
    opt = RiemannionFast([{"params": [a, b], "lora_pair": True}], weight_decay=0)
    before = b.detach() @ a.detach()

    def closure():
        opt.zero_grad()
        loss = (b @ a - before).square().sum()
        loss.backward()
        return loss

    assert opt.step(closure).item() == 0
    torch.testing.assert_close(b @ a, before, atol=2e-6, rtol=1e-5)


def test_restored_fp32_state_matches_original_without_aliasing():
    layer = Adapter().half()
    opt = riemannion_for_peft(layer, adapter="custom", init_scale=0.1, verbose=False)
    for p in layer.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    saved = deepcopy(opt.state_dict())
    other = deepcopy(layer)
    restored = riemannion_for_peft(other, adapter="custom", verbose=False)
    restored.load_state_dict(saved)
    for idx, state in restored.state_dict()["state"].items():
        for key, tensor in state.items():
            if isinstance(tensor, torch.Tensor):
                assert tensor.dtype == torch.float32
                original = saved["state"][idx][key]
                assert original.data_ptr() != tensor.data_ptr()
                torch.testing.assert_close(tensor, original, rtol=0, atol=0)
