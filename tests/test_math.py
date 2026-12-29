"""Independent dense oracle and stress cases for compact LoRA updates."""

import torch
import pytest
from torch import nn
import riemannion as ref
import riemannion_fast as fast


class BatchedCPU(fast.RiemannionFast):
    def _can_batch(self):
        return True


def pair(cls, a, b, lr):
    a, b = nn.Parameter(a.detach().clone()), nn.Parameter(b.detach().clone())
    opt = cls([dict(params=[a, b], lora_pair=True)], lr=lr, weight_decay=0)
    return a, b, opt


def step(case, target):
    a, b, opt = case
    opt.zero_grad(set_to_none=True)
    (0.5 * (b.float() @ a.float() - target).square().sum()).backward()
    opt.step()
    return b.detach().float() @ a.detach().float()


@pytest.mark.parametrize("cls", [ref.Riemannion, BatchedCPU])
def test_factor_sign(cls):
    target = torch.diag(torch.tensor([2.0, 0.0]))
    x = []
    for sign in [1.0, -1.0]:
        a = torch.tensor([[sign, 0.0]])
        x.append(step(pair(cls, a, a.T, 0.1), target))
    torch.testing.assert_close(x[0], x[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x[0][0, 0], torch.tensor(1.1))


class Layer(nn.Module):
    """Minimal PEFT-compatible module for factory tests."""

    def __init__(self):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(48, 16, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(16, 64, bias=False)})
        nn.init.zeros_(self.lora_B["default"].weight)
        self.scaling = {"default": 1.0}


def dense_first_step(x, target, r, lr):

    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    u, v = u[:, :r], vh[:r].T

    def project(z):
        left = u @ (u.T @ z)
        return left + ((z - left) @ v) @ v.T

    p, s, qh = torch.linalg.svd(project(x - target), full_matrices=False)
    keep = s > s.max() * 1e-7
    d = project(p[:, keep] @ qh[keep])
    p, s, qh = torch.linalg.svd(x - lr * d, full_matrices=False)
    return (p[:, :r] * s[:r].clamp_min(1e-8)) @ qh[:r]


@pytest.mark.parametrize("cls", [ref.Riemannion, BatchedCPU])
def test_rank_one_batch(cls):

    torch.manual_seed(0)
    count, m, r = 32, 128, 32
    grad = torch.randn(count, m, 1) * torch.empty(count, 1, r).uniform_(0.96, 1.04)
    grad[:, :r] = 0
    groups = []
    for g in grad:
        a, b = nn.Parameter(torch.eye(r, m)), nn.Parameter(torch.eye(m, r))
        groups.append(dict(params=[a, b], lora_pair=True))
        ((b @ a)[:, :r] * g).sum().backward()
    opt = cls(groups, lr=0.01, weight_decay=0)
    opt.step()
    for group in groups:
        if not all(torch.isfinite(p).all() for p in group["params"]):
            raise AssertionError("non-finite weights")


@pytest.mark.parametrize(
    "backend",
    [
        "reference",
        "batched_cpu",
        pytest.param(
            "batched_cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
        pytest.param(
            "triton",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not fast._HAS_TRITON,
                reason="CUDA and Triton required",
            ),
        ),
    ],
)
def test_first_step_against_dense_fp64(backend):
    device = "cuda" if backend in ("batched_cuda", "triton") else "cpu"
    for seed in range(100):
        torch.manual_seed(seed)
        layer = Layer().to(device)
        factory = fast.riemannion_for_peft if device == "cuda" else ref.riemannion_for_peft
        kwargs = {"use_triton": backend == "triton"} if device == "cuda" else {}
        opt = factory(layer, seed=seed, verbose=False, lr=1e-4, weight_decay=0, **kwargs)
        a = layer.lora_A["default"].weight
        b = layer.lora_B["default"].weight
        target = torch.randn(64, 48)
        x = (b.detach() @ a.detach()).cpu().double()
        if backend == "batched_cpu":
            opt = BatchedCPU(opt.param_groups, use_triton=False)
        result = step((a, b, opt), target.to(device)).cpu().double()
        expected = dense_first_step(x, target.double(), 16, 1e-4)
        assert (result - target).norm() < (x - target).norm(), seed
        assert (result - expected).norm() <= 0.01 * expected.norm(), seed


def test_loi_reproducibility_and_rollback():
    torch.manual_seed(4)
    layer = Layer()
    a = layer.lora_A["default"].weight
    b = layer.lora_B["default"].weight
    target = torch.randn(64, 48)

    def backward():
        (b @ a - target).square().mean().backward()

    def initialize(fn):
        ref.loi_initialize_peft(layer, fn, seed=11, power_iterations=0, verbose=False)

    initialize(backward)
    saved = a.detach().clone(), b.detach().clone()
    assert torch.linalg.matrix_rank(b @ a).item() == 16
    initialize(backward)
    torch.testing.assert_close((a, b), saved)

    def fail():
        backward()
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        initialize(fail)
    torch.testing.assert_close((a, b), saved)
    assert a.grad is None and b.grad is None
