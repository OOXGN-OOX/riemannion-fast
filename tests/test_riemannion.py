"""Regression tests for the reference, batched PyTorch and CUDA paths."""

import copy
import weakref

import pytest
import torch

from riemannion import Riemannion, init_manifold_
from riemannion_fast import RiemannionFast, _chol_inv_lt


def test_cholesky_failed_with_finite_diagonal():
    # The second matrix has a negative pivot even after the shift.
    gram = torch.tensor([[[2.0, 0.5], [0.5, 1.0]], [[1.0, 2.0], [2.0, 1.0]]])
    factor, inv_t, _ = _chol_inv_lt(gram)
    torch.testing.assert_close(factor[0], torch.linalg.cholesky(gram[0] + 2e-6 * torch.eye(2)))
    torch.testing.assert_close(factor[1], torch.eye(2) * (1 + 1e-6) ** 0.5)
    torch.testing.assert_close(factor.mT @ inv_t, torch.eye(2).expand_as(gram))


@pytest.mark.parametrize("resume_cls", [Riemannion, RiemannionFast])
def test_delayed_first_gradient_after_checkpoint(monkeypatch, resume_cls):
    monkeypatch.setattr(RiemannionFast, "_can_batch", lambda self: True)
    torch.manual_seed(33)
    pairs = []
    for dtype in (torch.float32, torch.float32, torch.bfloat16):
        a = torch.nn.Parameter(torch.randn(3, 20, dtype=dtype))
        b = torch.nn.Parameter(torch.zeros(24, 3, dtype=dtype))
        init_manifold_(a, b, init_scale=0.1)
        pairs.append((a, b))
    groups = [dict(params=[a, b], lora_pair=True) for a, b in pairs]
    opt = RiemannionFast(groups, lr=0.01, use_triton=False)
    target = torch.randn(24, 20)
    a, b = pairs[0]
    (b @ a - target).square().mean().backward()
    opt.step()
    assert len(opt._buckets[3]) == 2
    a, b = pairs[1]
    a0, b0 = [torch.nn.Parameter(x.detach().clone()) for x in (a, b)]
    ref = Riemannion([dict(params=[a0, b0], lora_pair=True)], lr=0.01)
    restored = resume_cls(groups, lr=0.01)
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    restored.zero_grad()
    for x, y in [*pairs, (a0, b0)]:
        (y.float() @ x.float() - target).square().mean().backward()
    ref.step()
    restored.step()
    torch.testing.assert_close(b @ a, b0 @ a0, atol=2e-6, rtol=2e-4)
    saved = restored.state_dict()
    assert [saved["state"][g["params"][1]]["step"] for g in saved["param_groups"]] == [2, 1, 1]


def test_checkpoint_views_follow_replaced_buffers_without_changing_updates(monkeypatch):
    monkeypatch.setattr(RiemannionFast, "_can_batch", lambda self: True)
    torch.manual_seed(51)
    A = torch.nn.Parameter(torch.randn(3, 20))
    B = torch.nn.Parameter(torch.zeros(24, 3))
    init_manifold_(A, B, init_scale=0.1)
    A2, B2 = [torch.nn.Parameter(p.detach().clone()) for p in (A, B)]
    opts = [
        RiemannionFast([dict(params=[a, b], lora_pair=True)], lr=0.002, use_triton=False)
        for a, b in [(A, B), (A2, B2)]
    ]
    target = torch.randn(24, 20)
    for step in range(3):
        for (a, b), opt in zip([(A, B), (A2, B2)], opts):
            opt.zero_grad()
            (b @ a - target).square().mean().backward()
            opt.step()
        torch.testing.assert_close(A, A2, rtol=0, atol=0)
        torch.testing.assert_close(B, B2, rtol=0, atol=0)
        if step == 0:
            # Only one run saves. Its temporary state_dict is immediately released,
            # just as after synchronous torch.save in Trainer.
            opts[0].state_dict()
            old = weakref.ref(opts[0]._buckets[3][0].U)
        else:
            assert old() is None, "Checkpoint state retained a replaced buffer"
            bucket = opts[0]._buckets[3][0]
            assert (
                opts[0].state[B]["U"].untyped_storage().data_ptr()
                == bucket.U.untyped_storage().data_ptr()
            )
            assert opts[0].state[B]["step"] == step + 1


@pytest.mark.parametrize("cls", [Riemannion, RiemannionFast])
def test_first_step_is_independent_of_warm_start_factorization(cls):
    torch.manual_seed(14)
    A = torch.nn.Parameter(torch.randn(3, 20))
    B = torch.nn.Parameter(torch.zeros(24, 3))
    init_manifold_(A, B, init_scale=0.1)
    gauge = torch.tensor([[2.0, 0.3, 0.0], [0.0, 0.5, 0.1], [0.0, 0.0, 1.4]])
    A2 = torch.nn.Parameter(torch.linalg.solve(gauge, A.detach()))
    B2 = torch.nn.Parameter(B.detach() @ gauge)
    target = torch.randn(24, 20)
    for a, b in [(A, B), (A2, B2)]:
        opt = cls([dict(params=[a, b], lora_pair=True)], lr=0.02, weight_decay=0)
        ((2 * b @ a - target).square().mean()).backward()
        opt.step()
    torch.testing.assert_close(B @ A, B2 @ A2, atol=2e-6, rtol=2e-4)


def test_bf16_dense_updates_accumulate_in_fp32_and_resume_exactly():
    parameter = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    master = torch.nn.Parameter(torch.ones(8))
    opt = Riemannion([parameter], lr=1e-4, weight_decay=0)
    ref = torch.optim.AdamW([master], lr=1e-4, weight_decay=0)
    for _ in range(40):
        parameter.grad = torch.full_like(parameter, 0.5)
        master.grad = torch.full_like(master, 0.5)
        opt.step()
        ref.step()
    assert not torch.equal(parameter, torch.ones_like(parameter))
    torch.testing.assert_close(parameter, master.detach().bfloat16(), rtol=0, atol=0)
    saved = copy.deepcopy(opt.state_dict())
    clone = torch.nn.Parameter(parameter.detach().clone())
    restored = Riemannion([clone], lr=1e-4)
    restored.load_state_dict(saved)
    for key in ("m", "v", "master"):
        assert restored.state[clone][key].dtype == torch.float32
        torch.testing.assert_close(
            restored.state[clone][key], opt.state[parameter][key], rtol=0, atol=0
        )
    for p, optimizer in [(parameter, opt), (clone, restored)]:
        p.grad = torch.ones_like(p)
        optimizer.step()
    torch.testing.assert_close(parameter, clone, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cls,device,dtype",
    [
        (Riemannion, "cpu", torch.float16),
        (Riemannion, "cpu", torch.bfloat16),
        (RiemannionFast, "cpu", torch.float16),
        (RiemannionFast, "cpu", torch.bfloat16),
        pytest.param(
            RiemannionFast,
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_lora_resume_keeps_geometry_and_next_update(cls, device, dtype):
    torch.manual_seed(15)
    A = torch.nn.Parameter(torch.randn(4, 24, device=device, dtype=dtype))
    B = torch.nn.Parameter(torch.zeros(32, 4, device=device, dtype=dtype))
    init_manifold_(A, B, init_scale=0.01)
    opt = cls([dict(params=[A, B], lora_pair=True)], lr=0.001)
    target = torch.randn(32, 24, device=device)

    def step(a, b, optimizer):
        optimizer.zero_grad()
        (b.float() @ a.float() - target).square().mean().backward()
        optimizer.step()

    step(A, B, opt)
    saved = copy.deepcopy(opt.state_dict())
    A2, B2 = [torch.nn.Parameter(p.detach().clone()) for p in (A, B)]
    if device == "cuda":
        bucket = opt._buckets[4][0]
        assert (
            opt.state[B]["U"].untyped_storage().data_ptr() == bucket.U.untyped_storage().data_ptr()
        )
    resumed = cls([dict(params=[A2, B2], lora_pair=True)], lr=0.001)
    resumed.load_state_dict(saved)
    for key in ("U", "V", "sigma", "mC", "mUp", "mVp"):
        assert resumed.state[B2][key].dtype == torch.float32
        torch.testing.assert_close(resumed.state[B2][key], opt.state[B][key], rtol=0, atol=0)
    step(A, B, opt)
    step(A2, B2, resumed)
    assert resumed.state_dict()["state"][1]["step"] == 2
    torch.testing.assert_close(B.float() @ A.float(), B2.float() @ A2.float(), rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rank", [4, 32])
def test_cuda_fast_step_matches_reference_at_small_and_large_rank(rank):
    torch.manual_seed(40)
    A = torch.nn.Parameter(torch.randn(rank, 128, device="cuda"))
    B = torch.nn.Parameter(torch.zeros(192, rank, device="cuda"))
    init_manifold_(A, B, init_scale=0.01)
    A2, B2 = [torch.nn.Parameter(p.detach().clone()) for p in (A, B)]
    target = torch.randn(192, 128, device="cuda")
    for a, b, cls in [(A, B, Riemannion), (A2, B2, RiemannionFast)]:
        optimizer = cls([dict(params=[a, b], lora_pair=True)], lr=0.001)
        (b @ a - target).square().mean().backward()
        optimizer.step()
    error = ((B @ A) - (B2 @ A2)).norm() / (B @ A).norm()
    assert error < 2e-3
