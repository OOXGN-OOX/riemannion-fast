"""Single-step equivalence and trajectory checks on synthetic LoRA factors.

Synchronize factors and momentum before comparing individual steps. Compare
B @ A and the ambient momentum because SVD signs can differ between backends.
"""

import copy

import pytest
import torch

import riemannion_fast as fast
from riemannion import Riemannion, init_manifold_
from riemannion_fast import RiemannionFast, _fused, _gram, _HAS_TRITON

DEV = "cuda" if torch.cuda.is_available() else "cpu"
USE_TRITON = _HAS_TRITON


# ------------------------------------------------------------------ helpers


def make_pairs(shapes, device=DEV, dtype=torch.float32, seed=0, init_scale=1e-3):
    g = torch.Generator()
    g.manual_seed(seed)
    pairs = []
    for m, n, r in shapes:
        A = torch.nn.Parameter((torch.randn(r, n, generator=g) * 0.1).to(device, dtype))
        B = torch.nn.Parameter(torch.zeros(m, r, device=device, dtype=dtype))
        init_manifold_(A, B, init_scale, generator=g)
        pairs.append((A, B))
    return pairs


def clone_pairs(pairs):
    return [
        (torch.nn.Parameter(A.detach().clone()), torch.nn.Parameter(B.detach().clone()))
        for A, B in pairs
    ]


def opt_for(pairs, cls, **kw):
    groups = [{"params": [A, B], "lora_pair": True} for A, B in pairs]
    if cls is RiemannionFast:
        kw.setdefault("use_triton", USE_TRITON)
    return cls(groups, **kw)


def grads_like(pairs, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    out = []
    for A, B in pairs:
        out.append(
            (
                torch.randn(A.shape, generator=g).to(A.device, A.dtype),
                torch.randn(B.shape, generator=g).to(B.device, B.dtype),
            )
        )
    return out


def set_grads(pairs, grads, skip=()):
    for i, ((A, B), (gA, gB)) in enumerate(zip(pairs, grads)):
        A.grad = None if i in skip else gA.clone()
        B.grad = None if i in skip else gB.clone()


def X_of(A, B):
    return B.detach().float() @ A.detach().float()


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def sync_fast_from_ref(o_ref, o_fast, p_ref, p_fast):
    """Copy the reference state to the fast path."""
    if not o_fast._can_batch():
        o_fast.load_state_dict(o_ref.state_dict())
        return
    for (Ar, Br), (Af, Bf) in zip(p_ref, p_fast):
        Af.data.copy_(Ar.data)
        Bf.data.copy_(Br.data)
    if o_fast._buckets is None:
        with torch.no_grad():
            o_fast._build_buckets()
    ref_state = {id(Bf): o_ref.state.get(Br) for (Ar, Br), (Af, Bf) in zip(p_ref, p_fast)}
    for buckets in o_fast._buckets.values():
        for bk in buckets:
            for i, (_A, B) in enumerate(bk.pairs):
                st = ref_state.get(id(B))
                if st and "U" in st:
                    bk.step[i] = st["step"]
                    bk.U[i] = st["U"]
                    bk.sigma[i] = st["sigma"]
                    bk.V[i] = st["V"]
                    bk.mC[i] = st["mC"]
                    bk.mUp[i] = st["mUp"]
                    bk.mVp[i] = st["mVp"]


def momentum_matrix(st):
    U, V = st["U"], st["V"]
    return U @ st["mC"] @ V.mT + st["mUp"] @ V.mT + U @ st["mVp"].mT


def fast_states(o_fast, p_fast):
    o_fast._export_states()
    return [o_fast.state[B] for _A, B in p_fast]


# -------------------------------------------------------------- unit: triton


def test_kernels_unit():
    """Exercise strided Gram products and fused updates."""
    if DEV != "cuda" or not USE_TRITON:
        pytest.skip("CUDA and Triton required")
    g = torch.Generator()
    g.manual_seed(0)
    for b, M, r, s in [(3, 1000, 16, 16), (2, 517, 8, 4), (5, 64, 4, 16), (1, 9216, 16, 16)]:
        X = torch.randn(b, M, r, generator=g).to(DEV)
        Y = torch.randn(b, M, s, generator=g).to(DEV)
        got = _gram(X, Y, True)
        want = X.mT @ Y
        assert rel(got, want) < 1e-5, f"gram {b, M, r, s}: rel={rel(got, want):.1e}"

        Z = torch.randn(b, r, M, generator=g).to(DEV)
        got = _gram(Z.mT, Y, True)
        want = Z @ Y
        assert rel(got, want) < 1e-5, f"gram strided {b, M, r, s}"
    for dt in (torch.float32, torch.bfloat16):
        b, M, r = 3, 700, 16
        mom = torch.randn(b, M, r, generator=g).to(DEV)
        gg = torch.randn(b, M, r, generator=g).to(DEV, dt)
        sc = torch.rand(b, r, generator=g).to(DEV) + 0.5
        U1 = torch.randn(b, M, r, generator=g).to(DEV)
        S1 = torch.randn(b, r, r, generator=g).to(DEV)
        U2 = torch.randn(b, M, r, generator=g).to(DEV)
        S2 = torch.randn(b, r, r, generator=g).to(DEV)
        out = torch.empty(b, M, r, device=DEV)
        _fused(
            out,
            M,
            r,
            mom=mom,
            beta=0.9,
            g=gg,
            scale=sc,
            m1=U1,
            s1=S1.mT,
            alpha1=-1.0,
            m2=U2,
            s2=S2,
            alpha2=2.0,
            use_triton=True,
        )
        want = 0.9 * mom + gg.float() * sc.unsqueeze(1) - U1 @ S1.mT + 2.0 * (U2 @ S2)
        assert rel(out, want) < 1e-5, f"fused all-terms dt={dt}: rel={rel(out, want):.1e}"

        outT = torch.empty(b, r, M, device=DEV, dtype=torch.bfloat16)
        _fused(outT.mT, M, r, g=U1, scale=sc, use_triton=True)
        wantT = (U1 * sc.unsqueeze(1)).mT.to(torch.bfloat16)
        assert rel(outT.float(), wantT.float()) < 1e-2, "fused bf16 transposed out"


# ------------------------------------------------- step-map equivalence


def _step_map_case(shapes, dtype, steps, tol_x, tol_m, seed, lr=0.02, wd=0.00316):
    """Synchronize before each update and compare in ambient coordinates."""
    p_ref = make_pairs(shapes, dtype=dtype, seed=seed)
    p_fast = clone_pairs(p_ref)
    o_ref = opt_for(p_ref, Riemannion, lr=lr, momentum=0.9, weight_decay=wd)
    o_fast = opt_for(p_fast, RiemannionFast, lr=lr, momentum=0.9, weight_decay=wd)
    worst_x = worst_s = worst_m = 0.0
    for t in range(steps):
        sync_fast_from_ref(o_ref, o_fast, p_ref, p_fast)
        grads = grads_like(p_ref, seed=seed * 1000 + t)
        set_grads(p_ref, grads)
        set_grads(p_fast, grads)
        o_ref.step()
        o_fast.step()
        sts = fast_states(o_fast, p_fast)
        for (Ar, Br), (Af, Bf), stf in zip(p_ref, p_fast, sts):
            str_ = o_ref.state[Br]
            worst_x = max(worst_x, rel(X_of(Af, Bf), X_of(Ar, Br)))
            worst_s = max(worst_s, rel(stf["sigma"], str_["sigma"]))
            worst_m = max(worst_m, rel(momentum_matrix(stf), momentum_matrix(str_)))
    assert worst_x < tol_x, f"adapter error {worst_x:.2e}"
    assert worst_s < tol_x, f"spectrum error {worst_s:.2e}"
    assert worst_m < tol_m, f"momentum error {worst_m:.2e}"
    return worst_x, worst_s, worst_m


def test_step_map_fp32():

    _step_map_case(
        shapes=((40, 30, 4), (64, 48, 8), (64, 48, 8), (33, 57, 8), (72, 60, 24)),
        dtype=torch.float32,
        steps=30,
        tol_x=1e-3,
        tol_m=1e-2,
        seed=1,
    )


def test_step_map_bf16():
    if DEV != "cuda":
        pytest.skip("CUDA required")
    _step_map_case(
        shapes=((96, 64, 16), (96, 64, 16), (48, 80, 16)),
        dtype=torch.bfloat16,
        steps=20,
        tol_x=1e-2,
        tol_m=5e-2,
        seed=3,
    )


@pytest.mark.skipif(DEV != "cuda", reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_high_rank_step_map(dtype):
    _step_map_case(
        shapes=((256, 192, 64), (256, 192, 64), (192, 256, 48)),
        dtype=dtype,
        steps=4,
        tol_x=1e-3 if dtype == torch.float32 else 1e-2,
        tol_m=1e-2 if dtype == torch.float32 else 5e-2,
        seed=5,
        lr=1e-4,
    )


def test_step_map_realistic():
    """A subset of large projection sizes in BF16."""
    if DEV != "cuda":
        pytest.skip("CUDA required")
    shapes = [
        (8192, 2560, 16),
        (1024, 2560, 16),
        (2560, 4096, 16),
        (12288, 2560, 16),
        (9216, 2560, 16),
        (2560, 9216, 16),
        (9216, 2560, 16),
        (1024, 2560, 16),
    ]
    _step_map_case(shapes, dtype=torch.bfloat16, steps=3, tol_x=1e-2, tol_m=5e-2, seed=17, lr=1e-4)


# --------------------------------------------------------- semantics


def test_missing_grads_semantics():
    """Skip whole pairs and supply only one factor gradient for another pair."""
    shapes = ((40, 30, 4), (40, 30, 4), (40, 30, 4))
    p_ref = make_pairs(shapes, seed=5)
    p_fast = clone_pairs(p_ref)
    o_ref = opt_for(p_ref, Riemannion, lr=0.02)
    o_fast = opt_for(p_fast, RiemannionFast, lr=0.02)
    for t in range(6):
        sync_fast_from_ref(o_ref, o_fast, p_ref, p_fast)
        skip = {t % 3}
        before = [(A.detach().clone(), B.detach().clone()) for A, B in p_fast]
        grads = grads_like(p_ref, seed=500 + t)
        set_grads(p_ref, grads, skip=skip)
        set_grads(p_fast, grads, skip=skip)

        half = (t + 1) % 3
        p_ref[half][0].grad = None
        p_fast[half][0].grad = None
        o_ref.step()
        o_fast.step()
        for i, ((Ar, Br), (Af, Bf)) in enumerate(zip(p_ref, p_fast)):
            if i in skip:
                assert torch.equal(Af.detach(), before[i][0]) and torch.equal(
                    Bf.detach(), before[i][1]
                ), f"inactive pair {i} changed"
            else:
                r_ = rel(X_of(Af, Bf), X_of(Ar, Br))
                assert r_ < 1e-3, f"active pair {i}: {r_:.2e}"
    for st_fast, (_A, B_ref) in zip(fast_states(o_fast, p_fast), p_ref):
        assert st_fast["step"] == o_ref.state[B_ref]["step"], "incorrect active step count"


def test_heterogeneous_param_groups():
    """Same shape and rank, different learning rates, momentum and decay."""
    p_ref = make_pairs(((64, 48, 8), (64, 48, 8)), seed=6)
    p_fast = clone_pairs(p_ref)
    settings = ((0.01, 0.8, 0.0), (0.03, 0.95, 0.01))

    def groups(pairs):
        return [
            {
                "params": [A, B],
                "lora_pair": True,
                "lr": lr,
                "momentum": momentum,
                "weight_decay": wd,
            }
            for (A, B), (lr, momentum, wd) in zip(pairs, settings)
        ]

    o_ref = Riemannion(groups(p_ref), lr=0.02)
    o_fast = RiemannionFast(groups(p_fast), lr=0.02, use_triton=USE_TRITON)
    grads = grads_like(p_ref, seed=600)
    set_grads(p_ref, grads)
    set_grads(p_fast, grads)
    o_ref.step()
    o_fast.step()
    for (Ar, Br), (Af, Bf) in zip(p_ref, p_fast):
        assert rel(X_of(Af, Bf), X_of(Ar, Br)) < 1e-3


def test_mixed_lora_and_adamw_groups():
    """An AdamW group may precede the LoRA groups."""
    pair_ref = make_pairs(((64, 48, 8),), seed=25)[0]
    pair_fast = clone_pairs([pair_ref])[0]
    plain_ref = torch.nn.Parameter(torch.randn(37, device=DEV))
    plain_fast = torch.nn.Parameter(plain_ref.detach().clone())

    def groups(pair, plain):
        A, B = pair
        return [
            {"params": [plain], "lr": 0.004, "weight_decay": 0.02},
            {
                "params": [A, B],
                "lora_pair": True,
                "lr": 0.02,
                "momentum": 0.9,
                "weight_decay": 0.00316,
            },
        ]

    o_ref = Riemannion(groups(pair_ref, plain_ref), lr=0.01)
    o_fast = RiemannionFast(groups(pair_fast, plain_fast), lr=0.01, use_triton=USE_TRITON)
    grads = grads_like([pair_ref], seed=2500)[0]
    pair_ref[0].grad, pair_ref[1].grad = grads[0].clone(), grads[1].clone()
    pair_fast[0].grad, pair_fast[1].grad = grads[0].clone(), grads[1].clone()
    plain_grad = torch.randn_like(plain_ref)
    plain_ref.grad = plain_grad.clone()
    plain_fast.grad = plain_grad.clone()
    o_ref.step()
    o_fast.step()
    assert rel(X_of(*pair_fast), X_of(*pair_ref)) < 1e-3
    assert torch.allclose(plain_fast, plain_ref, rtol=1e-6, atol=1e-7)


def test_rank_deficient_grad():
    """Calibrate the error bound with a perturbed reference on a near-singular step."""
    shapes = ((48, 36, 6),)
    p_ref = make_pairs(shapes, seed=7)
    p_fast = clone_pairs(p_ref)
    p_ctrl = clone_pairs(p_ref)
    o_ref = opt_for(p_ref, Riemannion, lr=0.02)
    o_fast = opt_for(p_fast, RiemannionFast, lr=0.02)
    o_ctrl = opt_for(p_ctrl, Riemannion, lr=0.02)
    for t in range(8):
        sync_fast_from_ref(o_ref, o_fast, p_ref, p_fast)
        for (Ar, Br), (Ac, Bc) in zip(p_ref, p_ctrl):
            Ac.data.copy_(Ar.data)
            Bc.data.copy_(Br.data)
            if Br in o_ref.state:
                o_ctrl.state[Bc] = {
                    k: (v.clone() if torch.is_tensor(v) else v) for k, v in o_ref.state[Br].items()
                }
        g = torch.Generator()
        g.manual_seed(700 + t)
        gA = torch.zeros(6, 36)
        gA[0] = torch.randn(36, generator=g)
        gA = gA.to(DEV)
        gB = torch.zeros(48, 6, device=DEV)
        for A, B in (p_ref[0], p_fast[0]):
            A.grad, B.grad = gA.clone(), gB.clone()
        p_ctrl[0][0].grad = gA.clone() * (1 + 1e-6)
        p_ctrl[0][1].grad = gB.clone()
        o_ref.step()
        o_fast.step()
        o_ctrl.step()
        Xf, Xr = X_of(*p_fast[0]), X_of(*p_ref[0])
        assert torch.isfinite(Xf).all(), "non-finite update"
        r_fast = rel(Xf, Xr)
        r_ctrl = rel(X_of(*p_ctrl[0]), Xr)
        tol = max(1e-3, 40 * r_ctrl)
        assert r_fast < tol, (
            f"t={t}: rank-deficient rel={r_fast:.2e} > tol={tol:.2e} (ctrl={r_ctrl:.2e})"
        )


# ------------------------------------------------------- functional (solo)


def test_orthonormality_drift(steps=300):
    """Check long-run orthogonality and tangency."""
    p = make_pairs(((60, 44, 8),), seed=9)
    o = opt_for(p, RiemannionFast, lr=0.03)
    for t in range(steps):
        set_grads(p, grads_like(p, seed=900 + t))
        o.step()
    st = fast_states(o, p)[0]
    r = st["U"].shape[1]
    eye = torch.eye(r, device=st["U"].device)
    ortho_u = float((st["U"].mT @ st["U"] - eye).abs().max())
    ortho_v = float((st["V"].mT @ st["V"] - eye).abs().max())
    tang = float((st["U"].mT @ st["mUp"]).abs().max() / (st["mUp"].norm() + 1e-30))
    assert ortho_u < 1e-5 and ortho_v < 1e-5, f"orthogonality drift: {ortho_u:.1e}/{ortho_v:.1e}"
    assert tang < 1e-5, f"tangency error {tang:.1e}"


def test_convergence_toy():
    """Compare the final loss with the best rank-r approximation."""
    torch.manual_seed(0)
    m, n, r, s = 40, 30, 4, 2.0
    T = (torch.randn(m, 8) @ torch.randn(8, n) / 8).to(DEV)
    torch.manual_seed(1)
    A = torch.nn.Parameter((torch.randn(r, n) * 0.1).to(DEV))
    B = torch.nn.Parameter(torch.zeros(m, r, device=DEV))
    g = torch.Generator()
    g.manual_seed(7)
    init_manifold_(A, B, 1e-6, generator=g)
    opt = opt_for([(A, B)], RiemannionFast, lr=0.03, momentum=0.9, weight_decay=0.0)
    lr0, steps = 0.03, 400
    for t in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr0 * (1 - t / steps)
        opt.zero_grad()
        loss = 0.5 * ((s * B @ A - T) ** 2).mean()
        loss.backward()
        opt.step()
    Ut, St, Vth = torch.linalg.svd(T)
    T_r = Ut[:, :r] @ torch.diag(St[:r]) @ Vth[:r]
    loss_star = float(0.5 * ((T_r - T) ** 2).mean())
    final = float(loss.detach())
    assert final < loss_star * 1.10 + 1e-8, f"loss {final:.6f} vs optimum {loss_star:.6f}"
    sv = torch.linalg.svdvals(X_of(A, B))
    assert int((sv > sv[0] * 1e-5).sum()) == r, f"rank drift: {sv[: r + 2].tolist()}"


def test_gauge_invariance():
    """Check invariance at intermediate steps as well as convergence."""
    torch.manual_seed(1)
    r, n, m = 4, 30, 40
    A0 = torch.randn(r, n) * 0.1
    T = (torch.randn(m, 8) @ torch.randn(8, n) / 8).to(DEV)

    def make(gauge=None):
        A = torch.nn.Parameter(A0.clone().to(DEV))
        B = torch.nn.Parameter(torch.zeros(m, r, device=DEV))
        g = torch.Generator()
        g.manual_seed(7)
        init_manifold_(A, B, 1e-6, generator=g)
        if gauge is not None:
            B.data = B.data @ gauge.to(DEV)
            A.data = torch.linalg.solve(gauge.to(DEV), A.data)
        return A, B

    def run(A, B):
        opt = opt_for([(A, B)], RiemannionFast, lr=0.03, momentum=0.9, weight_decay=0.0)
        trajectory = {}
        for t in range(400):
            opt.param_groups[0]["lr"] = 0.03 * (1 - t / 400)
            opt.zero_grad()
            (0.5 * ((2.0 * B @ A - T) ** 2).mean()).backward()
            opt.step()
            if t + 1 in (1, 10, 100, 400):
                trajectory[t + 1] = X_of(A, B)
        return trajectory, float((0.5 * ((2.0 * B @ A - T) ** 2).mean()).detach())

    S = torch.tensor([[2.0, 0.3, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.7, -0.2], [0, 0, 0, 0.8]])
    X1, _ = run(*make())
    X2, _ = run(*make(gauge=S))
    for step in X1:
        r_ = rel(X1[step], X2[step])
        assert r_ < 1e-2, f"gauge error at step {step}: {r_:.2e}"


def test_determinism():
    """Replay identical inputs twice."""
    outs = []
    for _ in range(2):
        p = make_pairs(((96, 64, 16), (48, 80, 16)), seed=11)
        o = opt_for(p, RiemannionFast, lr=0.02)
        for t in range(5):
            set_grads(p, grads_like(p, seed=1100 + t))
            o.step()
        outs.append([(A.detach().clone(), B.detach().clone()) for A, B in p])
    for (A1, B1), (A2, B2) in zip(*outs):
        assert torch.equal(A1, A2) and torch.equal(B1, B2), "non-deterministic update"


def test_state_dict_roundtrip():
    """Restore a checkpoint and continue bit for bit."""
    p1 = make_pairs(((64, 48, 8), (40, 30, 4)), seed=13)
    o1 = opt_for(p1, RiemannionFast, lr=0.02)
    for t in range(5):
        set_grads(p1, grads_like(p1, seed=1300 + t))
        o1.step()
    sd = o1.state_dict()
    p2 = clone_pairs(p1)
    o2 = opt_for(p2, RiemannionFast, lr=0.02)
    o2.load_state_dict(sd)
    for t in range(5, 10):
        grads = grads_like(p1, seed=1300 + t)
        set_grads(p1, grads)
        set_grads(p2, grads)
        o1.step()
        o2.step()
    for (A1, B1), (A2, B2) in zip(p1, p2):
        assert torch.equal(A1.detach(), A2.detach()) and torch.equal(B1.detach(), B2.detach()), (
            "checkpoint mismatch"
        )


def test_live_param_groups_after_replacement():
    """Read scheduler updates even after replacing the group dictionaries."""
    p = make_pairs(((64, 48, 8),), device=DEV, seed=21)
    o = opt_for(p, RiemannionFast, lr=1e-12, momentum=0.9, weight_decay=0.0)
    with torch.no_grad():
        o._build_buckets()

    o.param_groups = [dict(group, lr=0.02) for group in o.param_groups]
    set_grads(p, grads_like(p, seed=2100))
    before = X_of(*p[0]).clone()
    live = o._live_group_map()
    o._step_r_group(8, o._buckets[8], live)
    delta = float((X_of(*p[0]) - before).norm())
    assert delta > 1e-5, f"stale learning rate: delta={delta:.2e}"


def test_load_rebuilds_existing_buckets():
    """Rebuild buckets only on the batched path."""
    p = make_pairs(((64, 48, 8),), device=DEV, seed=22)
    o = opt_for(p, RiemannionFast, lr=0.02)
    set_grads(p, grads_like(p, seed=2200))
    o.step()
    if not o._can_batch():
        o.load_state_dict(o.state_dict())
        assert o._buckets is None
        assert o.state[p[0][1]]["step"] == 1
        return
    old_bucket = o._buckets[8][0]
    sd = o.state_dict()
    o.load_state_dict(sd)
    assert o._buckets[8][0] is not old_bucket, "stale bucket"
    assert o._bucket_pair_keys(o._buckets) == set(o._live_group_map()), "bucket parameter mismatch"


# High-rank kernels and core decompositions


@pytest.mark.parametrize("workers", [False, 0, -2, 1.5])
def test_invalid_worker_count_rejected_before_initialization(workers):
    with pytest.raises(ValueError, match="svd_workers"):
        fast.RiemannionFast([torch.nn.Parameter(torch.ones(1))], svd_workers=workers)
    with pytest.raises(ValueError, match="svd_workers"):
        fast.riemannion_for_peft(torch.nn.Module(), svd_workers=workers)


@pytest.mark.parametrize("batch,width", [(7, 64), (19, 64), (25, 128)])
def test_parallel_svd_layout_and_order(batch, width):
    k = torch.randn(batch, width, width, generator=torch.Generator().manual_seed(7))
    k[3].zero_()
    k[5, 1:] = 0
    original = k.clone()
    serial = fast._svd_cpu_batch(k, 1)
    parallel = fast._svd_cpu_batch(k, 3)
    u, s, vh = parallel
    assert [x.stride() for x in parallel] == [x.stride() for x in serial]
    torch.testing.assert_close(s, serial[1])
    torch.testing.assert_close((u * s.unsqueeze(-2)) @ vh, original, rtol=2e-5, atol=1e-5)
    assert torch.equal(k, original)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fast._HAS_TRITON, reason="CUDA and Triton required"
)
@pytest.mark.parametrize("rank", [48, 64])
def test_two_product_tile_strides_and_tail(rank):
    torch.manual_seed(rank)
    b, m = 3, 257
    x, y = [torch.randn(b, m, rank, device="cuda") for _ in range(2)]
    core = torch.randn(b, 2 * rank, 2 * rank, device="cuda")
    for mat in (core, core.mT):
        s1, s2 = mat[:, :rank, :rank], mat[:, rank:, :rank]
        out = torch.empty_like(x)
        fast._fused(out, m, rank, m1=x, s1=s1, m2=y, s2=s2, use_triton=True)
        with fast._fp32_matmul():
            expected = x @ s1 + y @ s2
        assert (out - expected).norm() < 1e-5 * expected.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("triton", [False, True])
def test_parallel_resume_matches_serial_cuda(triton):
    if triton and not fast._HAS_TRITON:
        pytest.skip("Triton required")
    torch.manual_seed(19)
    pairs = []
    for _ in range(17):
        a = torch.nn.Parameter(torch.randn(64, 144, device="cuda"))
        b = torch.nn.Parameter(torch.zeros(192, 64, device="cuda"))
        init_manifold_(a, b, init_scale=0.1)
        pairs.append((a, b))

    def optimizer(params, workers):
        groups = [dict(params=[a, b], lora_pair=True) for a, b in params]
        return fast.RiemannionFast(groups, use_triton=triton, svd_workers=workers)

    serial = optimizer(pairs, 1)
    for a, b in pairs:
        a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
    serial.step()
    clones = copy.deepcopy(pairs)
    parallel = optimizer(clones, 3)
    parallel.load_state_dict(copy.deepcopy(serial.state_dict()))
    for _ in range(2):
        for (a, b), (a2, b2) in zip(pairs, clones):
            a.grad = a2.grad = torch.randn_like(a)
            b.grad = b2.grad = torch.randn_like(b)
        serial.step()
        parallel.step()
        for (a, b), (a2, b2) in zip(pairs, clones):
            torch.testing.assert_close(b @ a, b2 @ a2, rtol=1e-5, atol=1e-7)
        for key in ["sigma", "mC", "mUp", "mVp"]:
            left = [v[key] for v in serial.state_dict()["state"].values() if key in v]
            right = [v[key] for v in parallel.state_dict()["state"].values() if key in v]
            assert len(left) == len(right) == len(pairs)
            torch.testing.assert_close(torch.stack(left), torch.stack(right))


@pytest.mark.parametrize("workers", [1, 3])
def test_packed_pair_preserves_retraction(workers):
    torch.manual_seed(2)
    b, r = 25, 32
    k = torch.randn(b, 2 * r, 2 * r)
    k[:, r:, r:] = 0
    k[1] = 0
    sig = torch.rand(b, r).sort(descending=True).values
    args = (k, sig, 1e-3, 0.01, 1e-8)
    expected = fast._retract_core(*args)
    result = fast._packed_retraction(*args, workers)

    def product(parts):
        p, s, q = parts
        return (p * s[:, None, :]) @ q

    torch.testing.assert_close(result[1], expected[1])
    torch.testing.assert_close(product(result), product(expected), atol=2e-6, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fast._HAS_TRITON, reason="CUDA and Triton required"
)
@pytest.mark.parametrize("r", [32, 48, 64])
def test_grouped_gram_with_tail_and_output_view(r):
    torch.manual_seed(r)
    x = torch.randn(5, r, 1287, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(5, 1287, r, device="cuda")
    storage = torch.full((7, r, r), -1.0, device="cuda")
    out = storage[1:-1]
    result = fast._gram(x.mT, y, True, out=out)
    with fast._fp32_matmul():
        expected = x.float() @ y
    assert result.data_ptr() == out.data_ptr()
    assert (out - expected).norm() < 1e-5 * expected.norm()
    assert torch.equal(out, fast._gram(x.mT, y, True))
    assert (storage[[0, -1]] == -1).all()
