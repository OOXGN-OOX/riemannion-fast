"""Riemannion: риманов Muon для LoRA на многообразии матриц фиксированного ранга.

По статье "LoRA meets Riemannion: Muon Optimizer for Parametrization-independent
Low-Rank Adapters" (ICLR 2026, arXiv:2507.12142).

Идея: оптимизируются не факторы A и B по отдельности (как AdamW/AdaMuon), а сама
матрица адаптера X = B@A как точка многообразия M_r матриц ранга r. Это убирает
неоднозначность факторизации (X = (BS)(S^-1 A) для любой обратимой S): шаг зависит
только от X, а не от координат факторов. В статье факторный Muon проигрывал Adam
на ~4 п.п., Riemannion обходил Adam (88.1 vs 87.1 на Llama-3-8B commonsense).

Один шаг (Algorithm статьи, приближённый Ortho):
  1. риманов градиент  G  = P_{T_X}(grad f)      - проекция на касательное пространство;
  2. momentum          M  = beta*M~ + G          - heavy ball; M~ - momentum, перенесённый
                                                   (transport) в текущую точку;
  3. Muon-шаг          D  = P_{T_X}(Ortho(M))    - ортогонализация через SVD ядра 2r x 2r;
  4. retraction        X+ = SVD_r(X*(1-lr*wd) - lr*D)  - усечённое SVD, ранг сохраняется.

Всё считается в факторизованном виде: полная матрица m x n нигде не материализуется,
стоимость шага O((m+n)r^2 + r^3). Вся геометрия (QR/SVD) - в fp32, независимо от
dtype весов и градиентов.

Внутреннее представление точки: X = U diag(sigma) V^T; в LoRA-веса записывается
сбалансированная факторизация B = U diag(sqrt(sigma)), A = diag(sqrt(sigma)) V^T -
forward peft не меняется, LoRA-scaling (alpha/r) прозрачен (входит в loss).

Гиперпараметры статьи (Llama-3-8B, LoRA r=16): lr=1e-4, momentum=0.9, wd=0.00316.
LR-клиппинг трейнера (глобальный clip_grad_norm) геометрию не ломает: он умножает
все градиенты на один скаляр, что эквивалентно скалярному масштабу римановa градиента.

Ограничение метода: многообразие фиксированного ранга не содержит нуля, поэтому
стандартная инициализация LoRA (B=0) на нём невозможна. riemannion_for_peft()
ставит точку с крошечными сингулярными значениями (init_scale): возмущение модели
ничтожно, а первый же retraction поворачивает подпространства в топ-r направлений
градиента (дешёвый аналог LOI из статьи).

1D и прочие не-LoRA параметры (если попадут в обучение) идут через обычный AdamW.
"""
import math
from contextlib import contextmanager

import torch
from torch.optim.optimizer import Optimizer


@contextmanager
def _geometry_fp32():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _balanced_grads(A, B, U, sigma, V, gA, gB):
    """Перенос градиентов исходных факторов в сбалансированный базис SVD.

    B = U H, A = K Vᵀ. Решаем Hᵀ (Uᵀ G) = gA и K (G V)ᵀ = gBᵀ
    сразу для одной пары или батча, без построения полной матрицы G.
    """
    sq = sigma.sqrt()
    UtG = torch.linalg.solve(B.float().mT @ U, gA.float())
    GV = torch.linalg.solve(A.float() @ V, gB.float().mT).mT
    return sq.unsqueeze(-1) * UtG, GV * sq.unsqueeze(-2)


def _qr(x):
    return torch.linalg.qr(x, mode="reduced")


def _orth_complement(Y, U):
    """Ортонормированный базис Q проекции Y на дополнение span(U) и R: Y_perp = Q R.

    Двойная проекция ("twice is enough"): при почти нулевых столбцах Y обычный QR
    возвращает произвольный базис, не ортогональный U, и точка теряет
    ортонормированность - повторная очистка убирает дрейф."""
    Y = Y - U @ (U.mT @ Y)
    Q, R = _qr(Y)
    Q = Q - U @ (U.mT @ Q)
    Q, R2 = _qr(Q)
    return Q, R2 @ R


@torch.no_grad()
def _factor_point(B32, A32, floor):
    """(U, sigma, V) точки X = B@A: QR узких факторов + SVD ядра r x r."""
    Qb, Rb = _qr(B32)
    Qa, Ra = _qr(A32.T)
    P, S, Wh = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ P, S.clamp_min(floor), Qa @ Wh.T


@torch.no_grad()
def init_manifold_(wA, wB, init_scale=1e-6, generator=None):
    """Ставит X = B@A на многообразие ранга r с сингулярными значениями init_scale.

    Подпространство V берётся из имеющейся (kaiming) инициализации A - оно уже
    случайное полного ранга; U - случайное ортонормированное. Возмущение модели
    ~init_scale по спектральной норме, т.е. практически ноль."""
    m, r = wB.shape
    g = torch.randn(m, r, generator=generator, dtype=torch.float32)
    U0, _ = _qr(g.to(wB.device))
    Qa, _ = _qr(wA.detach().float().T)
    sq = math.sqrt(init_scale)
    wB.data.copy_((U0 * sq).to(wB.dtype))
    wA.data.copy_((sq * Qa.T).to(wA.dtype))



@torch.no_grad()
def _set_lora_factors_(wA, wB, left=None, right=None):
    wA.zero_(); wB.zero_()
    if left is not None: wB[:, :left.shape[1]].copy_(left.to(wB.device, wB.dtype))
    if right is not None: wA[:right.shape[1]].copy_(right.T.to(wA.device, wA.dtype))


def loi_initialize_peft(model, backward, *, adapter="default", oversampling=None,
                        power_iterations=1, alpha=None, seed=None, verbose=True):
    """Algorithm 3 LOI (BackPropRSVD + Theorem 5.1); backward - колбэк loss.backward().

    Вся линейная алгебра (omega/Y/Z, QR, SVD) живёт на CPU в fp32: матрицы узкие
    (n x ~3r), CPU-фактаризации мгновенны, а VRAM занимает только сам backward -
    пик по памяти совпадает с обычным шагом обучения."""
    pairs = list(_iter_lora_pairs(model, adapter, require_grad=True))
    if not pairs or not callable(backward): raise ValueError("LOI needs LoRA pairs and a backward callback")
    if power_iterations < 0: raise ValueError("power_iterations must be non-negative")
    for name, a, b, scale in pairs:
        r = a.shape[0]
        if a.ndim != 2 or b.ndim != 2 or b.shape[1] != r or min(a.shape[1], b.shape[0]) < 2*r or not scale:
            raise ValueError(f"invalid LOI LoRA pair: {name}")
    # копии для отката - на CPU, чтобы не удваивать LoRA-веса в VRAM
    saved = [(a.detach().clone().cpu(), b.detach().clone().cpu()) for _, a, b, _ in pairs]
    def clear(): model.zero_grad(set_to_none=True)
    try:
        omega = {}
        for name, a, b, _ in pairs:
            r, n = a.shape; p = r if oversampling is None else oversampling; gen = None
            if seed is not None:
                gen = torch.Generator(); gen.manual_seed(seed + sum(name.encode()))
            omega[name] = torch.randn(n, min(n, b.shape[0], 2*r+p), dtype=torch.float32, generator=gen)
        def mul(vecs, side):
            out = {name: [] for name, *_ in pairs}; width = min(a.shape[0] for _, a, _, _ in pairs)
            n_passes = math.ceil(max(v.shape[1] for v in vecs.values()) / width) if vecs else 1
            pass_idx = 1
            for start in range(0, max(v.shape[1] for v in vecs.values()), width):
                if verbose:
                    print(f"  -> Gradient pass {pass_idx}/{n_passes}...")
                pass_idx += 1
                active = {name: v[:, start:start+width] for name, v in vecs.items() if start < v.shape[1]}
                clear()
                for name, a, b, _ in pairs:
                    x = active.get(name); _set_lora_factors_(a, b, x if side == "left" else None, x if side == "right" else None)
                backward()
                for name, a, b, scale in pairs:
                    x = active.get(name)
                    if x is None: continue
                    g = b.grad if side == "right" else a.grad
                    if g is None: raise RuntimeError(
                        f"LOI: нет градиента для {name} - слой не участвовал в forward. "
                        "Для vision/projector-слоёв LOI-примеры должны содержать картинки.")
                    z = g[:, :x.shape[1]] if side == "right" else g[:x.shape[1]].T
                    out[name].append(z.detach().float().div(float(scale)).cpu())
                clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # батчи переменной формы фрагментируют аллокатор
            return {name: torch.cat(xs, 1) for name, xs in out.items()}
        if verbose: print("LOI: Initial right pass...")
        Y = {name: _qr(x)[0] for name, x in mul(omega, "right").items()}
        for i in range(power_iterations):
            if verbose: print(f"LOI: Power iteration {i+1}/{power_iterations} (left)...")
            Z = {name: _qr(x)[0] for name, x in mul(Y, "left").items()}
            if verbose: print(f"LOI: Power iteration {i+1}/{power_iterations} (right)...")
            Y = {name: _qr(x)[0] for name, x in mul(Z, "right").items()}
        if verbose: print("LOI: Final left pass and SVD projection...")
        GTY = mul(Y, "left")
        for name, a, b, scaling in pairs:
            r = a.shape[0]; uh, _, vh = torch.linalg.svd(GTY[name].T, full_matrices=False)
            U, V = Y[name] @ uh[:, :2*r], vh[:2*r].T
            value = (-0.01 / math.sqrt(r) if alpha is None else float(alpha)) / float(scaling)
            s = math.sqrt(abs(value)); _set_lora_factors_(a, b, U[:, :r]*s, V[:, r:2*r]*math.copysign(s, value))
    except Exception:
        for (_, a, b, _), (old_a, old_b) in zip(pairs, saved): a.data.copy_(old_a); b.data.copy_(old_b)
        clear(); raise
    clear()
    if verbose:
        r = pairs[0][1].shape[0]; p = r if oversampling is None else oversampling
        print(f"Riemannion LOI: {len(pairs)} pairs, p={p}, q={power_iterations}, alpha={(-0.01/math.sqrt(r) if alpha is None else alpha):.6g}; {2*(power_iterations+1)*math.ceil((2*r+p)/r)} backward passes")

class Riemannion(Optimizer):
    """Риманов Muon на многообразии матриц ранга r для LoRA-пар (A, B).

    Группа с `lora_pair=True` должна содержать ровно [weight_A, weight_B]
    (A: r x n, B: m x r). Прочие группы обновляются AdamW (fp32-стейты).
    Собирать группы удобнее через riemannion_for_peft(model, ...).
    """

    def __init__(self, params, lr=1e-4, momentum=0.9, weight_decay=0.00316,
                 sigma_floor=1e-8, adam_betas=(0.9, 0.999), adam_eps=1e-8):
        if lr <= 0.0:
            raise ValueError(f"lr должен быть > 0, получен {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum должен быть в [0, 1), получен {momentum}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        sigma_floor=sigma_floor, adam_betas=adam_betas,
                        adam_eps=adam_eps, lora_pair=False)
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group['weight_decay'] < 0 or group['sigma_floor'] <= 0:
                raise ValueError('Invalid weight decay or singular-value floor')
            if group.get('lora_pair'):
                if len(group['params']) != 2:
                    raise ValueError('LoRA group must contain exactly [A, B]')
                A, B = group['params']
                if A.device != B.device:
                    raise ValueError('Both LoRA factors must be on the same device')
                if (A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]
                        or min(A.shape[1], B.shape[0]) < 2 * A.shape[0]):
                    raise ValueError('Riemannion requires LoRA rank <= half the input/output size')

    def load_state_dict(self, state_dict):
        # torch Optimizer otherwise casts floating states to the parameter dtype,
        # destroying FP32 geometry/master weights when parameters are BF16.
        saved_ids = [i for g in state_dict['param_groups'] for i in g['params']]
        parameters = [p for g in self.param_groups for p in g['params']]
        super().load_state_dict(state_dict)
        for saved_id, parameter in zip(saved_ids, parameters):
            for key, value in state_dict['state'].get(saved_id, {}).items():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    self.state[parameter][key] = value.to(device=parameter.device, dtype=torch.float32, copy=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("lora_pair"):
                wA, wB = group["params"]
                with _geometry_fp32():
                    self._pair_step(group, wA, wB)
            else:
                for p in group["params"]:
                    if p.grad is not None:
                        self._adamw_step(group, p)
        return loss

    # ------------------------------------------------------------------ pair

    def _pair_step(self, group, A, B):
        gA, gB = A.grad, B.grad
        if gA is None and gB is None:
            return
        lr, beta, wd = group["lr"], group["momentum"], group["weight_decay"]
        floor = group["sigma_floor"]
        gA = (gA.float() if gA is not None else torch.zeros(A.shape, device=A.device))
        gB = (gB.float() if gB is not None else torch.zeros(B.shape, device=B.device))
        m, r = B.shape
        n = A.shape[1]
        dev = B.device

        state = self.state[B]
        if "U" not in state:
            state["step"] = 0
            U, sigma, V = _factor_point(B.detach().float(), A.detach().float(), floor)
            state["U"], state["sigma"], state["V"] = U, sigma, V
            state["mC"] = torch.zeros(r, r, device=dev)
            state["mUp"] = torch.zeros(m, r, device=dev)
            state["mVp"] = torch.zeros(n, r, device=dev)
        U, sigma, V = state["U"], state["sigma"], state["V"]
        if state["step"] == 0:
            gA, gB = _balanced_grads(A, B, U, sigma, V, gA, gB)
        state["step"] += 1

        # --- 1. риманов градиент из факторных градиентов ---
        # При B = U diag(sqrt(s)), A = diag(sqrt(s)) V^T автоград даёт
        # gA = diag(sqrt(s)) U^T Ghat и gB = Ghat V diag(sqrt(s)),
        # где Ghat - градиент по X; полный Ghat (m x n) не материализуется.
        inv_sq = sigma.clamp_min(floor).rsqrt()
        UtG = inv_sq.unsqueeze(1) * gA            # (r, n) = U^T Ghat
        GV = gB * inv_sq.unsqueeze(0)             # (m, r) = Ghat V
        Cg = UtG @ V                              # (r, r) = U^T Ghat V
        Upg = GV - U @ Cg                         # (m, r), ортогонален U
        Vpg = UtG.T - V @ Cg.T                    # (n, r), ортогонален V

        # --- 2. heavy ball; momentum уже перенесён в текущее касательное
        # пространство в конце предыдущего шага ---
        C = beta * state["mC"] + Cg
        Up = beta * state["mUp"] + Upg
        Vp = beta * state["mVp"] + Vpg

        # --- 3. Ortho: касательная матрица имеет ранг <= 2r, её SVD сводится
        # к SVD ядра 2r x 2r; сингулярные значения -> 1 (полярный фактор) ---
        Qu, Ru = _orth_complement(Up, U)
        Qv, Rv = _orth_complement(Vp, V)
        K = torch.zeros(2 * r, 2 * r, device=dev)
        K[:r, :r] = C
        K[:r, r:] = Rv.T
        K[r:, :r] = Ru
        P1, S1, Q1h = torch.linalg.svd(K)
        Q1 = Q1h.T
        # численно нулевые сингулярные направления не поднимаем до 1 - это шум
        mask = (S1 > S1[0] * 1e-7).float() if float(S1[0]) > 0 else torch.zeros_like(S1)
        P1m = P1 * mask
        # проекция Ortho(M) обратно на касательное пространство, в компонентах:
        Cd = P1m[:r] @ Q1[:r].T                   # U^T D V
        Wd = P1m[r:] @ Q1[:r].T                   # Up_d = Qu @ Wd
        Zd = Q1[r:] @ P1m[:r].T                   # Vp_d = Qv @ Zd

        # --- 4. retraction: SVD_r(X*(1-lr*wd) - lr*D) в базисах [U,Qu] x [V,Qv] ---
        K2 = torch.zeros(2 * r, 2 * r, device=dev)
        K2[:r, :r] = torch.diag(sigma * (1.0 - lr * wd)) - lr * Cd
        K2[:r, r:] = -lr * Zd.T
        K2[r:, :r] = -lr * Wd
        P2, S2, Q2h = torch.linalg.svd(K2)
        Un = torch.cat([U, Qu], dim=1) @ P2[:, :r]
        Vn = torch.cat([V, Qv], dim=1) @ Q2h[:r].T
        sn = S2[:r].clamp_min(floor)

        # полировка точки: возвращает U/V к ортонормированности до машинной
        # точности (SVD ядра r x r - дёшево), иначе ошибка копится по шагам
        Qu2, Ru2 = _qr(Un)
        Qv2, Rv2 = _qr(Vn)
        Pp, Sp, Wph = torch.linalg.svd((Ru2 * sn.unsqueeze(0)) @ Rv2.T)
        Un, sn, Vn = Qu2 @ Pp, Sp.clamp_min(floor), Qv2 @ Wph.T

        # --- transport momentum в касательное пространство новой точки ---
        # M = U C V^T + Up V^T + U Vp^T = Pm @ Qm^T (компактная форма ранга <= 2r)
        Pm = torch.cat([U @ C + Up, U], dim=1)    # (m, 2r)
        Qm = torch.cat([V, Vp], dim=1)            # (n, 2r)
        MV = Pm @ (Qm.T @ Vn)
        MtU = Qm @ (Pm.T @ Un)
        Cn = Un.T @ MV
        state["mC"] = Cn
        state["mUp"] = MV - Un @ Cn
        state["mVp"] = MtU - Vn @ Cn.T
        state["U"], state["sigma"], state["V"] = Un, sn, Vn

        # --- запись сбалансированной факторизации обратно в LoRA-веса ---
        sq = sn.sqrt()
        B.data.copy_((Un * sq.unsqueeze(0)).to(B.dtype))
        A.data.copy_((sq.unsqueeze(1) * Vn.T).to(A.dtype))

    # ----------------------------------------------------------------- adamw

    def _adamw_step(self, group, p):
        lr, wd = group["lr"], group["weight_decay"]
        b1, b2 = group["adam_betas"]
        eps = group["adam_eps"]
        state = self.state[p]
        if "m" not in state:
            state["step"] = 0
            state["m"] = torch.zeros_like(p, dtype=torch.float32)
            state["v"] = torch.zeros_like(p, dtype=torch.float32)
        if p.dtype != torch.float32 and 'master' not in state:
            state['master'] = p.detach().float().clone()
        state["step"] += 1
        t = state["step"]
        g = p.grad.float()
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
        value = state.get('master', p)
        if wd != 0.0:
            value.mul_(1 - lr * wd)
        denominator = state['v'].sqrt().div_(math.sqrt(1 - b2**t)).add_(eps)
        value.addcdiv_(state['m'], denominator, value=-lr / (1 - b1**t))
        if value is not p:
            p.copy_(value)


# ---------------------------------------------------------------------- peft

def _iter_lora_pairs(model, adapter="default", require_grad=True):
    """(имя, weight_A, weight_B, scaling) для всех LoRA-слоёв peft-модели."""
    for name, mod in model.named_modules():
        lA = getattr(mod, "lora_A", None)
        lB = getattr(mod, "lora_B", None)
        if lA is None or lB is None or not hasattr(lA, "keys"):
            continue
        if adapter not in lA.keys() or adapter not in lB.keys():
            continue
        wA, wB = lA[adapter].weight, lB[adapter].weight
        if require_grad and not (wA.requires_grad and wB.requires_grad):
            continue
        scaling = getattr(mod, "scaling", None)
        s = scaling.get(adapter, 1.0) if isinstance(scaling, dict) else 1.0
        yield name, wA, wB, float(s)


def riemannion_for_peft(model, lr=1e-4, momentum=0.9, weight_decay=0.00316,
                        init_scale=1e-6, sigma_floor=1e-8, adapter="default",
                        seed=None, verbose=True):
    """Собирает Riemannion по всем обучаемым LoRA-парам peft-модели.

    Пары с B=0 (стандартная инициализация LoRA) переносятся на многообразие
    (см. init_manifold_) - вызывать ДО старта обучения. Обучаемые параметры
    вне LoRA-пар получают AdamW-группу с теми же lr/wd."""
    gen = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)

    groups, paired, n_init = [], set(), 0
    for name, wA, wB, _s in _iter_lora_pairs(model, adapter):
        if float(wB.detach().abs().max()) == 0.0:
            init_manifold_(wA, wB, init_scale, generator=gen)
            n_init += 1
        groups.append({"params": [wA, wB], "lora_pair": True, "name": name})
        paired.update((id(wA), id(wB)))
    if not groups:
        raise ValueError("LoRA-пары не найдены - это peft-модель с lora_A/lora_B?")

    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in paired]
    if rest:
        groups.append({"params": rest, "lora_pair": False})

    if verbose:
        print(f"Riemannion: {len(groups) - bool(rest)} LoRA-пар "
              f"(инициализировано на многообразии: {n_init}), "
              f"прочих параметров через AdamW: {sum(p.numel() for p in rest)}")
    return Riemannion(groups, lr=lr, momentum=momentum, weight_decay=weight_decay,
                      sigma_floor=sigma_floor)


@torch.no_grad()
def lora_spectra(model, adapter="default"):
    """{имя слоя: сингулярные значения ΔW (с учётом scaling), по убыванию}.

    Дёшево для любого оптимизатора: QR узких факторов + SVD ядра r x r,
    полная ΔW не материализуется. Основа для метрик обучения:
    ||ΔW||_F, спектральная норма, effective rank, sigma_min."""
    out = {}
    for name, wA, wB, s in _iter_lora_pairs(model, adapter, require_grad=False):
        _, Rb = _qr(wB.detach().float())
        _, Ra = _qr(wA.detach().float().T)
        out[name] = torch.linalg.svdvals(Rb @ Ra.T) * s
    return out


# ------------------------------------------------------------------ self-test

if __name__ == "__main__":
    # Быстрый CPU-тест: спуск на toy-задаче, сохранение ранга, тангенциальность
    # momentum и инвариантность к фактор-параметризации (gauge invariance).
    torch.manual_seed(0)
    m, n, r, s = 40, 30, 4, 2.0
    T = torch.randn(m, 8) @ torch.randn(8, n) / 8

    torch.manual_seed(1)
    A0 = torch.randn(r, n) * 0.1
    B0 = torch.zeros(m, r)

    def make_pair(gauge=None):
        A = torch.nn.Parameter(A0.clone())
        B = torch.nn.Parameter(B0.clone())
        g = torch.Generator()
        g.manual_seed(7)
        init_manifold_(A, B, 1e-6, generator=g)
        if gauge is not None:  # та же X = B@A, другая факторизация
            B.data = B.data @ gauge
            A.data = torch.linalg.solve(gauge, A.data)
        return A, B

    def run(A, B, steps=400, lr0=0.03):
        opt = Riemannion([{"params": [A, B], "lora_pair": True}],
                         lr=lr0, momentum=0.9, weight_decay=0.0)
        losses, trajectory = [], {}
        for t in range(steps):
            # линейный decay: у Muon-шага фиксированная спектральная норма,
            # без затухания lr он осциллирует вокруг минимума
            opt.param_groups[0]["lr"] = lr0 * (1 - t / steps)
            opt.zero_grad()
            loss = 0.5 * ((s * B @ A - T) ** 2).mean()
            loss.backward()
            opt.step()
            if t + 1 in (1, 10, 100, steps):
                trajectory[t + 1] = B.detach() @ A.detach()
            losses.append(float(loss.detach()))
        return losses, opt, trajectory

    # недостижимый минимум: лучшее приближение T матрицей ранга r (Эккарт-Янг)
    Ut, St, Vth = torch.linalg.svd(T)
    T_r = Ut[:, :r] @ torch.diag(St[:r]) @ Vth[:r]
    loss_star = float(0.5 * ((T_r - T) ** 2).mean())

    A1, B1 = make_pair()
    losses, opt, trajectory = run(A1, B1)
    assert losses[-1] < loss_star * 1.10 + 1e-8, (
        f"не сошлись к rank-{r} оптимуму: {losses[-1]:.6f} vs L*={loss_star:.6f}")

    sv = torch.linalg.svdvals((B1 @ A1).detach())
    assert int((sv > sv[0] * 1e-5).sum()) == r, f"ранг уплыл: {sv[:r + 2].tolist()}"

    st = opt.state[B1]
    tangency = float((st["U"].T @ st["mUp"]).abs().max())
    ortho = float((st["U"].T @ st["U"] - torch.eye(r)).abs().max())
    assert tangency < 1e-5, f"momentum не тангенциален: {tangency:.2e}"
    assert ortho < 1e-5, f"U потерял ортонормированность: {ortho:.2e}"

    # gauge invariance: другая факторизация той же начальной X -> та же траектория X
    S = torch.tensor([[2.0, 0.3, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.7, -0.2], [0, 0, 0, 0.8]])
    A2, B2 = make_pair(gauge=S)
    _, _, other = run(A2, B2)
    for step, X1 in trajectory.items():
        rel = float((X1 - other[step]).norm() / X1.norm())
        assert rel < 1e-3, f"нарушена инвариантность на шаге {step}: rel={rel:.2e}"

    print(f"OK: loss {losses[0]:.4f} -> {losses[-1]:.6f} (оптимум ранга {r}: {loss_star:.6f}), "
          f"ранг сохранён, тангенциальность {tangency:.1e}, gauge-инвариантность rel={rel:.1e}")

    # ------ LOI self-test: loi_initialize_peft на mock peft-модуле ------
    torch.manual_seed(42)
    loi_m, loi_n, loi_r = 32, 24, 3
    loi_T = torch.randn(loi_m, 10) @ torch.randn(10, loi_n) / 10

    # mock peft-модуль: lora_A/lora_B - dict[adapter -> nn.Linear-like с .weight]
    class _MockWeight(torch.nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(*shape))

    class _MockLoRA(torch.nn.Module):
        def __init__(self, m, n, r):
            super().__init__()
            self.lora_A = torch.nn.ModuleDict({"default": _MockWeight((r, n))})
            self.lora_B = torch.nn.ModuleDict({"default": _MockWeight((m, r))})
            self.scaling = {"default": 1.0}
            # kaiming-like init для A (LOI берёт V-подпространство из A)
            torch.nn.init.kaiming_uniform_(self.lora_A["default"].weight)

    mock_model = torch.nn.Module()
    mock_model.layer = _MockLoRA(loi_m, loi_n, loi_r)

    def loi_backward():
        mock_model.zero_grad()
        wA = mock_model.layer.lora_A["default"].weight
        wB = mock_model.layer.lora_B["default"].weight
        loss = 0.5 * ((wB @ wA - loi_T) ** 2).mean()
        loss.backward()

    loi_initialize_peft(mock_model, loi_backward, oversampling=loi_r,
                        power_iterations=1, alpha=-0.01 / math.sqrt(loi_r),
                        seed=7, verbose=False)

    wA_loi = mock_model.layer.lora_A["default"].weight.detach()
    wB_loi = mock_model.layer.lora_B["default"].weight.detach()
    X_loi = (wB_loi @ wA_loi).float()
    sv_loi = torch.linalg.svdvals(X_loi)
    assert int((sv_loi > sv_loi[0] * 1e-5).sum()) == loi_r, (
        f"LOI: ранг != {loi_r}: {sv_loi.tolist()}")

    # проверка выравнивания: касательное пространство LOI-точки должно захватывать
    # больше энергии градиента, чем случайная инициализация
    G = -loi_T  # при X≈0 градиент ≈ -T
    Ug, Sg, Vgh = torch.linalg.svd(G, full_matrices=False)
    # LOI берёт U из top r+1..2r, V из top 1..r (по Theorem 5.1)
    # Проекция G на span(U_loi, V_loi) должна быть высокой
    U_loi, _, V_loi = _factor_point(wB_loi.float(), wA_loi.float(), 1e-8)
    proj_U = float((U_loi.T @ Ug[:, :2*loi_r]).norm())
    proj_V = float((V_loi.T @ Vgh[:2*loi_r].T).norm())
    # с 2r=6 направлений из ранга-10 матрицы, случайное покрытие ~sqrt(6/min(m,n))≈0.5;
    # LOI должен дать значительно больше
    assert proj_U > 1.0, f"LOI: слабое U-выравнивание: {proj_U:.3f}"
    assert proj_V > 1.0, f"LOI: слабое V-выравнивание: {proj_V:.3f}"

    # LOI vs random: LOI даёт лучшую сходимость, если alpha достаточен для
    # фиксации подпространств (при крошечном alpha retraction мгновенно
    # разворачивает обе точки в одни направления, стирая разницу)
    mock_model2 = torch.nn.Module()
    mock_model2.layer = _MockLoRA(loi_m, loi_n, loi_r)
    torch.nn.init.kaiming_uniform_(mock_model2.layer.lora_A["default"].weight)
    def loi_backward2():
        mock_model2.zero_grad()
        wA2 = mock_model2.layer.lora_A["default"].weight
        wB2 = mock_model2.layer.lora_B["default"].weight
        (0.5 * ((wB2 @ wA2 - loi_T) ** 2).mean()).backward()
    loi_initialize_peft(mock_model2, loi_backward2, oversampling=loi_r,
                        power_iterations=1, alpha=-0.5, seed=7, verbose=False)
    wA_loi2 = mock_model2.layer.lora_A["default"].weight.detach()
    wB_loi2 = mock_model2.layer.lora_B["default"].weight.detach()

    def multi_step_loss(wA, wB, steps=30, lr0=0.02):
        A = torch.nn.Parameter(wA.clone())
        B = torch.nn.Parameter(wB.clone())
        opt = Riemannion([{"params": [A, B], "lora_pair": True}],
                         lr=lr0, momentum=0.9, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad()
            (0.5 * ((B @ A - loi_T) ** 2).mean()).backward()
            opt.step()
        return float(0.5 * ((B @ A - loi_T) ** 2).mean().detach())

    loss_loi = multi_step_loss(wA_loi2, wB_loi2)
    torch.manual_seed(99)
    wA_rnd = torch.nn.Parameter(torch.randn(loi_r, loi_n) * 0.01)
    wB_rnd = torch.nn.Parameter(torch.zeros(loi_m, loi_r))
    init_manifold_(wA_rnd, wB_rnd, 0.5)  # та же норма, случайные подпространства
    loss_rnd = multi_step_loss(wA_rnd.detach(), wB_rnd.detach())
    assert loss_loi < loss_rnd, (
        f"LOI не дал преимущества: loss_loi={loss_loi:.6f} >= loss_rnd={loss_rnd:.6f}")

    print(f"OK LOI: ранг {loi_r} сохранён, U-align={proj_U:.2f}, V-align={proj_V:.2f}, "
          f"loss@30 шагов: LOI={loss_loi:.6f} vs random={loss_rnd:.6f}")
