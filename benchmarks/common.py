"""Shared benchmark setup. All baselines operate on 2D LoRA factors."""

import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch

from riemannion import Riemannion
from riemannion_fast import RiemannionFast, _HAS_TRITON

METHODS = ("adamw", "adamuon", "reference", "batched", "triton")


class AdaMuon(torch.optim.Optimizer):
    """Factor baseline following Si et al., arXiv:2507.11005v3. BF16 moments."""

    def __init__(self, params, lr):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["v"] = torch.zeros_like(state["m"])
                m = state["m"].mul_(0.95).add_(p.grad.bfloat16(), alpha=0.05)
                x = m.sign()
                tall = x.size(0) > x.size(1)
                if tall:
                    x = x.mT
                x = x / (x.norm() + 1e-7)
                for _ in range(5):
                    a = x @ x.mT
                    x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
                if tall:
                    x = x.mT
                v = state["v"].mul_(0.95).addcmul_(x, x, value=0.05)
                update = x.float() / (v.float().sqrt() + 1e-8)
                update.mul_(0.2 * p.numel() ** 0.5 / (update.norm() + 1e-8))
                p.add_(update.to(p.dtype), alpha=-group["lr"])


def optimizer(method, pairs, lr=1e-4, *, svd_workers=1):
    params = [p for pair in pairs for p in pair]
    if method == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0, fused=True)
    if method == "adamuon":
        return AdaMuon(params, lr)
    groups = [dict(params=list(pair), lora_pair=True) for pair in pairs]
    if method == "reference":
        return Riemannion(groups, lr=lr, weight_decay=0)
    if method == "triton" and not _HAS_TRITON:
        raise RuntimeError("Triton is required to benchmark the Triton path")
    return RiemannionFast(
        groups, lr=lr, weight_decay=0, use_triton=method == "triton", svd_workers=svd_workers
    )


def environment(path):
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    info = dict(
        gpu=torch.cuda.get_device_name(),
        driver=driver,
        memory_mib=torch.cuda.get_device_properties(0).total_memory // 2**20,
        python=platform.python_version(),
        system=platform.system(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
    )
    for name in ("triton", "transformers", "accelerate", "peft", "bitsandbytes"):
        try:
            info[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    Path(path).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
