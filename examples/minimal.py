"""Fit one low-rank matrix on CPU using only PyTorch."""

import torch
from riemannion import init_manifold_
from riemannion_fast import RiemannionFast


def main():
    torch.manual_seed(7)
    a = torch.nn.Parameter(torch.randn(4, 24))
    b = torch.nn.Parameter(torch.zeros(32, 4))
    init_manifold_(a, b)
    opt = RiemannionFast([{"params": [a, b], "lora_pair": True}], lr=0.02)
    target = torch.randn(32, 4) @ torch.randn(4, 24) / 32
    initial = (b @ a - target).square().mean().item()
    for i in range(100):
        opt.param_groups[0]["lr"] = 0.02 * (1 - i / 100)
        opt.zero_grad(set_to_none=True)
        (b @ a - target).square().mean().backward()
        opt.step()
    final = (b @ a - target).square().mean().item()
    print(f"MSE {initial:.6f} -> {final:.6f}")
    assert final < initial


if __name__ == "__main__":
    main()
