"""Seeded linear regression. Select a rate on a separate pilot problem."""

import argparse
import csv
from pathlib import Path
import math
import torch

from riemannion import init_manifold_
from .common import METHODS, optimizer


def run(method, seed, rate, steps=80):
    torch.manual_seed(seed)
    x = torch.randn(768, 96, device="cuda")
    w = torch.randn(128, 8, device="cuda") @ torch.randn(8, 96, device="cuda") / 32
    y = x @ w.mT
    a = torch.nn.Parameter(torch.randn(8, 96, device="cuda"))
    b = torch.nn.Parameter(torch.zeros(128, 8, device="cuda"))
    init_manifold_(a, b)
    opt = optimizer(method, [(a, b)], rate)
    history = []
    for step in range(steps + 1):
        output = (x @ a.mT) @ b.mT
        train = (output[:512] - y[:512]).square().mean()
        with torch.no_grad():
            validation = (output[512:] - y[512:]).square().mean()
        if step % 5 == 0:
            history.append((method, seed, rate, step, train.item(), validation.item()))
        if step < steps:
            opt.param_groups[0]["lr"] = rate * (1 - step / steps)
            opt.zero_grad(set_to_none=True)
            train.backward()
            opt.step()
    if not math.isfinite(history[-1][-1]):
        raise RuntimeError(f"Unstable fit for {method}, seed {seed}, lr {rate}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    with (out / "convergence.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["method", "seed", "lr", "step", "train_mse", "validation_mse"])
        for method in METHODS:
            pilot = []
            for lr in (0.01, 0.05, 0.2):
                run0 = run(method, 0, lr)
                writer.writerows(run0)
                pilot.append((run0[-1][-1], lr))
            best = min(pilot)[1]
            for seed in (1, 2, 3):
                result = run(method, seed, best)
                writer.writerows(result)
                print(result[-1], flush=True)


if __name__ == "__main__":
    main()
