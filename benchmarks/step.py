"""Measure optimizer wall time and allocated CUDA memory on fixed projection shapes."""

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import torch

from riemannion import init_manifold_
from .common import METHODS, environment, optimizer

PROFILES = ("qwen35-4b", "qwen35-9b", "llama3-8b", "gemma4-e4b")


def shapes(profile):
    if profile.startswith("qwen"):
        h, f = (2560, 9216) if profile == "qwen35-4b" else (4096, 12288)
        attention = [(8192, h), (1024, h), (1024, h), (h, 4096)] * 8
        attention += [(8192, h), (4096, h), (h, 4096)] * 24
        layers = 32
    elif profile == "llama3-8b":
        h, f, layers = 4096, 14336, 32
        attention = [(h, h), (1024, h), (1024, h), (h, h)] * layers
    else:
        h, f, layers = 2560, 10240, 42
        attention = []
        for i in range(layers):
            d = 512 if (i + 1) % 6 == 0 else 256
            attention += [(8 * d, h), (h, 8 * d)]
            if i < 24:  # last 18 blocks share KV projections
                attention += [(2 * d, h), (2 * d, h)]
    return attention + [(f, h), (f, h), (h, f)] * layers


def measure(profile, rank, method, warmup, steps, svd_workers=1):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(7)
    dtype = torch.bfloat16
    pairs = []
    for m, n in shapes(profile):
        a = torch.nn.Parameter(torch.randn(rank, n, device="cuda", dtype=dtype))
        b = torch.nn.Parameter(torch.zeros(m, rank, device="cuda", dtype=dtype))
        init_manifold_(a, b)
        pairs.append((a, b))
    params = [p for pair in pairs for p in pair]
    for p in params:
        p.grad = torch.empty_like(p)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    opt = optimizer(method, pairs, svd_workers=svd_workers)
    samples = []
    for i in range(warmup + steps):
        for p in params:
            p.grad.normal_()
        torch.cuda.synchronize()
        if i == warmup:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if not i:
            first = ms
        if i >= warmup:
            samples.append(round(ms, 4))
    resident = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    if not torch.stack([p.detach().isfinite().all() for p in params]).all():
        raise RuntimeError("Non-finite factors")
    return dict(
        profile=profile,
        rank=rank,
        pairs=len(pairs),
        method=method,
        first_ms=round(first, 4),
        warmup=warmup,
        n=steps,
        median_ms=round(statistics.median(samples), 4),
        p95_ms=round(torch.tensor(samples, dtype=torch.float64).quantile(0.95).item(), 4),
        base_mib=round(base / 2**20, 2),
        resident_mib=round(resident / 2**20, 2),
        peak_mib=round(peak / 2**20, 2),
        samples_ms=" ".join(map(str, samples)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--ranks", nargs="+", type=int, default=[16, 8, 32, 64])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--svd-workers", type=int, default=1, help="CPU SVD workers for batched and Triton paths"
    )
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.svd_workers) < 1:
        parser.error("Use positive steps, warmup and SVD worker count")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "steps.csv").open("x", newline="", encoding="utf-8") as f:
        environment(args.out / "environment.json")
        writer = None
        for rank in args.ranks:
            for profile in args.profiles:
                for method in args.methods:
                    row = measure(profile, rank, method, args.warmup, args.steps, args.svd_workers)
                    row["svd_workers"] = args.svd_workers if method in ("triton", "batched") else 0
                    print(profile, rank, method, row["median_ms"], row["peak_mib"], flush=True)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    main()
