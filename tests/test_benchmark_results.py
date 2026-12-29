"""Verify the published samples on CPU without timing thresholds or model downloads."""

import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median, quantiles

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "rtx3060"
METHODS = ("adamw", "adamuon", "reference", "batched", "triton")
PAIRS = {"qwen35-4b": 200, "qwen35-9b": 200, "llama3-8b": 224, "gemma4-e4b": 258}


def read(name, *keys):
    with (ROOT / name).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    index = {tuple(row[key] for key in keys): row for row in rows}
    assert len(index) == len(rows), "duplicate measurements"
    return index


def timings(row, count):
    values = list(map(float, row["samples_ms"].split()))
    assert len(values) == int(row["n"]) == count
    assert int(row["warmup"]) == 2
    assert all(0 < x < float("inf") for x in values)
    return values


def test_step_samples():
    rows = read("steps.csv", "profile", "rank", "method")
    assert set(rows) == set(product(PAIRS, ("8", "16", "32", "64"), METHODS))
    for (profile, _, _), row in rows.items():
        assert int(row["pairs"]) == PAIRS[profile]
        assert int(row["svd_workers"]) == (6 if row["method"] in ("batched", "triton") else 0)
        times = timings(row, 10)
        assert float(row["median_ms"]) == pytest.approx(median(times), abs=0.000051)
        p95 = quantiles(times, n=100, method="inclusive")[94]
        assert float(row["p95_ms"]) == pytest.approx(p95, abs=0.000051)
        assert 0 < float(row["first_ms"]) < float("inf")
        assert 0 < float(row["base_mib"]) <= float(row["resident_mib"]) <= float(row["peak_mib"])


def test_training_samples():
    rows = read("train.csv", "seed", "method")
    assert set(rows) == set(product(("7", "11", "19"), METHODS))
    for (seed, _), row in rows.items():
        assert int(row["pairs"]) == 200
        times = timings(row, 8)
        speed = 64 * len(times) * 1000 / sum(times)
        assert float(row["input_tokens_s"]) == pytest.approx(speed, abs=0.00051)
        losses = list(map(float, row["train_loss"].split()))
        assert len(losses) == 10
        assert all(isfinite(x) for x in losses)
        assert isfinite(float(row["validation_after"]))
        initial = float(rows[seed, "adamw"]["validation_before"])
        assert float(row["validation_before"]) == pytest.approx(initial, abs=1e-4)


def test_regression_pilot_and_curves():
    rows = read("convergence.csv", "method", "seed", "lr", "step")
    expected = set()
    for method in METHODS:
        rates = ("0.01", "0.05", "0.2")
        _, best = min((float(rows[method, "0", lr, "80"]["validation_mse"]), lr) for lr in rates)
        for step in range(0, 81, 5):
            expected.update((method, "0", lr, str(step)) for lr in rates)
            expected.update((method, seed, best, str(step)) for seed in ("1", "2", "3"))
    assert set(rows) == expected
    for row in rows.values():
        for key in ("train_mse", "validation_mse"):
            assert 0 <= float(row[key]) < float("inf")
