# Running the checks

Run commands in the repository root. Tests use synthetic tensors. No pretrained checkpoints, network access or GPU are required for the CPU suites once dependencies are installed.

```bash
python -m pip install ".[test,peft]"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q -rs
python riemannion.py
python riemannion_fast.py
```

On PowerShell, set `$env:OMP_NUM_THREADS = "1"` and `$env:MKL_NUM_THREADS = "1"` before running Python. For a minimal installation use `.[test]` and expect the optional PEFT module to skip. Use `CUDA_VISIBLE_DEVICES=""` to force CPU on Linux.

## What each suite verifies

| Test file | Coverage |
| --- | --- |
| [test_math.py](../tests/test_math.py) | Dense FP64 oracle, sign flips, zero-B factory initialization, rank-one batches, LOI rollback |
| [test_batched.py](../tests/test_batched.py) | Triton kernels, high-rank updates, packed and parallel SVD, missing gradients, schedulers, replay and convergence |
| [test_riemannion.py](../tests/test_riemannion.py) | Failed Cholesky, delayed gradients, mixed dtypes, checkpoint storage and precision |
| [test_contract.py](../tests/test_contract.py) | Parameter validation, adapter selection, scaled spectra, closures and state ownership |
| [test_integration.py](../tests/test_integration.py) | Actual PEFT layers on a tiny randomly initialized Llama, LOI, model and optimizer restore, Trainer with accumulation |

The dense oracle forms a 64 by 48 matrix for 100 seeds at rank 16. It projects the full gradient, forms a polar factor and performs truncated SVD in FP64. Each initial update must reduce the loss and differ from the oracle by at most 1% in relative Frobenius norm. The CPU runs use the reference and a forced batched PyTorch path. On CUDA the same oracle checks batched PyTorch and, when available, Triton.

For one-step equivalence, the fast implementation starts from the reference state before each step. The tests compare the product, spectrum and transported momentum with dtype-specific tolerances. Separate trajectory tests check gauge invariance at steps 1, 10, 100 and 400. Approximate SVDs on ill-conditioned inputs can amplify small perturbations, so the deficient-gradient test uses a perturbed control run.

[The benchmark checks](../tests/test_benchmark_results.py) also recalculate step timings and throughput from the recorded samples and verify the pilot selection for regression. They run offline on CPU without speed thresholds.

## CUDA

With a supported NVIDIA GPU and a matching Triton installation, run the same pytest command without hiding the device. Inspect the skip summary. The kernel test requires Triton. The comparison tests and explicit CUDA checkpoint tests require CUDA. To exercise CUDA without Triton, select `use_triton=False` in the fast class or factory. The [benchmarks](benchmarks.md) run both paths.

## Distribution checks

[The workflow](../.github/workflows/tests.yml) tests the two CPU environments, builds a source distribution and builds the wheel from that archive. It runs metadata checks, installs the wheel and exercises it in Python isolated mode. The artifact is named for the source commit and includes SHA-256 checksums. No publishing credentials are needed.

```bash
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Use a fresh environment with PyTorch, NumPy and pytest for this installation test.

```bash
python -m pip install dist/*.whl
python -I examples/minimal.py
python -I -m pytest --import-mode=importlib -q tests/test_math.py tests/test_riemannion.py
```

When reporting a numerical failure, include the seed, shapes, factor dtypes, device, PyTorch version, path used and the first step that diverges. A small synthetic reproducer is preferable to private model weights.
