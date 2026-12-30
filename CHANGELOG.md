# Changelog

## 0.1.0.post1 — 2026-12-30

- Fix the cover, benchmark chart and documentation links on PyPI.
- Add pip installation instructions and a starting learning rate for LoRA adapters when switching from AdamW.

## 0.1.0 — 2026-12-29

- Fit fixed-rank LoRA adapters with a reference PyTorch step or batched CUDA updates. Optional Triton kernels fuse factor updates and accumulate Gram products in blocks.
- Initialize new adapters with a small full-rank perturbation or a loss-informed probe. Existing full-rank factors are supported.
- Apply the first gradient in the correct basis when starting from equivalent full-rank factorizations.
- Preserve FP32 geometry and AdamW state when resuming with FP16 or BF16 weights. Save the model and optimizer at the same step. Previously rounded state cannot be recovered.
- Handle rank-deficient tangent projections with a selective Householder QR fallback.
- For ranks above 16, Fast runs the two dependent SVDs in one CPU round trip. Set `svd_workers` to parallelize large batches. The default is one worker.

The package keeps the two original imports, `riemannion` and `riemannion_fast`. Python 3.10+ and PyTorch 2.6+ are required. The CUDA path is experimental.
