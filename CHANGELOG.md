# Changelog

## 0.1.0 — Unreleased

- Fit fixed-rank LoRA adapters with a reference PyTorch step or batched CUDA updates. Optional Triton kernels accelerate Gram products and factor updates.
- Initialize new adapters with a small full-rank perturbation or a loss-informed probe. Existing full-rank factors are supported.
- Apply the first gradient in the correct basis when starting from equivalent full-rank factorizations.
- Preserve FP32 geometry and AdamW state when resuming with FP16 or BF16 weights. Save the model and optimizer at the same step. Previously rounded state cannot be recovered.
- Handle rank-deficient tangent projections with a selective Householder QR fallback.

The package keeps the two original imports, `riemannion` and `riemannion_fast`. Python 3.10+ and PyTorch 2.6+ are required. The CUDA path is experimental.
