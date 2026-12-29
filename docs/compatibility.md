# Compatibility and limits

[Getting started](../README.md) · [API](api.md) · [Test instructions](testing.md)

## Supported interface

- Python 3.10+ and PyTorch 2.6+ are the declared minimums. The two modules are pure Python. Install the PyTorch build suitable for your hardware first.
- The reference optimizer accepts dense, real-valued factor tensors. The factory looks for the standard PEFT `lora_A` and `lora_B` linear weights. The base model may be frozen or quantized. The trainable adapters must use floating-point tensors.
- Keep the default floating-point dtype at FP32. Weights may use FP32, BF16 or FP16. Call `optimizer.step()` outside autocast. Use supported hardware and a gradient scaler where appropriate. The optimizer does not repair non-finite gradients.
- `2 * rank <= min(input_size, output_size)` is required for every pair. Use full-rank factors or let the factory initialize an all-zero B. For very small projections, reduce the rank or exclude those modules.
- Each pair must live on one device. The public examples cover a single device. Move the model before creating the optimizer. Do not replace parameters or add LoRA groups after the first step.

## Paths covered for 0.1.0

| Path | Evidence | Scope |
| --- | --- | --- |
| Linux CPU | GitHub Actions | Python 3.10 / torch 2.6 and Python 3.12 / torch 2.10 |
| Windows CPU | Local tests | Python 3.13 / torch 2.6 |
| NVIDIA CUDA | RTX 3060, Windows | Python 3.13 / torch 2.6, CUDA 12.4, batched PyTorch without Triton |
| NVIDIA CUDA | RTX 3060, WSL2 | Python 3.12 / torch 2.10, CUDA 12.8, Triton 3.6 |
| PEFT and Trainer | Offline CPU integration | PEFT 0.18.1, Transformers 5.2.0, Accelerate 1.13.0 |

CUDA support is experimental. When Triton is unavailable the CUDA path uses batched PyTorch. If any LoRA factor is on CPU, Fast falls back to the reference step for the optimizer. The small SVD helper moves cores wider than 32 to the CPU, including the two largest decompositions for ranks above 16. The QR fallback also checks a mask on the host. Results depend on CPU throughput as well as GPU speed.

For nearly rank-deficient gradients the polar cutoff of `1e-7` relative to the largest singular value can retain numerical noise. Both implementations use the same cutoff. Check the first updates against higher precision when working with very few supervised targets.

The tests do not establish support for ROCm, Apple MPS, FSDP, ZeRO, DDP, CUDA graph capture, dynamic adapter insertion, merged adapters, DoRA or compiled optimizer steps. They do not establish bitwise equivalence across vendors, PyTorch builds or SVD implementations.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No matching pairs | Verify adapter key, projection names and `requires_grad` on both factors |
| Singular solve on first step | Check both factor ranks before backward. Use the factory for a fresh zero B |
| All parameters are in the dense group | An explicit pair needs `lora_pair=True`. Inspect the group order and trainable weights |
| Lower throughput than expected | Check rank, layer count, Triton availability, transfers and the fraction of time spent outside the optimizer |
| Resume mismatch | Restore the same model step, architecture, scaling, group order, scheduler, dtype and random state |
| GPU memory pressure | Compare resident and peak allocations, then reduce adapter rank or the number of targeted layers |
