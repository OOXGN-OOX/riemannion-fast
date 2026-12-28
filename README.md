# Riemannion Fast

A PyTorch implementation of Riemannion for LoRA fine-tuning, with a second implementation that batches updates across layers and uses optional Triton kernels on CUDA.

The optimization method is due to Vladimir Bogachev, Vladimir Aletov, Alexander Molozhavenko, Denis Bobkov, Vera Soboleva, Aibek Alanov and Maxim Rakhuba. See [LoRA meets Riemannion: Muon Optimizer for Parametrization-independent Low-Rank Adapters](https://arxiv.org/abs/2507.12142). This repository is an independent implementation. The main engineering contribution here is the batched optimizer step in [riemannion_fast.py](riemannion_fast.py).

## What changes in the fast version?

The reference implementation updates one pair of LoRA factors at a time. Both versions operate on a fixed-rank update `B @ A` using compact factors, so the optimizer can avoid constructing the dense weight update.

| Operation | Reference | Fast |
| --- | --- | --- |
| Scheduling | One LoRA pair per step of the inner loop | Group compatible layers by shape, rank and optimizer settings |
| Orthogonalization | Reduced QR with re-projection | Shifted CholeskyQR2 with re-projection |
| Small matrix decompositions | Per pair | Batched across compatible layers |
| Tall, narrow matrix products and updates | PyTorch operations | Optional Triton kernels for Gram products and fused updates |

The two implementations can differ numerically. Compare the reconstructed adapters and training loss when evaluating changes. Individual factors can differ even when their products agree.

## Run the built-in checks

Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware. Run both commands from the repository root in an environment with PyTorch installed.

```bash
python riemannion.py
python riemannion_fast.py
```

The first script checks a synthetic low-rank problem, including convergence, rank, factorization invariance and gradient-informed initialization (LOI). The second runs a CPU smoke test. Both use synthetic tensors and require no model download. Neither measures CUDA performance.

## Use with PEFT

Attach a trainable LoRA adapter to your model first. This example assumes a single device, an adapter called `default`, and a batch that produces a scalar loss. Freeze any parameters you want to keep fixed before constructing the optimizer.

```python
from riemannion_fast import riemannion_for_peft

optimizer = riemannion_for_peft(model, adapter="default", lr=1e-4, seed=7)
model.train()
optimizer.zero_grad(set_to_none=True)
loss = model(**batch).loss
loss.backward()
optimizer.step()
```

The factory initializes zero B factors in place with a small, nonzero fixed-rank update. Other trainable parameters use an AdamW step. To use the reference version, import the same factory from `riemannion`.

## Execution details

- CPU uses the reference step. On CUDA, pass `use_triton=False` to keep batching and use PyTorch operations. The same batched fallback applies when Triton is unavailable.
- The optimizer uses FP32 for the geometric calculations. It casts the updated factors back to the parameter dtype.
- The current SVD helper moves matrices wider than 32 columns to the CPU. This affects the two 2r-by-2r decompositions at ranks above 16 and introduces transfers and synchronization.
- The CUDA path is experimental. This repository makes no end-to-end speedup claim. ROCm compatibility has not been verified.
