![Riemannion Fast — LoRA Optimizer](https://raw.githubusercontent.com/OOXGN-OOX/riemannion-fast/v0.1.0/docs/figures/riemannion.svg)

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/api.md">API</a> &nbsp;·&nbsp;
  <a href="https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/algorithm.md">How it works</a> &nbsp;·&nbsp;
  <a href="https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/benchmarks.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/testing.md">Tests</a>
</p>

**Riemannion Fast** is a PyTorch optimizer for LoRA fine-tuning. It optimizes the adapter product `B @ A` directly, batches updates across layers and keeps the matrices compact throughout the step.

- **PEFT integration** — create the optimizer directly from a model with a LoRA adapter.
- **CUDA acceleration** — batch matching layers with PyTorch or fused Triton kernels.
- **FP32 checkpoints** — preserve geometry and momentum when training with FP16 or BF16 adapters.

## Qwen3.5-4B on RTX 3060

Riemannion Fast processed **104.9 input tokens/s** with Triton, or **3.22×** the training throughput of the Riemannion reference. The 4-bit model used 200 rank-16 LoRA pairs.

![Qwen3.5-4B training throughput in input tokens per second. Fast 104.9, reference 32.6, fused AdamW 98.3 and AdaMuon 42.0.](https://raw.githubusercontent.com/OOXGN-OOX/riemannion-fast/v0.1.0/benchmarks/results/rtx3060/training.png)

Median of three runs. Each run timed eight 64-token steps after two warm-up steps, including forward, backward and the optimizer update.

[Optimizer timings by rank, peak memory and loss curves →](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/benchmarks.md)

## Quick start

With **Python 3.10+**, install [PyTorch 2.6+](https://pytorch.org/get-started/locally/) for your hardware, then install Riemannion Fast from [PyPI](https://pypi.org/project/riemannion-fast/).

```bash
python -m pip install riemannion-fast
```

### Train a PEFT adapter

Install the integration with `python -m pip install "riemannion-fast[peft]"`. Attach a LoRA adapter to your model and create the optimizer **before the first forward pass**.

```python
from riemannion_fast import riemannion_for_peft

adamw_lr = 2e-4
optimizer = riemannion_for_peft(model, lr=adamw_lr, seed=7)
for group in optimizer.param_groups:
    if group["lora_pair"]:
        group["lr"] = 5 * adamw_lr

model.train()

for batch in dataloader:
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
```

The factory selects trainable pairs in the `default` adapter and initializes a fresh zero B with a small full-rank update. Other trainable parameters use AdamW. Each pair requires `2 * rank <= min(input_size, output_size)`.

**Learning rate.** When switching from AdamW, try **5× your LoRA learning rate** as a starting point. For example, use `1e-3` for Riemannion Fast if you use `2e-4` for AdamW. The example keeps other trainable parameters at the AdamW rate.

This starting point was tested on Stable Diffusion 1.5, SmolLM2-135M and Qwen2.5-0.5B with `rank = alpha = 16` and AdamW rates from `1e-4` to `2e-4`.

[Adapter selection and checkpoint resume](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/api.md) · [Device and rank requirements](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/compatibility.md)

## Implementations

| Optimizer | How it runs |
| --- | --- |
| [Riemannion](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/riemannion.py) | Reference PyTorch implementation, one adapter pair at a time |
| [Riemannion Fast](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/riemannion_fast.py) | Batches compatible pairs on CUDA and uses the reference step on CPU |

Fast uses Triton when available on CUDA. Set `use_triton=False` to use batched PyTorch. For high ranks, see [CPU SVD tuning](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/docs/api.md#high-ranks-on-cuda).

## Offline examples

Run these commands from the repository root. The CPU example needs only PyTorch. The other examples use the `peft` extra and build a tiny model locally.

| Task | Command |
| --- | --- |
| Fit a low-rank matrix on CPU | `python -m examples.minimal` |
| Fit a LoRA adapter | `python -m examples.peft_lora` |
| Initialize from a loss batch | `python -m examples.loi_initialization` |
| Verify the first step after resume | `python -m examples.checkpoint_resume` |
| Resume Trainer with a scheduler and accumulation | `python -m examples.transformers_trainer` |

## Credits

**Method** · [*LoRA meets Riemannion*](https://arxiv.org/abs/2507.12142) by Vladimir Bogachev, Vladimir Aletov, Alexander Molozhavenko, Denis Bobkov, Vera Soboleva, Aibek Alanov and Maxim Rakhuba.

**Implementation** · [OOXGN-OOX](https://github.com/OOXGN-OOX) — PyTorch reference, batched updates and Triton kernels.

[MIT-0 license](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/LICENSE) · [Changelog](https://github.com/OOXGN-OOX/riemannion-fast/blob/main/CHANGELOG.md) · [Report an issue](https://github.com/OOXGN-OOX/riemannion-fast/issues)
