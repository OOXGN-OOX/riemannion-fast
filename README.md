![Riemannion Fast — LoRA optimization in PyTorch](docs/figures/riemannion.svg)

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="docs/api.md">API</a> &nbsp;·&nbsp;
  <a href="docs/algorithm.md">How it works</a> &nbsp;·&nbsp;
  <a href="docs/benchmarks.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="docs/testing.md">Tests</a>
</p>

**Riemannion Fast** optimizes the low-rank weight update `B @ A` in a LoRA adapter. It keeps the update in compact form, batches layers with matching shapes and uses optional Triton kernels on NVIDIA GPUs.

The repository includes a readable PyTorch reference and a fast implementation with the same PEFT interface. Both keep geometry and momentum in FP32, including when you save and resume training with BF16 or FP16 adapters.

## Quick start

Use **Python 3.10+** and install [PyTorch 2.6+](https://pytorch.org/get-started/locally/) for your hardware. From the repository root, install the package and fit a small matrix on CPU.

```bash
python -m pip install .
python -m examples.minimal
```

### Train a PEFT adapter

Install the integration with `python -m pip install ".[peft]"`. Attach a LoRA adapter to your model, freeze any weights you want to keep fixed and create the optimizer **before the first forward pass**.

```python
from riemannion_fast import riemannion_for_peft

optimizer = riemannion_for_peft(model, lr=1e-4, seed=7)
model.train()

for batch in dataloader:
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
```

The factory selects trainable pairs in the `default` adapter. It replaces a fresh all-zero B with a small full-rank initialization. Other trainable parameters go to AdamW. Each pair requires `2 * rank <= min(input_size, output_size)`.

[Run the complete example](examples/peft_lora.py) · [Choose an adapter or resume a run](docs/api.md)

## RTX 3060 results

On **Qwen3.5-4B**, the Triton path processed **102.1 input tokens/s** in a short training run, compared with **32.6** for the reference and **98.3** for fused AdamW. These are medians over three seeds with 200 rank-16 LoRA pairs on a 4-bit base model.

![Qwen3.5-4B training throughput on an RTX 3060](benchmarks/results/rtx3060/training.png)

Each run used two warm-up steps and eight timed steps of 64 tokens. The Triton and AdamW ranges overlap. AdamW had the lowest final loss on the generated arithmetic text. These short runs measure throughput and do not establish which optimizer trains a better model.

### How much time does the optimizer take?

In a separate test with generated gradients and rank-16 BF16 adapters, the Triton step took **37–95 ms** across four projection profiles. Fused AdamW had the lowest step time. At rank 64, batched PyTorch beat Triton on all four profiles.

[All 80 measurements, peak memory and regression curves →](docs/benchmarks.md)

## Choose an implementation

| Path | How to select it | Best starting point for |
| --- | --- | --- |
| [Reference](riemannion.py) | Import from `riemannion` | CPU or inspecting one pair at a time |
| [Batched PyTorch](riemannion_fast.py) | Import from `riemannion_fast` and set `use_triton=False` | CUDA without Triton or higher ranks |
| [Triton](riemannion_fast.py) | Use the fast factory on CUDA with Triton installed | Many layers with matching shapes at small ranks |

CUDA support is experimental. Fast uses the reference step on CPU. On CUDA it falls back to batched PyTorch when Triton is unavailable. At ranks above 16, the largest SVDs run on the CPU and introduce transfers.

[Supported configurations](docs/compatibility.md) · [Math and numerical choices](docs/algorithm.md)

## Offline examples

The PEFT examples create a tiny model locally. Run them from the checkout with the `peft` extra installed.

| Task | Command |
| --- | --- |
| Fit a LoRA adapter | `python -m examples.peft_lora` |
| Initialize from a loss batch | `python -m examples.loi_initialization` |
| Verify the first step after resume | `python -m examples.checkpoint_resume` |
| Resume Trainer with a scheduler and accumulation | `python -m examples.transformers_trainer` |

## Credits and citation

**Method.** Vladimir Bogachev, Vladimir Aletov, Alexander Molozhavenko, Denis Bobkov, Vera Soboleva, Aibek Alanov and Maxim Rakhuba introduced Riemannion and its gradient-informed initialization in [*LoRA meets Riemannion*](https://arxiv.org/abs/2507.12142).

**Software.** [OOXGN-OOX](https://github.com/OOXGN-OOX) developed this independent PyTorch implementation, including batched updates and Triton kernels. For research use, please cite [the paper](https://doi.org/10.48550/arXiv.2507.12142) and [the software](CITATION.cff).

[MIT license](LICENSE) · [Changelog](CHANGELOG.md) · [Report an issue](https://github.com/OOXGN-OOX/riemannion-fast/issues)
