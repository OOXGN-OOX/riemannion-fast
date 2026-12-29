# RTX 3060 benchmarks

[Training](#qwen35-4b-training) · [Optimizer steps](#optimizer-steps) · [Regression](#rank-8-regression) · [Reproduce](#reproduce-the-measurements)

**Riemannion** is the reference implementation. **Fast** uses batched CUDA updates with Triton enabled. AdamW and AdaMuon are comparison baselines. Measurements use a GeForce RTX 3060 (12 GB) under WSL2, an Intel Core i5-10400F, PyTorch 2.10.0, CUDA 12.8 and Triton 3.6.0. [Recorded environment](../benchmarks/results/rtx3060/environment.json)

## Qwen3.5-4B training

![Median training throughput per optimizer with the range across three seeds.](../benchmarks/results/rtx3060/training.png)

| Optimizer | Input tokens/s | Peak MiB | Initial loss | Final loss |
| --- | ---: | ---: | ---: | ---: |
| Fused AdamW | 98.3 | 3,996 | 1.2934 | 1.0354 |
| AdaMuon | 42.0 | 3,880 | 1.2934 | 1.2883 |
| Riemannion | 32.6 | 3,996 | 1.2934 | 1.1738 |
| Riemannion Fast | 104.9 | 4,120 | 1.2934 | 1.1763 |

The [Qwen3.5-4B text model](https://huggingface.co/unsloth/Qwen3.5-4B) uses NF4 double quantization, BF16 computation and 200 FP32 LoRA pairs with rank and alpha 16. All methods start from the same balanced factors for each seed. The learning rate is `1e-4` with zero dropout and weight decay.

- **Throughput** is the median across seeds 7, 11 and 19. Each run processes two warm-up steps and eight timed steps of 64 input tokens. CUDA synchronizes around each step, including gradient clearing, forward, backward and the optimizer update.
- **Memory** is the highest peak allocation across the three runs. Model loading, tokenization and evaluation are excluded from timing.
- **Loss** is mean token cross-entropy on four separately generated blocks before training and after ten updates. The data consists of arithmetic strings such as `17 + 5 = 22` with operands drawn from 0 to 99. The loss covers the full sequence. This short workload measures training throughput.

[Training script](../benchmarks/train.py) · [Per-step losses, timings and memory](../benchmarks/results/rtx3060/train.csv)

## Optimizer steps

![Reference and Fast step times at ranks 16 and 64 on four projection profiles.](../benchmarks/results/rtx3060/step.png)

Median milliseconds per `optimizer.step()` with generated BF16 gradients. Lower is faster. Speedup divides the reference time by Fast time. Fast uses `svd_workers=6` with one thread per LAPACK call. This setting affects ranks above 16. The default is one worker. [CPU tuning](api.md#high-ranks-on-cuda)

| Profile | Rank | AdamW | AdaMuon | Riemannion | Fast | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 8 | 8.6 | 670.9 | 1269.0 | 35.6 | 35.7× |
| Qwen3.5-4B | 16 | 14.2 | 768.1 | 1281.0 | 46.0 | 27.9× |
| Qwen3.5-4B | 32 | 17.8 | 684.8 | 2154.7 | 89.0 | 24.2× |
| Qwen3.5-4B | 64 | 29.9 | 698.4 | 3691.7 | 285.1 | 12.9× |
| Qwen3.5-9B | 8 | 8.9 | 738.4 | 1236.2 | 33.4 | 37.0× |
| Qwen3.5-9B | 16 | 16.9 | 844.7 | 1386.1 | 34.7 | 39.9× |
| Qwen3.5-9B | 32 | 20.6 | 726.3 | 2223.6 | 94.7 | 23.5× |
| Qwen3.5-9B | 64 | 36.9 | 723.2 | 3973.2 | 316.7 | 12.5× |
| Llama 3 8B | 8 | 9.1 | 769.3 | 1521.7 | 30.2 | 50.3× |
| Llama 3 8B | 16 | 15.3 | 823.7 | 1569.6 | 34.6 | 45.4× |
| Llama 3 8B | 32 | 24.0 | 795.2 | 2493.2 | 108.1 | 23.1× |
| Llama 3 8B | 64 | 40.1 | 796.9 | 4190.7 | 361.4 | 11.6× |
| Gemma 4 E4B | 8 | 9.3 | 908.2 | 1559.2 | 45.6 | 34.2× |
| Gemma 4 E4B | 16 | 13.2 | 929.4 | 1713.2 | 46.7 | 36.7× |
| Gemma 4 E4B | 32 | 20.2 | 996.5 | 3190.6 | 120.0 | 26.6× |
| Gemma 4 E4B | 64 | 34.7 | 988.9 | 4764.2 | 335.0 | 14.2× |

The [shape profiles](../benchmarks/step.py) use 200 LoRA pairs for each Qwen profile, 224 for Llama and 258 for Gemma. No base model or backward pass is involved. Each configuration uses seed 7, BF16 factors, fresh normal gradients, a learning rate of `1e-4` and zero weight decay. Gradient generation finishes before timing.

Each row contains ten synchronized steps after two warm-ups. The first step may include compilation and is recorded separately. Wall time includes transfers and CPU decompositions. Shared machine load and cache state affect the results. Fast and the comparison baselines were measured in separate runs on the same machine.

### Fast memory and latency

Peak allocated CUDA memory in MiB and p95 step time in milliseconds. Peak allocation includes factors, gradients, optimizer state and temporaries after warm-up. It excludes reserved memory and driver allocations. The p95 uses linear interpolation.

| Profile | Rank 16 MiB | Rank 16 p95 | Rank 64 MiB | Rank 64 p95 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 708 | 57.6 | 2,864 | 343.9 |
| Qwen3.5-9B | 920 | 37.7 | 3,713 | 346.5 |
| Llama 3 8B | 965 | 43.3 | 3,931 | 371.5 |
| Gemma 4 E4B | 830 | 50.4 | 3,377 | 347.7 |

[Raw samples, first step, p95 and memory at all ranks](../benchmarks/results/rtx3060/steps.csv)

## Rank-8 regression

![Mean validation MSE over 80 optimizer steps on a logarithmic scale.](../benchmarks/results/rtx3060/convergence.png)

| Optimizer | Initial LR | Train MSE | Validation MSE |
| --- | ---: | ---: | ---: |
| Fused AdamW | 0.05 | 6.25e-05 | 7.7e-05 |
| AdaMuon | 0.2 | 0.00728 | 0.00818 |
| Riemannion | 0.2 | 0.000197 | 0.000247 |
| Riemannion Fast | 0.2 | 0.0002 | 0.000253 |

Each seed creates a noise-free rank-8 linear map from 96 to 128 features with 512 training and 256 validation examples. All methods use the same FP32 initialization and full-batch updates.

A pilot on seed 0 selects the learning rate with the lowest validation MSE at step 80 from `0.01`, `0.05` and `0.2` separately for each method. The schedule multiplies that rate by `1 - step / 80` for steps 0 through 79. The table averages the final errors for seeds 1, 2 and 3. The Riemannion curves largely overlap.

[Regression script](../benchmarks/convergence.py) · [All curves including pilot runs](../benchmarks/results/rtx3060/convergence.csv)

## Optimizer settings

The [benchmark factory](../benchmarks/common.py) uses the following CSV keys. All runs use zero weight decay.

| CSV key | Update |
| --- | --- |
| `reference` | [Riemannion](https://arxiv.org/abs/2507.12142) with FP32 geometry and momentum 0.9, one pair at a time |
| `triton` | Riemannion Fast with Triton enabled |
| `batched` | The same Fast optimizer with `use_triton=False`, recorded in CSV as a kernel control |
| `adamw` | PyTorch fused AdamW with default betas and parameter-dtype moments |
| `adamuon` | Local 2D factor baseline based on [Si et al.](https://arxiv.org/abs/2507.11005), BF16 moments, coefficients 0.95, sign of momentum, five Newton–Schulz iterations and target RMS 0.2 |

## Reproduce the measurements

Start with CUDA PyTorch and matching Triton. Run from the repository root with a fresh output directory. The step and regression runs need no model files. The training script reads a pinned snapshot from the Hugging Face cache.

```bash
python -m pip install ".[peft,plots]" bitsandbytes==0.49.2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.step --out results --svd-workers 6
python -m benchmarks.convergence --out results
hf download unsloth/Qwen3.5-4B --revision 3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636
HF_HUB_OFFLINE=1 python -m benchmarks.train --out results
python -m benchmarks.plots results
```

To regenerate the figures from the recorded CSV files, run `python -m benchmarks.plots benchmarks/results/rtx3060` with Matplotlib installed.
