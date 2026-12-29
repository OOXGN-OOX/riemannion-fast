# RTX 3060 benchmarks

[Training](#qwen35-4b-training) · [Optimizer steps](#optimizer-steps) · [Regression](#rank-8-regression) · [Reproduce](#reproduce-the-measurements)

Three experiments answer different questions. Training measures how many input tokens a short run processes. The step benchmark isolates optimizer overhead on generated tensors. Regression measures how closely each optimizer can fit a known low-rank map.

The measurements used one NVIDIA GeForce RTX 3060 (12 GB) under WSL2, an Intel Core i5-10400F, one PyTorch CPU thread, CUDA 12.8, PyTorch 2.10.0 and Triton 3.6.0. [Recorded environment](../benchmarks/results/rtx3060/environment.json)

## Qwen3.5-4B training

![Median training throughput per optimizer. See the table for exact values.](../benchmarks/results/rtx3060/training.png)

| Optimizer | Input tokens/s | Peak MiB | Initial loss | Final loss |
| --- | ---: | ---: | ---: | ---: |
| Fused AdamW | 98.3 | 3,996 | 1.2934 | 1.0354 |
| AdaMuon | 42.0 | 3,880 | 1.2934 | 1.2883 |
| Reference | 32.6 | 3,996 | 1.2934 | 1.1738 |
| Batched PyTorch | 81.4 | 4,118 | 1.2934 | 1.1746 |
| Fast · Triton | 102.1 | 4,118 | 1.2934 | 1.1763 |

The Triton path processed 3.13 times as many tokens per second as the reference. The throughput ranges for Triton and fused AdamW overlap. Fused AdamW had the lowest mean final loss on the generated arithmetic text.

Throughput is the median of three runs. Each run divides 512 input tokens by the total time for eight training steps. Memory is the highest peak across the runs. Loss is the mean cross-entropy over three independently seeded evaluation streams before training and after ten updates, including two warm-up updates.

- **Model.** The text model from [unsloth/Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B) loads with NF4 double quantization and BF16 compute. PEFT adds 200 FP32 LoRA pairs, rank 16, alpha 16, dropout zero. All methods start from the same balanced factors for each seed.
- **Data.** Random integers from 0 to 99 form strings such as `17 + 5 = 22`. The tokenizer packs the stream into blocks of 64 tokens, one per step. The causal loss covers the whole sequence, including formatting. Four evaluation blocks use a separate random stream. Individual sums may repeat.
- **Timing.** CUDA synchronizes before and after each step. Timing includes clearing gradients, forward, backward and the optimizer. Loading, tokenization and evaluation are excluded. The optimizer order rotates across seeds 7, 11 and 19. The base model stays resident and each run resets the adapters and optimizer state.

This short workload tests integration and throughput at a shared learning rate of `1e-4`. The learning rate was not tuned for each method. Losses here cannot establish reasoning accuracy, generalization or final model quality. Throughput depends on sequence length, batch size, quantization and other activity on the machine.

[Training script](../benchmarks/train.py) · [Per-step losses, timings and memory](../benchmarks/results/rtx3060/train.csv)

## Optimizer steps

![Rank-16 median times for reference, batched PyTorch and Triton.](../benchmarks/results/rtx3060/step.png)

Values are median milliseconds per `optimizer.step()`. Lower is faster. The ratio divides the reference time by the Triton time before rounding the table to one decimal place.

| Profile | Rank | AdamW | AdaMuon | Reference | Batched | Triton | Ref / Triton |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 8 | 8.6 | 670.9 | 1269.0 | 138.1 | 44.3 | 28.6× |
| Qwen3.5-4B | 16 | 14.2 | 768.1 | 1281.0 | 190.6 | 95.2 | 13.5× |
| Qwen3.5-4B | 32 | 17.8 | 684.8 | 2154.7 | 406.1 | 226.8 | 9.5× |
| Qwen3.5-4B | 64 | 29.9 | 698.4 | 3691.7 | 1035.8 | 1098.2 | 3.4× |
| Qwen3.5-9B | 8 | 8.9 | 738.4 | 1236.2 | 174.3 | 33.4 | 37.0× |
| Qwen3.5-9B | 16 | 16.9 | 844.7 | 1386.1 | 216.5 | 40.1 | 34.6× |
| Qwen3.5-9B | 32 | 20.6 | 726.3 | 2223.6 | 483.5 | 228.6 | 9.7× |
| Qwen3.5-9B | 64 | 36.9 | 723.2 | 3973.2 | 1108.2 | 1283.1 | 3.1× |
| Llama 3 8B | 8 | 9.1 | 769.3 | 1521.7 | 179.8 | 34.5 | 44.1× |
| Llama 3 8B | 16 | 15.3 | 823.7 | 1569.6 | 219.5 | 37.2 | 42.2× |
| Llama 3 8B | 32 | 24.0 | 795.2 | 2493.2 | 489.2 | 259.3 | 9.6× |
| Llama 3 8B | 64 | 40.1 | 796.9 | 4190.7 | 1259.1 | 1407.3 | 3.0× |
| Gemma 4 E4B | 8 | 9.3 | 908.2 | 1559.2 | 147.3 | 49.8 | 31.3× |
| Gemma 4 E4B | 16 | 13.2 | 929.4 | 1713.2 | 183.9 | 52.1 | 32.9× |
| Gemma 4 E4B | 32 | 20.2 | 996.5 | 3190.6 | 465.9 | 289.7 | 11.0× |
| Gemma 4 E4B | 64 | 34.7 | 988.9 | 4764.2 | 1237.1 | 1350.6 | 3.5× |

Fused AdamW took the least time in all 16 configurations. Among Riemannion paths, Triton led at ranks 8, 16 and 32. Batched PyTorch led at 64. In both fast paths the SVD helper moves matrices wider than 32 columns to the CPU. The largest cores are `2r × 2r`, so ranks 32 and 64 include CPU computation and transfers.

### Rank-16 memory and latency

The first five numeric columns show peak allocated GPU memory in MiB. The last column gives the 95th percentile of Triton step time in milliseconds.

| Profile | AdamW | AdaMuon | Reference | Batched | Triton | Triton p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 233 | 243 | 366 | 833 | 738 | 107.5 |
| Qwen3.5-9B | 314 | 318 | 479 | 1,085 | 957 | 55.2 |
| Llama 3 8B | 328 | 332 | 501 | 1,158 | 1,006 | 43.3 |
| Gemma 4 E4B | 274 | 277 | 417 | 1,008 | 864 | 62.8 |

Peak memory uses `torch.cuda.max_memory_allocated()` after resetting the counter at the end of warm-up. It includes live tensors, optimizer state and temporaries. PyTorch reserved memory and driver allocations are excluded. The CSV also records allocations before optimizer construction and after the last step. Batching uses more peak memory than the reference across these four rank-16 profiles.

### Workload and timing

- The [shape definitions](../benchmarks/step.py) approximate projection workloads. Qwen3.5 uses 200 pairs per profile, Llama 3 uses 224 and Gemma 4 uses 258. The [Gemma configuration](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json) is modeled with 18 shared-KV layers. No model weights, activations or backward passes enter this experiment.
- Each configuration uses seed 7, BF16 factors, fresh normal gradients and a learning rate of `1e-4`. Gradient generation finishes before timing. A wall clock and CUDA synchronization capture both host and device work. The first of two warm-up steps includes lazy initialization and may include compilation. Cache state varies by run.
- Each row contains ten measured steps from a single run in fixed method order. The p95 uses linear interpolation. Short samples are sensitive to background load, clock changes and warm caches. Repeat these timings on the target machine.

[Raw step samples, first step, p95 and memory at all ranks](../benchmarks/results/rtx3060/steps.csv)

## Rank-8 regression

![Mean validation MSE over 80 optimizer steps on a logarithmic scale.](../benchmarks/results/rtx3060/convergence.png)

| Optimizer | Initial LR | Train MSE | Validation MSE |
| --- | ---: | ---: | ---: |
| Fused AdamW | 0.05 | 6.25e-05 | 7.7e-05 |
| AdaMuon | 0.2 | 0.00728 | 0.00818 |
| Reference | 0.2 | 0.000197 | 0.000247 |
| Batched PyTorch | 0.2 | 0.0002 | 0.000252 |
| Fast · Triton | 0.2 | 0.0002 | 0.000253 |

The target is a noise-free rank-8 linear map from 96 to 128 features. Each seed creates a fresh problem with 512 training and 256 validation examples. The FP32 factors use the same initialization across methods. Each update uses all 512 training examples.

A pilot on seed 0 selects the rate with the lowest validation MSE at step 80 from `0.01`, `0.05` and `0.2` separately for each method. The schedule multiplies that rate by `1 - step / 80` for steps 0 through 79. The table averages the final errors for seeds 1, 2 and 3. The pilot is excluded. Similar curves can overlap on the plot.

[Regression script](../benchmarks/convergence.py) · [All curves including pilot runs](../benchmarks/results/rtx3060/convergence.csv)

## Optimizer settings

All runs use zero weight decay. The [benchmark factory](../benchmarks/common.py) constructs five optimizers.

| CSV key | Update |
| --- | --- |
| `adamw` | PyTorch fused AdamW on individual factors with default betas and parameter-dtype moments |
| `adamuon` | Local 2D factor baseline based on [Si et al.](https://arxiv.org/abs/2507.11005), BF16 moments, coefficients 0.95, sign of momentum, five Newton–Schulz iterations and target RMS 0.2 |
| `reference` | [Riemannion](https://arxiv.org/abs/2507.12142) with FP32 geometry and momentum 0.9, one pair at a time |
| `batched` | Riemannion Fast with `use_triton=False` |
| `triton` | Riemannion Fast with fused Triton kernels enabled |

The baselines differ in precision, optimizer state, Python overhead and kernel fusion. Timings compare these specific implementations.

## Reproduce the measurements

Use a fresh output directory and the repository root. Start with a CUDA build of PyTorch and matching Triton. The step and regression runs need no model files. The optional training run reads a pinned snapshot from the Hugging Face cache.

```bash
python -m pip install ".[peft,plots]" bitsandbytes==0.49.2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.step --out results
python -m benchmarks.convergence --out results

hf download unsloth/Qwen3.5-4B --revision 3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636
HF_HUB_OFFLINE=1 python -m benchmarks.train --out results
python -m benchmarks.plots results
```

The scripts refuse to overwrite existing CSV files. For a smaller timing run use `python -m benchmarks.step --out quick --profiles qwen35-4b --ranks 16 --methods batched triton`. The [plot script](../benchmarks/plots.py) expects all default configurations. To regenerate just the published figures from the recorded data, run `python -m benchmarks.plots benchmarks/results/rtx3060` with Matplotlib installed.
