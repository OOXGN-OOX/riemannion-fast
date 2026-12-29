# API and training guide

[Install](../README.md) · [Mathematics](algorithm.md) · [Compatibility](compatibility.md)

## Choose a step implementation

| Import | Behavior |
| --- | --- |
| `from riemannion import riemannion_for_peft` | Reference step, one pair at a time |
| `from riemannion_fast import riemannion_for_peft` | Batched CUDA step, with Triton when installed. Reference fallback on CPU |
| `from riemannion import Riemannion` | Explicit parameter groups, reference |
| `from riemannion_fast import RiemannionFast` | Explicit parameter groups, fast |

### PEFT factory

```python
from riemannion_fast import riemannion_for_peft

optimizer = riemannion_for_peft(
    model, lr=1e-4, momentum=0.9, weight_decay=0.00316,
    init_scale=1e-6, sigma_floor=1e-8, adapter="default",
    seed=7, verbose=False, use_triton=True, svd_workers=1,
)
```

Construct the optimizer **before the first training forward pass**. The factory finds modules with trainable `lora_A[adapter].weight` and `lora_B[adapter].weight`. A zero B is initialized in place. Check `optimizer.param_groups` to confirm which layers were selected. Any other trainable parameters go to the dense AdamW branch, including weights of other trainable adapters. Freeze parameters you want to exclude first.

| Argument | Default | Meaning |
| --- | --- | --- |
| `lr` | `1e-4` | Step size. Schedulers may change each group |
| `momentum` | `0.9` | Heavy-ball coefficient in [0, 1) |
| `weight_decay` | `0.00316` | Decay applied to the adapter product |
| `init_scale` | `1e-6` | Positive initial singular value for all-zero B |
| `sigma_floor` | `1e-8` | Positive lower bound on updated singular values |
| `adapter` | `"default"` | PEFT adapter key |
| `seed` | `None` | CPU generator seed for initialization. Seed the model separately |
| `verbose` | `True` | Report the number of pairs and auxiliary parameters |
| `use_triton` | `True` | Fast factory only. Set to `False` to use PyTorch kernels on CUDA |
| `svd_workers` | `1` | Fast factory only. Maximum number of concurrent CPU SVD calls for cores wider than 32 |

### Explicit groups

```python
from riemannion import init_manifold_
from riemannion_fast import RiemannionFast

# a and b are trainable Parameters. Only initialize a fresh zero-B pair.
init_manifold_(a, b, init_scale=1e-6)
optimizer = RiemannionFast([
    {"params": [a, b], "lora_pair": True, "lr": 1e-4},
    {"params": [bias], "lr": 5e-5, "weight_decay": 0.0},
])
```

The order is `[A, B]` with shapes `(r, n)` and `(m, r)`, on one device, with `2*r <= min(m, n)`. Supply full-rank factors. For a warm start leave both loaded weights intact. Check [the minimal example](../examples/minimal.py) for a complete script.

Both classes accept `lr`, `momentum`, `weight_decay`, `sigma_floor`, `adam_betas=(0.9, 0.999)` and `adam_eps=1e-8`. Only `RiemannionFast` accepts `use_triton` and the keyword-only `svd_workers`. A missing gradient for one factor counts as zero. A pair missing both gradients skips the update, decay and step counter.

### High ranks on CUDA

For rank 32 or 64 with hundreds of pairs, start with `svd_workers=4` or `6` and benchmark on the target machine. Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before starting Python for this comparison. These environment variables affect other CPU operations in the process. Each worker can otherwise launch its own parallel LAPACK call.

The default of one worker keeps SVD calls serial. Larger values split batches of at least 16 cores into independent chunks, with at most one worker per eight matrices. The setting affects both batched CUDA paths. It leaves the reference step, cores up to size 32 and checkpoint format unchanged. Pass the setting again when constructing a new optimizer for resume.

### LOI and diagnostics

- `init_manifold_(wA, wB, init_scale=1e-6, generator=None)` overwrites both factors. Use a CPU generator.
- `loi_initialize_peft(model, backward, *, adapter="default", oversampling=None, power_iterations=1, alpha=None, seed=None, verbose=True)` probes the same loss repeatedly. The callback runs a forward pass and calls `backward()` without stepping. Supply inputs that activate every target layer. Disable stochastic layers and avoid an active gradient accumulation window. Defaults use oversampling `r` and `alpha=-0.01/sqrt(r)`. For uniform ranks with both dimensions at least `3r`, the defaults take 12 backward passes. The function restores the factors if a probe raises. [Example](../examples/loi_initialization.py)
- `lora_spectra(model, adapter="default")` returns singular values by module name, including PEFT scaling. It also examines frozen pairs. Use occasionally because it performs QR and SVD per layer.

## Training and resume

Use the usual PyTorch order. Zero gradients before each accumulation window, call backward on each scaled microbatch loss and step once outside autocast. Unscale gradients before clipping if you use a gradient scaler. A global clipping coefficient depends on factor norms and may change under reparameterization.

Save the model, optimizer and scheduler together. For exact replay include scaler, random number generators and data position. Save `state_dict()` immediately or deep-copy it for an in-memory snapshot. Batched state can share storage with live buffers.

Recreate the same adapter layout and group order. Restore model weights, construct the optimizer and scheduler, then restore their state dictionaries. Avoid re-running LOI on a resumed adapter. Restore in the original dtype for a replay comparison. Previous precision lost to an older checkpoint cannot be reconstructed.

[Full checkpoint example](../examples/checkpoint_resume.py) · [Trainer example with gradient accumulation](../examples/transformers_trainer.py)
