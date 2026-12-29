# How Riemannion updates a LoRA pair

[API](api.md) · [Verification](testing.md) · [Benchmarks](benchmarks.md)

Riemannion updates the adapter matrix $X = BA$ at fixed rank $r$. The [reference implementation](../riemannion.py) processes one pair at a time. [Riemannion Fast](../riemannion_fast.py) batches the same operations on CUDA. Both work with thin factors and small square matrices. The largest SVD is $2r \times 2r$.

The method and loss-informed initialization follow [Bogachev et al., *LoRA meets Riemannion*](https://arxiv.org/abs/2507.12142).

## Starting point

For a layer with $n$ inputs and $m$ outputs, the optimizer stores a thin SVD of the unscaled adapter. PEFT includes its scaling factor in the gradients.

```math
X = BA = U\Sigma V^\top
```

| Factor | Shape | Role |
| --- | --- | --- |
| $B$ | $m \times r$ | Output weights |
| $A$ | $r \times n$ | Input weights |
| $U$, $V$ | $m \times r$, $n \times r$ | Orthonormal bases |
| $\Sigma$ | $r \times r$ | Diagonal matrix of singular values |

**Fresh adapter.** An all-zero $B$ gives rank zero. Before the first forward pass, the PEFT factory chooses a random orthonormal left basis, keeps the row space of $A$ and sets each singular value to `init_scale`. This introduces a small perturbation. For a loss-informed start, [LOI](../examples/loi_initialization.py) uses repeated backward passes and a randomized SVD to choose both subspaces.

**Existing adapter.** Supply full-rank factors with $2r \leq \min(m,n)$. On the first active step, QR factorizations of $B$ and $A^\top$ reduce the initial SVD to an $r \times r$ matrix.

## From factor gradients to the update

### 1. Recover the gradient in the current basis

For every invertible $S$, the factors $BS$ and $S^{-1}A$ give the same product. Their gradients depend on the chosen factors. The first backward pass therefore needs a change of basis.

Let $G = \nabla_X L$ and let $g_A$ and $g_B$ be the gradients from autograd. Write $B = UH$ and $A = JV^\top$, where $H = U^\top B$ and $J = AV$. On each pair’s first active step, `_balanced_grads` solves two systems in FP32.

```math
\begin{aligned}
H^\top (U^\top G) &= g_A \\
J (GV)^\top &= g_B^\top
\end{aligned}
```

After the first update, both factors share the singular values equally. The two solves reduce to diagonal scaling.

### 2. Project the gradient and add momentum

The tangent projection keeps the components that change the adapter within the fixed-rank manifold to first order.

```math
P_X(G) = UU^\top G + GVV^\top - UU^\top GVV^\top
```

The two products from step 1 suffice to compute this projection without allocating the dense gradient. With momentum coefficient $\beta$ and transported momentum $\widetilde M$, the update is

```math
M = \beta \widetilde M + P_X(G).
```

### 3. Compute the direction in a small matrix

Store $M$ as three blocks. The columns of $Y_u$ are orthogonal to $U$, and those of $Y_v$ are orthogonal to $V$.

```math
M = UCV^\top + Y_u V^\top + UY_v^\top
```

Factor $Y_u = Q_u R_u$ and $Y_v = Q_v R_v$ with QR. In the extended bases $[U, Q_u]$ and $[V, Q_v]$, the entire momentum fits in one square matrix.

```math
K =
\begin{bmatrix}
C & R_v^\top \\
R_u & 0
\end{bmatrix}
```

Compute the SVD of $K$. Replace each singular value above $10^{-7}$ times the largest with one and set the rest to zero. This gives a truncated polar factor. Setting its lower-right block to zero projects it back onto the tangent space. The resulting direction $D$ stays in the same bases.

### 4. Restore the rank and transport momentum

With learning rate $\eta$ and weight decay $\lambda$, truncate the proposed update to rank $r$. The brackets denote reconstruction from the leading $r$ singular components.

```math
X_{+} = [(1-\eta\lambda)X - \eta D]_r
```

The optimizer reorthogonalizes both bases with QR and refines the spectrum with an $r \times r$ SVD. `sigma_floor` bounds the retained singular values from below. The balanced factors written back to the model are

```math
B_{+} = U_{+}\sqrt{\Sigma_{+}}, \qquad
A_{+} = \sqrt{\Sigma_{+}}V_{+}^\top.
```

The next step starts with $\widetilde M_{+} = P_{X_{+}}(M)$. To check factorization invariance, compare the products $BA$ and transported momenta in the same coordinates. Individual singular vectors can change sign.

## How Fast schedules the work

Fast groups pairs by shape, device, factor dtypes and singular-value floor. Within each step it partitions active pairs by their current optimizer settings and whether they need the initial gradient conversion. Pairs missing both gradients skip the step.

| LoRA rank | Polar factor and retraction | Final refinement |
| --- | --- | --- |
| 1–16 | GPU | GPU |
| 17–32 | CPU, one round trip | GPU |
| 33 and above | CPU, one round trip | CPU |

For cores wider than 32 columns, Fast transfers the momentum core and spectrum together. The CPU computes both dependent SVDs and sends back only the retained vectors and values. [`svd_workers`](api.md#high-ranks-on-cuda) controls how many batches of independent cores can run concurrently. The default is one worker.

**QR stability.** Shifted CholeskyQR2 reprojects the basis between passes. Fast checks the Cholesky status and diagonal. If the factorization fails or the shift dominates a first-pass pivot, the affected projections use Householder QR. One mask transfer per partition identifies these projections across all buckets.

**Triton kernels.** At ranks 33–64, updates with two matrix products use 32-row tiles to reduce register pressure. For at least 1,024 rows and a padded rank of 32 or 64, each Gram program accumulates four 64-row products before writing a partial result. The second QR pass and momentum transport reuse temporary buffers.

Per pair, the step costs $O((m+n)r^2 + r^3)$ operations. Persistent geometry and momentum occupy $2(m+n)r + r^2 + r$ FP32 values. [Measured peak memory](benchmarks.md#fast-memory-and-latency) also includes weights, gradients and temporary storage.
