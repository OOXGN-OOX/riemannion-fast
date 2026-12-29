# How the optimizer updates a LoRA pair

[API](api.md) · [Verification](testing.md) · [Performance](benchmarks.md)

The method and gradient-informed initialization are from [Bogachev et al., *LoRA meets Riemannion*](https://arxiv.org/abs/2507.12142). This note describes the coordinates, numerical choices and batching used in [the reference](../riemannion.py) and [the fast implementation](../riemannion_fast.py).

## From factor gradients to a tangent vector

Write the unscaled adapter as $X=BA=U\Sigma V^\top$, where $B$ has shape $m\times r$ and $A$ has shape $r\times n$. PEFT scaling is already included in the gradients. For any invertible $S$, the factors $BS$ and $S^{-1}A$ represent the same adapter. A meaningful comparison uses the product and the transported momentum in ambient coordinates.

The optimizer computes the initial thin SVD by factoring $B$ and $A^\top$ with QR and decomposing the $r\times r$ core. The first backward pass used the original factors. With $B=UH$, $A=K V^\top$ and $G=\nabla_X L$, the two linear systems are

$$
H^\top (U^\top G)=g_A,\qquad K(GV)^\top=g_B^\top.
$$

Here $H=U^\top B$ and $K=AV$. `_balanced_grads` solves both systems in FP32 on the first active step of each pair. A pair skipped before a checkpoint follows this path when it first receives a gradient. After an update, the weights are $U\sqrt{\Sigma}$ and $\sqrt{\Sigma}V^\top$, so subsequent steps use diagonal scaling. Rank-deficient input factors can make these solves singular. The factory handles the usual all-zero $B$ before the first forward pass.

The orthogonal tangent projector is

$$
P_X(Z)=UU^\top Z+ZVV^\top-UU^\top ZVV^\top.
$$

Store a tangent vector as $UCV^\top+U_\perp V^\top+UV_\perp^\top$. For the gradient, $C=U^\top GV$, $U_\perp=GV-UC$ and $V_\perp=G^\top U-VC^\top$. The dense $G$ is only needed by the small test oracle.

## Momentum, direction and retraction

1. Combine the projected gradient with the previously transported momentum, $M=\beta\widetilde M+P_X(G)$.
2. Factor the two perpendicular components with QR. In the augmented bases the momentum has the following small block form.

   $$
   \begin{bmatrix} C & R_v^\top \\ R_u & 0 \end{bmatrix}
   $$

3. Compute a polar factor by replacing singular values above $10^{-7}$ times the largest with one and the others with zero. Project the result onto the tangent space to obtain $D$.
4. Retract by truncating the SVD of $(1-\eta\lambda)X-\eta D$ to rank $r$. Reorthogonalize the factors, apply the singular-value floor, then write the balanced weights.
5. Transport $M$ by projection onto the tangent space at the new point. Saving this projected momentum avoids an extra transport at the next step.

The largest core has size $2r\times 2r$. Per pair, work scales as $O((m+n)r^2+r^3)$. Persistent geometric state contains $2(m+n)r+r^2+r$ FP32 values. Gradients, weight buffers, allocator overhead and temporary decompositions require additional memory.

## Batched execution

Compatible pairs share buffers by shape, device, factor dtypes and singular-value floor. The live learning rate, momentum, decay, floor and first-update status determine the active partitions. This allows schedulers to replace group dictionaries and individual layers to skip a step.

The fast path forms Gram matrices and uses shifted CholeskyQR2 with re-projection. Both the factorization status and finite diagonal are checked. When a first-pass pivot is dominated by the shift or Cholesky fails, the affected projections are recomputed by Householder QR. Checking the mask incurs a host synchronization. The optional Triton kernels fuse tall-matrix operations and reduce partial Gram products. SVDs wider than 32 columns currently run on the CPU.

Floating-point differences accumulate, especially around repeated or near-zero singular values. Comparing raw factors across different kernels can be misleading because a singular vector and its negative are both valid.

## Initialization

The default factory chooses a random orthonormal left basis and the span of the existing right factor for a fresh adapter. The small nonzero singular values put the point on the fixed-rank manifold. This changes the initial model slightly.

`loi_initialize_peft` instead uses repeated backward probes and a randomized SVD to select subspaces. It temporarily replaces trainable factors, uses CPU FP32 for the small decompositions and clears gradients. See [the LOI example](../examples/loi_initialization.py). It is intended for a fresh adapter.
