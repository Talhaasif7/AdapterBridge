# What is proved, and what the code does

This page derives every bound that the tests check. The derivations were redone from the papers' PDFs
(RAC-LoRA, arXiv:2410.08305v1; Bernoulli-LoRA, arXiv:2508.03820), not copied from them.

## Notation

One layer has a weight `W` with `m` rows and `n` columns. Its update is `s·B·A` with `s = α/r`,
`B` of shape `m×r` and `A` of shape `r×n`. `f` is the loss, `f*` its minimum, `∇f` its gradient in `W`.

| Assumption | Meaning |
|---|---|
| `L`-smooth | `f(U) ≤ f(V) + <∇f(V), U−V> + (L/2)·‖U−V‖²_F` |
| PL with constant `μ` | `‖∇f(W)‖²_F ≥ 2μ·(f(W) − f*)` |

A block *samples B* (left sketch) and trains `A` from zero, or *samples A* (right sketch) and trains
`B` from zero. RAC-LoRA always samples the same side. Bernoulli-LoRA samples `B` with probability `p`.

## 1. One step on the trained factor is a projected gradient step

Take a left sketch. By the chain rule, at `A = 0` the gradient with respect to `A` is `s·Bᵀ∇f(W)`.
One gradient step with learning rate `η` gives `A = −η·s·Bᵀ∇f(W)`. Merging adds `s·B·A` to `W`:

    W⁺ = W − η·s²·B·Bᵀ·∇f(W)

Let `H_B = B(BᵀB)†Bᵀ` be the orthogonal projection onto the columns of `B`.

* **Orthonormal sketch** (`BᵀB = I`): `B·Bᵀ = H_B`, so `W⁺ = W − γ·H_B·∇f(W)` with

      γ = η·(α/r)²

* **Gaussian sketch:** `B·Bᵀ` is not a projection, so plain gradient descent is *not* the method the
  theorem below covers. The papers get the projection by including `(BᵀB)†` in the step for `A`:
  `A = −η·(BᵀB)†Bᵀ∇f(W)`, which gives `γ = η·α/r`. This library does not implement that preconditioned step.

The right sketch is the mirror image: `W⁺ = W − η·s²·∇f(W)·AᵀA`, and `AᵀA = H_A` for orthonormal rows.

The factor `(α/r)²` matters in practice: doubling `α` multiplies the effective step by four. To run at
the theory's largest step, `γ = 1/L`, set `η = (r/α)²/L`.

**Several steps per block.** While `B` stays fixed, each later gradient step on `A` also equals
`W ← W − γ·H_B·∇f(W)` with the same `H_B`. Such a step cannot increase `f` when `γ ≤ 1/L` (section 2), so a
block of `K` steps does at least as well as its first step. The bound below then holds with `T` = number of blocks.

## 2. Linear convergence under PL

For `γ ≤ 1/L`, smoothness and `H² = H = Hᵀ` give

    f(W⁺) ≤ f(W) − γ<∇f, H∇f> + (Lγ²/2)‖H∇f‖²
          = f(W) − γ(1 − Lγ/2)‖H∇f‖²
          ≤ f(W) − (γ/2)‖H∇f‖²

Take the expectation over the sketch. A left sketch gives `E‖H_B∇f‖² = <∇f, E[H_B]∇f>`. For orthonormal
sketches drawn uniformly, `E[H_B]` commutes with every rotation, so it is a multiple of `I`; its trace is
`r`, so `E[H_B] = (r/m)·I`. In the same way `E[H_A] = (r/n)·I`. With probability `p` for the left sketch,

    E‖H∇f‖² = λ_min·‖∇f‖²,     λ_min = p·r/m + (1−p)·r/n

With PL this gives `E f(W⁺) − f* ≤ (1 − γμλ_min)(f(W) − f*)`, and after `T` blocks

    E f(W^T) − f* ≤ (1 − γ·μ·λ_min)^T · (f(W⁰) − f*),     0 < γ ≤ 1/L

This agrees with Theorem 5.5 of the RAC-LoRA paper (`p = 0` or `1`).

**The constant cannot be improved in general.** For `f(W) = ½‖W − W*‖²_F` we have `L = μ = 1`. With `γ = 1` the step gives
`W⁺ − W* = (I − H)(W − W*)`, so `E f(W⁺) = (1 − λ_min)·f(W)`: the bound holds with equality.

**Several layers.** View all weights as one vector. `H` is then block-diagonal and `E[H]` has the value
`p·r/m_l + (1−p)·r/n_l` on layer `l`, so `λ_min` is the minimum over layers. Only the expectation of each
block enters, so it does not matter that the code uses one draw of the side for all layers.

**Dimensions in the papers.** Definitions 4.1 and 4.2 of the RAC-LoRA paper give the sampled factors sizes
`n×r` and `r×m`, while its `W` is `m×n`. That product has the wrong shape, so the two sizes look
swapped. This page uses `B: m×r` and `A: r×n` throughout.

## 3. Full-rank sketches

If `r = m`, an orthonormal `B` is square and `H_B = I`, so the method is exactly gradient descent. For the right
sketch this needs `r = n`. A mixture with `0 < p < 1` therefore needs a square weight with `r = m = n`.

## 4. Why plain LoRA can stall

LoRA's update never has rank above `r`. If the best update has a higher rank, the loss cannot go below the best
rank-`r` value. For `f(W) = ½‖W − W*‖²_F` that value is `½·Σ_{i>r} σ_i²`, where `σ_i` are the singular values of
`W* − W⁰` (Eckart-Young). A chain of `T` blocks reaches rank up to `r·T` and has no such floor.

## 5. What compiling costs

The chain's update is `ΔW = s·Σ B_t·A_t = s·[B_1 … B_T]·[A_1; …; A_T]`, of rank at most `min(r·T, m, n)`. With reduced
QR factorisations of the stacked factors, `ΔW = Q_B·(s·R_B·R_Aᵀ)·Q_Aᵀ`, so an SVD of the small core gives the
singular values of `ΔW`. Keeping the largest `k` is the best rank-`k` approximation, with errors

    Frobenius: sqrt(Σ_{i>k} σ_i²)          spectral: σ_{k+1}

These are the numbers in `certificate.json`. They connect to the loss through smoothness. If `E` is the total error
over all layers and `W` the chain-trained weights,

    f(W + E) − f(W) ≤ ‖∇f(W)‖·‖E‖_F + (L/2)·‖E‖²_F

At a minimiser the first term is zero. For a neural network `L` is unknown, so **the certificate bounds weight error,
not accuracy**. Accuracy has to be measured.

## 6. What is not covered

* **Adam and AdamW.** Their steps are not `−η·gradient`, so section 1 does not apply. The experiments on
  real tasks use AdamW, as the papers' experiments do. The bound says nothing about those runs.
* **Minibatch gradients.** They add a noise term. The papers have separate theorems; the tests here check
  the deterministic case only.
* **LoRA and COLA.** Both factors move, so a block is not a projected gradient step.
* **Gaussian sketches** with plain gradient descent (section 1).
* **Neural networks** need not satisfy the PL condition.

## Where each statement is tested

| Statement | Test |
|---|---|
| One step equals `W − γH∇f(W)`, and does not for Gaussian sketches | `tests/test_train_chain.py::test_one_step_is_a_projected_gradient_step` |
| `E[B·Bᵀ] = (r/m)·I` | `tests/test_compile.py::test_the_projection_is_isotropic` |
| Mean loss stays under the bound | `tests/test_train_chain.py::test_mean_loss_stays_under_the_theoretical_bound` |
| The bound is an equality when the Hessian is the identity | `tests/test_train_chain.py::test_the_bound_is_exact_when_the_hessian_is_the_identity` |
| Full-rank sketches equal gradient descent | `tests/test_train_chain.py::test_full_rank_sketches_give_full_gradient_descent` |
| LoRA stalls at the rank-`r` value, chains do not | `tests/test_train_chain.py::test_lora_stalls_where_chains_keep_improving` |
| Compilation errors equal the discarded singular values | `tests/test_compile.py::test_truncation_error_is_the_discarded_singular_values` |
