"""Companion to experiment 1: how often does the mean of 30 seeds rise above an exact bound by chance?

    python experiments/quadratic_chance.py [--smoke]

For L/μ = 1 the bound is an equality, so a finite average lies above it about as often as below. This simulates the
theory itself, W⁺ - W* = (I - b·bᵀ)(W - W*) with b uniform on the sphere (r = 1, p = 1), without using the library.
It reports how often a batch of 30 runs exceeds the bound by 3 standard errors at some step, which is the
criterion in quadratic.py, and the ratio of the mean over all runs to the bound.
"""

import numpy as np
from common import parse_args, save

M, N, SEEDS = 20, 10, 30


def main() -> None:
    args = parse_args(__doc__)
    config = dict(m=M, n=N, r=1, p=1.0, blocks=50 if args.smoke else 300, batches=20 if args.smoke else 300, seed=12345)
    rng = np.random.default_rng(config["seed"])
    T, runs = config["blocks"], config["batches"] * SEEDS
    D = np.broadcast_to(rng.normal(size=(M, N)), (runs, M, N)).copy()
    loss = np.empty((runs, T + 1))
    loss[:, 0] = np.einsum("rmn,rmn->r", D, D)
    for t in range(T):
        b = rng.normal(size=(runs, M))
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        D -= b[:, :, None] * np.einsum("rm,rmn->rn", b, D)[:, None, :]
        loss[:, t + 1] = np.einsum("rmn,rmn->r", D, D)
    bound = loss[0, 0] * (1 - 1 / M) ** np.arange(T + 1)
    batches = loss.reshape(config["batches"], SEEDS, T + 1)
    limit = bound * (1 + 1e-9) + 3 * batches.std(1, ddof=1) / np.sqrt(SEEDS)
    flagged = np.any((batches.mean(1) > limit)[:, 1:], axis=1)
    ratio = loss.mean(0) / bound
    steps = [t for t in (1, 20, 50, 100) if t <= T]
    results = dict(share_of_batches_flagged=float(flagged.mean()), mean_over_bound={t: float(ratio[t]) for t in steps})
    print(results)
    save("quadratic_chance", args.smoke, config, results)


if __name__ == "__main__":
    main()
