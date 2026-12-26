"""Experiment 1: measured convergence of chain training on a quadratic, against the bound in docs/theory.md.

    python experiments/quadratic.py [--smoke]

f(W) = ½<W - W*, P (W - W*) Q> with known L and μ, exact gradients, one gradient step per block, γ = 1/L.
"""

import math

import numpy as np
import torch
from common import COLOURS, axes, parse_args, save, save_figure
from torch import nn

from adapterbridge.chain import Chain, ChainConfig

M, N = 20, 10
RESOLVED = 1e-20  # below this share of the first loss, double precision leaves mostly rounding noise


def problem(condition: float) -> tuple[torch.Tensor, ...]:
    """P and Q have eigenvalues between 1/sqrt(condition) and 1, so L = 1 and μ = 1/condition."""
    rng = np.random.default_rng(0)

    def spd(d: int) -> torch.Tensor:
        q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        return torch.from_numpy(q @ np.diag(np.linspace(1 / math.sqrt(condition), 1.0, d)) @ q.T)

    return spd(M), spd(N), torch.from_numpy(rng.normal(size=(M, N)))


def run(
    P: torch.Tensor, Q: torch.Tensor, target: torch.Tensor, p: float, r: int, seed: int, blocks: int
) -> list[float]:
    model = nn.Sequential(nn.Linear(N, M, bias=False, dtype=torch.float64))
    model[0].weight.data.zero_()
    config = ChainConfig(method="bernoulli", p=p, r=r, alpha=r, block_steps=1, seed=seed, target_modules=["0"])
    chain = Chain(model, config)
    optimizer = torch.optim.SGD(chain.parameters(), lr=1.0)  # alpha = r, so γ = lr = 1/L
    identity, losses = torch.eye(N, dtype=torch.float64), []
    for t in range(blocks + 1):
        D = model(identity).T - target
        loss = 0.5 * (D * (P @ D @ Q)).sum()
        losses.append(loss.item())
        if t < blocks:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            chain.step(optimizer)
    return losses


def measured_rate(mean: np.ndarray) -> tuple[float, int]:
    """The average factor per block, and the number of blocks it covers: those whose loss is still resolved."""
    last = int(np.flatnonzero(mean > RESOLVED * mean[0])[-1])
    return float((mean[last] / mean[0]) ** (1 / last)), last


def main() -> None:
    args = parse_args(__doc__)
    torch.set_num_threads(1)
    config = dict(
        m=M, n=N, conditions=[1, 10], ps=[0.0, 0.5, 1.0], ranks=[1, 2, 5], blocks=300, seeds=list(range(30)),
    )  # fmt: skip
    if args.smoke:
        config.update(ps=[0.5], ranks=[2], blocks=50, seeds=[0, 1, 2])
    results = []
    for condition in config["conditions"]:
        P, Q, target = problem(condition)
        for r in config["ranks"]:
            for p in config["ps"]:
                T = config["blocks"]
                runs = np.array([run(P, Q, target, p, r, seed, T) for seed in config["seeds"]])
                lam = p * r / M + (1 - p) * r / N
                bound = runs[0, 0] * (1 - lam / condition) ** np.arange(T + 1)
                mean, error = runs.mean(0), runs.std(0, ddof=1) / math.sqrt(len(runs))
                factor, last = measured_rate(mean)
                # From block 1: at block 0 both sides are the same number up to rounding.
                exceeds = mean[1 : last + 1] > bound[1 : last + 1] * (1 + 1e-9) + 3 * error[1 : last + 1]
                every = max(1, T // 30)
                results.append(
                    dict(
                        condition=condition, r=r, p=p, lambda_min=lam,
                        measured_factor_per_block=factor, blocks_measured=last,
                        bound_factor_per_block=1 - lam / condition,
                        mean_exceeds_bound_by_3_standard_errors=bool(exceeds.any()),
                        block=list(range(0, T + 1, every)),
                        mean_loss=mean[::every].tolist(), standard_error=error[::every].tolist(),
                        bound=bound[::every].tolist(),
                    )
                )  # fmt: skip
                print({k: v for k, v in results[-1].items() if not isinstance(v, list)}, flush=True)
    path = save("quadratic", args.smoke, config, results)

    figure, panels = axes(
        len(config["conditions"]), "Quadratic, p = 0.5: mean loss (solid) and theoretical bound (dashed)"
    )
    for ax, condition in zip(panels, config["conditions"], strict=True):
        for colour, r in zip(COLOURS, config["ranks"], strict=False):
            row = next(x for x in results if (x["condition"], x["r"], x["p"]) == (condition, r, 0.5))
            ax.plot(row["block"], row["mean_loss"], color=colour, label=f"r = {r}")
            ax.plot(row["block"], row["bound"], color=colour, linestyle="--", linewidth=1.2)
        ax.set(yscale="log", xlabel="block", title=f"L/μ = {condition}")
        ax.set_ylim(bottom=1e-9)
        ax.legend()
    panels[0].set_ylabel("f(W) − f*")
    save_figure(figure, path)


if __name__ == "__main__":
    main()
