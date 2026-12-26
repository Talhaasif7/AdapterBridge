"""Experiment 4: what adapter rank does a chain-trained model need at serving time?

    python experiments/serving_rank.py [--smoke] [--jobs 2]

Uses the MNIST task of experiment 2. Every run trains for the same number of epochs; the chain length T says how often
the update is merged and restarted. The chain is then compiled to rank k with `adapterbridge compile`, and the
compiled adapter is applied to the base model and tested. There are two references. "Full fine-tuning" is its weight
change, cut to rank k by a dense SVD. "LoRA trained at rank k" is what a compiled chain has to beat: plain
LoRA that trains at the serving rank from the start, with the same optimizer, learning rate and number of epochs.
"""

import copy
import multiprocessing
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from common import COLOURS, axes, parse_args, save, save_figure
from mnist import LAYERS, evaluate, finetune, fit, load, pretrained, steps_per_epoch
from torch import nn

from adapterbridge.core.compiler import compile_chain
from adapterbridge.core.factors import load_adapter

RANKS = [1, 2, 4, 8, 16, 32, 64]
LORA = "LoRA trained at rank k"
METHODS = {
    "RAC-LoRA, frozen B": ("rac", 1.0),
    "Bernoulli-LoRA, p=0.5": ("bernoulli", 0.5),
    "COLA, B random": ("cola", 1.0),
}


def with_update(base: nn.Module, update: dict[str, np.ndarray]) -> nn.Module:
    model = copy.deepcopy(base)
    with torch.no_grad():
        for name, delta in update.items():
            model.get_submodule(name).weight += torch.from_numpy(delta).float()
    return model


def compiled_rows(base: nn.Module, chain_dir: Path, data: dict) -> list[dict[str, Any]]:
    rows = []
    for k in RANKS:
        # SGLang sets no upper limit on the rank, so every k can be compiled and compared.
        certificate = compile_chain(chain_dir, chain_dir.with_name("adapter"), "sglang", rank=k, overwrite=True)
        update = {x.name: x.scale * x.B @ x.A for x in load_adapter(chain_dir.with_name("adapter"))}
        errors = [layer.relative_frobenius_error for layer in certificate.layers]
        accuracy = evaluate(with_update(base, update), data["test_b"])[1]
        rows.append(dict(k=k, compiled_rank=certificate.rank, accuracy=accuracy, worst_error=max(errors),
                         total_error=certificate.total_frobenius_error / certificate.total_frobenius_norm))  # fmt: skip
    return rows


def dense_rows(base: nn.Module, tuned: nn.Module, data: dict) -> list[dict[str, Any]]:
    svds = {}
    for name in LAYERS:
        change = (tuned.get_submodule(name).weight - base.get_submodule(name).weight).detach().numpy()
        svds[name] = np.linalg.svd(change, full_matrices=False)
    # Full fine-tuning also moves the biases. They are kept, so that only the rank is tested.
    shell = copy.deepcopy(tuned)
    for name in LAYERS:
        shell.get_submodule(name).weight = copy.deepcopy(base.get_submodule(name).weight)
    rows = []
    for k in RANKS:
        update = {name: (u[:, :k] * s[:k]) @ vt[:k] for name, (u, s, vt) in svds.items()}
        errors = [np.linalg.norm(s[k:]) / np.linalg.norm(s) for _, s, _ in svds.values()]
        lost, total = (np.sqrt(sum(np.sum(s[i:] ** 2) for _, s, _ in svds.values())) for i in (k, 0))
        accuracy = evaluate(with_update(shell, update), data["test_b"])[1]
        rows.append(dict(k=k, accuracy=accuracy, worst_error=float(max(errors)), total_error=float(lost / total)))
    return rows


def lora_rows(data: dict, seed: int, epochs: int) -> list[dict[str, Any]]:
    rows = []
    for k in RANKS:
        model = finetune(data, seed, epochs, "lora", 1.0, None, r=k)[0]
        rows.append(dict(k=k, accuracy=evaluate(model, data["test_b"])[1]))
    return rows


def one_seed(seed: int, smoke: bool, epochs: int, ranks: list[int], lengths: list[int]) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    data = load(smoke)
    base = pretrained(data, seed, epochs)
    tuned = copy.deepcopy(base)
    fit(tuned, None, data, "b", epochs, seed)
    merged = evaluate(tuned, data["test_b"])[1]
    results = [dict(method="Full fine-tuning", r=None, T=None, seed=seed, merged_accuracy=merged,
                    ranks=dense_rows(base, tuned, data)),
               dict(method=LORA, seed=seed, ranks=lora_rows(data, seed, epochs))]  # fmt: skip
    for name, (method, p) in METHODS.items():
        for r in ranks:
            for T in lengths:
                block_steps = steps_per_epoch(data) * epochs // T
                model, chain = finetune(data, seed, epochs, method, p, block_steps, r=r)
                with tempfile.TemporaryDirectory() as tmp:
                    chain.save(Path(tmp) / "chain")
                    rows = compiled_rows(base, Path(tmp) / "chain", data)
                merged = evaluate(model, data["test_b"])[1]
                results.append(
                    dict(method=name, r=r, T=len(chain.blocks), seed=seed, merged_accuracy=merged, ranks=rows)
                )
                print({k: v for k, v in results[-1].items() if k != "ranks"}, flush=True)
    return results


def main() -> None:
    args = parse_args(__doc__, jobs=dict(type=int, default=1, help="processes, one seed each"))
    config: dict[str, Any] = dict(epochs=50, seeds=[0, 1, 2], update_ranks=[1, 4], chain_lengths=[5, 50])
    if args.smoke:
        config = dict(epochs=2, seeds=[0], update_ranks=[1], chain_lengths=[2, 4])
    data = load(args.smoke)
    if steps_per_epoch(data) * config["epochs"] % max(config["chain_lengths"]):
        print("note: the last block of the longest chain is shorter than the others")
    work = partial(one_seed, smoke=args.smoke, epochs=config["epochs"], ranks=config["update_ranks"],
                   lengths=config["chain_lengths"])  # fmt: skip
    if args.jobs == 1:
        runs = [row for seed in config["seeds"] for row in work(seed)]
    else:
        with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
            runs = [row for part in pool.imap(work, config["seeds"]) for row in part]

    lora = np.array([[row["accuracy"] for row in x["ranks"]] for x in runs if x["method"] == LORA])
    lora_summary = dict(k=RANKS, accuracy=lora.mean(0).tolist(), accuracy_std=lora.std(0, ddof=len(lora) > 1).tolist())
    compiled, summary = [x for x in runs if x["method"] != LORA], []
    for key in dict.fromkeys((x["method"], x["r"], x["T"]) for x in compiled):
        group = [x for x in compiled if (x["method"], x["r"], x["T"]) == key]
        accuracy = np.array([[row["accuracy"] for row in x["ranks"]] for x in group])
        merged = np.array([x["merged_accuracy"] for x in group])
        error = np.array([[row["worst_error"] for row in x["ranks"]] for x in group])
        total = np.array([[row["total_error"] for row in x["ranks"]] for x in group])

        def smallest(ok: np.ndarray) -> int | None:
            return next((k for k, good in zip(RANKS, ok, strict=True) if good), None)

        summary.append(
            dict(
                method=key[0], r=key[1], T=key[2], merged_accuracy=merged.mean(), k=RANKS,
                accuracy=accuracy.mean(0).tolist(), accuracy_std=accuracy.std(0, ddof=len(group) > 1).tolist(),
                worst_weight_error=error.mean(0).tolist(), total_weight_error=total.mean(0).tolist(),
                k_for_mean_accuracy_within_half_a_point=smallest(accuracy.mean(0) >= merged.mean() - 0.5),
                k_for_weight_error_below_1_percent=smallest(error.mean(0) <= 0.01),
            )
        )  # fmt: skip
        print({k: v for k, v in summary[-1].items() if not isinstance(v, list)})
    path = save(
        "serving_rank", args.smoke, config, dict(summary=summary, lora_trained_at_rank_k=lora_summary, runs=runs)
    )

    figure, (left, right) = axes(2, "MNIST: accuracy and weight error after compiling a chain to rank k")
    longest = max(config["chain_lengths"])
    shown = [x for x in summary if x["r"] in (None, 1) and x["T"] in (None, longest)]
    # Some curves lie on top of each other: open markers of different shape and size keep them all visible.
    for colour, marker, size, row in zip(COLOURS, "osD^", (6, 11, 5, 8), shown, strict=False):
        style = dict(color=colour, marker=marker, markersize=size, markerfacecolor="none", markeredgewidth=1.5)
        label = row["method"] + ("" if row["T"] is None else f" (r = 1, T = {row['T']})")
        left.plot(RANKS, row["accuracy"], label=label, **style)
        right.plot(RANKS, row["total_weight_error"], label=label, **style)
    left.plot(RANKS, lora_summary["accuracy"], color="#666666", linestyle="--", marker="x", markersize=6, label=LORA)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks(RANKS, [str(k) for k in RANKS])
        ax.set_xlabel("rank k of the compiled adapter")
    left.set_ylabel("test accuracy, digits 5-9 (%)")
    right.set_ylabel("relative weight error, all layers")
    left.legend(fontsize=8)
    save_figure(figure, path)


if __name__ == "__main__":
    main()
