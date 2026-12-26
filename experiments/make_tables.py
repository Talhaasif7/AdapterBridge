"""Write the result tables in experiments/README.md and README.md from the raw JSON files, so no number is typed by hand.

python experiments/make_tables.py
"""

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PAGE, FRONT = HERE / "README.md", HERE.parent / "README.md"
MARK = "<!-- Everything below is written by experiments/make_tables.py. Do not edit it by hand. -->"
# The README is also the page on PyPI, where relative links do not work.
REPOSITORY = "https://github.com/Talhaasif7/adapterbridge/blob/main"
RAW = "https://raw.githubusercontent.com/Talhaasif7/adapterbridge/main"
FRONT_MARKS = ("<!-- Results: written by experiments/make_tables.py. -->", "<!-- End of the results. -->")


def load(name: str) -> dict[str, Any] | None:
    path = HERE / "results" / f"{name}.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *rows]) + "\n"


def provenance(name: str, record: dict[str, Any]) -> str:
    return (
        f"`{record['command']}`, commit `{record['commit'][:7]}`, {record['wall_seconds'] / 60:.0f} minutes. "
        f"Raw data: [results/{name}.json](results/{name}.json)\n"
    )


def number(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def quadratic() -> str:
    record = load("quadratic")
    text = "## 1. Quadratic: measured rate and bound\n\n"
    if record is None:
        return text + "Not yet run.\n"
    rows = [
        [str(x["condition"]), str(x["r"]), str(x["p"]), f"{x['lambda_min']:.3f}", f"{x['measured_factor_per_block']:.4f}",
         f"{x['bound_factor_per_block']:.4f}", str(x["blocks_measured"]), "yes" if x["mean_exceeds_bound_by_3_standard_errors"] else "no"]
        for x in record["results"]
    ]  # fmt: skip
    header = [
        "L/μ",
        "r",
        "p",
        "λ_min",
        "measured factor per block",
        "bound",
        "blocks measured",
        "mean above bound + 3 s.e.?",
    ]
    seeds, blocks = len(record["config"]["seeds"]), record["config"]["blocks"]
    note = (
        f"Mean over {seeds} seeds, {blocks} blocks. A smaller factor is faster. The measured factor and the last column use only the blocks whose mean "
        "loss is above 1e-20 of the first one: below that, double precision leaves mostly rounding noise.\n\n"
        "![Quadratic](results/quadratic.png)\n"
    )
    chance = load("quadratic_chance")
    if chance is not None:
        found = chance["results"]
        low, high = min(found["mean_over_bound"].values()), max(found["mean_over_bound"].values())
        note += (
            "\nFor L/μ = 1 the bound is an equality, so an average over finitely many seeds can fall on either side of it. A "
            f"simulation of the theory itself, without this library, flags {100 * found['share_of_batches_flagged']:.1f}% of batches of "
            f"30 seeds in the same way. Over all its {30 * chance['config']['batches']} runs, the mean divided by the bound is between "
            f"{low:.3f} and {high:.3f} ([results/quadratic_chance.json](results/quadratic_chance.json)).\n"
        )
    return text + provenance("quadratic", record) + "\n" + table(header, rows) + "\n" + note


def mnist() -> str:
    record = load("mnist")
    text = "## 2. MNIST: pretrain on 0-4, fine-tune on 5-9, rank 1\n\n"
    if record is None:
        return text + "Not yet run.\n"
    summary = record["results"]["summary"]
    reset = {x["method"]: x for x in summary if x["reset_optimizer"] is True}
    constant = {
        x["method"]: x for x in (load("mnist_constant_lr") or {"results": {"summary": []}})["results"]["summary"]
    }
    rows = []
    for x in summary:
        if x["reset_optimizer"] is True:
            continue
        fixed, other = constant.get(x["method"]), reset.get(x["method"])
        rows.append(
            [x["method"], f"{x['mean']:.1f} ± {x['std']:.1f}", f"{x['median']:.1f}",
             *(f"{y['mean']:.1f} ± {y['std']:.1f}" if y else "–" for y in (fixed, other)),
             number(x["rac_lora_paper"]), number(x["bernoulli_lora_paper"], 2)]
        )  # fmt: skip
    header = [
        "Method",
        "ours, mean ± std",
        "ours, median",
        "ours, constant learning rate",
        "ours, optimizer reset at restarts",
        "RAC-LoRA paper",
        "Bernoulli-LoRA paper",
    ]
    ours = {x["method"]: x for x in summary if x["reset_optimizer"] is not True}
    restarted = [
        name for name in ours if name.startswith(("COLA", "RAC", "Bern")) and ours[name]["bernoulli_lora_paper"]
    ]
    gap = max(abs(ours[name]["median"] - ours[name]["bernoulli_lora_paper"]) for name in restarted)
    frozen = [x["accuracy"] for x in record["results"]["runs"] if x["method"] == "Frozen B"]
    note = f"""Test accuracy in percent, {summary[0]["seeds"]} seeds. The papers' columns are copied from their Table 3; the Bernoulli-LoRA paper
reports medians of 20 seeds.

**What it shows**

* Restarting helps a lot at rank 1, and every low-rank method stays below full fine-tuning.
* RAC-LoRA beats LoRA but is not more accurate than COLA, which trains both factors: {ours["RAC-LoRA, frozen B"]["mean"]:.2f} against
  {ours["COLA, B random"]["mean"]:.2f} with B sampled, {ours["RAC-LoRA, frozen A"]["mean"]:.2f} against {ours["COLA, A random"]["mean"]:.2f} with A sampled.
  What it offers instead is fewer trained parameters, and a convergence theorem for gradient descent.
* Bernoulli-LoRA with p = 0.5 lands between the two RAC-LoRA variants. With p = 0.99 it matches the better one.
* Resetting the optimizer at each restart, which the authors' code does not do, was slightly better on average for every method.

**Differences from the papers**

* COLA, RAC-LoRA and Bernoulli-LoRA are within {gap:.1f} points of the Bernoulli-LoRA paper's medians.
* A frozen factor without restarts depends on one random direction for the whole run, so the seed matters: our standard deviations
  are {ours["Frozen A"]["std"]:.1f} and {ours["Frozen B"]["std"]:.1f}, and the Bernoulli-LoRA paper reports 6.9 and 7.2. The RAC-LoRA paper's 81.6 is still
  above our best seed, {max(frozen):.1f}. It gives no spread for this table, and we do not know the reason.
* Our plain LoRA is better than in both papers, most of all with A sampled. We do not know why. Known differences in the setup are listed at the
  top of `mnist.py`. The learning rate schedule is not the reason: with a constant rate every low-rank run gives exactly the same accuracy.
"""
    return text + provenance("mnist", record) + "\n" + table(header, rows) + "\n" + note


def llm() -> str:
    record = load("llm")
    text = "## 3. Qwen2.5-0.5B on RTE and MRPC\n\n"
    if record is None:
        return text + "**Not yet run.** It needs a GPU. The script passes its `--smoke` test on a CPU.\n"
    rows = []
    for x in record["results"]:
        run = x["runs"][0]
        rows.append(
            [x["task"], x["method"], f"{x['mean']:.1f} ± {x['std']:.1f}", f"{x['best_lr']:g}",
             f"{run['trainable_parameters']:.0f}", number(run["peak_memory_mb"], 0),
             f"{sum(r['train_seconds'] for r in x['runs']) / len(x['runs']):.0f}"]
        )  # fmt: skip
    header = ["Task", "Method", "accuracy", "learning rate", "trainable parameters", "peak memory (MiB)", "seconds"]
    return text + provenance("llm", record) + "\n" + table(header, rows)


def lora_against_chains(record: dict[str, Any]) -> tuple[str, list[float]]:
    """At how many ranks plain LoRA beats every compiled chain, and the best compiled chain at each rank."""
    chains = [x["accuracy"] for x in record["results"]["summary"] if x["T"]]
    best = [max(column) for column in zip(*chains, strict=True)]
    wins = sum(a > b for a, b in zip(record["results"]["lora_trained_at_rank_k"]["accuracy"], best, strict=True))
    return f"all {wins} ranks" if wins == len(best) else f"{wins} of the {len(best)} ranks", best


def serving_rank() -> str:
    record = load("serving_rank")
    text = "## 4. What rank does a chain need at serving time? (MNIST)\n\n"
    if record is None:
        return text + "Not yet run.\n"
    summary = record["results"]["summary"]
    ranks = summary[0]["k"]
    direct = record["results"]["lora_trained_at_rank_k"]
    rows = [["LoRA trained at rank k", "k", "–", "–", *map(number, direct["accuracy"]), "–", "–"]]
    rows += [
        [x["method"], str(x["r"] or "–"), str(x["T"] or "–"), number(x["merged_accuracy"]), *map(number, x["accuracy"]),
         str(x["k_for_mean_accuracy_within_half_a_point"] or "none"), str(x["k_for_weight_error_below_1_percent"] or "none")]
        for x in summary
    ]  # fmt: skip
    header = [
        "Trained with",
        "r",
        "T",
        "merged",
        *(f"k={k}" for k in ranks),
        "k for accuracy −0.5",
        "k for 1% weight error",
    ]
    note = (
        f"Test accuracy in percent after compiling to rank k, mean of {len(record['config']['seeds'])} seeds. All runs train for "
        f"{record['config']['epochs']} epochs; T is the number of blocks. The last two columns are the smallest tested k whose mean "
        "accuracy is within 0.5 points of the merged model, and whose worst layer has a relative weight error of at most 1%. "
        "The first row is not compiled: it is plain LoRA, trained at each rank from the start.\n\n"
        "![Serving rank](results/serving_rank.png)\n"
    )
    wins, best = lora_against_chains(record)
    chain = next(x for x in summary if (x["method"], x["r"], x["T"]) == ("RAC-LoRA, frozen B", 1, 50))
    at = ranks.index(16)
    note += f"""
**What it shows**

* **Plain LoRA trained at the serving rank beats every compiled chain at {wins}.** At rank 16 it reaches
  {direct["accuracy"][at]:.1f}, the best compiled chain {best[at]:.1f}. If you can afford to train at the serving rank, do that.
* A chain can still help when only a small rank fits in training. RAC-LoRA with r = 1 and T = 50, compiled to rank 16, reaches
  {chain["accuracy"][at]:.1f}; LoRA trained at rank 1 reaches {direct["accuracy"][0]:.1f}.
* The rank needed is below the limit r·T of these long chains, but it grows with their length: compare T = 5 and T = 50.
* Weight error is a very cautious guide to accuracy. Cutting that same chain to rank 16 moves its accuracy from {chain["merged_accuracy"]:.1f} to
  {chain["accuracy"][at]:.1f}, although {100 * chain["total_weight_error"][at]:.0f}% of its update (in Frobenius norm) is gone.

This is one small task and network. The learning rate was the same everywhere and was not tuned per rank. With the scale fixed at
1, a higher rank also means larger steps, for LoRA and chains alike.
"""
    return text + provenance("serving_rank", record) + "\n" + table(header, rows) + "\n" + note


def front_results() -> str:
    """The short version for the project's README: one table and one plot."""
    text = "## Results\n\n"
    record, ranks = load("mnist"), load("serving_rank")
    if record is None or ranks is None:
        return text + f"See [experiments/README.md]({REPOSITORY}/experiments/README.md).\n"
    shown = {
        "Full fine-tuning": "Full fine-tuning",
        "LoRA, B random": "LoRA",
        "COLA, B random": "COLA",
        "RAC-LoRA, frozen B": "RAC-LoRA",
        "Bernoulli-LoRA, p=0.5": "Bernoulli-LoRA, p = 0.5",
        "Bernoulli-LoRA, p=0.99": "Bernoulli-LoRA, p = 0.99",
    }
    rows = [
        [shown[x["method"]], f"{x['mean']:.1f} ± {x['std']:.1f}", number(x["rac_lora_paper"]), number(x["bernoulli_lora_paper"], 2)]
        for x in record["results"]["summary"] if x["method"] in shown and x["reset_optimizer"] is not True
    ]  # fmt: skip
    if load("llm") is None:
        rows.append(["Qwen2.5-0.5B on RTE and MRPC, seven methods", "**not yet run**, needs a GPU", "–", "–"])
    seeds = len(record["config"]["seeds"])
    wins, best = lora_against_chains(ranks)
    direct, at = ranks["results"]["lora_trained_at_rank_k"]["accuracy"], ranks["results"]["summary"][0]["k"].index(16)
    chain = next(
        x for x in ranks["results"]["summary"] if (x["method"], x["r"], x["T"]) == ("RAC-LoRA, frozen B", 1, 50)
    )
    return (
        text
        + f"MNIST, the papers' setting: a small network trained on digits 0-4, then fine-tuned on 5-9 with rank 1. Accuracy in percent, {seeds} seeds. "
        "LoRA, COLA and RAC-LoRA start from a random B and a zero A, the better of their two variants.\n\n"
        + table(["Method", "ours, mean ± std", "RAC-LoRA paper", "Bernoulli-LoRA paper"], rows)
        + f"\n![Accuracy and weight error against the rank of the compiled adapter]({RAW}/experiments/results/serving_rank.png)\n\n"
        f"Compiling a rank-1 RAC-LoRA chain of 50 blocks to rank 16 moves its accuracy from {chain['merged_accuracy']:.1f} to {chain['accuracy'][at]:.1f}. **But plain LoRA trained at the "
        f"serving rank beats every compiled chain at {wins} we tried** (3 seeds; at rank 16: {direct[at]:.1f} against {best[at]:.1f}). On this task a "
        f"chain only pays off if training itself must stay at a small rank: LoRA trained at rank 1 reaches {direct[0]:.1f}, the compiled chain {chain['accuracy'][at]:.1f}. "
        f"All variants, commands and raw data: [experiments/README.md]({REPOSITORY}/experiments/README.md).\n"
    )


def render(page: str) -> str:
    return page.split(MARK)[0] + MARK + "\n\n" + "\n".join([quadratic(), mnist(), llm(), serving_rank()])


def render_front(page: str) -> str:
    start, end = FRONT_MARKS
    return page.split(start)[0] + start + "\n\n" + front_results() + "\n" + end + page.split(end)[1]


if __name__ == "__main__":
    for path, write in ((PAGE, render), (FRONT, render_front)):
        path.write_text(write(path.read_text("utf-8")), "utf-8", newline="\n")
        print("wrote", path)
