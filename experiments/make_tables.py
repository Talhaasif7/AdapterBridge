"""Write the result tables in experiments/README.md from the raw JSON files, so that no number is typed by hand.

python experiments/make_tables.py
"""

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PAGE = HERE / "README.md"
MARK = "<!-- Everything below is written by experiments/make_tables.py. Do not edit it by hand. -->"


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
            "\nFor L/μ = 1 the bound is an equality, so an average over few seeds lies above it about as often as below. A "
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
    rows = []
    for x in summary:
        if x["reset_optimizer"] is True:
            continue
        other = reset.get(x["method"])
        rows.append(
            [x["method"], f"{x['mean']:.1f} ± {x['std']:.1f}", f"{x['median']:.1f}",
             f"{other['mean']:.1f} ± {other['std']:.1f}" if other else "–",
             number(x["rac_lora_paper"]), number(x["bernoulli_lora_paper"], 2)]
        )  # fmt: skip
    header = [
        "Method",
        "ours, mean ± std",
        "ours, median",
        "ours, optimizer reset at restarts",
        "RAC-LoRA paper",
        "Bernoulli-LoRA paper",
    ]
    note = (
        f"Test accuracy in percent, {summary[0]['seeds']} seeds. The papers' columns are copied from their Table 3.\n"
    )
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


def serving_rank() -> str:
    record = load("serving_rank")
    text = "## 4. What rank does a chain need at serving time? (MNIST)\n\n"
    if record is None:
        return text + "Not yet run.\n"
    summary = record["results"]["summary"]
    ranks = summary[0]["k"]
    rows = [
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
        "accuracy is within 0.5 points of the merged model, and whose worst layer has a relative weight error of at most 1%.\n\n"
        "![Serving rank](results/serving_rank.png)\n"
    )
    return text + provenance("serving_rank", record) + "\n" + table(header, rows) + "\n" + note


def render(page: str) -> str:
    return page.split(MARK)[0] + MARK + "\n\n" + "\n".join([quadratic(), mnist(), llm(), serving_rank()])


if __name__ == "__main__":
    PAGE.write_text(render(PAGE.read_text("utf-8")), "utf-8", newline="\n")
    print("wrote", PAGE)
