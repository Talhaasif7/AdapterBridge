"""Experiment 3: Qwen2.5-0.5B on two GLUE tasks, seven training methods with the same search budget.

    python experiments/llm.py [--smoke] [--tasks rte mrpc] [--methods lora cola ...] [--block-steps 50] [--name llm]

The model answers " yes" or " no"; accuracy compares the logits of these two tokens, so there is no new head and a
compiled adapter holds everything that was trained. For every task and method, each learning rate in the
same grid is tried once and scored on 10% of the training set. The best one is then trained with three new seeds on
the whole training set and scored on GLUE's validation set. Chains are also compiled to several ranks
and scored again. The full run needs one GPU with 16 GB and `pip install -e .[train] transformers datasets`.
"""

import argparse
import copy
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from common import parse_args, save
from torch.nn import functional as F

from adapterbridge.chain import Chain, ChainConfig
from adapterbridge.core.compiler import compile_chain
from adapterbridge.core.factors import load_adapter

MODEL = "Qwen/Qwen2.5-0.5B"
METHODS = ["full", "lora", "rslora", "lora+", "cola", "rac", "bernoulli"]
PROMPTS = {
    "rte": "{sentence1}\nQuestion: {sentence2} True or false? Answer yes or no.\nAnswer:",
    "mrpc": "Sentence 1: {sentence1}\nSentence 2: {sentence2}\nDo they mean the same? Answer yes or no.\nAnswer:",
}
YES_LABEL = {"rte": 0, "mrpc": 1}  # RTE: 0 is entailment. MRPC: 1 is equivalent.
Example = tuple[list[int], int]


def real_setup(task: str) -> tuple[Any, list[int], list[Example], list[Example]]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    answers = [tokenizer.encode(word) for word in (" no", " yes")]
    if any(len(a) != 1 for a in answers):
        raise RuntimeError(f"the answers are not single tokens: {answers}")

    def encode(split: Any) -> list[Example]:
        return [(tokenizer.encode(PROMPTS[task].format(**x))[-256:], int(x["label"] == YES_LABEL[task])) for x in split]

    data = load_dataset("nyu-mll/glue", task)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    return model, [a[0] for a in answers], encode(data["train"]), encode(data["validation"])


def smoke_setup(task: str) -> tuple[Any, list[int], list[Example], list[Example]]:
    """A tiny random model and a made-up task (is the first token below 16?). Its numbers mean nothing."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2)  # fmt: skip
    rng = np.random.default_rng(0)
    rows = [rng.integers(0, 32, size=rng.integers(4, 12)).tolist() for _ in range(320)]
    examples = [(row, int(row[0] < 16)) for row in rows]
    return Qwen2ForCausalLM(config), [40, 41], examples[:256], examples[256:]


def batch(examples: list[Example], device: str) -> tuple[torch.Tensor, ...]:
    """Pad on the right; return ids, mask, the position of the last real token, and labels."""
    lengths = torch.tensor([len(ids) for ids, _ in examples])
    ids = torch.zeros(len(examples), int(lengths.max()), dtype=torch.long)
    for row, (tokens, _) in zip(ids, examples, strict=True):
        row[: len(tokens)] = torch.tensor(tokens)
    mask = (torch.arange(ids.shape[1]) < lengths[:, None]).long()
    return tuple(x.to(device) for x in (ids, mask, lengths - 1, torch.tensor([label for _, label in examples])))


def answer_logits(
    model: Any, answers: list[int], ids: torch.Tensor, mask: torch.Tensor, last: torch.Tensor
) -> torch.Tensor:
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(ids)), last])[:, answers].float()


def autocast(device: str) -> Any:
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.no_grad()
def accuracy(model: Any, answers: list[int], examples: list[Example], device: str) -> float:
    model.eval()
    hits = 0
    for i in range(0, len(examples), 64):
        ids, mask, last, labels = batch(examples[i : i + 64], device)
        with autocast(device):
            hits += int((answer_logits(model, answers, ids, mask, last).argmax(1) == labels).sum())
    model.train()
    return 100 * hits / len(examples)


def configure(method: str, r: int, block_steps: int, width: int, seed: int) -> ChainConfig:
    """rsLoRA is LoRA with alpha·sqrt(r); LoRA+ is LoRA with a larger learning rate for B (see `train`)."""
    shared = dict(target_modules=["q_proj", "v_proj"], r=r, seed=seed)
    if method in ("rac", "bernoulli"):
        p = 1.0 if method == "rac" else 0.5
        return ChainConfig(method=method, p=p, alpha=r, block_steps=block_steps, sketch="orthonormal", **shared)
    # A starts with the variance PEFT's default start gives it: uniform on ±1/sqrt(width).
    start = dict(sketch="gaussian", gaussian_std=1 / math.sqrt(3 * width))
    alpha = r * math.sqrt(r) if method == "rslora" else r
    if method == "cola":
        return ChainConfig(method="cola", alpha=alpha, block_steps=block_steps, **start, **shared)
    return ChainConfig(method="lora", alpha=alpha, **start, **shared)


def train(
    base: Any, answers: list[int], examples: list[Example], method: str, lr: float, seed: int, s: argparse.Namespace
) -> tuple[Any, Chain | None, dict[str, Any]]:
    model = copy.deepcopy(base).to(s.device).train()
    chain = None
    if method == "full":
        groups = [dict(params=list(model.parameters()), lr=lr)]
        trainable = sum(p.numel() for p in model.parameters())
    else:
        chain = Chain(model, configure(method, s.r, s.block_steps, model.config.hidden_size, seed), base_model=MODEL)
        layers = list(chain.layers.values())
        ratio = 16 if method == "lora+" else 1  # the ratio the LoRA+ paper recommends
        groups = [
            dict(params=[x.chain_A for x in layers], lr=lr),
            dict(params=[x.chain_B for x in layers], lr=ratio * lr),
        ]
        a, b = (sum(p.numel() for p in g["params"]) for g in groups)
        trainable = {"rac": a, "bernoulli": (a + b) / 2}.get(method, a + b)  # bernoulli: the average over blocks
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    scaler = torch.amp.GradScaler(s.device, enabled=s.device == "cuda")
    if s.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    order = torch.Generator().manual_seed(seed)
    start, steps = time.time(), 0
    for _ in range(s.epochs):
        for index in torch.randperm(len(examples), generator=order).split(s.batch):
            ids, mask, last, labels = batch([examples[i] for i in index], s.device)
            with autocast(s.device):
                loss = F.cross_entropy(answer_logits(model, answers, ids, mask, last), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            steps += 1
            if chain:
                chain.step(optimizer)
    cost = dict(
        trainable_parameters=trainable, steps=steps, train_seconds=time.time() - start,
        peak_memory_mb=torch.cuda.max_memory_allocated() / 2**20 if s.device == "cuda" else None,
    )  # fmt: skip
    return (chain.finish() if chain else model), chain, cost


def compiled_accuracy(base: Any, chain: Chain, answers: list[int], test: list[Example], s: Any) -> list[dict[str, Any]]:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        chain.save(Path(tmp) / "chain")
        for k in s.compiled_ranks:
            certificate = compile_chain(Path(tmp) / "chain", Path(tmp) / "adapter", "sglang", rank=k, overwrite=True)
            model = copy.deepcopy(base).to(s.device)
            with torch.no_grad():
                for x in load_adapter(Path(tmp) / "adapter"):
                    B, A = (torch.from_numpy(v.copy()).to(s.device) for v in (x.B, x.A))
                    model.get_submodule(x.name).weight += x.scale * B @ A
            rows.append(dict(k=k, compiled_rank=certificate.rank, accuracy=accuracy(model, answers, test, s.device),
                             worst_weight_error=certificate.worst_relative_frobenius_error))  # fmt: skip
    return rows


def main() -> None:
    args = parse_args(
        __doc__,
        tasks=dict(nargs="+", default=list(PROMPTS), choices=list(PROMPTS)),
        methods=dict(nargs="+", default=METHODS, choices=METHODS),
        block_steps=dict(type=int, default=50, help="steps between merges for cola, rac and bernoulli"),
        name=dict(default="llm", help="result file name; choose another one when running only a part"),
    )
    s = argparse.Namespace(
        r=8, epochs=3, batch=16, lrs=[1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], seeds=[1, 2, 3],
        compiled_ranks=[1, 2, 4, 8, 16, 32, 64, 128], block_steps=args.block_steps,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )  # fmt: skip
    if args.smoke:
        s = argparse.Namespace(**{**vars(s), "r": 2, "epochs": 1, "lrs": [1e-3, 1e-2], "seeds": [1], "device": "cpu",
                                  "compiled_ranks": [1, 4], "block_steps": 4})  # fmt: skip
    elif s.device == "cpu":
        raise SystemExit("The full run needs a GPU. Use --smoke to check the script on a CPU.")
    config = dict(model="tiny random Qwen2" if args.smoke else MODEL, tasks=args.tasks, methods=args.methods, **vars(s))
    results = []
    for task in args.tasks:
        base, answers, train_set, test = (smoke_setup if args.smoke else real_setup)(task)
        shuffled = [train_set[i] for i in np.random.default_rng(0).permutation(len(train_set))]
        held_out, rest = shuffled[: len(shuffled) // 10], shuffled[len(shuffled) // 10 :]
        majority = 100 * max(np.mean([y for _, y in test]), 1 - np.mean([y for _, y in test]))
        print(task, "majority class:", majority, "untrained:", accuracy(base.to(s.device), answers, test, s.device))
        base = base.to("cpu")
        for method in args.methods:
            search = {}
            for lr in s.lrs:
                search[lr] = accuracy(train(base, answers, rest, method, lr, 0, s)[0], answers, held_out, s.device)
            best = max(search, key=lambda lr: search[lr])
            runs = []
            for seed in s.seeds:
                model, chain, cost = train(base, answers, train_set, method, best, seed, s)
                runs.append(dict(seed=seed, accuracy=accuracy(model, answers, test, s.device), **cost))
                del model
                if chain and method in ("cola", "rac", "bernoulli"):
                    runs[-1]["compiled"] = compiled_accuracy(base, chain, answers, test, s)
                print(task, method, best, runs[-1], flush=True)
            scores = [run["accuracy"] for run in runs]
            results.append(
                dict(
                    task=task, method=method, majority_class=majority, search=search, best_lr=best,
                    best_lr_is_at_the_edge_of_the_grid=best in (s.lrs[0], s.lrs[-1]), mean=float(np.mean(scores)),
                    std=float(np.std(scores, ddof=1)) if len(scores) > 1 else None, runs=runs,
                )
            )  # fmt: skip
            save(args.name, args.smoke, config, results)  # after every method, so that a lost session loses little


if __name__ == "__main__":
    main()
