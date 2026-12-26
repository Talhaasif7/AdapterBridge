"""Experiment 2: pretrain on digits 0-4, fine-tune on digits 5-9 with rank-1 updates.

    python experiments/mnist.py [--smoke] [--jobs 2] [--constant-lr]

The setting of Table 3 in the RAC-LoRA paper and of Table 3 in the Bernoulli-LoRA paper: a 3-layer MLP
(784-64-64-5), rank = alpha = 1, a merge after every epoch. Settings that the papers do not state are taken from
the authors' public code (github.com/IgorSokoloff/Bernoulli-LoRA_experiments), reimplemented here:
N(0, 1) sketches, AdamW with weight decay 0.01, dropout 0.1, and optimizer state kept across merges.

Learning rate: both papers say it is fixed at 2e-4. The code cuts it by 10 after 10 epochs without a better validation
loss, except in full fine-tuning. The default here makes that cut for every method; --constant-lr never does.

Other differences: the code starts all runs from one pretrained model, while each seed here pretrains its own (always
with the cut). Their early stopping (patience 40 of 50 epochs) is left out.
"""

import gzip
import hashlib
import multiprocessing
import time
from functools import partial
from typing import Any

import numpy as np
import torch
from common import DATA, RUNS, parse_args, save
from torch import nn
from torch.nn import functional as F

from adapterbridge.chain import Chain, ChainConfig

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {  # MD5 sums as published by torchvision
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
LAYERS = ["0", "3", "6"]
LR, WEIGHT_DECAY, BATCH = 2e-4, 0.01, 128

# (method, p, blocks restart every epoch). p = 1 samples B and trains A; p = 0 samples A and trains B.
METHODS: dict[str, tuple[str, float, bool]] = {
    "LoRA, A random": ("lora", 0.0, False),
    "COLA, A random": ("cola", 0.0, True),
    "Frozen A": ("rac", 0.0, False),
    "RAC-LoRA, frozen A": ("rac", 0.0, True),
    "LoRA, B random": ("lora", 1.0, False),
    "COLA, B random": ("cola", 1.0, True),
    "Frozen B": ("rac", 1.0, False),
    "RAC-LoRA, frozen B": ("rac", 1.0, True),
    "Bernoulli-LoRA, p=0.5": ("bernoulli", 0.5, True),
    "Bernoulli-LoRA, p=0.99": ("bernoulli", 0.99, True),
}
# Reported accuracy: RAC-LoRA paper Table 3 (test accuracy), Bernoulli-LoRA paper Table 3 (median of 20 seeds).
PAPERS = {
    "Full fine-tuning": (98.0, 99.5),
    "LoRA, A random": (83.8, 85.69),
    "COLA, A random": (92.6, 93.32),
    "Frozen A": (62.3, 64.04),
    "RAC-LoRA, frozen A": (92.0, 93.02),
    "LoRA, B random": (87.0, 89.82),
    "COLA, B random": (96.2, 96.55),
    "Frozen B": (81.6, 74.52),
    "RAC-LoRA, frozen B": (96.1, 96.49),
    "Bernoulli-LoRA, p=0.99": (None, 96.46),
}


def load(smoke: bool) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Normalised images (n, 784) and labels, split by digit group. Downloads MNIST once."""
    arrays = []
    for name, md5 in FILES.items():
        path = DATA / name
        if not path.exists():
            DATA.mkdir(exist_ok=True)
            torch.hub.download_url_to_file(URL + name, str(path), progress=False)
        raw = path.read_bytes()
        if hashlib.md5(raw).hexdigest() != md5:
            raise RuntimeError(f"{path} is damaged; delete it and run again")
        arrays.append(np.frombuffer(gzip.decompress(raw), np.uint8, offset=16 if "images" in name else 8).copy())
    x, y, xt, yt = (torch.from_numpy(a) for a in arrays)
    x, xt = ((images.view(-1, 784).float() / 255 - 0.1307) / 0.3081 for images in (x, xt))
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    parts = {
        "train": (x[order[:55000]], y[order[:55000]]),
        "val": (x[order[55000:]], y[order[55000:]]),
        "test": (xt, yt),
    }
    data = {}
    for part, (images, labels) in parts.items():
        for group, low in (("a", 0), ("b", 5)):
            keep = (labels >= low) & (labels < low + 5)
            images_, labels_ = images[keep], labels[keep].long() - low
            data[f"{part}_{group}"] = (images_[:1500], labels_[:1500]) if smoke else (images_, labels_)
    return data


def mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(784, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 5)
    )


@torch.no_grad()
def evaluate(model: nn.Module, data: tuple[torch.Tensor, torch.Tensor]) -> tuple[float, float]:
    """Return (loss, accuracy in percent)."""
    model.eval()
    out = model(data[0])
    model.train()
    return F.cross_entropy(out, data[1]).item(), 100 * (out.argmax(1) == data[1]).float().mean().item()


def fit(
    model: nn.Module, chain: Chain | None, data: dict, group: str, epochs: int, seed: int, constant_lr: bool = False
) -> None:
    images, labels = data[f"train_{group}"]
    parameters = chain.parameters() if chain else model.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
    torch.manual_seed(seed)
    for _ in range(epochs):
        for index in torch.randperm(len(images)).split(BATCH):
            F.cross_entropy(model(images[index]), labels[index]).backward()
            optimizer.step()
            optimizer.zero_grad()
            if chain:
                chain.step(optimizer)
        if not constant_lr:
            schedule.step(evaluate(model, data[f"val_{group}"])[0])


def pretrained(data: dict, seed: int, epochs: int) -> nn.Sequential:
    """The model trained on digits 0-4. Cached, because every method starts from it."""
    path = RUNS / f"mnist_base_{seed}_{epochs}_{len(data['train_a'][0])}.pt"
    model = mlp()
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model
    torch.manual_seed(seed)
    model = mlp()
    fit(model, None, data, "a", epochs, seed)
    RUNS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def finetune(
    data: dict,
    seed: int,
    epochs: int,
    method: str,
    p: float,
    block_steps: int | None,
    r: int = 1,
    reset: bool = False,
    constant_lr: bool = False,
) -> tuple[nn.Module, Chain]:
    model = pretrained(data, seed, epochs)
    config = ChainConfig(
        method=method, p=p, r=r, alpha=r, block_steps=block_steps, target_modules=LAYERS, sketch="gaussian",
        reset_optimizer=reset, seed=seed,
    )  # fmt: skip
    chain = Chain(model, config, base_model="mnist-mlp")
    fit(model, chain, data, "b", epochs, seed, constant_lr)
    return chain.finish(), chain


def steps_per_epoch(data: dict) -> int:
    return -(-len(data["train_b"][0]) // BATCH)


def one_seed(seed: int, smoke: bool, epochs: int, constant_lr: bool) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    data = load(smoke)
    rows = []

    def record(name: str, model: nn.Module, start: float, reset: bool | None = None) -> None:
        accuracy = evaluate(model, data["test_b"])[1]
        rows.append(dict(method=name, seed=seed, reset_optimizer=reset, accuracy=accuracy, seconds=time.time() - start))
        print(rows[-1], flush=True)

    base = pretrained(data, seed, epochs)
    record("No fine-tuning", base, time.time())
    start = time.time()
    fit(base, None, data, "b", epochs, seed, constant_lr)
    record("Full fine-tuning", base, start)
    for name, (method, p, restarts) in METHODS.items():
        for reset in (False, True) if restarts and not constant_lr else (False,):
            start = time.time()
            block = steps_per_epoch(data) if restarts else None
            tuned = finetune(data, seed, epochs, method, p, block, reset=reset, constant_lr=constant_lr)[0]
            record(name, tuned, start, reset)
    return rows


def main() -> None:
    args = parse_args(
        __doc__,
        jobs=dict(type=int, default=1, help="processes, one seed each"),
        constant_lr=dict(action="store_true", help="never cut the learning rate; writes mnist_constant_lr.json"),
    )
    config = dict(
        epochs=2 if args.smoke else 50, seeds=[0] if args.smoke else [0, 1, 2, 3, 4], lr=LR, batch=BATCH, rank=1,
        constant_lr=args.constant_lr,
    )  # fmt: skip
    load(args.smoke)
    work = partial(one_seed, smoke=args.smoke, epochs=config["epochs"], constant_lr=args.constant_lr)
    if args.jobs == 1:
        rows = [row for seed in config["seeds"] for row in work(seed)]
    else:
        with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
            rows = [row for part in pool.imap(work, config["seeds"]) for row in part]
    summary = []
    for key in dict.fromkeys((r["method"], r["reset_optimizer"]) for r in rows):
        values = [r["accuracy"] for r in rows if (r["method"], r["reset_optimizer"]) == key]
        rac, bernoulli = PAPERS.get(key[0], (None, None)) if key[1] is not True else (None, None)
        summary.append(
            dict(
                method=key[0], reset_optimizer=key[1], mean=float(np.mean(values)), median=float(np.median(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None, seeds=len(values),
                rac_lora_paper=rac, bernoulli_lora_paper=bernoulli,
            )
        )  # fmt: skip
        print(summary[-1])
    save("mnist_constant_lr" if args.constant_lr else "mnist", args.smoke, config, dict(summary=summary, runs=rows))


if __name__ == "__main__":
    main()
