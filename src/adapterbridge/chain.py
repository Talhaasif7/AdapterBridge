"""Train a chain of low-rank updates: LoRA, COLA, RAC-LoRA and Bernoulli-LoRA in one loop.

    config = ChainConfig(method="bernoulli", p=0.5, r=8, alpha=8, block_steps=50, target_modules=["q_proj"])
    chain = Chain(model, config)
    optimizer = torch.optim.AdamW(chain.parameters(), lr=1e-3)
    for batch in data:
        loss(model, batch).backward()
        optimizer.step()
        optimizer.zero_grad()
        chain.step(optimizer)       # after `block_steps` steps: merge, resample, zero, reset
    chain.finish()                  # merge the last block and give back plain nn.Linear layers
    chain.save("runs/chain")        # what `adapterbridge compile` reads

Each target layer computes x -> (W + (α/r)·B·A)·x. A block starts with one factor sampled and the
other zero, so a restart never changes the model's output. RAC-LoRA and Bernoulli-LoRA keep the sampled factor
frozen; LoRA and COLA train both. See docs/theory.md for what is proved and for which optimizer.
"""

import hashlib
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.nn import functional as F

from adapterbridge.core.chain_format import (
    Side,
    SketchKind,
    array_sha256,
    make_sketch,
    read_chain,
    sample_side,
    write_chain,
)


class ChainConfig(BaseModel):
    """What to train.

    method       "lora": both factors, one block. "cola": both factors, a new block every
                 `block_steps`. "rac": the sampled factor is frozen, always on the same side.
                 "bernoulli": as "rac", but each block draws the side.
    p            Probability that a block samples B and trains A; otherwise it samples A and trains B.
                 Only "bernoulli" may use values other than 0 and 1. With p=1 and p=0 it is RAC-LoRA.
                 The default, 0, is LoRA's usual start: A random, B zero.
    block_steps  Optimizer steps per block. None means one block, which for "rac" is LoRA with a
                 frozen random factor.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["lora", "cola", "rac", "bernoulli"]
    target_modules: list[str] = Field(min_length=1)
    r: int = Field(ge=1)
    alpha: float = Field(gt=0)
    p: float = Field(default=0.0, ge=0, le=1)
    block_steps: int | None = Field(default=None, ge=1)
    sketch: SketchKind = "orthonormal"
    gaussian_std: float = Field(default=1.0, gt=0)
    reset_optimizer: bool = True
    seed: int = 0

    @model_validator(mode="after")
    def _method_and_settings_agree(self) -> "ChainConfig":
        if self.method != "bernoulli" and self.p not in (0.0, 1.0):
            raise ValueError(f"method '{self.method}' needs p=0 or p=1; only 'bernoulli' draws the side")
        if self.method == "lora" and self.block_steps is not None:
            raise ValueError("'lora' has a single block; use 'cola' to restart every block_steps steps")
        if self.method in ("cola", "bernoulli") and self.block_steps is None:
            raise ValueError(f"'{self.method}' needs block_steps")
        return self


class ChainLinear(nn.Linear):
    """An nn.Linear that shares its weight with the original layer and adds (α/r)·B·A to it."""

    def __init__(self, base: nn.Linear, r: int, scale: float):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        m, n = base.weight.shape
        self.chain_A = nn.Parameter(base.weight.new_zeros(r, n))
        self.chain_B = nn.Parameter(base.weight.new_zeros(m, r))
        self.scale = scale
        self.frozen: Side | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Detaching keeps the frozen factor out of the graph: its grad stays None and optimizers skip it.
        A = self.chain_A.detach() if self.frozen == "A" else self.chain_A
        B = self.chain_B.detach() if self.frozen == "B" else self.chain_B
        return F.linear(x, self.weight, self.bias) + self.scale * F.linear(F.linear(x, A), B)

    @torch.no_grad()
    def merge(self) -> None:
        self.weight += self.scale * (self.chain_B @ self.chain_A)


def _targets(model: nn.Module, target_modules: list[str]) -> dict[str, nn.Linear]:
    """Find target layers by PEFT's rule: the full name, or a suffix after a dot."""
    uses: dict[int, int] = {}
    for _, parameter in model.named_parameters(remove_duplicate=False):
        uses[id(parameter)] = uses.get(id(parameter), 0) + 1
    found = {}
    for name, module in model.named_modules():
        if not any(name == t or name.endswith(f".{t}") for t in target_modules):
            continue
        kind = type(module).__name__
        if getattr(model, "is_quantized", False) or "4bit" in kind or "8bit" in kind.lower():
            raise NotImplementedError(
                f"{name}: quantized base weights (4-bit, 8-bit) are not supported yet. Each block is merged into the "
                "weights, and rounding to the quantized grid would lose part of every update."
            )
        if type(module) is not nn.Linear:
            raise NotImplementedError(f"{name} is a {kind}; only torch.nn.Linear is supported")
        if module.weight.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"{name} has {module.weight.dtype} weights, which would round small merges away. Load the model in "
                "float32; to train in half precision, use autocast (fp16=True or bf16=True in TrainingArguments)."
            )
        if uses[id(module.weight)] > 1:
            raise ValueError(f"{name} shares its weight with another layer, so merging would change that layer too")
        found[name] = module
    if not found:
        raise ValueError(f"no layer matches target_modules={target_modules}")
    return found


class Chain:
    """Wraps the target layers of `model` in place and runs the blocks. Every other parameter is frozen."""

    def __init__(self, model: nn.Module, config: ChainConfig, base_model: str | None = None):
        targets = _targets(model, config.target_modules)
        self.model, self.config = model, config
        self.base_model = base_model or getattr(getattr(model, "config", None), "_name_or_path", None) or None
        self.blocks: list[dict[str, Any]] = []
        self.steps_in_block = 0
        self.finished = False
        # Lets `load` notice that it was given other base weights than training started from.
        rows = b"".join(layer.weight[0].detach().cpu().numpy().tobytes() for layer in targets.values())
        self._fingerprint = hashlib.sha256(rows).hexdigest()
        model.requires_grad_(False)
        self.layers = {name: ChainLinear(layer, config.r, config.alpha / config.r) for name, layer in targets.items()}
        self._replace(self.layers)
        self._start_block()

    def _replace(self, modules: Mapping[str, nn.Module]) -> None:
        for name, module in modules.items():
            parent, _, child = name.rpartition(".")
            setattr(self.model.get_submodule(parent), child, module)

    def parameters(self) -> list[nn.Parameter]:
        """Both factors of every layer. Pass all of them to the optimizer: the trained side can change."""
        return [p for layer in self.layers.values() for p in (layer.chain_A, layer.chain_B)]

    @property
    def total_steps(self) -> int:
        return sum(block["steps"] for block in self.blocks) + self.steps_in_block

    @torch.no_grad()
    def _start_block(self) -> None:
        config, t = self.config, len(self.blocks)
        sampled = sample_side(config.seed, t, config.p)
        self._sketch_hashes = {}
        for name, layer in self.layers.items():
            m, n = layer.weight.shape
            dim = m if sampled == "B" else n
            sketch = make_sketch(config.seed, t, name, sampled, dim, config.r, config.sketch, config.gaussian_std)
            self._sketch_hashes[name] = array_sha256(sketch)
            random, zero = (layer.chain_B, layer.chain_A) if sampled == "B" else (layer.chain_A, layer.chain_B)
            random.copy_(torch.from_numpy(sketch))
            zero.zero_()
            random.grad = zero.grad = None
            layer.frozen = sampled if config.method in ("rac", "bernoulli") else None

    def _export_block(self, finished: bool) -> dict[str, Any]:
        frozen = next(iter(self.layers.values())).frozen
        tensors = {
            f"{name}.{side}": parameter.detach().cpu().numpy().copy()
            for name, layer in self.layers.items()
            for side, parameter in (("A", layer.chain_A), ("B", layer.chain_B))
            if side != frozen
        }
        hashes = self._sketch_hashes if frozen else {}
        return dict(frozen=frozen, steps=self.steps_in_block, finished=finished, sketch_sha256=hashes, tensors=tensors)

    def step(self, optimizer: Any) -> None:
        """Call once after every optimizer step."""
        if self.finished:
            raise RuntimeError("this chain is finished")
        self.steps_in_block += 1
        if self.steps_in_block == self.config.block_steps:
            self._end_block()
            if self.config.reset_optimizer:
                for parameter in self.parameters():
                    optimizer.state.pop(parameter, None)
            self._start_block()

    def _end_block(self) -> None:
        self.blocks.append(self._export_block(finished=True))
        for layer in self.layers.values():
            layer.merge()
        self.steps_in_block = 0

    def finish(self) -> nn.Module:
        """Merge an unfinished block and restore plain nn.Linear layers holding the trained weights."""
        if not self.finished:
            if self.steps_in_block:
                self._end_block()
            plain = {}
            for name, layer in self.layers.items():
                plain[name] = nn.Linear(layer.in_features, layer.out_features, device="meta")
                plain[name].weight, plain[name].bias = layer.weight, layer.bias
            self._replace(plain)
            self.finished = True
        return self.model

    def save(self, path: str | Path) -> None:
        """Write the chain so far, replacing an earlier save. A block in progress is included."""
        others = [n for n, p in self.model.named_parameters() if p.requires_grad and ".chain_" not in f".{n}"]
        if others:
            warnings.warn(f"these trained parameters are not part of the chain: {', '.join(others[:3])}", stacklevel=2)
        blocks = self.blocks + ([self._export_block(finished=False)] if self.steps_in_block else [])
        if not blocks:
            raise RuntimeError("nothing was trained yet")
        spec = dict(
            base_model=self.base_model,
            target_modules=self.config.target_modules,
            r=self.config.r,
            alpha=self.config.alpha,
            seed=self.config.seed,
            sketch=self.config.sketch,
            gaussian_std=self.config.gaussian_std,
            layers={name: tuple(layer.weight.shape) for name, layer in self.layers.items()},
            training={"config": self.config.model_dump(), "base_fingerprint": self._fingerprint},
        )
        write_chain(path, spec, blocks, overwrite=True)

    @classmethod
    def load(cls, model: nn.Module, path: str | Path) -> "Chain":
        """Continue a saved chain. `model` must hold the base weights the chain started from.

        Restore the optimizer yourself, or let the Hugging Face Trainer do it.
        """
        spec, blocks = read_chain(path)
        chain = cls(model, ChainConfig(**spec.training["config"]), base_model=spec.base_model)
        if chain._fingerprint != spec.training["base_fingerprint"]:
            raise ValueError("the model's weights are not the base weights this chain started from")
        for entry, tensors in zip(spec.blocks, blocks, strict=True):
            chain._start_block()
            chain.steps_in_block = entry.steps
            with torch.no_grad():
                for name, layer in chain.layers.items():
                    layer.chain_A.copy_(torch.from_numpy(tensors[f"{name}.A"]))
                    layer.chain_B.copy_(torch.from_numpy(tensors[f"{name}.B"]))
            if entry.finished:
                chain._end_block()
        if chain.steps_in_block == 0:
            chain._start_block()
        return chain
