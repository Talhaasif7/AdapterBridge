"""The on-disk format of a training chain, and the seeded sketches it relies on.

A chain is the sequence of low-rank updates (α/r)·B_t·A_t that training merged into the base
weights, one per block t. The folder holds:

    chain.json                what was trained: settings, layer shapes, one entry per block
    block_00000.safetensors   the trained factor(s) of block 0, named "<module>.A" / "<module>.B"

A factor that was sampled and frozen is not stored. It is rebuilt from the seed and compared with
the SHA-256 recorded during training, so a different sketch can never be used unnoticed.
"""

import hashlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from safetensors.numpy import save_file

from adapterbridge.core.factors import LoraLayer, load_adapter, read_tensors
from adapterbridge.core.remapper import replace_directory, staging_directory
from adapterbridge.version import __version__

CHAIN_FILE = "chain.json"
Side = Literal["A", "B"]
SketchKind = Literal["orthonormal", "gaussian"]


class ChainBlock(BaseModel):
    """One block. `frozen` is the side that was sampled and not trained, or None if both were trained."""

    file: str = Field(pattern=r"^block_\d+\.safetensors$")
    sha256: str
    steps: int
    finished: bool = True
    frozen: Side | None
    sketch_sha256: dict[str, str] = Field(default_factory=dict)


class ChainSpec(BaseModel):
    """The contents of chain.json. Layer shapes are (m, n) for a weight of m rows and n columns."""

    format: Literal["adapterbridge-chain/1"] = "adapterbridge-chain/1"
    adapterbridge_version: str = __version__
    base_model: str | None
    target_modules: list[str]
    r: int = Field(ge=1)
    alpha: float = Field(gt=0)
    seed: int
    sketch: SketchKind
    gaussian_std: float = 1.0
    layers: dict[str, tuple[int, int]] = Field(min_length=1)
    blocks: list[ChainBlock] = Field(min_length=1)
    training: dict[str, Any] = Field(default_factory=dict)

    def rebuild_sketch(self, block: int, layer: str, side: Side) -> np.ndarray:
        dim = self.layers[layer][0 if side == "B" else 1]
        return make_sketch(self.seed, block, layer, side, dim, self.r, self.sketch, self.gaussian_std)


def _seeded(*key: object) -> np.random.RandomState:
    # NumPy guarantees that RandomState's stream never changes (NEP 19); Generator's may.
    return np.random.RandomState(np.frombuffer(hashlib.sha256(json.dumps(key).encode()).digest(), "<u4"))


def sample_side(seed: int, block: int, p: float) -> Side:
    """With probability p sample B (and train A), otherwise sample A. One draw for all layers."""
    return "B" if _seeded(seed, block, "side").random_sample() < p else "A"


def make_sketch(
    seed: int, block: int, layer: str, side: Side, dim: int, r: int, kind: SketchKind, gaussian_std: float = 1.0
) -> np.ndarray:
    """Sample a (dim, r) sketch for side B, or its transpose (r, dim) for side A, as float32.

    "orthonormal" has orthonormal columns (rows for A), uniformly distributed; it needs r <= dim.
    "gaussian" has independent N(0, gaussian_std^2) entries.
    """
    g = _seeded(seed, block, layer, side).standard_normal((dim, r))
    if kind == "orthonormal":
        if r > dim:
            raise ValueError(f"{layer}: an orthonormal sketch of rank {r} does not fit in dimension {dim}")
        q, upper = np.linalg.qr(g)
        g = q * np.where(np.diag(upper) < 0, -1.0, 1.0)  # fixes QR's sign choice, which makes q uniform
    else:
        g = g * gaussian_std
    # Math libraries differ in the last bits. Rounding to a grid that float32 represents exactly
    # makes those differences vanish, so the hash is the same on another machine.
    g = np.round(g * 2.0**20) / 2.0**20
    return (g if side == "B" else g.T).astype(np.float32)


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_chain(path: str | Path, spec: dict[str, Any], blocks: list[dict[str, Any]], overwrite: bool = False) -> None:
    """Write a chain folder. Each block is ChainBlock's fields without file and sha256, plus `tensors`."""
    destination = Path(path).resolve()
    if destination.exists() and not (overwrite and (destination / CHAIN_FILE).is_file()):
        raise FileExistsError(f"'{path}' exists; only an earlier chain can be replaced, with overwrite=True")
    staging = staging_directory(destination)
    try:
        entries = []
        for i, block in enumerate(blocks):
            file = staging / f"block_{i:05d}.safetensors"
            save_file({k: np.ascontiguousarray(v) for k, v in block["tensors"].items()}, file)
            meta = {k: v for k, v in block.items() if k != "tensors"}
            entries.append(ChainBlock(file=file.name, sha256=file_sha256(file), **meta))
        text = ChainSpec(**spec, blocks=entries).model_dump_json(indent=2)
        (staging / CHAIN_FILE).write_text(text, "utf-8")
        replace_directory(staging, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def read_chain(path: str | Path) -> tuple[ChainSpec, list[dict[str, np.ndarray]]]:
    """Read a chain and return its spec and, per block, all factors. Every hash and shape is checked."""
    folder = Path(path)
    if not (folder / CHAIN_FILE).is_file():
        raise FileNotFoundError(f"{folder / CHAIN_FILE} does not exist")
    spec = ChainSpec.model_validate_json((folder / CHAIN_FILE).read_text("utf-8"))
    blocks = []
    for i, block in enumerate(spec.blocks):
        if file_sha256(folder / block.file) != block.sha256:
            raise ValueError(f"{block.file} does not match the SHA-256 in {CHAIN_FILE}; the chain is damaged")
        tensors = read_tensors(folder / block.file)
        for layer, (m, n) in spec.layers.items():
            if block.frozen is not None:
                sketch = spec.rebuild_sketch(i, layer, block.frozen)
                if array_sha256(sketch) != block.sketch_sha256.get(layer):
                    raise ValueError(
                        f"block {i}, {layer}: the sketch rebuilt from seed {spec.seed} differs from the one used in "
                        "training. Read the chain with the NumPy version and machine type that trained it."
                    )
                tensors[f"{layer}.{block.frozen}"] = sketch
            shapes = [tensors[f"{layer}.{side}"].shape if f"{layer}.{side}" in tensors else None for side in "BA"]
            if shapes != [(m, spec.r), (spec.r, n)]:
                raise ValueError(f"block {i}, {layer}: expected factors {(m, spec.r)} and {(spec.r, n)}, got {shapes}")
        blocks.append(tensors)
    return spec, blocks


def concatenate(spec: ChainSpec, blocks: list[dict[str, np.ndarray]]) -> Iterator[LoraLayer]:
    """Yield one layer at a time: sum_t s·B_t·A_t = s·[B_1 ... B_T]·[A_1; ...; A_T]."""
    for layer in spec.layers:
        B = np.concatenate([block[f"{layer}.B"] for block in blocks], axis=1)
        A = np.concatenate([block[f"{layer}.A"] for block in blocks], axis=0)
        yield LoraLayer(layer, B, A, spec.alpha / spec.r)


def iter_layers(path: str | Path) -> Iterator[LoraLayer]:
    """Yield the layers of a chain folder or of a PEFT adapter folder."""
    if (Path(path) / CHAIN_FILE).is_file():
        yield from concatenate(*read_chain(path))
    else:
        yield from load_adapter(path)
