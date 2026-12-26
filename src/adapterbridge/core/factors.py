"""Read LoRA factors from a PEFT adapter with NumPy only, including BF16."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, deserialize

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
PEFT_PREFIX = "base_model.model."

_FACTOR = re.compile(r"^(?P<module>.+)\.(?:lora_(?P<side>[AB])\.weight|lora_embedding_(?P<emb>[AB]))$")


class UnsupportedAdapterError(ValueError):
    """The adapter is not a plain LoRA, so ΔW cannot be computed from its factors alone."""


@dataclass(frozen=True)
class LoraLayer:
    """One layer's update, ΔW = scale * B @ A, with B of shape (m, r) and A of shape (r, n)."""

    name: str
    B: np.ndarray
    A: np.ndarray
    scale: float


def factor_svd(B: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD (U, s, Vt) of B @ A in float64, without forming the dense m x n matrix.

    With reduced QR factorisations B = Q_B R_B and A^T = Q_A R_A, B A = Q_B (R_B R_A^T) Q_A^T. Q_B and
    Q_A have orthonormal columns, so the singular values of B A are those of the small core R_B R_A^T.
    """
    if not (np.isfinite(B).all() and np.isfinite(A).all()):
        raise ValueError("the factors contain NaN or infinity")
    qb, rb = np.linalg.qr(B.astype(np.float64))
    qa, ra = np.linalg.qr(A.T.astype(np.float64))
    u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u, s, vt @ qa.T


def split_factor_key(key: str) -> tuple[str, str] | None:
    """Split a tensor name into (module, 'A' or 'B'), or return None if it is not a LoRA factor."""
    match = _FACTOR.match(key)
    if match is None:
        return None
    return match["module"].removeprefix(PEFT_PREFIX), match["side"] or match["emb"]


def read_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load a safetensors file. BF16 is widened to float32, which is exact."""
    try:
        entries = deserialize(Path(path).read_bytes())
    except SafetensorError as e:
        raise ValueError(f"{path} is not a valid safetensors file: {e}") from e
    tensors = {}
    for name, info in entries:
        if info["dtype"] == "BF16":
            values = (np.frombuffer(info["data"], "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] in ("F64", "F32", "F16"):
            values = np.frombuffer(info["data"], "<f" + str(int(info["dtype"][1:]) // 8))
        else:
            raise UnsupportedAdapterError(f"{name} has dtype {info['dtype']}; expected F64, F32, F16 or BF16")
        tensors[name] = values.reshape(info["shape"])
    return tensors


def _pattern_value(pattern: dict | None, module: str, default: float) -> float:
    """Look up a per-layer override the way PEFT's `get_pattern_key` does."""
    for key, value in (pattern or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return value
    return default


def layer_scale(config: dict, module: str) -> tuple[int, float]:
    """Return (rank, scaling) for a module: alpha/r, or alpha/sqrt(r) with rsLoRA."""
    r = int(_pattern_value(config.get("rank_pattern"), module, config["r"]))
    if r < 1:
        raise ValueError(f"{module} has rank {r}; the rank must be at least 1")
    alpha = _pattern_value(config.get("alpha_pattern"), module, config["lora_alpha"])
    return r, alpha / (math.sqrt(r) if config.get("use_rslora") else r)


def load_adapter(path: str | Path) -> list[LoraLayer]:
    """Load every layer of a PEFT LoRA adapter, sorted by name.

    Raises FileNotFoundError, ValueError or UnsupportedAdapterError; it never guesses.
    """
    path = Path(path)
    for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{path / name} does not exist")
    config = json.loads((path / ADAPTER_CONFIG).read_text("utf-8"))
    if str(config.get("peft_type", "LORA")).upper() != "LORA":
        raise UnsupportedAdapterError(f"peft_type {config['peft_type']} is not LoRA")
    tensors = read_tensors(path / ADAPTER_WEIGHTS)
    if config.get("use_dora") or any("lora_magnitude_vector" in key for key in tensors):
        raise UnsupportedAdapterError("DoRA is not supported: its update also depends on the base weights")

    pairs: dict[str, dict[str, np.ndarray]] = {}
    for key, value in tensors.items():
        if (split := split_factor_key(key)) is not None:
            pairs.setdefault(split[0], {})[split[1]] = value
    if not pairs:
        raise ValueError(f"{path / ADAPTER_WEIGHTS} contains no LoRA factors")

    layers = []
    for module, pair in sorted(pairs.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(f"{module} has only lora_{next(iter(pair))}")
        A, B = pair["A"], pair["B"]
        if A.ndim != 2 or B.ndim != 2:
            raise UnsupportedAdapterError(f"{module} has {A.ndim}-D factors; only 2-D layers are supported")
        r, scale = layer_scale(config, module)
        if A.shape[0] != r or B.shape[1] != r:
            raise ValueError(f"{module}: factors {B.shape} x {A.shape} do not match the configured rank {r}")
        layers.append(LoraLayer(module, B, A, scale))
    return layers
