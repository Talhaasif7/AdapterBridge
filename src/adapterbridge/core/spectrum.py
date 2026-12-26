"""Size, singular values and rank measures of the updates in an adapter or a chain."""

import numpy as np
from pydantic import BaseModel

from adapterbridge.core.chain_format import iter_layers
from adapterbridge.core.factors import factor_svd


class Spectrum(BaseModel):
    """Size and rank measures of one update ΔW with singular values s_1 >= s_2 >= ...

    stable_rank is ||ΔW||_F^2 / ||ΔW||_2^2. effective_rank is exp(H(p)) with p_i = s_i / sum(s),
    H the Shannon entropy. energy[k-1] is the share of ||ΔW||_F^2 kept by the best rank-k
    approximation. The ranks and the energy are None for a zero update, where they are undefined.
    """

    name: str
    shape: tuple[int, int] | None
    singular_values: list[float]
    frobenius_norm: float
    spectral_norm: float
    stable_rank: float | None
    effective_rank: float | None
    energy: list[float] | None


class Analysis(BaseModel):
    """`overall` treats the model's update as one block-diagonal matrix with a layer per block.

    Its `energy[k-1]` is the share kept when every layer is cut to rank k.
    """

    layers: list[Spectrum]
    overall: Spectrum


def _spectrum(name: str, shape: tuple[int, int] | None, s: np.ndarray, kept: np.ndarray) -> Spectrum:
    """`kept[k-1]` is the squared norm kept at rank k."""
    zero = s[0] == 0
    p = s[s > 0] / s.sum() if not zero else s
    return Spectrum(
        name=name,
        shape=shape,
        singular_values=s.tolist(),
        frobenius_norm=float(np.linalg.norm(s)),
        spectral_norm=float(s[0]),
        stable_rank=None if zero else float(np.sum((s / s[0]) ** 2)),
        effective_rank=None if zero else float(np.exp(-np.sum(p * np.log(p)))),
        energy=None if zero else (kept / kept[-1]).tolist(),
    )


def analyze(path: str) -> Analysis:
    """Measure every layer of a PEFT LoRA adapter or of a training chain."""
    layers, values = [], []
    for layer in iter_layers(path):
        try:
            s = abs(layer.scale) * factor_svd(layer.B, layer.A)[1]
        except ValueError as e:
            raise ValueError(f"{layer.name}: {e}") from e
        values.append(s)
        layers.append(_spectrum(layer.name, (layer.B.shape[0], layer.A.shape[1]), s, np.cumsum(s**2)))
    longest = max(len(s) for s in values)
    kept = sum(np.cumsum(np.pad(s, (0, longest - len(s))) ** 2) for s in values)
    union = np.sort(np.concatenate(values))[::-1]
    return Analysis(layers=layers, overall=_spectrum("overall", None, union, np.asarray(kept)))
