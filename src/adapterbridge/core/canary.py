"""Check that every LoRA layer carries a finite, non-zero update."""

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from adapterbridge.core.factors import factor_svd, load_adapter


class CanaryResult(BaseModel):
    """`not_run` means no norm was computed; `message` says why."""

    status: Literal["passed", "failed", "not_run"]
    message: str
    layer_norms: dict[str, float] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def execute_canary_probe(checkpoint_path: str, epsilon: float = 1e-8) -> CanaryResult:
    """Compute ||ΔW||_F for each layer and fail if any is not finite or not above `epsilon`."""
    try:
        layers = load_adapter(checkpoint_path)
    except (OSError, ValueError, KeyError) as e:
        return CanaryResult(status="not_run", message=f"Canary not run: {type(e).__name__}: {e}")

    norms = {}
    for layer in layers:
        finite = np.isfinite(layer.A).all() and np.isfinite(layer.B).all()
        norms[layer.name] = (
            float(abs(layer.scale) * np.linalg.norm(factor_svd(layer.B, layer.A)[1])) if finite else math.nan
        )
    bad = [name for name, norm in norms.items() if not (math.isfinite(norm) and norm > epsilon)]
    if bad:
        shown = ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
        message = f"{len(bad)} of {len(norms)} layers have a zero or non-finite update: {shown}"
        return CanaryResult(status="failed", message=message, layer_norms=norms)
    message = f"No layer's update is zero (layers: {len(norms)}, smallest ||ΔW||_F = {min(norms.values()):.3e})."
    return CanaryResult(status="passed", message=message, layer_norms=norms)
