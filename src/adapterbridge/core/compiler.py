"""Compile a training chain into one PEFT adapter and certify how much of the update was lost."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from safetensors.numpy import save_file

from adapterbridge.core.chain_format import CHAIN_FILE, concatenate, file_sha256, read_chain
from adapterbridge.core.factors import ADAPTER_CONFIG, ADAPTER_WEIGHTS, PEFT_PREFIX, factor_svd
from adapterbridge.core.lineage import scan_checkpoint
from adapterbridge.core.remapper import check_destination, replace_directory, staging_directory
from adapterbridge.rules import RuleSet, load_rules
from adapterbridge.targets.profile import RuleProfile
from adapterbridge.version import __version__

CERTIFICATE = "certificate.json"
STATEMENT = (
    "This certifies weight error only: how far the compiled update is from the chain's update, layer by layer. "
    "It says nothing about task accuracy, which must be measured on the task."
)


class CompileError(RuntimeError):
    """The chain cannot be compiled as asked. Nothing was written."""


class LayerCertificate(BaseModel):
    """Errors of one layer. By Eckart-Young no rank-k matrix does better than the first two.

    frobenius_error = sqrt(sum_{i>k} s_i^2) and spectral_error = s_{k+1}, from the discarded singular
    values. measured_frobenius_error compares the float32 factors as written with the chain.
    """

    name: str
    shape: tuple[int, int]
    chain_rank_bound: int
    frobenius_norm: float
    spectral_norm: float
    frobenius_error: float
    spectral_error: float
    relative_frobenius_error: float
    measured_frobenius_error: float


class Certificate(BaseModel):
    """The contents of certificate.json."""

    statement: str = STATEMENT
    adapterbridge_version: str = __version__
    target: str
    rank_rule_source: str | None
    requested: dict[str, float]
    rank: int
    lora_alpha: int
    scaling: float
    use_rslora: bool = False
    server_flag: str | None
    engine_warnings: list[str]
    worst_relative_frobenius_error: float
    total_frobenius_error: float
    total_frobenius_norm: float
    chain_blocks: int
    chain_sha256: dict[str, str]
    adapter_sha256: dict[str, str]
    layers: list[LayerCertificate]


def _tail_errors(s: np.ndarray, length: int) -> np.ndarray:
    """errors[k] = relative Frobenius error at rank k, for k = 0 .. length."""
    tail = np.sqrt(np.append(np.cumsum(s[::-1] ** 2)[::-1], 0.0))
    return np.pad(tail / tail[0] if tail[0] > 0 else tail, (0, length + 1 - len(tail)))


def _choose_rank(errors: np.ndarray, rules: RuleSet, rank: int | None, tol: float) -> int:
    """errors[k] is the worst layer's relative error at rank k; the last entry is the exact chain."""
    bound, cap = len(errors) - 1, rules.max_rank
    if rank is not None:
        if cap is not None and rank > cap:
            raise CompileError(f"{rules.target} serves rank {cap} at most; rank {rank} was requested.")
        return min(rank, bound)
    needed = max(1, int(np.argmax(errors <= tol)))
    if cap is not None and needed > cap:
        raise CompileError(
            f"A relative error of {tol:g} needs rank {needed}, but {rules.target} serves rank {cap} at most, where "
            f"the worst layer's error is {errors[cap]:.3g}. Merge the chain into the base weights and serve the "
            "merged model, or accept a larger --tol."
        )
    # The server reserves room for one of a few ranks, so the rest of that room is free accuracy.
    return min(min([c for c in rules.rank_choices or [] if c >= needed], default=needed), bound)


def compile_chain(
    chain: str | Path,
    destination: str | Path,
    target: str,
    rank: int | None = None,
    tol: float = 0.01,
    overwrite: bool = False,
) -> Certificate:
    """Write one PEFT adapter for the whole chain, plus certificate.json, to `destination`.

    Uses `rank` if given. Otherwise it uses the smallest rank the engine supports for which every
    layer's relative Frobenius error is at most `tol`. Raises CompileError if there is none.
    """
    if (rank is not None and rank < 1) or tol < 0:
        raise ValueError("rank must be at least 1 and tol at least 0")
    rules = load_rules(target)
    if not rules.supports_adapters:
        raise CompileError(f"{rules.target} cannot load LoRA adapters. Merge the chain into the base weights instead.")
    output = check_destination(chain, destination, overwrite)

    spec, blocks = read_chain(chain)
    layers = list(concatenate(spec, blocks))
    svds = [factor_svd(layer.scale * layer.B.astype(np.float64), layer.A) for layer in layers]
    bound = max(len(s) for _, s, _ in svds)
    worst = np.max([_tail_errors(s, bound) for _, s, _ in svds], axis=0)
    k = _choose_rank(worst, rules, rank, tol)

    tensors, certificates = {}, []
    for layer, (u, s, vt) in zip(layers, svds, strict=True):
        root = np.sqrt(s[:k])
        pad = k - len(root)
        B = np.pad(u[:, :k] * root, ((0, 0), (0, pad))).astype(np.float32)
        A = np.pad(root[:, None] * vt[:k], ((0, pad), (0, 0))).astype(np.float32)
        tensors[f"{PEFT_PREFIX}{layer.name}.lora_A.weight"] = np.ascontiguousarray(A)
        tensors[f"{PEFT_PREFIX}{layer.name}.lora_B.weight"] = np.ascontiguousarray(B)
        # Re-measure from the stored factors: ||s·B_c·A_c - B·A||_F = ||[s·B_c, -B]·[A_c; A]||_F.
        difference = factor_svd(np.hstack([layer.scale * layer.B.astype(np.float64), -B]), np.vstack([layer.A, A]))[1]
        norm, error, measured = (float(np.linalg.norm(x)) for x in (s, s[k:], difference))
        if abs(measured - error) > 1e-5 * norm:
            raise RuntimeError(f"{layer.name}: measured error {measured} contradicts the predicted {error}")
        certificates.append(
            LayerCertificate(
                name=layer.name,
                shape=spec.layers[layer.name],
                chain_rank_bound=len(s),
                frobenius_norm=norm,
                spectral_norm=float(s[0]),
                frobenius_error=error,
                spectral_error=float(s[k]) if k < len(s) else 0.0,
                relative_frobenius_error=error / norm if norm > 0 else 0.0,
                measured_frobenius_error=measured,
            )
        )

    staging = staging_directory(output)
    try:
        save_file(tensors, staging / ADAPTER_WEIGHTS, metadata={"format": "pt"})
        config: dict[str, Any] = {
            "peft_type": "LORA", "base_model_name_or_path": spec.base_model, "target_modules": spec.target_modules,
            "r": k, "lora_alpha": k, "use_rslora": False, "use_dora": False, "rank_pattern": {}, "alpha_pattern": {},
            "bias": "none", "lora_dropout": 0.0, "fan_in_fan_out": False, "init_lora_weights": True,
            "modules_to_save": None, "inference_mode": True, "task_type": None,
        }  # fmt: skip
        (staging / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2), "utf-8")
        report = RuleProfile(rules).validate_manifest(scan_checkpoint(str(staging)))
        if not report.is_compatible:
            raise CompileError(
                f"{rules.target} would not load the result: {'; '.join(e.message for e in report.errors)}"
            )
        choices = [c for c in rules.rank_choices or [] if c >= k]
        certificate = Certificate(
            target=rules.target,
            rank_rule_source=rules.url(rules.rank_source) if rules.rank_source else None,
            requested={"tol": tol} if rank is None else {"rank": rank},
            rank=k,
            lora_alpha=k,
            scaling=1.0,
            server_flag=f"{rules.rank_flag} {min(choices, default=k)}" if rules.rank_flag else None,
            engine_warnings=[w.message for w in report.warnings],
            worst_relative_frobenius_error=max(c.relative_frobenius_error for c in certificates),
            total_frobenius_error=float(np.linalg.norm([c.frobenius_error for c in certificates])),
            total_frobenius_norm=float(np.linalg.norm([c.frobenius_norm for c in certificates])),
            chain_blocks=len(blocks),
            chain_sha256={f: file_sha256(Path(chain) / f) for f in [CHAIN_FILE, *(b.file for b in spec.blocks)]},
            adapter_sha256={f: file_sha256(staging / f) for f in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)},
            layers=certificates,
        )
        (staging / CERTIFICATE).write_text(certificate.model_dump_json(indent=2), "utf-8")
        replace_directory(staging, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return certificate
