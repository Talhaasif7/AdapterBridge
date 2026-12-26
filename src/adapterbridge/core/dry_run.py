"""Estimate adapter memory and check tensor-parallel divisibility from headers alone."""

from adapterbridge.models.manifest import CheckpointManifest
from adapterbridge.models.report import VerificationResult

# Keys are the dtype names used in safetensors headers.
DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2,
    "I16": 2, "U16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
}  # fmt: skip


def run_dry_run_verification(manifest: CheckpointManifest, tensor_parallel_size: int = 1) -> VerificationResult:
    """Add up tensor sizes and check that each layer's wide dimension splits evenly.

    This reads headers only. It does not start or simulate an engine.
    """
    issues = list(manifest.validation_errors)
    total = 0
    for name, meta in manifest.tensor_manifest.items():
        if meta.dtype not in DTYPE_BYTES:
            raise ValueError(f"{name} has unknown dtype {meta.dtype}")
        total += meta.n_elements * DTYPE_BYTES[meta.dtype]
        if tensor_parallel_size > 1 and len(meta.shape) >= 2 and max(meta.shape) % tensor_parallel_size:
            issues.append(f"{name}: dimension {max(meta.shape)} does not divide by {tensor_parallel_size}")
    return VerificationResult(
        success=not issues,
        reason="Shapes and ranks are consistent." if not issues else f"{len(issues)} problem(s) found.",
        tensor_parallel_size=tensor_parallel_size,
        memory_estimate_mb=round(total / 2**20, 6),
        sharding_issues=issues,
    )
