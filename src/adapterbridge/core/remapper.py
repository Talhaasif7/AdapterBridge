"""Plan and carry out `adapterbridge fix`: small, reversible repairs written to a new folder."""

import json
import shutil
import struct
import uuid
from pathlib import Path

from adapterbridge.core.factors import ADAPTER_CONFIG, ADAPTER_WEIGHTS, PEFT_PREFIX
from adapterbridge.models.manifest import CheckpointManifest
from adapterbridge.models.report import RemediationAction, RemediationOperation, RemediationPlan

# v0.2.0's `fix` rewrote "base_model.model.model.X" and "base_model.model.X" both to "model.X".
# These are the module names for which only one original spelling is possible.
_LOST_MODEL_PREFIX = ("layers.", "embed_tokens.", "decoder.layers.")
_LOST_TOP_LEVEL = ("lm_head.", "transformer.h.", "gpt_neox.layers.")


def restore_peft_key(key: str) -> str:
    """Return the standard PEFT name for `key`, or raise if the original cannot be known."""
    if key.startswith(PEFT_PREFIX):
        return key
    rest = key.removeprefix("model.")
    if key.startswith("model.") and rest.startswith(_LOST_MODEL_PREFIX):
        return PEFT_PREFIX + key
    if rest.startswith(_LOST_TOP_LEVEL):
        return PEFT_PREFIX + rest
    raise ValueError(f"Cannot tell what '{key}' was called in the original PEFT file; re-export the adapter instead")


def plan_repairs(
    manifest: CheckpointManifest, output_path: str, base_model: str | None, engine: str
) -> RemediationPlan:
    """List the changes `fix` would make. Raises ValueError if it would have to guess."""
    operations = []
    key_map = {k: restore_peft_key(k) for k in manifest.tensor_manifest if not k.startswith(PEFT_PREFIX)}
    if key_map:
        operations.append(RemediationOperation(action=RemediationAction.REMAP_TENSOR_KEY, details={"key_map": key_map}))
    if not manifest.base_model_id:
        if not base_model:
            raise ValueError(f"{ADAPTER_CONFIG} does not name a base model; pass it with --base-model")
        details = {"base_model": base_model}
        operations.append(RemediationOperation(action=RemediationAction.SET_BASE_MODEL, details=details))
    if engine == "ollama" and "Modelfile" not in manifest.files:
        if not base_model:
            raise ValueError("Ollama needs the base model's Ollama name for the Modelfile; pass it with --base-model")
        details = {"base_model": base_model}
        operations.append(RemediationOperation(action=RemediationAction.WRITE_MODELFILE, details=details))
    return RemediationPlan(
        output_path=output_path, operations=operations, summary=f"{len(operations)} change(s) planned."
    )


def check_destination(source: str | Path, destination: str | Path, overwrite: bool) -> Path:
    """Resolve the destination, refusing anything that could destroy the source or existing data."""
    src, dst = Path(source).resolve(), Path(destination).resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError(f"The destination '{destination}' must not be, contain, or be inside the source '{source}'")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"'{destination}' already exists; pass --overwrite to replace it")
    return dst


def replace_directory(staging: Path, destination: Path) -> None:
    """Move a finished staging folder into place, deleting what was there."""
    if destination.is_dir():
        shutil.rmtree(destination)
    elif destination.exists():
        destination.unlink()
    staging.rename(destination)


def staging_directory(destination: Path) -> Path:
    """Create an empty folder next to `destination`, so the final move is a rename."""
    staging = destination.parent / f".adapterbridge_staging_{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True)
    return staging


def rename_tensors(path: Path, key_map: dict[str, str]) -> None:
    """Rename tensors in place by rewriting the header; tensor bytes are copied unchanged."""
    temp = path.with_name(path.name + ".tmp")
    with open(path, "rb") as src, open(temp, "wb") as dst:
        (length,) = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(length))
        renamed = {key_map.get(name, name): value for name, value in header.items()}
        if len(renamed) != len(header):
            raise ValueError("Renaming would merge two tensors")
        encoded = json.dumps(renamed, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        dst.write(struct.pack("<Q", len(encoded)) + encoded)
        shutil.copyfileobj(src, dst)
    temp.replace(path)


def execute_remediation_plan(manifest: CheckpointManifest, plan: RemediationPlan, overwrite: bool = False) -> str:
    """Copy the adapter's files to the destination with the planned changes applied."""
    destination = check_destination(manifest.checkpoint_path, plan.output_path, overwrite)
    staging = staging_directory(destination)
    try:
        for name in manifest.files:
            shutil.copy2(Path(manifest.checkpoint_path) / name, staging / name)
        for op in plan.operations:
            if op.action == RemediationAction.REMAP_TENSOR_KEY:
                rename_tensors(staging / ADAPTER_WEIGHTS, op.details["key_map"])
            elif op.action == RemediationAction.SET_BASE_MODEL:
                config = {**manifest.adapter_config, "base_model_name_or_path": op.details["base_model"]}
                (staging / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2), "utf-8")
            elif op.action == RemediationAction.WRITE_MODELFILE:
                (staging / "Modelfile").write_text(f"FROM {op.details['base_model']}\nADAPTER .\n", "utf-8")
        replace_directory(staging, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return str(destination)
