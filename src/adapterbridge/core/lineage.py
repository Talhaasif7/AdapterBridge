"""Scan an adapter directory into a manifest, reading headers only."""

import json
import math
from pathlib import Path
from typing import Any

from safetensors import SafetensorError, safe_open

from adapterbridge.core.factors import ADAPTER_CONFIG, ADAPTER_WEIGHTS, layer_scale, split_factor_key
from adapterbridge.models.manifest import CheckpointManifest, TensorMetadata


def extract_tensor_headers(file_path: str | Path) -> dict[str, TensorMetadata]:
    """Read names, shapes and dtypes from a safetensors file."""
    headers = {}
    with safe_open(str(file_path), framework="np") as f:
        for key in f.keys():  # noqa: SIM118 (safe_open is not a dict)
            part = f.get_slice(key)
            shape = list(part.get_shape())
            headers[key] = TensorMetadata(
                name=key, shape=shape, dtype=str(part.get_dtype()), n_elements=math.prod(shape)
            )
    return headers


def _read_json(path: Path, errors: list[str]) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as e:
        errors.append(f"{path.name} cannot be read: {e}")
        return {}
    if not isinstance(data, dict):
        errors.append(f"{path.name} is not a JSON object")
        return {}
    return data


def _check_shapes(config: dict[str, Any], headers: dict[str, TensorMetadata], errors: list[str]) -> None:
    sides: dict[str, dict[str, list[int]]] = {}
    for key, meta in headers.items():
        if (split := split_factor_key(key)) is not None:
            sides.setdefault(split[0], {})[split[1]] = meta.shape
    if not sides:
        errors.append(f"{ADAPTER_WEIGHTS} contains no LoRA factors")
    for module, shapes in sides.items():
        if set(shapes) != {"A", "B"}:
            errors.append(f"{module} has only lora_{next(iter(shapes))}")
            continue
        if len(shapes["A"]) != 2 or len(shapes["B"]) != 2:
            continue  # convolution or stacked MoE factors: the rank axis is layout-specific
        rank, _ = layer_scale(config, module)
        if shapes["A"][0] != rank or shapes["B"][1] != rank:
            errors.append(f"{module}: factors {shapes['B']} x {shapes['A']} do not match the configured rank {rank}")


def scan_checkpoint(checkpoint_path: str) -> CheckpointManifest:
    """Inspect a local adapter directory. Problems go into `validation_errors`, never ignored."""
    path = Path(checkpoint_path)
    errors: list[str] = []
    if not path.is_dir():
        errors.append(f"Checkpoint path '{checkpoint_path}' does not exist or is not a directory")
        return CheckpointManifest(checkpoint_path=checkpoint_path, validation_errors=errors)

    files = sorted(p.name for p in path.iterdir() if p.is_file())
    config: dict[str, Any] = {}
    if ADAPTER_CONFIG in files:
        config = _read_json(path / ADAPTER_CONFIG, errors)
        if config and not all(isinstance(config.get(k), int | float) and config[k] > 0 for k in ("r", "lora_alpha")):
            errors.append(f"{ADAPTER_CONFIG} needs positive numbers for r and lora_alpha")
    else:
        errors.append(f"{ADAPTER_CONFIG} is missing")

    headers: dict[str, TensorMetadata] = {}
    if ADAPTER_WEIGHTS in files:
        try:
            headers = extract_tensor_headers(path / ADAPTER_WEIGHTS)
        except (SafetensorError, OSError) as e:
            errors.append(f"{ADAPTER_WEIGHTS} cannot be read: {e}")
        if headers and config and not errors:
            _check_shapes(config, headers, errors)
    elif "adapter_model.bin" in files:
        errors.append(
            f"adapter_model.bin is a pickle file and is not inspected; re-save the adapter as {ADAPTER_WEIGHTS}"
        )
    else:
        errors.append(f"{ADAPTER_WEIGHTS} is missing")

    template = None
    if "tokenizer_config.json" in files:
        value = _read_json(path / "tokenizer_config.json", errors).get("chat_template")
        template = value if isinstance(value, str) else None
    if "chat_template.jinja" in files:
        template = (path / "chat_template.jinja").read_text("utf-8")
    return CheckpointManifest(
        checkpoint_path=checkpoint_path,
        adapter_config=config,
        files=files,
        chat_template_str=template,
        tensor_manifest=headers,
        validation_errors=errors,
    )
