"""Build small PEFT-shaped adapters with NumPy only (no torch needed)."""

import json
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

PREFIX = "base_model.model.model.layers.{}.self_attn.q_proj.lora_{}.weight"


def write_bf16(path, tensors):
    """Write float32 arrays as BF16 (NumPy has no bfloat16, so do it by hand)."""
    header, blob = {}, b""
    for name, value in tensors.items():
        raw = (np.ascontiguousarray(value).view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(value.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + blob)


def make_adapter(path, r=4, m=12, n=16, layers=2, zero_layers=(), bf16=False, key=PREFIX, ranks=None, **config):
    """Write an adapter directory and return (path, {layer: (B, A)})."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tensors, factors = {}, {}
    for i in range(layers):
        k = (ranks or {}).get(i, r)
        A = rng.normal(size=(k, n)).astype(np.float32)
        B = rng.normal(size=(m, k)).astype(np.float32)
        if i in zero_layers:
            B[:] = 0
        tensors[key.format(i, "A")], tensors[key.format(i, "B")] = A, B
        factors[i] = (B, A)
    (write_bf16 if bf16 else lambda p, t: save_file(t, p))(path / "adapter_model.safetensors", tensors)
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": 8,
        "target_modules": ["q_proj"],
        "base_model_name_or_path": "org/tiny",
    }
    cfg.update(config)
    (path / "adapter_config.json").write_text(json.dumps({k: v for k, v in cfg.items() if v is not None}))
    return str(path), factors


def keys(path):
    from safetensors import safe_open

    with safe_open(str(Path(path) / "adapter_model.safetensors"), framework="np") as f:
        return sorted(f.keys())
