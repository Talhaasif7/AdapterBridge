"""The check functions that rule files refer to by name.

Each takes the manifest and the rule's params and returns None if the rule does
not apply, or a short detail string if it does.
"""

from collections.abc import Callable

from adapterbridge.core.factors import PEFT_PREFIX, split_factor_key
from adapterbridge.models.manifest import CheckpointManifest

Check = Callable[[CheckpointManifest, dict], str | None]


def _some(items: list[str]) -> str | None:
    if not items:
        return None
    return ", ".join(items[:3]) + (f" and {len(items) - 3} more" if len(items) > 3 else "")


def _nonstandard_keys(m: CheckpointManifest, params: dict) -> str | None:
    return _some([k for k in m.tensor_manifest if not k.startswith(PEFT_PREFIX)])


def _rank_or_alpha_pattern(m: CheckpointManifest, params: dict) -> str | None:
    return _some([k for k in ("rank_pattern", "alpha_pattern") if m.adapter_config.get(k)])


def _dora(m: CheckpointManifest, params: dict) -> str | None:
    if m.adapter_config.get("use_dora"):
        return "use_dora=true"
    return _some([k for k in m.tensor_manifest if "lora_magnitude_vector" in k])


def _bias(m: CheckpointManifest, params: dict) -> str | None:
    bias = m.adapter_config.get("bias", "none")
    if bias != "none":
        return f"bias={bias}"
    return "lora_bias=true" if m.adapter_config.get("lora_bias") else None


def _init(m: CheckpointManifest, params: dict) -> str | None:
    init = m.adapter_config.get("init_lora_weights", True)
    return f"init_lora_weights={init}" if isinstance(init, str) and init.lower() not in params["allowed"] else None


def _string_target_modules(m: CheckpointManifest, params: dict) -> str | None:
    value = m.adapter_config.get("target_modules")
    return f"target_modules={value!r}" if isinstance(value, str) and value not in params["allowed"] else None


def _embedding_lora(m: CheckpointManifest, params: dict) -> str | None:
    modules = [s[0] for s in map(split_factor_key, m.tensor_manifest) if s]
    return _some(sorted({x for x in modules if x.rsplit(".", 1)[-1] in ("embed_tokens", "lm_head")}))


def _non_integer_alpha(m: CheckpointManifest, params: dict) -> str | None:
    alpha = m.adapter_config.get("lora_alpha")
    # JSON 8.0 also fails: Go's decoder rejects any number written with a decimal point.
    return None if isinstance(alpha, int) and alpha >= 0 else f"lora_alpha={alpha!r}"


CHECKS: dict[str, Check] = {
    "always": lambda m, p: "",
    "nonstandard_keys": _nonstandard_keys,
    "rslora": lambda m, p: "use_rslora=true" if m.adapter_config.get("use_rslora") else None,
    "rank_or_alpha_pattern": _rank_or_alpha_pattern,
    "alpha_pattern": lambda m, p: "alpha_pattern" if m.adapter_config.get("alpha_pattern") else None,
    "dora": _dora,
    "bias": _bias,
    "full_weights": lambda m, p: _some([k for k in m.tensor_manifest if ".lora_" not in k]),
    "modules_to_save": lambda m, p: _some(
        [x for x in m.adapter_config.get("modules_to_save") or [] if x not in p["allowed"]]
    ),
    "base_altering_init": _init,
    "string_target_modules": _string_target_modules,
    "embedding_lora": _embedding_lora,
    "added_tokens": lambda m, p: "added_tokens.json" if "added_tokens.json" in m.files else None,
    "moe_experts": lambda m, p: _some([k for k in m.tensor_manifest if ".experts." in k]),
    "non_integer_alpha": _non_integer_alpha,
}
