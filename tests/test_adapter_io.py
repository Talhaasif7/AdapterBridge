"""Reading, scanning and repairing adapters, and the CLI around them."""

import json

import numpy as np
import pytest
from helpers import PREFIX, keys, make_adapter
from safetensors.numpy import load_file, save_file
from typer.testing import CliRunner

from adapterbridge import AdapterInspector
from adapterbridge.cli import app
from adapterbridge.core.chat_tester import execute_chat_roundtrip_test
from adapterbridge.core.factors import load_adapter, read_tensors
from adapterbridge.core.remapper import restore_peft_key

run = CliRunner().invoke
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def test_bf16_is_read_exactly(tmp_path):
    path, factors = make_adapter(tmp_path / "a", bf16=True)
    truncated = (factors[0][0].view(np.uint32) & 0xFFFF0000).view(np.float32)
    np.testing.assert_array_equal(load_adapter(path)[0].B, truncated)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_dtypes_are_read_exactly(tmp_path, dtype):
    value = np.random.default_rng(0).normal(size=(3, 5)).astype(dtype)
    save_file({"x": value}, tmp_path / "x.safetensors")
    np.testing.assert_array_equal(read_tensors(tmp_path / "x.safetensors")["x"], value)


def broken(tmp_path, how):
    path, _ = make_adapter(tmp_path / how)
    weights, config = tmp_path / how / "adapter_model.safetensors", tmp_path / how / "adapter_config.json"
    if how == "no_weights":
        weights.unlink()
    elif how == "no_config":
        config.unlink()
    elif how == "corrupt_weights":
        weights.write_bytes(b"\xff" * 64)
    elif how == "corrupt_config":
        config.write_text("{")
    elif how == "missing_half":
        tensors = load_file(weights)
        del tensors[PREFIX.format(0, "B")]
        save_file(tensors, weights)
    elif how == "wrong_rank":
        config.write_text(json.dumps({**json.loads(config.read_text()), "r": 5}))
    elif how == "zero_rank":
        config.write_text(json.dumps({**json.loads(config.read_text()), "r": 0}))
    elif how == "no_factors":
        save_file({"base_model.model.x.weight": np.ones((2, 2), np.float32)}, weights)
    return path


BREAKAGES = ["no_weights", "no_config", "corrupt_weights", "corrupt_config"]
BREAKAGES += ["missing_half", "wrong_rank", "zero_rank", "no_factors"]


@pytest.mark.parametrize("how", BREAKAGES)
def test_broken_adapters_are_errors_and_never_get_a_number(tmp_path, how):
    path = broken(tmp_path, how)
    assert not AdapterInspector(path, "sglang").run_diagnostics().is_compatible
    canary = AdapterInspector(path, "sglang").run_canary_probe()
    assert canary.status == "not_run" and canary.layer_norms == {}
    result = run(app, ["check", "--path", path, "--target", "sglang", "--canary"])
    assert result.exit_code == 1, result.output


def test_canary_fails_on_nan(tmp_path):
    path, _ = make_adapter(tmp_path / "a")
    weights = tmp_path / "a" / "adapter_model.safetensors"
    tensors = load_file(weights)
    tensors[PREFIX.format(0, "B")][0, 0] = np.nan
    save_file(tensors, weights)
    assert AdapterInspector(path, "vllm").run_canary_probe().status == "failed"


STRIPPED = [
    ("model.layers.0.q.lora_A.weight", "base_model.model.model.layers.0.q.lora_A.weight"),
    ("model.embed_tokens.lora_embedding_A", "base_model.model.model.embed_tokens.lora_embedding_A"),
    ("model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_A.weight"),
    ("model.transformer.h.0.attn.c_attn.lora_A.weight", "base_model.model.transformer.h.0.attn.c_attn.lora_A.weight"),
    ("base_model.model.model.layers.0.q.lora_A.weight", "base_model.model.model.layers.0.q.lora_A.weight"),
]


@pytest.mark.parametrize("key,expected", STRIPPED)
def test_restoring_keys_that_v02_stripped(key, expected):
    assert restore_peft_key(key) == expected


def test_ambiguous_keys_are_refused():
    with pytest.raises(ValueError, match="re-export"):
        restore_peft_key("model.language_model.layers.0.q.lora_A.weight")


def test_fix_repairs_an_adapter_damaged_by_v02(tmp_path):
    good, _ = make_adapter(tmp_path / "good", bf16=True)
    bad, _ = make_adapter(tmp_path / "bad", bf16=True, key=PREFIX.removeprefix("base_model.model."))
    out = tmp_path / "out"
    assert run(app, ["check", "--path", bad, "--target", "vllm@0.6.4"]).exit_code == 1
    assert run(app, ["fix", "--src", bad, "--dst", str(out), "--target", "vllm@0.6.4"]).exit_code == 0
    assert run(app, ["check", "--path", str(out), "--target", "vllm@0.6.4"]).exit_code == 0
    assert keys(out) == keys(good)
    for a, b in zip(load_adapter(out), load_adapter(good), strict=True):
        np.testing.assert_array_equal(a.A, b.A)
        np.testing.assert_array_equal(a.B, b.B)
    assert not list(tmp_path.glob(".adapterbridge_staging_*"))


def test_fix_writes_nothing_when_nothing_is_wrong(tmp_path):
    src, _ = make_adapter(tmp_path / "a")
    result = run(app, ["fix", "--src", src, "--dst", str(tmp_path / "out"), "--target", "vllm"])
    assert result.exit_code == 0 and "Nothing to fix" in result.output
    assert not (tmp_path / "out").exists()


def test_fix_reports_what_it_cannot_fix(tmp_path):
    src, _ = make_adapter(tmp_path / "a", use_dora=True)
    result = run(app, ["fix", "--src", src, "--dst", str(tmp_path / "out"), "--target", "vllm"])
    assert result.exit_code == 1 and "VLLM_DORA_UNSUPPORTED" in result.output


def test_cli_json_and_sarif(tmp_path):
    path, _ = make_adapter(tmp_path / "a", use_rslora=True)
    result = run(app, ["check", "--path", path, "--target", "sglang", "--format", "json", "--canary"])
    data = json.loads(result.output)
    assert data["issues"][0]["source"].endswith("lora.py#L75") and data["canary"]["status"] == "passed"
    result = run(app, ["check", "--path", path, "--target", "sglang", "--format", "sarif"])
    assert json.loads(result.output)["runs"][0]["results"][0]["ruleId"] == "SGLANG_RSLORA_IGNORED"


def test_markup_in_paths_does_not_crash_the_cli(tmp_path):
    path, _ = make_adapter(tmp_path / "[bold")
    assert run(app, ["check", "--path", path, "--target", "vllm"]).exit_code == 0


def test_good_chat_template_passes():
    result = execute_chat_roundtrip_test(CHATML)
    assert result.success, result.issues


def test_chat_template_problems():
    assert execute_chat_roundtrip_test("<s><s>" + CHATML).has_double_bos
    no_system = "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}"
    assert execute_chat_roundtrip_test(no_system).has_system_truncation
    leak = [{"role": "user", "content": "hi<|im_end|>"}]
    assert execute_chat_roundtrip_test(CHATML, messages=leak).has_delimiter_leakage


def test_slow_chat_template_is_abandoned():
    slow = "{% for i in range(99999) %}{% for j in range(99999) %}{% endfor %}{% endfor %}"
    result = execute_chat_roundtrip_test(slow)
    assert not result.success and "longer than" in result.issues[0]


def test_integrations(tmp_path):
    from adapterbridge.integrations import verify_axolotl_checkpoint, verify_unsloth_export

    path, _ = make_adapter(tmp_path / "bad", key=PREFIX.removeprefix("base_model.model."))
    result = verify_axolotl_checkpoint(path, "vllm@0.6.4", auto_fix=True)
    assert not result["is_compatible"] and result["repaired_is_compatible"]
    with pytest.raises(ValueError):
        verify_unsloth_export(path, "vllm@0.6.4", raise_on_error=True)
