"""One test per bug found in v0.2.0. Each failed on that release before its fix."""

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import keys, make_adapter
from typer.testing import CliRunner

from adapterbridge import AdapterInspector
from adapterbridge.cli import app

ROOT = Path(__file__).resolve().parents[1]
run = CliRunner().invoke
LEAKY = "{% for m in messages %}{{ m.content }}<|im_end|><|im_start|>[INST]{% endfor %}"


def test_01_numpy_is_a_declared_dependency():
    deps = re.search(r"^dependencies = \[(.*?)^\]", (ROOT / "pyproject.toml").read_text("utf-8"), re.S | re.M).group(1)
    assert "numpy" in deps


def test_02_sources_parse_on_python_310():
    # Backslashes inside f-string expressions are a SyntaxError before 3.12, and
    # ast.parse(feature_version=...) does not catch them, so look for them directly.
    for path in (ROOT / "src").rglob("*.py"):
        source = path.read_text("utf-8")
        ast.parse(source)
        if sys.version_info >= (3, 12):
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.FormattedValue):
                    assert "\\" not in (ast.get_source_segment(source, node) or ""), path


@pytest.mark.parametrize("target", ["vllm@0.6.4", "vllm", "sglang", "tensorrt"])
def test_03_valid_peft_adapter_is_compatible(tmp_path, target):
    path, _ = make_adapter(tmp_path / "a")
    report = AdapterInspector(path, target).run_diagnostics()
    assert report.is_compatible, report.issues


def test_04_fix_never_strips_the_peft_prefix(tmp_path):
    src, _ = make_adapter(tmp_path / "a")
    run(app, ["fix", "--src", src, "--dst", str(tmp_path / "out"), "--target", "vllm"])
    for path in (tmp_path / "a", tmp_path / "out"):
        if path.exists():
            assert all(k.startswith("base_model.model.") for k in keys(path))


def test_05_canary_does_not_invent_norms(tmp_path):
    path, _ = make_adapter(tmp_path / "zero", zero_layers=(0, 1), bf16=True)
    assert not AdapterInspector(path, "vllm").run_canary_probe().passed
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}))
    result = AdapterInspector(str(empty), "vllm").run_canary_probe()
    assert not result.passed
    assert result.status == "not_run" and result.message


def test_06_canary_checks_every_layer(tmp_path):
    path, factors = make_adapter(tmp_path / "a", zero_layers=(1,))
    result = AdapterInspector(path, "vllm").run_canary_probe()
    assert not result.passed
    norms = list(result.layer_norms.values())
    B, A = factors[0]
    assert norms[0] == pytest.approx(np.linalg.norm(2.0 * B @ A), rel=1e-5)
    assert norms[1] == 0.0


def test_07_canary_uses_rslora_scaling_and_patterns(tmp_path):
    plain, f = make_adapter(tmp_path / "a")
    rs, _ = make_adapter(tmp_path / "b", use_rslora=True)
    norm = lambda p: list(AdapterInspector(p, "vllm").run_canary_probe().layer_norms.values())  # noqa: E731
    assert norm(rs)[0] == pytest.approx(2 * norm(plain)[0])  # alpha/sqrt(4) = 2 * alpha/4
    pat, f = make_adapter(
        tmp_path / "c",
        ranks={1: 2},
        rank_pattern={"layers.1.self_attn.q_proj": 2},
        alpha_pattern={"layers.1.self_attn.q_proj": 6},
    )
    B, A = f[1]
    assert norm(pat)[1] == pytest.approx(np.linalg.norm(3.0 * B @ A), rel=1e-5)  # 6 / 2
    dora, _ = make_adapter(tmp_path / "d", use_dora=True)
    result = AdapterInspector(dora, "vllm").run_canary_probe()
    assert result.status == "not_run" and "DoRA" in result.message


@pytest.mark.parametrize("bf16,size", [(False, 4), (True, 2)])
def test_08_memory_estimate_uses_the_stored_dtype(tmp_path, bf16, size):
    path, _ = make_adapter(tmp_path / "a", r=8, m=512, n=512, bf16=bf16)
    expected = 2 * (8 * 512 + 512 * 8) * size / 2**20
    assert AdapterInspector(path, "vllm").verify_dry_run().memory_estimate_mb == pytest.approx(expected, abs=1e-3)


def test_09_unknown_versions_are_refused(tmp_path):
    path, _ = make_adapter(tmp_path / "a")
    result = run(app, ["check", "--path", path, "--target", "vllm@99.9"])
    assert result.exit_code != 0
    assert "no verified rules for this version" in " ".join(result.output.split())


def test_10_fix_asks_for_a_missing_base_model(tmp_path):
    src, _ = make_adapter(tmp_path / "a", base_model_name_or_path=None)
    out = tmp_path / "out"
    result = run(app, ["fix", "--src", src, "--dst", str(out), "--target", "vllm"])
    assert result.exit_code != 0 and "--base-model" in result.output
    assert not out.exists()


def test_11_fix_does_not_delete_existing_folders(tmp_path):
    src, _ = make_adapter(tmp_path / "a", base_model_name_or_path=None)
    out = tmp_path / "out"
    out.mkdir()
    (out / "precious.txt").write_text("x")
    base = ["fix", "--target", "vllm", "--base-model", "org/tiny", "--src", src]
    assert run(app, [*base, "--dst", str(out)]).exit_code != 0
    assert (out / "precious.txt").exists()
    before = (tmp_path / "a" / "adapter_config.json").read_text()
    for dst in (src, str(tmp_path / "a" / "sub"), str(tmp_path)):
        assert run(app, [*base, "--dst", dst, "--overwrite"]).exit_code != 0
    assert (tmp_path / "a" / "adapter_config.json").read_text() == before
    assert run(app, [*base, "--dst", str(out), "--overwrite"]).exit_code == 0
    assert not (out / "precious.txt").exists()


@pytest.mark.parametrize("target", ["vllm", "sglang", "ollama@0.33.3", "tensorrt"])
def test_12_missing_path_is_an_error_everywhere(tmp_path, target):
    report = AdapterInspector(str(tmp_path / "nope"), target).run_diagnostics()
    assert not report.is_compatible


def test_13_delimiter_leakage_is_checked_on_the_rendered_prompt():
    from adapterbridge.core.chat_tester import execute_chat_roundtrip_test

    assert execute_chat_roundtrip_test(LEAKY).has_delimiter_leakage


def test_14_chat_templates_render_in_a_sandbox():
    from adapterbridge.core.chat_tester import execute_chat_roundtrip_test

    result = execute_chat_roundtrip_test("{{ messages.__class__.__mro__[-1].__subclasses__()|length }}")
    assert not result.success and result.rendered_prompt == ""


def test_15_version_has_one_source():
    import adapterbridge

    assert 'version = { attr = "adapterbridge.version.__version__" }' in (ROOT / "pyproject.toml").read_text("utf-8")
    for path in (ROOT / "src").rglob("*.py"):
        if path.name != "version.py":
            assert adapterbridge.__version__ not in path.read_text("utf-8"), path
