"""Rule files are well formed, and every check fires exactly when it should."""

import json

import pytest
from helpers import make_adapter

from adapterbridge import AdapterInspector
from adapterbridge.core.checks import CHECKS
from adapterbridge.rules import Rule, UnknownRulesError, available_targets, load_rules


@pytest.mark.parametrize("target", available_targets())
def test_rule_files_cite_a_pinned_tag_and_known_checks(target):
    rules = load_rules(target)
    assert f"/v{rules.version}/" in rules.source_root and len(rules.commit) == 40
    for rule in rules.rules:
        assert rule.check in CHECKS
        assert "#L" in rules.url(rule.source)
    assert len({r.code for r in rules.rules}) == len(rules.rules)


def test_an_unverified_rule_cannot_be_an_error():
    with pytest.raises(ValueError, match="unverified"):
        Rule(check="always", code="X", severity="error", status="unverified", source="s", message="m")


def test_version_resolution():
    assert load_rules("vllm").version == "0.36.0"  # newest, not alphabetical
    assert load_rules("VLLM@v0.6.4").version == "0.6.4"
    with pytest.raises(UnknownRulesError, match="no verified rules for this version"):
        load_rules("vllm@0.7.0")
    with pytest.raises(UnknownRulesError, match="Unknown engine"):
        load_rules("nope")


def codes(path, target):
    return {(i.code, i.severity.value) for i in AdapterInspector(path, target).run_diagnostics().issues}


LM_HEAD = "base_model.model.block{}.lm_head.lora_{}.weight"
EXPERT = "base_model.model.model.layers.0.mlp.experts.{}.down_proj.lora_{}.weight"

CASES = [
    ("vllm@0.6.4", {"use_rslora": True}, ("VLLM_RSLORA_IGNORED", "error")),
    ("vllm@0.6.4", {"alpha_pattern": {"layers.0.self_attn.q_proj": 4}}, ("VLLM_PATTERN_IGNORED", "error")),
    ("vllm@0.6.4", {"use_dora": True}, ("VLLM_DORA_UNSUPPORTED", "error")),
    ("vllm@0.6.4", {"key": "model.layers.{}.self_attn.q_proj.lora_{}.weight"}, ("VLLM_KEY_PREFIX", "error")),
    ("vllm@0.6.4", {"r": 300}, ("RANK_LIMIT", "error")),
    ("vllm@0.6.4", {"r": 17}, ("RANK_LIMIT", "warning")),
    ("vllm@0.36.0", {"key": "model.layers.{}.self_attn.q_proj.lora_{}.weight"}, ("PEFT_KEY_PREFIX", "warning")),
    ("vllm@0.36.0", {"r": 300}, ("RANK_LIMIT", "warning")),
    ("vllm@0.36.0", {"r": 513}, ("RANK_LIMIT", "error")),
    ("vllm@0.36.0", {"bias": "all"}, ("VLLM_BIAS_UNSUPPORTED", "error")),
    ("vllm@0.36.0", {"modules_to_save": ["lm_head"]}, ("VLLM_MODULES_TO_SAVE_UNSUPPORTED", "error")),
    ("vllm@0.36.0", {"init_lora_weights": "pissa"}, ("VLLM_INIT_UNSUPPORTED", "error")),
    ("vllm@0.36.0", {"key": LM_HEAD, "layers": 1}, ("VLLM_EMBEDDING_LORA_NEEDS_FLAG", "warning")),
    ("vllm@0.36.0", {"key": EXPERT}, ("VLLM_MOE_LAYOUT", "warning")),
    ("sglang", {"use_rslora": True}, ("SGLANG_RSLORA_IGNORED", "error")),
    (
        "sglang",
        {"ranks": {1: 2}, "rank_pattern": {"layers.1.self_attn.q_proj": 2}},
        ("SGLANG_PATTERN_UNSUPPORTED", "error"),
    ),
    ("sglang", {"use_dora": True}, ("SGLANG_DORA_UNSUPPORTED", "error")),
    ("sglang", {"target_modules": ".*q_proj"}, ("SGLANG_TARGET_MODULES_REGEX", "error")),
    ("tensorrt", {"key": LM_HEAD, "layers": 1}, ("TRT_EMBEDDING_LORA_DROPPED", "error")),
    ("tensorrt", {"alpha_pattern": {"layers.0.self_attn.q_proj": 4}}, ("TRT_ALPHA_PATTERN_IGNORED", "error")),
    ("tensorrt", {"r": 65}, ("RANK_LIMIT", "warning")),
    ("ollama@0.33.3", {"lora_alpha": 1.5}, ("OLLAMA_ALPHA_NOT_INTEGER", "error")),
    ("ollama@0.33.3", {"use_rslora": True}, ("OLLAMA_RSLORA_IGNORED", "error")),
    ("ollama@0.40.26", {}, ("OLLAMA_ADAPTERS_REMOVED", "error")),
]


@pytest.mark.parametrize("target,change,expected", CASES)
def test_rule_fires(tmp_path, target, change, expected):
    path, _ = make_adapter(tmp_path / "a", **change)
    assert expected in codes(path, target)


@pytest.mark.parametrize("target", [t for t in available_targets() if t != "ollama@0.40.26"])
def test_plain_lora_has_no_errors(tmp_path, target):
    path, _ = make_adapter(tmp_path / "a")
    found = codes(path, target)
    assert not [c for c in found if c[1] == "error"]
    assert found <= {("OLLAMA_BASE_ARCHITECTURE", "warning")}


def test_rank_pattern_counts_towards_the_limit(tmp_path):
    path, _ = make_adapter(tmp_path / "a", ranks={1: 600}, rank_pattern={"layers.1.self_attn.q_proj": 600})
    assert ("RANK_LIMIT", "error") in codes(path, "vllm@0.36.0")


def test_added_tokens_warning(tmp_path):
    path, _ = make_adapter(tmp_path / "a")
    (tmp_path / "a" / "added_tokens.json").write_text(json.dumps({"<x>": 1}))
    assert ("SGLANG_ADDED_TOKENS", "warning") in codes(path, "sglang")
