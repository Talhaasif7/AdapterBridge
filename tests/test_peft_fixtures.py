"""The core package agrees with adapters and updates written by real PEFT."""

from pathlib import Path

import numpy as np
import pytest

from adapterbridge import AdapterInspector
from adapterbridge.core.factors import load_adapter, read_tensors
from adapterbridge.rules import available_targets

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = [ROOT / "examples/sample_adapter", *sorted(p for p in (ROOT / "tests/fixtures").iterdir() if p.is_dir())]


@pytest.mark.parametrize("path", ADAPTERS, ids=lambda p: p.name)
def test_update_matches_the_one_peft_computes(path):
    expected = read_tensors(path / "expected_delta.safetensors")
    layers = load_adapter(path)
    assert {layer.name for layer in layers} == set(expected)
    norms = AdapterInspector(str(path), "vllm").run_canary_probe().layer_norms
    for layer in layers:
        delta = layer.scale * layer.B.astype(np.float64) @ layer.A.astype(np.float64)
        # PEFT stores the embedding update transposed, as the embedding table is.
        delta = delta if delta.shape == expected[layer.name].shape else delta.T
        np.testing.assert_allclose(delta, expected[layer.name], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(norms[layer.name], np.linalg.norm(expected[layer.name]), rtol=1e-9)


@pytest.mark.parametrize("target", [t for t in available_targets() if t != "ollama@0.40.26"])
def test_the_sample_adapter_has_no_errors(target):
    assert AdapterInspector(str(ADAPTERS[0]), target).run_diagnostics().is_compatible
