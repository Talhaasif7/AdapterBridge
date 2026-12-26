"""Phase 1 gate: the linear algebra behind `analyze` and `compile`, checked against dense matrices."""

import json
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

from adapterbridge import cli
from adapterbridge.cli import app
from adapterbridge.core.chain_format import (
    array_sha256,
    iter_layers,
    make_sketch,
    read_chain,
    sample_side,
    write_chain,
)
from adapterbridge.core.compiler import CompileError, compile_chain
from adapterbridge.core.factors import factor_svd, load_adapter, read_tensors
from adapterbridge.core.spectrum import analyze

run = CliRunner().invoke
SHAPES = {"model.layers.0.self_attn.q_proj": (30, 40), "model.layers.0.mlp.down_proj": (24, 50)}


def make_chain(path, r=3, blocks=6, frozen="BABBAA", alpha=6.0, decay=1.0, shapes=SHAPES, sketch="orthonormal"):
    """Write a random chain. Return the dense sum of its blocks, formed naively in float64."""
    spec = dict(base_model="org/tiny", target_modules=["q_proj", "down_proj"], r=r, alpha=alpha, seed=7, sketch=sketch,
                layers=shapes)  # fmt: skip
    rng = np.random.default_rng(1)
    entries, dense = [], {name: np.zeros(shape) for name, shape in shapes.items()}
    for t in range(blocks):
        side = {"A": "A", "B": "B", "-": None}[frozen[t]]
        tensors, hashes = {}, {}
        for name, (m, n) in shapes.items():
            factors = {
                "B": rng.normal(size=(m, r)).astype(np.float32),
                "A": (decay**t * rng.normal(size=(r, n))).astype(np.float32),
            }
            if side:
                factors[side] = make_sketch(7, t, name, side, m if side == "B" else n, r, sketch)
                hashes[name] = array_sha256(factors[side])
            tensors.update({f"{name}.{s}": v for s, v in factors.items() if s != side})
            dense[name] += alpha / r * factors["B"].astype(np.float64) @ factors["A"].astype(np.float64)
        entries.append(dict(frozen=side, steps=5, sketch_sha256=hashes, tensors=tensors))
    write_chain(path, spec, entries)
    return dense


def relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("sketch", ["orthonormal", "gaussian"])
def test_concatenated_chain_equals_the_dense_sum(tmp_path, sketch):
    dense = make_chain(tmp_path / "chain", frozen="BA-BA-", sketch=sketch)
    for layer in iter_layers(tmp_path / "chain"):
        assert layer.B.shape[1] == 6 * 3
        product = layer.scale * layer.B.astype(np.float64) @ layer.A.astype(np.float64)
        assert relative(product, dense[layer.name]) < 1e-12


@pytest.mark.parametrize("r,blocks", [(3, 6), (3, 20), (24, 2)])  # the last two exceed min(m, n)
def test_singular_values_match_a_dense_svd(tmp_path, r, blocks):
    dense = make_chain(tmp_path / "chain", r=r, blocks=blocks, frozen="BA" * 10)
    result = analyze(str(tmp_path / "chain"))
    for layer in result.layers:
        s = np.linalg.svd(dense[layer.name], compute_uv=False)
        mine = np.array(layer.singular_values)
        np.testing.assert_allclose(mine, s[: len(mine)], atol=1e-12 * s[0])
        assert len(mine) == min(r * blocks, *layer.shape) and np.all(s[len(mine) :] < 1e-12 * s[0])


def test_analysis_measures(tmp_path):
    dense = make_chain(tmp_path / "chain")
    result = analyze(str(tmp_path / "chain"))
    for layer in result.layers:
        s = np.linalg.svd(dense[layer.name], compute_uv=False)
        assert layer.frobenius_norm == pytest.approx(np.linalg.norm(dense[layer.name]))
        assert layer.spectral_norm == pytest.approx(np.linalg.norm(dense[layer.name], 2))
        assert layer.stable_rank == pytest.approx(np.sum(s**2) / s[0] ** 2)
        p = s[s > 1e-12] / s.sum()
        assert layer.effective_rank == pytest.approx(np.exp(-np.sum(p * np.log(p))))
        np.testing.assert_allclose(layer.energy, (np.cumsum(s**2) / np.sum(s**2))[: len(layer.energy)])
    # Overall: the same measures for diag(ΔW_1, ΔW_2), except energy, which cuts every block to rank k.
    (a, b), overall = dense.values(), result.overall
    block = np.block([[a, np.zeros((a.shape[0], b.shape[1]))], [np.zeros((b.shape[0], a.shape[1])), b]])
    s = np.linalg.svd(block, compute_uv=False)
    assert overall.stable_rank == pytest.approx(np.sum(s**2) / s[0] ** 2)
    cut = sum(np.sum(np.linalg.svd(x, compute_uv=False)[:4] ** 2) for x in (a, b))
    assert overall.energy[3] == pytest.approx(cut / np.sum(s**2))


def test_spectrum_of_equal_singular_values():
    """A case with a known answer: k equal singular values have stable rank k and effective rank k."""
    B = make_sketch(0, 0, "x", "B", 20, 5, "orthonormal")
    A = make_sketch(0, 0, "x", "A", 30, 5, "orthonormal")
    np.testing.assert_allclose(factor_svd(B, A)[1], np.ones(5), atol=1e-5)


def test_zero_and_broken_updates(tmp_path):
    from helpers import make_adapter

    path, _ = make_adapter(tmp_path / "zero", zero_layers=(1,))
    layer = analyze(path).layers[1]
    assert layer.frobenius_norm == 0 and layer.stable_rank is None and layer.energy is None
    with pytest.raises(ValueError, match="NaN"):
        factor_svd(np.full((3, 1), np.nan), np.ones((1, 3)))


@pytest.mark.parametrize("rank", [1, 4, 8, 17, 18, 100])
def test_truncation_error_is_the_discarded_singular_values(tmp_path, rank):
    dense = make_chain(tmp_path / "chain")
    certificate = compile_chain(tmp_path / "chain", tmp_path / "out", "vllm@0.36.0", rank=rank)
    assert certificate.rank == min(rank, 18)  # six rank-3 blocks have rank at most 18
    for layer, entry in zip(
        load_adapter(tmp_path / "out"), sorted(certificate.layers, key=lambda x: x.name), strict=True
    ):
        full = dense[layer.name]
        s = np.linalg.svd(full, compute_uv=False)
        difference = full - layer.scale * layer.B.astype(np.float64) @ layer.A.astype(np.float64)
        floor = 1e-6 * s[0]  # float32 storage
        assert np.linalg.norm(difference) == pytest.approx(np.linalg.norm(s[rank:18]), abs=floor)
        assert np.linalg.norm(difference, 2) == pytest.approx(s[rank] if rank < 18 else 0, abs=floor)
        assert entry.frobenius_error == pytest.approx(np.linalg.norm(s[rank:18]), abs=1e-9)
        assert entry.spectral_error == pytest.approx(s[rank] if rank < 18 else 0, abs=1e-9)
        assert entry.measured_frobenius_error == pytest.approx(np.linalg.norm(difference), abs=1e-9)


def test_tolerance_picks_the_smallest_rank_the_engine_supports(tmp_path):
    dense = make_chain(tmp_path / "chain", decay=0.2)
    values = [np.linalg.svd(d, compute_uv=False) for d in dense.values()]
    errors = np.array([max(np.linalg.norm(s[k:]) / np.linalg.norm(s) for s in values) for k in range(19)])
    for tol in (0.5, 0.1, 0.01, 1e-3):
        needed = int(np.argmax(errors <= tol))
        exact = compile_chain(tmp_path / "chain", tmp_path / f"s{tol}", "sglang", tol=tol)
        assert exact.rank == needed
        stepped = compile_chain(tmp_path / "chain", tmp_path / f"v{tol}", "vllm@0.36.0", tol=tol)
        assert stepped.rank == min(c for c in (1, 8, 16, 18) if c >= needed)
        assert stepped.worst_relative_frobenius_error <= tol
    # A needed rank that is itself a supported choice must not be rounded up to the next one.
    at_eight = compile_chain(tmp_path / "chain", tmp_path / "eight", "vllm@0.36.0", tol=float(errors[8]) * (1 + 1e-9))
    assert errors[7] > errors[8] * (1 + 1e-9) and at_eight.rank == 8


def test_tolerance_that_no_supported_rank_meets(tmp_path):
    make_chain(tmp_path / "chain", r=70, blocks=4, shapes={"model.layers.0.self_attn.q_proj": (280, 280)})
    with pytest.raises(CompileError, match=r"Merge the chain into the base weights") as error:
        compile_chain(tmp_path / "chain", tmp_path / "out", "vllm@0.6.4", tol=1e-6)
    assert "serves rank 256 at most" in str(error.value) and not (tmp_path / "out").exists()
    with pytest.raises(CompileError, match="256 at most"):
        compile_chain(tmp_path / "chain", tmp_path / "out", "vllm@0.6.4", rank=257)
    assert compile_chain(tmp_path / "chain", tmp_path / "out", "vllm@0.36.0", tol=0).rank == 280


def test_engines_without_adapters_are_refused(tmp_path):
    make_chain(tmp_path / "chain")
    with pytest.raises(CompileError, match="cannot load LoRA adapters"):
        compile_chain(tmp_path / "chain", tmp_path / "out", "ollama@0.40.26")


def test_certificate_contents(tmp_path):
    import hashlib

    make_chain(tmp_path / "chain")
    compile_chain(tmp_path / "chain", tmp_path / "out", "vllm@0.36.0", rank=9)
    data = json.loads((tmp_path / "out/certificate.json").read_text())
    assert "weight error only" in data["statement"] and data["scaling"] == 1.0
    assert data["server_flag"] == "--max-lora-rank 16" and data["rank_rule_source"].startswith("https://github.com/")
    for folder, key in (("chain", "chain_sha256"), ("out", "adapter_sha256")):
        for file, digest in data[key].items():
            assert hashlib.sha256((tmp_path / folder / file).read_bytes()).hexdigest() == digest
    assert len(data["chain_sha256"]) == 7


def test_damaged_chains_are_refused(tmp_path):
    make_chain(tmp_path / "chain")
    file = tmp_path / "chain" / "chain.json"
    original = file.read_text()
    file.write_text(original.replace('"seed": 7', '"seed": 8'))
    with pytest.raises(ValueError, match="sketch rebuilt from seed 8"):
        read_chain(tmp_path / "chain")
    file.write_text(original.replace("block_00000.safetensors", "../block_00000.safetensors"))
    with pytest.raises(ValueError):
        read_chain(tmp_path / "chain")
    file.write_text(original)
    block = tmp_path / "chain" / "block_00002.safetensors"
    block.write_bytes(block.read_bytes()[:-1] + b"\x01")
    with pytest.raises(ValueError, match="damaged"):
        read_chain(tmp_path / "chain")


def test_only_trained_factors_are_stored(tmp_path):
    make_chain(tmp_path / "chain", frozen="BABBAA")
    stored = read_tensors(tmp_path / "chain" / "block_00000.safetensors")
    assert set(stored) == {f"{name}.A" for name in SHAPES}


def test_sketches():
    B = make_sketch(3, 1, "layer", "B", 50, 4, "orthonormal")
    np.testing.assert_allclose(B.T @ B, np.eye(4), atol=2e-6)
    A = make_sketch(3, 1, "layer", "A", 50, 4, "orthonormal")
    assert A.shape == (4, 50) and not np.array_equal(A.T, B)
    np.testing.assert_allclose(A @ A.T, np.eye(4), atol=2e-6)
    G = make_sketch(3, 1, "layer", "B", 5000, 4, "gaussian", 0.5)
    assert abs(G.std() - 0.5) < 0.02 and abs(G.mean()) < 0.02
    with pytest.raises(ValueError, match="does not fit"):
        make_sketch(0, 0, "x", "B", 3, 4, "orthonormal")
    # The same bits on every platform and NumPy version: this ran on Windows first, and in CI on Linux.
    assert array_sha256(make_sketch(0, 0, "x", "B", 64, 4, "orthonormal"))[:16] == "bbffb4824e2fb27e"
    assert array_sha256(make_sketch(0, 0, "x", "A", 64, 4, "gaussian"))[:16] == "32c9903da0ffc4c4"


def test_the_projection_is_isotropic():
    """E[B Bᵀ] = (r/m)·I, which is where λ_min = r/m comes from."""
    mean = np.mean([(B := make_sketch(s, 0, "x", "B", 6, 2, "orthonormal")) @ B.T for s in range(4000)], axis=0)
    np.testing.assert_allclose(mean, np.eye(6) * 2 / 6, atol=0.03)


def test_side_sampling():
    draws = [sample_side(seed, block, 0.3) for seed in range(40) for block in range(100)]
    assert abs(draws.count("B") / 4000 - 0.3) < 0.03
    assert {sample_side(0, b, 1.0) for b in range(200)} == {"B"} and {sample_side(0, b, 0.0) for b in range(200)} == {
        "A"
    }


def test_cli(tmp_path):
    make_chain(tmp_path / "chain")
    chain, out = str(tmp_path / "chain"), str(tmp_path / "out")
    result = run(app, ["analyze", "--path", chain], env={"COLUMNS": "200"})
    assert result.exit_code == 0 and "k=16" in result.output, result.output
    result = run(app, ["analyze", "--path", chain, "--format", "json"])
    assert len(json.loads(result.output)["layers"]) == 2
    args = ["compile", "--chain", chain, "--dst", out, "--target", "vllm@0.36.0"]
    assert run(app, [*args, "--rank", "8"]).exit_code == 0
    assert run(app, ["check", "--path", out, "--target", "vllm@0.36.0", "--canary"]).exit_code == 0
    assert run(app, args).exit_code == 2  # the destination exists
    assert run(app, [*args, "--overwrite", "--rank", "513"]).exit_code == 1
    assert Path(out).is_dir()
    assert run(app, [*args, "--rank", "8", "--tol", "0.1"]).exit_code == 2
    assert run(app, ["compile", "--chain", out, "--dst", str(tmp_path / "x"), "--target", "vllm"]).exit_code == 2


def test_tables_do_not_cut_names_or_links(monkeypatch):
    """At 100 columns, layer names used to end in 'model.layers.0.…' and links to the engine source in 'cre…'."""
    monkeypatch.setattr(cli, "console", Console(width=100))
    sample = str(Path(__file__).parents[1] / "examples/sample_adapter")
    output = run(app, ["analyze", "--path", sample]).output
    assert "…" not in output and "q_proj" in output and "v_proj" in output
    output = run(app, ["check", "--path", sample, "--target", "ollama"]).output
    assert "https://" in output and "…" not in output
