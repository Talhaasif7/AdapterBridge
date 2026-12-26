"""Chains in real Transformers models: the Trainer callback, and compiled adapters loaded by real PEFT."""
# ruff: noqa: E402

import json
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pytest.importorskip("accelerate")

from adapterbridge.chain import Chain, ChainConfig
from adapterbridge.core.compiler import compile_chain
from adapterbridge.core.spectrum import analyze
from adapterbridge.integrations.hf_trainer import ChainCallback


def tiny_llama():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False,
    )  # fmt: skip
    return transformers.LlamaForCausalLM(config)


def config(method="bernoulli", **changes):
    settings = dict(method=method, target_modules=["q_proj", "down_proj"], r=2, alpha=4.0, block_steps=3, p=0.5)
    return ChainConfig(**{**settings, **changes})


TOKENS = torch.randint(0, 32, (12, 10), generator=torch.Generator().manual_seed(0))
ROWS = [{"input_ids": row, "labels": row} for row in TOKENS]


def logits(model):
    with torch.no_grad():
        return model.eval()(TOKENS[:4]).logits


@pytest.mark.parametrize("method,p", [("bernoulli", 0.5), ("rac", 1.0), ("cola", 0.0)])
def test_compiled_adapter_matches_the_merged_model(tmp_path, method, p):
    """Phase 1 gate: nothing truncated, loaded by PeftModel on the original base, same logits."""
    model = tiny_llama()
    base = logits(model)
    chain = Chain(model, config(method, p=p), base_model="tiny")
    opt = torch.optim.AdamW(chain.parameters(), lr=0.05)
    for _ in range(10):
        model(input_ids=TOKENS, labels=TOKENS).loss.backward()
        opt.step()
        opt.zero_grad()
        chain.step(opt)
    merged = logits(chain.finish())
    chain.save(tmp_path / "chain")
    certificate = compile_chain(tmp_path / "chain", tmp_path / "adapter", "vllm@0.36.0", tol=0)
    assert certificate.rank == 8 and certificate.worst_relative_frobenius_error == 0  # 4 blocks of rank 2

    served = peft.PeftModel.from_pretrained(tiny_llama(), tmp_path / "adapter")
    assert (merged - base).abs().max() > 1e-2  # training moved the outputs 1000 times more than the tolerance below
    torch.testing.assert_close(logits(served), merged, rtol=0, atol=1e-5)

    cut = compile_chain(tmp_path / "chain", tmp_path / "cut", "vllm@0.36.0", rank=1)
    assert cut.worst_relative_frobenius_error > 0.01
    loaded = peft.PeftModel.from_pretrained(tiny_llama(), tmp_path / "cut")
    assert (logits(loaded) - merged).abs().max() > 1e-3


def trainer(model, chain, output, steps):
    args = transformers.TrainingArguments(
        output_dir=str(output), max_steps=steps, save_steps=4, per_device_train_batch_size=4, learning_rate=0.02,
        report_to=[], use_cpu=True, seed=0, disable_tqdm=True, logging_steps=1000,
    )  # fmt: skip
    return transformers.Trainer(model=model, args=args, train_dataset=ROWS, callbacks=[ChainCallback(chain)])


def test_trainer_saves_and_resumes_exactly(tmp_path):
    model = tiny_llama()
    trainer(model, Chain(model, config()), tmp_path / "full", 10).train()
    assert type(model.model.layers[0].self_attn.q_proj) is torch.nn.Linear

    checkpoint = tmp_path / "full" / "checkpoint-4"  # one step into the second block
    spec = json.loads((checkpoint / "chain" / "chain.json").read_text())
    assert [b["finished"] for b in spec["blocks"]] == [True, False]

    resumed = tiny_llama()
    chain = Chain.load(resumed, checkpoint / "chain")
    trainer(resumed, chain, tmp_path / "resumed", 10).train(resume_from_checkpoint=str(checkpoint))
    for a, b in zip(model.state_dict().values(), resumed.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    a, b = (analyze(str(tmp_path / run / "chain")).overall for run in ("full", "resumed"))
    assert a.singular_values == b.singular_values and a.frobenius_norm > 0


def test_trainer_and_chain_must_be_at_the_same_step(tmp_path):
    model = tiny_llama()
    trainer(model, Chain(model, config()), tmp_path / "a", 4).train()
    fresh = tiny_llama()
    with pytest.raises(ValueError, match=r"build the chain with Chain\.load"):
        trainer(fresh, Chain(fresh, config()), tmp_path / "b", 8).train(
            resume_from_checkpoint=str(tmp_path / "a" / "checkpoint-4")
        )


def test_the_guides_trainer_example_runs(tmp_path, monkeypatch):
    guide = (Path(__file__).parents[1] / "docs/guide.md").read_text("utf-8")
    code = next(c for c in re.findall(r"```python\n(.*?)```", guide, re.S) if "ChainCallback" in c)
    assert "max_steps=500" in code
    monkeypatch.chdir(tmp_path)
    exec(code.replace("max_steps=500", "max_steps=2"), {"model": tiny_llama(), "train_dataset": ROWS})
    assert analyze("run/chain").overall.frobenius_norm > 0
