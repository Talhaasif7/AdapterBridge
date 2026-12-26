"""Regenerate the committed adapters with real PEFT on a tiny random model.

    python tests/make_fixtures.py

Needs torch, transformers and peft. The core tests only read the output, so they need none of them.
Each folder holds what `save_pretrained` wrote, plus `expected_delta.safetensors`: the dense update
of every layer as PEFT itself computes it (`get_delta_weight`).
"""

import shutil
from pathlib import Path

import peft
import torch
import transformers
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {
    # Also the example adapter used by the README, the CI wheel job and the GitHub Action.
    ROOT / "examples/sample_adapter": dict(target_modules=["q_proj", "v_proj"], r=4, lora_alpha=8),
    ROOT / "tests/fixtures/rslora_patterns_bf16": dict(
        target_modules=["q_proj", "down_proj"],
        r=4,
        lora_alpha=8,
        use_rslora=True,
        rank_pattern={"layers.1.self_attn.q_proj": 2},
        alpha_pattern={"down_proj": 3},
    ),
    ROOT / "tests/fixtures/embeddings": dict(target_modules=["embed_tokens", "lm_head", "q_proj"], r=3, lora_alpha=3),
}


def tiny_llama() -> torch.nn.Module:
    config = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False,
    )  # fmt: skip
    return transformers.LlamaForCausalLM(config)


def main() -> None:
    for path, settings in FIXTURES.items():
        torch.manual_seed(0)
        model = peft.get_peft_model(
            tiny_llama(), peft.LoraConfig(task_type="CAUSAL_LM", **settings), autocast_adapter_dtype=False
        )
        model.peft_config["default"].base_model_name_or_path = "adapterbridge/tiny-random-llama"
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_" in name:
                    parameter.normal_(std=0.02)
        if path.name.endswith("bf16"):
            model = model.to(torch.bfloat16)
        shutil.rmtree(path, ignore_errors=True)
        model.save_pretrained(path, save_embedding_layers=False)
        (path / "README.md").unlink(missing_ok=True)  # PEFT's empty model card template
        delta = {
            name.removeprefix("base_model.model."): module.to(torch.float64).get_delta_weight("default").contiguous()
            for name, module in model.named_modules()
            if isinstance(module, peft.tuners.lora.LoraLayer)
        }
        save_file(delta, path / "expected_delta.safetensors")
        print(path.relative_to(ROOT), len(delta), "layers, peft", peft.__version__)


if __name__ == "__main__":
    main()
