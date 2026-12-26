# AdapterBridge

[![CI](https://github.com/Talhaasif7/adapterbridge/actions/workflows/ci.yml/badge.svg)](https://github.com/Talhaasif7/adapterbridge/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/adapterbridge.svg)](https://pypi.org/project/adapterbridge/)

**Train low-rank chains (RAC-LoRA, Bernoulli-LoRA) and compile them into one LoRA adapter that inference engines can serve.**

LoRA's update has rank at most `r`, so it can stall above the optimum. RAC-LoRA and Bernoulli-LoRA avoid this, with
convergence proofs, by merging a fresh rank-`r` update after every block, so after `T` blocks the total update can have rank `r·T`. Inference engines limit the rank of an
adapter, so AdapterBridge compiles the chain into one standard PEFT adapter and reports exactly how much of the update was lost.

```bash
pip install adapterbridge            # check, analyze, compile: no PyTorch needed
pip install adapterbridge[train]     # adds chain training
```

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM
from adapterbridge.chain import Chain, ChainConfig

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32)
config = ChainConfig(method="bernoulli", p=0.5, r=8, alpha=8, block_steps=50, target_modules=["q_proj", "v_proj"])
chain = Chain(model, config)
optimizer = torch.optim.AdamW(chain.parameters(), lr=1e-3)
for batch in batches:  # your data: dicts with input_ids, attention_mask and labels
    model(**batch).loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    chain.step(optimizer)  # every 50 steps: merge, draw a new random factor, restart
chain.finish()
chain.save("chain")
```

```bash
adapterbridge compile --chain chain --dst adapter --target vllm@0.36.0 --tol 0.05
adapterbridge check --path adapter --target vllm@0.36.0 --canary
vllm serve Qwen/Qwen2.5-0.5B --enable-lora --max-lora-rank 64 --lora-modules mine=adapter
```

`compile` picks the smallest rank the engine supports that keeps every layer's relative weight error below `--tol`, prints the
`--max-lora-rank` to use, and writes `certificate.json`. If no supported rank is enough, it says so and suggests merging instead.

<!-- Results: written by experiments/make_tables.py. -->

MNIST, the papers' setting: a small network trained on digits 0-4, then fine-tuned on 5-9 with rank 1. Accuracy in percent, 5 seeds. LoRA, COLA and RAC-LoRA start from a random B and a zero A, the better of their two variants.

| Method | ours, mean ± std | RAC-LoRA paper | Bernoulli-LoRA paper |
| --- | --- | --- | --- |
| Full fine-tuning | 98.3 ± 0.2 | 98.0 | 99.50 |
| LoRA | 90.1 ± 0.4 | 87.0 | 89.82 |
| COLA | 96.5 ± 0.1 | 96.2 | 96.55 |
| RAC-LoRA | 96.5 ± 0.2 | 96.1 | 96.49 |
| Bernoulli-LoRA, p = 0.5 | 95.5 ± 0.3 | – | – |
| Bernoulli-LoRA, p = 0.99 | 96.5 ± 0.1 | – | 96.46 |
| Qwen2.5-0.5B on RTE and MRPC, seven methods | **not yet run**, needs a GPU | – | – |

![Accuracy and weight error against the rank of the compiled adapter](https://raw.githubusercontent.com/Talhaasif7/adapterbridge/main/experiments/results/serving_rank.png)

Compiling a rank-1 RAC-LoRA chain of 50 blocks to rank 16 moves its accuracy from 96.5 to 96.3. **But plain LoRA trained at the serving rank beats every compiled chain at all 7 ranks we tried** (3 seeds; at rank 16: 98.0 against 97.2). On this task a chain only pays off if training itself must stay at a small rank: LoRA trained at rank 1 reaches 89.8, the compiled chain 96.3. All variants, commands and raw data: [experiments/README.md](https://github.com/Talhaasif7/adapterbridge/blob/main/experiments/README.md).

<!-- End of the results. -->

## Limitations

- **The certificate is about weights, not accuracy.** Measure accuracy on your task after compiling.
- **The convergence bound covers gradient descent with orthonormal sketches.** Real training uses AdamW, which it does not cover. See
  [docs/theory.md](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/theory.md).
- **No engine was started in our tests.** Engine rules were read from engine source at fixed versions
  ([docs/target_engines.md](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/target_engines.md)). Compiled adapters are loaded and compared in real PEFT.
- Training supports float32 `nn.Linear` layers on one device. Quantized base models are refused, so QLoRA is not supported yet.

This is an independent implementation. It is not affiliated with or endorsed by KAUST or the authors of the papers.

## What is in the box

| Command | What it does |
|---|---|
| `adapterbridge compile` | turns a chain into one PEFT adapter, with a certificate |
| `adapterbridge analyze` | norms, stable rank, effective rank and energy per rank for an adapter or chain |
| `adapterbridge check` | checks an adapter against source-cited rules for vLLM, SGLang, TensorRT-LLM and Ollama |
| `adapterbridge fix` | restores PEFT tensor names, for example in adapters damaged by version 0.2.0 |
| `adapterbridge verify`, `doctor` | size estimate from file headers; ask a running server whether it serves the adapter |

`ChainConfig(method=...)` covers `"lora"`, `"cola"` (train both factors, restart), `"rac"` (RAC-LoRA) and `"bernoulli"` (Bernoulli-LoRA).
There is also a callback for the Hugging Face Trainer.

Documentation: [Python](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/sdk_reference.md) · [command line](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/cli_reference.md) · [theory](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/theory.md) ·
[engine rules](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/target_engines.md) · [pipelines](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/cicd_integration.md) · [related work](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/related_work.md) ·
[experiments](https://github.com/Talhaasif7/adapterbridge/blob/main/experiments/README.md) · [changelog](https://github.com/Talhaasif7/adapterbridge/blob/main/CHANGELOG.md)

## Citation

Please cite the method you use: RAC-LoRA ([Malinovsky et al., 2024](https://arxiv.org/abs/2410.08305)), Bernoulli-LoRA
([Sokolov et al., 2025](https://arxiv.org/abs/2508.03820)), COLA ([Xia et al., 2024](https://arxiv.org/abs/2401.04151)), LoRA
([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). For this software, see [CITATION.cff](https://github.com/Talhaasif7/adapterbridge/blob/main/CITATION.cff).

Apache 2.0 license.
