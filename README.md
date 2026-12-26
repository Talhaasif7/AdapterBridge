# AdapterBridge

[![CI](https://github.com/Talhaasif7/adapterbridge/actions/workflows/ci.yml/badge.svg)](https://github.com/Talhaasif7/adapterbridge/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/adapterbridge.svg)](https://pypi.org/project/adapterbridge/)

**Check LoRA adapters before you serve them, and turn low-rank training chains (RAC-LoRA, Bernoulli-LoRA) into one adapter that inference
engines can load.**

A *LoRA adapter* is a small set of weights that changes how a large model behaves. Its *rank* says how rich that change can be. Two things often
go wrong between training and serving: the engine rejects the adapter, or the training method produces an update whose rank is too high for the
engine. AdapterBridge handles both.

```text
 you have an adapter ──────────────► check ──► problems? ──► fix ──┐
                                                                   ├──► serve it (vLLM, SGLang, ...)
 you train a chain ──► chain folder ──► compile ──► one adapter ───┘
 (small rank, many restarts)              └──► certificate.json: how much was lost
```

## What do you want to do?

| I want to… | Use | What happens |
|---|---|---|
| know whether my adapter will load in vLLM, SGLang, TensorRT-LLM or Ollama | [`check`](https://github.com/Talhaasif7/adapterbridge#check-an-adapter) | It reads the files and lists every problem, with a link to the line of engine source behind it. Nothing is changed and no GPU is needed |
| repair an adapter whose tensor names are broken | [`fix`](https://github.com/Talhaasif7/adapterbridge#check-an-adapter) | It writes a repaired copy to a new folder. Your original stays as it is |
| see which layers changed most, and what rank an adapter really uses | `analyze` | It prints norms and ranks for every layer |
| train with a very small rank but still learn a complex change | [`adapterbridge.chain`](https://github.com/Talhaasif7/adapterbridge#train-compile-serve) | Training writes a chain: one small update per block |
| serve that chain | [`compile`](https://github.com/Talhaasif7/adapterbridge#train-compile-serve) | It writes one normal PEFT adapter, and a certificate of the exact weight error |
| estimate how much memory an adapter takes | `verify` | It adds up the sizes in the file headers |
| test a server that is already running | `doctor` | It asks the server whether it lists the adapter, and sends one prompt |

New to this? The [user guide](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/guide.md) explains every step, setting and error message in plain words.

## Install

```bash
pip install adapterbridge            # check, fix, analyze, compile: no PyTorch needed
pip install "adapterbridge[train]"   # adds chain training (installs PyTorch)
```

Python 3.10 or newer.

## Check an adapter

Point `check` at the folder that holds `adapter_config.json` and `adapter_model.safetensors`:

```console
$ adapterbridge check --path my-adapter --target vllm --canary
No errors found by the vllm@0.36.0 rules. This does not start the engine.
Canary passed: No layer's update is zero (layers: 4, smallest ||ΔW||_F = 2.383e-02).
```

`--canary` also confirms that no layer's update is zero, which is what a failed or empty training run looks like. When something is wrong,
you see what, and why:

```console
$ adapterbridge check --path my-adapter --target ollama
                                    my-adapter -> ollama@0.40.26
┌──────────┬─────────────────────────┬─────────────────────────────────────────────────────────────┐
│ Severity │ Code                    │ Message                                                     │
├──────────┼─────────────────────────┼─────────────────────────────────────────────────────────────┤
│ ERROR    │ OLLAMA_ADAPTERS_REMOVED │ Ollama 0.40.26 rejects every LoRA adapter ('LoRA adapters   │
│          │                         │ are no longer supported'). Merge the adapter into the base  │
│          │                         │ weights instead.                                            │
│          │                         │ https://github.com/ollama/ollama/blob/v0.40.26/server/creat │
│          │                         │ e.go#L107-L108                                              │
└──────────┴─────────────────────────┴─────────────────────────────────────────────────────────────┘
1 error(s) for ollama@0.40.26.
```

The command exits with 0 if there are no errors, 1 if there are, and 2 if it could not run, so it can stop a pipeline. If `check` reports
`PEFT_KEY_PREFIX`, repair the names:

```console
$ adapterbridge fix --src old-adapter --dst fixed-adapter --target vllm
Restored the names of 8 tensors.
Wrote fixed-adapter.
```

## Train, compile, serve

This complete example runs on a laptop CPU in seconds. The "model" is a single layer that has to learn a change of rank 6, and we only allow
rank 2 in training. Save it as `train_chain.py`:

```python
import torch
from torch import nn

from adapterbridge.chain import Chain, ChainConfig

torch.manual_seed(0)

# A stand-in for your model: one layer, and a change of rank 6 that it has to learn.
model = nn.Sequential()
model.add_module("layer", nn.Linear(16, 16, bias=False))
goal = model.layer.weight.detach() + torch.randn(16, 6) @ torch.randn(6, 16) / 16

# Train with rank 2 only. Every 10 steps: merge the update, draw a new random factor, start again.
config = ChainConfig(method="bernoulli", p=0.5, r=2, alpha=2, block_steps=10, target_modules=["layer"])
chain = Chain(model, config, base_model="my-base-model")
optimizer = torch.optim.SGD(chain.parameters(), lr=4.0)

for step in range(1, 601):
    x = torch.randn(64, 16)
    loss = (model(x) - x @ goal.T).pow(2).mean()
    if step in (1, 200, 400, 600):
        print(f"step {step}: loss {loss.item():.4f}")
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    chain.step(optimizer)  # call this after every optimizer step

chain.finish()  # merge the last block; `model` is a normal model again
chain.save("chain")  # the folder that `adapterbridge compile` reads
```

```console
$ python train_chain.py
step 1: loss 0.4887
step 200: loss 0.0262
step 400: loss 0.0025
step 600: loss 0.0001
```

**What just happened?** Plain LoRA with rank 2 gets stuck here, because its whole update can never exceed rank 2. The chain starts a new rank-2
update every 10 steps and adds up all 60 of them, so the loss keeps falling. The price is that the total no longer fits in a rank-2 adapter.

**Compile** the chain into one adapter. `--tol 0.05` allows at most 5% weight error in any layer:

```console
$ adapterbridge compile --chain chain --dst adapter --target vllm --tol 0.05
Compiled 60 block(s) into one rank-8 adapter: adapter
Largest relative weight error of any layer: 0.00283
Serve vllm@0.36.0 with --max-lora-rank 8 or higher.
certificate.json certifies weight error, not task accuracy.
```

It needed rank 6 and chose 8, because that is the next size vLLM's server can be set to. The folder `adapter` is a standard PEFT adapter.
**Check** it, and it is ready:

```console
$ adapterbridge check --path adapter --target vllm --canary
No errors found by the vllm@0.36.0 rules. This does not start the engine.
Canary passed: No layer's update is zero (layers: 1, smallest ||ΔW||_F = 2.871e+00).
```

### With a real model

The same steps with a language model. `batches` is your own data:

```python
import torch
from transformers import AutoModelForCausalLM
from adapterbridge.chain import Chain, ChainConfig

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32)
config = ChainConfig(method="bernoulli", p=0.5, r=8, alpha=8, block_steps=50, target_modules=["q_proj", "v_proj"])
chain = Chain(model, config)
optimizer = torch.optim.AdamW(chain.parameters(), lr=1e-3)
for batch in batches:  # dicts with input_ids, attention_mask and labels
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
vllm serve Qwen/Qwen2.5-0.5B --enable-lora --max-lora-rank 64 --lora-modules mine=adapter   # use the rank that compile printed
```

If you use the Hugging Face `Trainer`, add one callback instead of the loop: see the [guide](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/guide.md#hugging-face-trainer).

## Should you use a chain?

| Your situation | What we suggest |
|---|---|
| You can train at the rank you want to serve | Train plain LoRA at that rank. It was better in our test below |
| Only a very small rank fits in memory during training | Train a chain and compile it. It was much better than plain LoRA at that small rank |
| You study RAC-LoRA or Bernoulli-LoRA | Use the chain. [docs/theory.md](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/theory.md) derives the convergence bound, and the tests check it |
| You already have a normal LoRA adapter | You need no chain. Use `check` and `analyze` |

<!-- Results: written by experiments/make_tables.py. -->

## Results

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

## Documentation

| Page | For |
|---|---|
| [User guide](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/guide.md) | every step, setting and error message in plain words |
| [Command line](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/cli_reference.md) · [Python](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/sdk_reference.md) | complete reference |
| [Pipelines](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/cicd_integration.md) | GitHub Actions, pre-commit, Kubernetes |
| [Engine rules](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/target_engines.md) | what is checked for which version, with sources |
| [Theory](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/theory.md) · [Experiments](https://github.com/Talhaasif7/adapterbridge/blob/main/experiments/README.md) · [Related work](https://github.com/Talhaasif7/adapterbridge/blob/main/docs/related_work.md) | for researchers |
| [Changelog](https://github.com/Talhaasif7/adapterbridge/blob/main/CHANGELOG.md) | what changed. **Read it if you used `fix` in version 0.2.0** |

## Citation

Please cite the method you use: RAC-LoRA ([Malinovsky et al., 2024](https://arxiv.org/abs/2410.08305)), Bernoulli-LoRA
([Sokolov et al., 2025](https://arxiv.org/abs/2508.03820)), COLA ([Xia et al., 2024](https://arxiv.org/abs/2401.04151)), LoRA
([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). For this software, see [CITATION.cff](https://github.com/Talhaasif7/adapterbridge/blob/main/CITATION.cff).

Apache 2.0 license.
