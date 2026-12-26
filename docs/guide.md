# User guide

This guide explains what AdapterBridge does, what happens at every step, and what to do when something goes wrong. The outputs shown are real:
the test suite runs these commands and compares.

- [Words you will meet](#words-you-will-meet)
- [1. Check an adapter](#1-check-an-adapter)
- [2. Fix an adapter](#2-fix-an-adapter)
- [3. Look inside an adapter](#3-look-inside-an-adapter)
- [4. Train a chain](#4-train-a-chain)
- [5. Compile a chain](#5-compile-a-chain)
- [6. Serve it](#6-serve-it)
- [Error messages and what to do](#error-messages-and-what-to-do)
- [Questions](#questions)

## Words you will meet

| Word | Meaning |
|---|---|
| Base model | The large model you start from, for example `Qwen/Qwen2.5-0.5B` |
| LoRA adapter | A small folder of weights that changes the base model for your task: `adapter_config.json` and `adapter_model.safetensors` |
| Rank (`r`) | How rich the adapter's change can be. A higher rank can express more, and needs more memory |
| Factors `A` and `B` | The two thin matrices an adapter stores for each layer. The change to the layer's weights is `(alpha/r)·B·A` |
| Engine | The server that runs the model: vLLM, SGLang, TensorRT-LLM or Ollama |
| Block | A stretch of training steps with one pair of factors. At its end, the change is added to the weights and new factors start |
| Chain | All the blocks of one training run. Their sum can have a much higher rank than any single block |
| Compile | Squeeze a chain into one normal adapter, dropping the parts that matter least to the weights |
| Weight error | How far the compiled change is from the chain's change. 0.05 means 5% |

## 1. Check an adapter

```console
$ adapterbridge check --path my-adapter --target vllm --canary
No errors found by the vllm@0.36.0 rules. This does not start the engine.
Canary passed: No layer's update is zero (layers: 4, smallest ||ΔW||_F = 2.383e-02).
```

**What happens:** the command reads the two adapter files and compares them with rules taken from the engine's source code. It changes nothing,
needs no GPU and does not start the engine. So "no errors" means that no known problem was found, not that the engine was tried.

* `--target vllm` uses the newest vLLM version we have rules for. Name your version if you can: `--target vllm@0.6.4`. If there are no rules for it,
  the command says so instead of guessing. See the [list of versions](target_engines.md).
* `--canary` computes the size of every layer's change. If a layer's change is exactly zero, NaN or infinite, the check fails.

An **ERROR** means the engine rejects the adapter or silently computes something wrong with it. A **WARNING** is something to know, but may be fine.
These are the ones you are most likely to see:

| Code | What it means | What to do |
|---|---|---|
| `INVALID_ADAPTER` | A file is missing or damaged, or the folder does not exist | Check the path. It must be the folder with the two files, not a file |
| `PEFT_KEY_PREFIX`, `VLLM_KEY_PREFIX` | The tensor names lost their standard beginning, for example through `fix` in version 0.2.0 | Run [`fix`](#2-fix-an-adapter) |
| `RANK_LIMIT` | The adapter's rank is above what the server allows by default, or allows at all | Start the server with the flag in the message, or use a lower rank |
| `..._DORA_...` | The adapter uses DoRA, which this engine does not support | Train without DoRA, or merge the adapter into the base model |
| `..._RSLORA_IGNORED` | The engine ignores rsLoRA's scaling, so the adapter would have the wrong strength | Do what the message says: turn `use_rslora` off in `adapter_config.json` and adjust `lora_alpha` |
| `OLLAMA_ADAPTERS_REMOVED` | This Ollama version loads no adapters at all | Merge the adapter into the base model, with `merge_and_unload()` in PEFT |

**Exit codes**, for scripts and pipelines: 0 means no errors, 1 means errors were found, 2 means the command could not run.
See [pipelines](cicd_integration.md) for GitHub Actions, pre-commit and Kubernetes.

## 2. Fix an adapter

An adapter with broken names looks like this:

```console
$ adapterbridge check --path old-adapter --target vllm
                                     old-adapter -> vllm@0.36.0
┌──────────┬─────────────────┬─────────────────────────────────────────────────────────────────────┐
│ Severity │ Code            │ Message                                                             │
├──────────┼─────────────────┼─────────────────────────────────────────────────────────────────────┤
│ WARNING  │ PEFT_KEY_PREFIX │ Some tensor names do not start with 'base_model.model.', so PEFT    │
│          │                 │ cannot load this adapter. v0.2.0 of adapterbridge fix caused this;  │
│          │                 │ the current one restores the names. Found:                          │
│          │                 │ model.layers.0.self_attn.q_proj.lora_A.weight,                      │
│          │                 │ model.layers.0.self_attn.q_proj.lora_B.weight,                      │
│          │                 │ model.layers.0.self_attn.v_proj.lora_A.weight and 5 more.           │
└──────────┴─────────────────┴─────────────────────────────────────────────────────────────────────┘
No errors found by the vllm@0.36.0 rules. This does not start the engine.
```

```console
$ adapterbridge fix --src old-adapter --dst fixed-adapter --target vllm
Restored the names of 8 tensors.
Wrote fixed-adapter.
```

**What happens:** a repaired copy is written to `--dst`. The folder in `--src` is never changed. An existing `--dst` is only replaced if you add `--overwrite`.

`fix` does three things and no more: it restores missing `base_model.model.` prefixes, fills in a missing base model name (give it with `--base-model`),
and writes a `Modelfile` when the target is an Ollama version. It cannot make an engine accept a feature it does not support. If the right repair is
unclear, it stops rather than guess.

## 3. Look inside an adapter

```console
$ adapterbridge analyze --path my-adapter
                                             my-adapter
┌───────────────────────┬───────┬───────────┬──────────┬─────────────┬───────────┬────────┬────────┐
│ Layer                 │ Shape │ Fro. norm │ Spectral │ Stable rank │ Eff. rank │ k=1    │ k=2    │
├───────────────────────┼───────┼───────────┼──────────┼─────────────┼───────────┼────────┼────────┤
│ model.layers.0.self_a │ 16x16 │ 0.02383   │ 0.01675  │ 2.02        │ 3.82      │ 0.4942 │ 0.7346 │
│ ttn.q_proj            │       │           │          │             │           │        │        │
│ model.layers.0.self_a │ 16x16 │ 0.02895   │ 0.01942  │ 2.22        │ 3.65      │ 0.4498 │ 0.7877 │
│ ttn.v_proj            │       │           │          │             │           │        │        │
│ model.layers.1.self_a │ 16x16 │ 0.02763   │ 0.01755  │ 2.48        │ 3.84      │ 0.4036 │ 0.7561 │
│ ttn.q_proj            │       │           │          │             │           │        │        │
│ model.layers.1.self_a │ 16x16 │ 0.02671   │ 0.01783  │ 2.24        │ 3.76      │ 0.4458 │ 0.7115 │
│ ttn.v_proj            │       │           │          │             │           │        │        │
├───────────────────────┼───────┼───────────┼──────────┼─────────────┼───────────┼────────┼────────┤
│ overall               │       │ 0.05369   │ 0.01942  │ 7.65        │ 15.03     │ 0.4453 │ 0.7500 │
└───────────────────────┴───────┴───────────┴──────────┴─────────────┴───────────┴────────┴────────┘
                     k=...: share of the squared Frobenius norm kept at rank k
```

**What happens:** nothing is written. The command prints one row per layer. It works for chains too.

| Column | How to read it |
|---|---|
| Fro. norm | The overall size of the change in this layer. A layer near zero hardly learned anything |
| Spectral | The size of the change in its strongest direction |
| Stable rank, Eff. rank | Two ways to say how many directions really matter. Far below `r`: a smaller rank might have been enough |
| k=1, k=2, … | The share of the change (squared norm) that a rank-k adapter would keep. 0.75 under k=2 means 75% |

Add `--format json` to get all singular values.

## 4. Train a chain

First decide whether you need one. **If you can train at the rank you want to serve, train plain LoRA:** in our MNIST experiment it beat every
compiled chain. A chain helps when training must stay at a small rank. The numbers are in [experiments](../experiments/README.md).

Install the training part with `pip install "adapterbridge[train]"`. The [README](../README.md#train-compile-serve) has a complete small example.
With its rank-2 chain, the loss falls to almost zero:

```console
$ python train_chain.py
step 1: loss 0.4887
step 200: loss 0.0262
step 400: loss 0.0025
step 600: loss 0.0001
```

If you replace its `config` line with plain LoRA of the same rank,

```python
config = ChainConfig(method="lora", r=2, alpha=2, target_modules=["layer"])
```

the loss gets stuck, because one rank-2 update cannot express a rank-6 change:

```console
$ python train_lora.py
step 1: loss 0.4887
step 200: loss 0.1684
step 400: loss 0.1517
step 600: loss 0.1512
```

### What happens in training

1. `Chain(model, config)` finds the layers named in `target_modules`, adds the two factors to each, and freezes everything else.
2. A block starts. One factor gets random values, the other is zero, so the model's output does not change.
3. Your optimizer trains the block. With `"rac"` and `"bernoulli"`, only the factor that started at zero is trained.
4. After `block_steps` steps, `chain.step` adds the update to the weights, draws new random values and starts the next block.
5. `chain.finish()` adds the last block and gives back a normal model with the trained weights.
6. `chain.save("chain")` writes `chain.json` and one small file per block. That folder is all that `compile` needs.

Your own training loop must follow three rules: give the optimizer `chain.parameters()`, call `chain.step(optimizer)` after **every**
`optimizer.step()`, and call `chain.finish()` at the end.

### Settings, and what happens if you change them

| Setting | What it does | If you change it |
|---|---|---|
| `method` | `"lora"`: one block, both factors trained. `"cola"`: restarts, both trained. `"rac"`: restarts, the random factor stays frozen, always the same side. `"bernoulli"`: as `"rac"`, but each block draws the side | `"rac"` and `"bernoulli"` train fewer weights and have a convergence proof for gradient descent |
| `target_modules` | Which layers to train, by name or ending, such as `["q_proj", "v_proj"]` | More layers: more can change, more memory |
| `r` | Rank of each block | Higher: each block learns more, and needs more memory |
| `alpha` | The update is multiplied by `alpha/r` | Start with `alpha = r`. With plain gradient descent, doubling it acts like a four times larger learning rate |
| `block_steps` | Optimizer steps per block | Smaller: more restarts and a higher total rank. Larger: closer to plain LoRA. On MNIST, 50 blocks were better than 5 in the same number of epochs |
| `p` | Chance that a block draws `B` at random and trains `A` | For `"rac"` it must be 0 or 1. In theory, 1 is faster for layers with fewer outputs than inputs, and 0 for the opposite |
| `sketch` | How the random factor is drawn: `"orthonormal"` or `"gaussian"` | The proof covers orthonormal. Tune the learning rate again after a change |
| `reset_optimizer` | Forget the optimizer's memory of the old factors at each restart | `True` was slightly better in our MNIST runs |
| `seed` | Fixes all random factors | The same seed gives the same chain |

### Hugging Face Trainer

Add one callback. You also need `pip install transformers accelerate`.

```python
from transformers import Trainer, TrainingArguments
from adapterbridge.chain import Chain, ChainConfig
from adapterbridge.integrations.hf_trainer import ChainCallback

config = ChainConfig(method="bernoulli", p=0.5, r=8, alpha=8, block_steps=50, target_modules=["q_proj", "v_proj"])
chain = Chain(model, config)  # before the Trainer is created
trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="run", max_steps=500, learning_rate=1e-3),
    train_dataset=train_dataset,
    callbacks=[ChainCallback(chain)],
)
trainer.train()  # the chain is saved in run/chain, and with every checkpoint
```

### Stop and continue

`chain.save("chain")` works at any time, also in the middle of a block. To continue, load the **original** base model again:

```python
chain = Chain.load(model, "chain")
```

This replays the saved blocks. In your own loop, save and restore the optimizer's state yourself. With the Trainer, load the chain from the checkpoint
and call `trainer.train(resume_from_checkpoint="run/checkpoint-500")`.

## 5. Compile a chain

```console
$ adapterbridge compile --chain chain --dst adapter --target vllm --tol 0.05
Compiled 60 block(s) into one rank-8 adapter: adapter
Largest relative weight error of any layer: 0.00283
Serve vllm@0.36.0 with --max-lora-rank 8 or higher.
certificate.json certifies weight error, not task accuracy.
```

**What happens:** the command adds up all blocks, finds the smallest rank that is accurate enough and that the engine can serve, and writes a normal
PEFT adapter to `--dst`. The chain stays as it is.

* `--tol 0.05` is the largest weight error you accept in any layer. The default is 0.01. **Smaller** means closer to the chain and a **higher** rank.
* `--rank 4` sets the rank yourself. The command then tells you the error you get. Use one or the other.

SGLang accepts every rank, so there the effect is easy to see. With a loose tolerance, a smaller adapter is enough:

```console
$ adapterbridge compile --chain chain --dst strict --target sglang --tol 0.05
Compiled 60 block(s) into one rank-6 adapter: strict
Largest relative weight error of any layer: 0.00944
Serve sglang@1.0.1 with --max-lora-rank 6 or higher.
certificate.json certifies weight error, not task accuracy.
```

```console
$ adapterbridge compile --chain chain --dst loose --target sglang --tol 0.3
Compiled 60 block(s) into one rank-4 adapter: loose
Largest relative weight error of any layer: 0.217
Serve sglang@1.0.1 with --max-lora-rank 4 or higher.
certificate.json certifies weight error, not task accuracy.
```

vLLM's server is set to one of a few sizes (1, 8, 16, 32, …). It reserves that much room anyway, so `compile` uses all of it. If no rank works, nothing is
written, and you are told why:

```console
$ adapterbridge compile --chain chain --dst big --target vllm --rank 600
Not compiled: vllm@0.36.0 serves rank 512 at most; rank 600 was requested.
```

**How strict should you be?** Weight error is a cautious guide. In our MNIST experiment, a chain lost a fifth of its update and almost no accuracy. So try
a few values, **measure your own task's accuracy** for each, and keep the smallest adapter that is good enough.

### The certificate

`certificate.json` in the new folder records what was done, so that you or someone else can verify it later:

| Field | Meaning |
|---|---|
| `rank`, `target`, `server_flag` | What was chosen, for which engine, and how to start the server |
| `worst_relative_frobenius_error` | The largest weight error of any layer. This is what `--tol` limits |
| `layers` | The errors of every layer, computed in theory and measured again from the file as written |
| `chain_sha256`, `adapter_sha256` | Fingerprints of the input and output files |

It says nothing about accuracy on your task.

## 6. Serve it

Start the server with at least the rank that `compile` printed:

```bash
vllm serve Qwen/Qwen2.5-0.5B --enable-lora --max-lora-rank 8 --lora-modules mine=adapter
```

Then ask it whether the adapter is there, and send one prompt:

```bash
adapterbridge doctor --endpoint http://localhost:8000 --adapter-id mine
```

`doctor` shows that the server answers under that name. Whether the answers are good is for you to judge.

## Error messages and what to do

| Message contains | Why | What to do |
|---|---|---|
| `no verified rules for this version` | We have not read that engine version's source | Use the closest version in the list the message shows, and test the adapter in the engine |
| `already exists; pass --overwrite` | Your files are protected from being replaced | Choose another `--dst`, or add `--overwrite` |
| `does not name a base model` | The adapter's config has no base model | Add `--base-model NAME` |
| `Not compiled: A relative error of` | No rank the engine serves is accurate enough | Raise `--tol`, or serve the merged model that `chain.finish()` gives you |
| `no layer matches target_modules` | The names do not fit your model | Print `[name for name, _ in model.named_modules()]` and choose from it |
| `quantized base weights` | The model was loaded in 4-bit or 8-bit | Load it with `dtype=torch.float32` |
| `would round small merges away` | The model was loaded in half precision | Load it in float32. Autocast (`fp16=True` or `bf16=True`) is fine |
| `shares its weight with another layer` | For example, the input and output embeddings are one matrix | Leave that layer out of `target_modules` |
| `not the base weights this chain started from` | You passed the trained model to `Chain.load` | Load the original base model first |
| `load_best_model_at_end is not supported` | The Trainer would swap in weights that do not match the chain | Turn that option off |

## Questions

**Do I need a GPU?** Not for the commands. For training, it depends on your model. Training is tested on one device only.

**Do I need PyTorch?** Only for training. All commands work without it.

**Can I use a compiled adapter outside these engines?** Yes. It is a standard PEFT adapter, and our tests load it with `PeftModel.from_pretrained`.

**Can I use QLoRA (4-bit)?** Not yet. Each block is added to the base weights, and rounding them to 4 bits would lose part of every update.

**Was my engine tested?** The rules come from reading its source code at the listed version. No engine was started in our tests, so try the adapter once
before you rely on it.

**Something is wrong or unclear?** Open an [issue](https://github.com/Talhaasif7/adapterbridge/issues) with the command and its output.
