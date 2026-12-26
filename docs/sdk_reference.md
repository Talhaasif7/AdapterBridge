# Python reference

## Training a chain

`adapterbridge.chain` needs `pip install adapterbridge[train]`.

`ChainConfig` has these fields:

| Field | Meaning |
|---|---|
| `method` | `"lora"`, `"cola"`, `"rac"` or `"bernoulli"` |
| `target_modules` | layer names or suffixes, matched as PEFT does |
| `r`, `alpha` | rank and scaling; the update is `(alpha/r)·B·A` |
| `p` | probability that a block samples `B` and trains `A`; otherwise it samples `A` and trains `B`. Must be 0 or 1 except for `"bernoulli"`. Default 0, which is LoRA's usual start |
| `block_steps` | optimizer steps per block; `None` means a single block |
| `sketch`, `gaussian_std` | `"orthonormal"` (default) or `"gaussian"` with that standard deviation |
| `reset_optimizer` | clear the factors' optimizer state at each restart (default `True`) |
| `seed` | the sketches and the choice of side depend only on this |

`Chain(model, config)` replaces the target layers in place and freezes everything else. Then:

* `chain.parameters()`: pass these to the optimizer. Both factors are included, because the trained side can change.
* `chain.step(optimizer)`: call after every `optimizer.step()`.
* `chain.finish()`: merge the last block and restore plain `nn.Linear` layers.
* `chain.save(path)`: also works in the middle of a block.
* `Chain.load(model, path)`: continue. `model` must hold the original base weights. Restore the optimizer state yourself.

With the Hugging Face Trainer, add `ChainCallback(chain)` from `adapterbridge.integrations.hf_trainer`. It saves the chain with every
checkpoint and at the end. To resume, build the chain with `Chain.load(model, "checkpoint-N/chain")` and call
`trainer.train(resume_from_checkpoint="checkpoint-N")`.

Only `torch.nn.Linear` layers in float32 or float64 are supported. Use autocast to train in half precision. Quantized bases,
tied weights and other layer types raise an error. Multi-GPU training is untested.

## Analysing and compiling

```python
from adapterbridge.core.compiler import compile_chain
from adapterbridge.core.spectrum import analyze

certificate = compile_chain("chain", "adapter", "vllm@0.36.0", tol=0.05)
print(certificate.rank, certificate.worst_relative_frobenius_error)
print(analyze("adapter").overall.stable_rank)
```

`compile_chain` raises `CompileError` if the engine cannot serve a good enough adapter.

## Checking

```python
from adapterbridge import AdapterInspector

inspector = AdapterInspector("adapter", "vllm@0.36.0")
report = inspector.run_diagnostics()  # report.is_compatible, report.errors, report.to_sarif()
canary = inspector.run_canary_probe()  # canary.status is "passed", "failed" or "not_run"
```

`verify_axolotl_checkpoint` and `verify_unsloth_export` in `adapterbridge.integrations` wrap the same check for training scripts.

## Adding an engine

Subclass `BaseTargetProfile` and register it under the entry point group `adapterbridge.targets`.
[examples/02_custom_target_profile.py](../examples/02_custom_target_profile.py) is a complete example. The built-in engines cannot
be replaced this way.

## The chain format

A chain folder holds `chain.json` and one `block_NNNNN.safetensors` per block. A block stores the trained factors only. The sampled
factor is rebuilt from the seed and must match the SHA-256 recorded in training. The random numbers come from NumPy's
`RandomState`, whose stream is frozen, and are rounded to multiples of 2⁻²⁰, so that small differences between math libraries
do not change them. In the rare case that they still do, reading the chain fails with an error; compile it on the kind of
machine that trained it.
