# Engine rules

<!-- Written by scripts/write_rules_doc.py. Do not edit by hand. -->

Each rule file describes one engine version. Every rule links to the line of engine source it was read from, at that
version's tag. `verified` means the behaviour was read in that source. It does not mean that the engine was run.
Unverified rules are only ever warnings.

A version without a rule file is refused: behaviour changes between versions, and guessing is what this tool should prevent.
To add a version, copy a file in `src/adapterbridge/rules/`, check every rule against the new tag, and run this script.


## ollama@0.33.3

Rank: no limit found.

| Code | Level | What happens | Source |
|---|---|---|---|
| `OLLAMA_BASE_ARCHITECTURE` | warning | Ollama only converts adapters whose base model is a llama or gemma2 architecture. The adapter does not record this, so check it yourself. | [source](https://github.com/ollama/ollama/blob/v0.33.3/convert/convert.go#L257-L265) |
| `OLLAMA_ALPHA_NOT_INTEGER` | error | Ollama decodes lora_alpha as an unsigned integer and fails on anything else. | [source](https://github.com/ollama/ollama/blob/v0.33.3/convert/convert.go#L35) |
| `OLLAMA_RSLORA_IGNORED` | error | Ollama's llama.cpp (b10760) scales by alpha/rank and the converter drops use_rslora, so the adapter is mis-scaled. | [source](https://github.com/ggml-org/llama.cpp/blob/b10760/src/llama-adapter.h#L53-L57) |
| `OLLAMA_ALPHA_PATTERN_IGNORED` | error | Ollama stores one global alpha, so layers covered by alpha_pattern are mis-scaled. | [source](https://github.com/ollama/ollama/blob/v0.33.3/convert/convert.go#L162-L176) |
| `OLLAMA_DORA` | warning (unverified) | The converter has no mapping for DoRA magnitude vectors. What happens to them was not traced. | [source](https://github.com/ollama/ollama/blob/v0.33.3/convert/convert_llama_adapter.go#L55-L73) |

## ollama@0.40.26

Does not load LoRA adapters.

| Code | Level | What happens | Source |
|---|---|---|---|
| `OLLAMA_ADAPTERS_REMOVED` | error | Ollama 0.40.26 rejects every LoRA adapter ('LoRA adapters are no longer supported'). Merge the adapter into the base weights instead. | [source](https://github.com/ollama/ollama/blob/v0.40.26/server/create.go#L107-L108) |

## sglang@1.0.1

[Rank](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora_manager.py#L945-L951): set by `--max-lora-rank`, taken from the adapters by default. No upper limit found.

| Code | Level | What happens | Source |
|---|---|---|---|
| `SGLANG_RSLORA_IGNORED` | error | SGLang ignores use_rslora and scales by lora_alpha/r, so the adapter loads but is mis-scaled. Setting use_rslora=false and lora_alpha=lora_alpha*sqrt(r) gives the same weights. | [source](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora.py#L75) |
| `SGLANG_PATTERN_UNSUPPORTED` | error | SGLang uses the global r and lora_alpha for every layer. alpha_pattern is ignored, and a layer with a different rank fails the buffer shape assertion in mem_pool.py#L901-L903. | [source](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora.py#L75) |
| `SGLANG_DORA_UNSUPPORTED` | error | SGLang does not support DoRA adapters. | [source](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora_manager.py#L387-L390) |
| `SGLANG_ADDED_TOKENS` | warning | SGLang rejects adapters that add tokens. added_tokens.json is present; it is only accepted if every token id is already in the base vocabulary. | [source](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora_manager.py#L382-L385) |
| `SGLANG_TARGET_MODULES_REGEX` | error | SGLang needs target_modules to be a list, 'all' or 'all-linear'. A regular expression raises ValueError. | [source](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/lora/lora_config.py#L132-L136) |

## tensorrt@1.3.0

[Rank](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/_torch/peft/lora/config.py#L82-L87): set by `LoraConfig.max_lora_rank`, the default is 64. No upper limit found.

| Code | Level | What happens | Source |
|---|---|---|---|
| `TRT_EMBEDDING_LORA_DROPPED` | error | TensorRT-LLM silently skips LoRA factors on embed_tokens and lm_head. | [source](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/_torch/peft/lora/loaders.py#L109-L113) |
| `TRT_ALPHA_PATTERN_IGNORED` | error | TensorRT-LLM scales every layer with the global lora_alpha, so layers covered by alpha_pattern are mis-scaled. | [source](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/_torch/peft/lora/manager.py#L812-L815) |

## vllm@0.6.4

[Rank](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/config.py#L1683-L1688): `--max-lora-rank` can be [8, 16, 32, 64, 128, 256]; the default is 16. `compile` uses these values.

| Code | Level | What happens | Source |
|---|---|---|---|
| `VLLM_KEY_PREFIX` | error | vLLM 0.6.4 always drops the first two parts of a tensor name, so keys must start with 'base_model.model.'. 'adapterbridge fix' restores the prefix. | [source](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/lora/utils.py#L106-L109) |
| `VLLM_RSLORA_IGNORED` | error | vLLM 0.6.4 ignores use_rslora and scales by lora_alpha/r, so the adapter loads but is mis-scaled. Setting use_rslora=false and lora_alpha=lora_alpha*sqrt(r) gives the same weights. | [source](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/lora/lora.py#L32-L33) |
| `VLLM_PATTERN_IGNORED` | error | vLLM 0.6.4 reads only the global r and lora_alpha, so layers covered by rank_pattern or alpha_pattern are mis-scaled. | [source](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/lora/models.py#L277-L278) |
| `VLLM_DORA_UNSUPPORTED` | error | vLLM 0.6.4 raises ValueError on DoRA magnitude vectors. | [source](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/lora/utils.py#L117) |
| `VLLM_FULL_WEIGHTS_UNSUPPORTED` | error | vLLM 0.6.4 raises ValueError on tensors that are not LoRA factors (for example from modules_to_save). | [source](https://github.com/vllm-project/vllm/blob/v0.6.4/vllm/lora/utils.py#L106-L117) |

## vllm@0.36.0

[Rank](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/lora.py#L33): `--max-lora-rank` can be [1, 8, 16, 32, 64, 128, 256, 320, 512]; the default is 16. `compile` uses these values.

| Code | Level | What happens | Source |
|---|---|---|---|
| `VLLM_DORA_UNSUPPORTED` | error | vLLM does not support DoRA. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/peft_helper.py#L67-L68) |
| `VLLM_BIAS_UNSUPPORTED` | error | vLLM rejects adapters with bias other than 'none' or with lora_bias. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/peft_helper.py#L209-L210) |
| `VLLM_MODULES_TO_SAVE_UNSUPPORTED` | error | vLLM only accepts 'classifier' and 'score' in modules_to_save. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/peft_helper.py#L54-L66) |
| `VLLM_INIT_UNSUPPORTED` | error | vLLM rejects initialisations that modify the base weights (PiSSA, OLoRA, CorDA, LoftQ). Convert with PEFT's path_initial_model_for_weight_conversion. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/peft_helper.py#L90-L101) |
| `VLLM_EMBEDDING_LORA_NEEDS_FLAG` | warning | vLLM ignores LoRA on embed_tokens and lm_head (it only logs a warning) unless the server is started with --enable-lora-embedding-modules. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/model_manager.py#L1320-L1333) |
| `VLLM_MOE_LAYOUT` | warning | vLLM rejects MoE expert LoRA whose 2D/3D layout does not match the base model's wrapper. The adapter alone does not say which layout is needed, so this was not checked. | [source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/lora/model_manager.py#L1388-L1406) |
