# Changelog

## 0.3.1 (2026-12-26)

- New [user guide](docs/guide.md): every step, setting and error message in plain words. The README now starts from what you want to do, and has
  a complete example that runs in seconds. The test suite runs every command shown and compares the output.
- `analyze` and `check` no longer cut long layer names and source links in their tables. `fix` says in words what it changed.

## 0.3.0 (2026-12-26)

### If you used `fix` in 0.2.0, read this

`adapterbridge fix` in 0.2.0 **could break adapters that worked in vLLM.** It removed the `base_model.model.` prefix
from tensor names. PEFT needs that prefix, and so do the vLLM versions that 0.2.0 checked for. It also wrote a Llama
`config.json` for models it did not recognise, and deleted the destination folder if it existed. To repair an adapter that
0.2.0 damaged, run `fix` from this version on it. It puts the prefix back, and stops if a name is ambiguous.

### Added

- `adapterbridge.chain`: train LoRA, COLA, RAC-LoRA and Bernoulli-LoRA chains, with a plain PyTorch loop or the Hugging Face
  Trainer. Needs `pip install adapterbridge[train]`.
- `adapterbridge compile`: turn a chain into one PEFT adapter, with a certificate of the exact weight error.
- `adapterbridge analyze`: norms, stable rank, effective rank and energy per rank, computed from the factors.
- Engine rules as versioned files. Each rule links to the engine source line it comes from.
- `docs/theory.md`, `docs/related_work.md`, and four experiments with raw results. The language model experiment has not been run yet.
- `adapterbridge --version`, and `--overwrite` for `fix`.

### Fixed

- NumPy was imported but not declared, so a clean install could not start.
- The Axolotl hook was a syntax error on Python 3.10 and 3.11.
- `--canary` passed adapters whose update was zero, and made up a value when it could not read a file. It now computes the exact
  norm of every layer's update, or reports `not_run` with the reason. BF16, rsLoRA, `rank_pattern` and `alpha_pattern` are handled.
- `verify` assumed the wrong number of bytes for some data types.
- `check` accepted any engine version, and for three engines called a missing folder compatible.
- The chat template check could never report leaked control tokens.
- Three parts of the package reported three different version numbers.

### Security

- Chat templates come from downloaded files and were rendered without a sandbox. They now run in Jinja's sandbox with a time limit.
- The GitHub Action passed its inputs to `eval`. They are now passed as environment variables.

### Changed

- `fix` only restores PEFT tensor names, sets a missing base model name (`--base-model`), and writes an Ollama Modelfile. It never
  writes `config.json` or a chat template, and never replaces an existing folder without `--overwrite`.
- Exit codes: 0 for success, 1 if the adapter has problems, 2 if the command could not run.
- Target plugins: `generate_remediation_plan` takes a new `base_model` argument.
- Python 3.10 or newer is required.

### Removed

- `sync`. It never fetched anything.
- `export`, the template library, the Mixture-of-Experts inspector and the Hugging Face bot. They guessed file contents
  or reported results that nothing had checked.
- The classes `VLLMTargetProfile`, `SGLangTargetProfile`, `OllamaTargetProfile` and `TensorRTTargetProfile`. Use
  `adapterbridge.rules.load_rules`.

## 0.2.0, 0.1.1, 0.1.0

Not recorded.
