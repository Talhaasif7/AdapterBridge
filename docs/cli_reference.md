# Command line reference

Exit codes: 0 for success, 1 if the adapter has problems (or cannot be compiled as asked), 2 if the command could not run.
`--target` takes an engine (`vllm`, the newest version with rules) or an exact version (`vllm@0.36.0`). See
[target_engines.md](target_engines.md) for the versions.

## check

    adapterbridge check --path ADAPTER --target ENGINE[@VERSION] [--canary] [--chat-test]
                        [--format text|json|sarif|pr-comment] [--output FILE]

Checks an adapter folder against the engine's rules. It reads files only; it does not start the engine.
`--canary` also computes the exact Frobenius norm of every layer's update and fails if one is zero, NaN or infinite.
`--chat-test` also shows the adapter's own chat template rendered on a short conversation.

## fix

    adapterbridge fix --src ADAPTER --dst NEW_FOLDER --target ENGINE [--base-model NAME] [--overwrite]

Writes a repaired copy. The source is never changed. It can restore missing `base_model.model.` prefixes, set a missing base
model name, and write an Ollama Modelfile. If nothing needs fixing, it writes nothing. If it would have to guess, it stops.

## analyze

    adapterbridge analyze --path ADAPTER_OR_CHAIN [--format text|json] [--output FILE]

For every layer and overall: `‖ΔW‖_F`, spectral norm, stable rank `‖ΔW‖²_F/‖ΔW‖²₂`, effective rank (the exponential of the
entropy of the normalised singular values), and the share of `‖ΔW‖²_F` kept at each rank. The dense matrix is never formed.

## compile

    adapterbridge compile --chain CHAIN --dst ADAPTER --target ENGINE[@VERSION] [--tol 0.01 | --rank K] [--overwrite]

Turns a training chain into one PEFT adapter. `--tol` is the largest relative Frobenius error allowed in any layer. The
smallest rank that meets it is chosen, then rounded up to the next value the engine's server can be set to, because
the server reserves that much room anyway. If no rank the engine serves is enough, nothing is written and the
command suggests merging the chain into the base weights.

`certificate.json` in the output holds, per layer, the Frobenius and spectral error from the discarded singular values and the
error measured again from the stored float32 factors, plus the scaling, the engine rule and SHA-256 hashes of all files. It
certifies weight error, **not** task accuracy.

## verify

    adapterbridge verify --path ADAPTER --target ENGINE [--tensor-parallel-size N]

Adds up tensor sizes and checks shapes, from the file headers. This is an estimate for the adapter alone.

## doctor

    adapterbridge doctor --endpoint http://localhost:8000 --adapter-id NAME [--prompt TEXT]

Asks a running OpenAI-compatible server whether it lists the adapter, and sends it one prompt. It shows that the server
answers under that name, not that the answer is good.
