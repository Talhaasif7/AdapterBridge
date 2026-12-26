# Using the check in pipelines

## GitHub Actions

```yaml
- uses: actions/checkout@v4
- uses: Talhaasif7/adapterbridge@v0.3.1
  with:
    checkpoint-path: adapters/my-lora
    target-engine: vllm@0.36.0
    format: sarif                    # optional: text, json, sarif or pr-comment
    output: adapterbridge.sarif      # optional
- uses: github/codeql-action/upload-sarif@v3
  if: always()
  with:
    sarif_file: adapterbridge.sarif
```

The step fails if the adapter has errors. Warnings do not fail it.

## pre-commit

```yaml
repos:
  - repo: https://github.com/Talhaasif7/adapterbridge
    rev: v0.3.1
    hooks:
      - id: adapterbridge-check
        args: ["--path", "adapters/my-lora", "--target", "vllm@0.36.0"]
```

## Docker and Kubernetes

No image is published. Build your own:

```bash
docker build -t adapterbridge .
docker run --rm -v "$PWD/adapter:/workspace/adapter" adapterbridge check --path adapter --target vllm@0.36.0
```

As an init container, use the entry point `adapterbridge-init` with the environment variables `ADAPTER_PATH`, `TARGET_ENGINE` and `AUTO_FIX`.
The pod starts only if the adapter passes. Unless `AUTO_FIX` is `false`, a failing adapter is repaired into
`$ADAPTER_PATH-repaired`, and that copy must pass. Your server has to load the repaired folder.
