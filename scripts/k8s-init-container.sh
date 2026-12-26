#!/usr/bin/env bash
# Block pod start-up unless the mounted adapter passes `adapterbridge check`.
# Unless AUTO_FIX=false, write a repaired copy to "$ADAPTER_PATH-repaired" and require that copy to pass.
set -euo pipefail

ADAPTER_PATH="${ADAPTER_PATH:-/mnt/adapters/latest}"
TARGET_ENGINE="${TARGET_ENGINE:-vllm}"
AUTO_FIX="${AUTO_FIX:-true}"

if adapterbridge check --path "$ADAPTER_PATH" --target "$TARGET_ENGINE"; then
  exit 0
fi
if [ "$AUTO_FIX" != "true" ]; then
  echo "The adapter failed the check and AUTO_FIX is not true." >&2
  exit 1
fi
adapterbridge fix --src "$ADAPTER_PATH" --dst "$ADAPTER_PATH-repaired" --target "$TARGET_ENGINE" --overwrite
adapterbridge check --path "$ADAPTER_PATH-repaired" --target "$TARGET_ENGINE"
echo "Serve the repaired copy: $ADAPTER_PATH-repaired"
