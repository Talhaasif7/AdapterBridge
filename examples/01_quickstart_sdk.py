"""Check the sample adapter, damage it the way adapterbridge 0.2.0 did, and repair it."""

import tempfile
from pathlib import Path

from adapterbridge import AdapterInspector
from adapterbridge.core.remapper import rename_tensors

SAMPLE = Path(__file__).parent / "sample_adapter"

with tempfile.TemporaryDirectory() as tmp:
    good = AdapterInspector(str(SAMPLE), "vllm@0.6.4")
    print("sample:", good.run_diagnostics().summary)
    print("canary:", good.run_canary_probe().message)

    damaged = Path(tmp) / "damaged"
    damaged.mkdir()
    for file in SAMPLE.iterdir():
        (damaged / file.name).write_bytes(file.read_bytes())
    renames = {key: key.removeprefix("base_model.model.") for key in good.manifest.tensor_manifest}
    rename_tensors(damaged / "adapter_model.safetensors", renames)

    bad = AdapterInspector(str(damaged), "vllm@0.6.4")
    for issue in bad.run_diagnostics().errors:
        print("damaged:", issue.code, issue.message, issue.source)
    plan = bad.auto_repair(str(Path(tmp) / "repaired"))
    print("repaired:", AdapterInspector(plan.output_path, "vllm@0.6.4").run_diagnostics().summary)
