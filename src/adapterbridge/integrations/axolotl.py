"""Check, and optionally repair, an adapter written by Axolotl."""

from typing import Any

from adapterbridge.core.inspector import AdapterInspector


def verify_axolotl_checkpoint(
    checkpoint_dir: str, target_engine: str = "vllm", auto_fix: bool = False
) -> dict[str, Any]:
    """Check the adapter. With `auto_fix`, write a repaired copy to '<checkpoint_dir>-fixed' if it has errors.

    `is_compatible` describes the original; `repaired_is_compatible` the copy, or None if none was written.
    """
    inspector = AdapterInspector(checkpoint_dir, target_engine)
    report = inspector.run_diagnostics()
    repaired_path = repaired_ok = None
    if auto_fix and not report.is_compatible:
        destination = str(inspector.checkpoint_path).rstrip("/\\") + "-fixed"
        if inspector.auto_repair(destination).operations:
            repaired_path = destination
            repaired_ok = AdapterInspector(destination, target_engine).run_diagnostics().is_compatible
    return {
        "is_compatible": report.is_compatible,
        "checkpoint_path": checkpoint_dir,
        "target_engine": report.target_engine,
        "repaired_path": repaired_path,
        "repaired_is_compatible": repaired_ok,
        "summary": report.summary,
    }
