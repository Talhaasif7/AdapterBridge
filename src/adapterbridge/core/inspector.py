"""The main Python entry point: inspect, check and repair one adapter."""

from adapterbridge.core.canary import CanaryResult, execute_canary_probe
from adapterbridge.core.chat_tester import ChatRoundTripResult, execute_chat_roundtrip_test
from adapterbridge.core.dry_run import run_dry_run_verification
from adapterbridge.core.lineage import scan_checkpoint
from adapterbridge.core.remapper import execute_remediation_plan
from adapterbridge.models.manifest import CheckpointManifest
from adapterbridge.models.report import RemediationPlan, ValidationReport, VerificationResult
from adapterbridge.models.target_spec import TargetEngine
from adapterbridge.targets.registry import get_target_profile


class AdapterInspector:
    """Inspect the adapter at `checkpoint_path` for `target_engine` ('vllm', 'vllm@0.6.4', ...)."""

    def __init__(self, checkpoint_path: str, target_engine: TargetEngine | str):
        self.checkpoint_path = str(checkpoint_path)
        name = target_engine.value if isinstance(target_engine, TargetEngine) else target_engine
        self.target_profile = get_target_profile(name)
        self._manifest: CheckpointManifest | None = None

    @property
    def manifest(self) -> CheckpointManifest:
        if self._manifest is None:
            self._manifest = scan_checkpoint(self.checkpoint_path)
        return self._manifest

    def run_diagnostics(self) -> ValidationReport:
        """Check the adapter against the engine's rules."""
        return self.target_profile.validate_manifest(self.manifest)

    def run_canary_probe(self) -> CanaryResult:
        """Check that every layer has a finite, non-zero update."""
        return execute_canary_probe(self.checkpoint_path)

    def run_chat_test(self, messages: list[dict[str, str]] | None = None) -> ChatRoundTripResult:
        """Render the adapter's own chat template, if it ships one."""
        if self.manifest.chat_template_str is None:
            return ChatRoundTripResult(success=False, issues=["Not run: the adapter ships no chat template."])
        return execute_chat_roundtrip_test(self.manifest.chat_template_str, messages=messages)

    def auto_repair(
        self, destination_path: str, fallback_base_model: str | None = None, overwrite: bool = False
    ) -> RemediationPlan:
        """Write a repaired copy to `destination_path`. Writes nothing if there is nothing to repair."""
        if any("does not exist" in e for e in self.manifest.validation_errors):
            raise FileNotFoundError(self.manifest.validation_errors[0])
        plan = self.target_profile.generate_remediation_plan(self.manifest, destination_path, fallback_base_model)
        if plan.operations:
            execute_remediation_plan(self.manifest, plan, overwrite=overwrite)
        return plan

    def verify_dry_run(self, tensor_parallel_size: int = 1) -> VerificationResult:
        """Estimate memory and check shapes from the headers."""
        return run_dry_run_verification(self.manifest, tensor_parallel_size=tensor_parallel_size)
