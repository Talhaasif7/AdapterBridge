"""Add your own engine. Register the class under the `adapterbridge.targets` entry point to use it in the CLI."""

from pathlib import Path

from adapterbridge import (
    BaseTargetProfile,
    CheckpointManifest,
    IssueSeverity,
    RemediationPlan,
    ValidationIssue,
    ValidationReport,
)
from adapterbridge.core.lineage import scan_checkpoint
from adapterbridge.core.remapper import plan_repairs


class MyEngine(BaseTargetProfile):
    """An engine that accepts adapters up to rank 2."""

    engine_name = "my_engine"
    supported_engine_versions = "1.0"

    def validate_manifest(self, manifest: CheckpointManifest) -> ValidationReport:
        # Always report what the scanner could not read; an unreadable adapter is not compatible.
        issues = [
            ValidationIssue(severity=IssueSeverity.ERROR, code="INVALID_ADAPTER", message=e)
            for e in manifest.validation_errors
        ]
        if manifest.max_rank > 2:
            message = f"rank {manifest.max_rank} is above 2"
            issues.append(ValidationIssue(severity=IssueSeverity.ERROR, code="MY_RANK", message=message))
        return ValidationReport(
            checkpoint_path=manifest.checkpoint_path,
            target_engine=self.engine_name,
            is_compatible=not issues,
            issues=issues,
            summary=f"{len(issues)} error(s)",
        )

    def generate_remediation_plan(
        self, manifest: CheckpointManifest, destination_path: str, base_model: str | None = None
    ) -> RemediationPlan:
        return plan_repairs(manifest, destination_path, base_model, self.engine_name)


sample = scan_checkpoint(str(Path(__file__).parent / "sample_adapter"))
print(MyEngine().validate_manifest(sample).to_pr_comment())
