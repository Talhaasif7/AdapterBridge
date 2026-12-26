"""The engine profile used for every built-in engine: it applies one versioned rule file."""

from adapterbridge.core.chat_tester import execute_chat_roundtrip_test
from adapterbridge.core.checks import CHECKS
from adapterbridge.core.remapper import plan_repairs
from adapterbridge.models.manifest import CheckpointManifest
from adapterbridge.models.report import IssueSeverity, RemediationPlan, ValidationIssue, ValidationReport
from adapterbridge.models.target_spec import BaseTargetProfile
from adapterbridge.rules import RuleSet

_PEFT_KEYS_MESSAGE = (
    "Some tensor names do not start with 'base_model.model.', so PEFT cannot load this adapter. "
    "v0.2.0 of adapterbridge fix caused this; the current one restores the names."
)


class RuleProfile(BaseTargetProfile):
    """Checks an adapter against a RuleSet."""

    def __init__(self, rules: RuleSet):
        self.rules = rules

    @property
    def engine_name(self) -> str:
        return self.rules.engine

    @property
    def supported_engine_versions(self) -> str:
        return self.rules.version

    def _rank_issue(self, manifest: CheckpointManifest) -> ValidationIssue | None:
        rank, rules = manifest.max_rank, self.rules
        source = rules.url(rules.rank_source) if rules.rank_source else None
        if rules.max_rank is not None and rank > rules.max_rank:
            message = f"Rank {rank} is above the largest rank {rules.target} can be configured for ({rules.max_rank})."
            severity = IssueSeverity.ERROR
        elif rules.rank_default is not None and rank > rules.rank_default:
            needed = min((c for c in rules.rank_choices or [rank] if c >= rank), default=rank)
            message = (
                f"Rank {rank} is above the default limit of {rules.rank_default}; set {rules.rank_flag} to {needed}."
            )
            severity = IssueSeverity.WARNING
        else:
            return None
        return ValidationIssue(severity=severity, code="RANK_LIMIT", message=message, source=source, status="verified")

    def validate_manifest(self, manifest: CheckpointManifest) -> ValidationReport:
        issues = [
            ValidationIssue(severity=IssueSeverity.ERROR, code="INVALID_ADAPTER", message=e)
            for e in manifest.validation_errors
        ]
        for rule in self.rules.rules:
            detail = CHECKS[rule.check](manifest, rule.params)
            if detail is not None:
                issues.append(
                    ValidationIssue(
                        severity=IssueSeverity(rule.severity),
                        code=rule.code,
                        message=rule.message + (f" Found: {detail}." if detail else ""),
                        source=self.rules.url(rule.source),
                        status=rule.status,
                    )
                )
        if (rank_issue := self._rank_issue(manifest)) is not None:
            issues.append(rank_issue)
        covered = any(rule.check == "nonstandard_keys" for rule in self.rules.rules)
        if not covered and (keys := CHECKS["nonstandard_keys"](manifest, {})):
            message = f"{_PEFT_KEYS_MESSAGE} Found: {keys}."
            issues.append(ValidationIssue(severity=IssueSeverity.WARNING, code="PEFT_KEY_PREFIX", message=message))
        if manifest.chat_template_str is not None:
            issues += [
                ValidationIssue(severity=IssueSeverity.WARNING, code="CHAT_TEMPLATE", message=message)
                for message in execute_chat_roundtrip_test(manifest.chat_template_str).issues
            ]
        errors = sum(i.severity == IssueSeverity.ERROR for i in issues)
        summary = (
            f"{errors} error(s) for {self.rules.target}."
            if errors
            else f"No errors found by the {self.rules.target} rules. This does not start the engine."
        )
        return ValidationReport(
            checkpoint_path=manifest.checkpoint_path,
            target_engine=self.rules.target,
            is_compatible=errors == 0,
            issues=issues,
            summary=summary,
        )

    def generate_remediation_plan(
        self, manifest: CheckpointManifest, destination_path: str, base_model: str | None = None
    ) -> RemediationPlan:
        return plan_repairs(manifest, destination_path, base_model, self.engine_name)
