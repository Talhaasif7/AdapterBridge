"""Data models for diagnostic reports, remediation plans, and verification results."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from adapterbridge.version import __version__


class IssueSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ValidationIssue(BaseModel):
    """Represents a single diagnostic rule check failure or warning."""

    model_config = ConfigDict(frozen=True)

    severity: IssueSeverity
    code: str
    message: str
    source: str | None = None
    status: str | None = None


class ValidationReport(BaseModel):
    """Structured report returned by static validation ('adapterbridge check')."""

    model_config = ConfigDict(frozen=True)

    checkpoint_path: str
    target_engine: str
    is_compatible: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
    summary: str = ""

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == IssueSeverity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == IssueSeverity.WARNING]

    def to_sarif(self) -> dict[str, Any]:
        """Export report in full SARIF v2.1.0 format for GitHub Code Scanning integration."""
        rules_map: dict[str, dict[str, Any]] = {}
        sarif_results = []

        for issue in self.issues:
            if issue.code not in rules_map:
                rules_map[issue.code] = {
                    "id": issue.code,
                    "name": issue.code.replace("_", " ").title(),
                    "shortDescription": {"text": issue.message},
                    "fullDescription": {"text": issue.message},
                    "help": {"text": issue.source or issue.message},
                    "defaultConfiguration": {"level": "error" if issue.severity == IssueSeverity.ERROR else "warning"},
                }

            # GitHub code scanning drops results without a location.
            uri = f"{self.checkpoint_path.replace(chr(92), '/')}/adapter_config.json"
            result_entry: dict[str, Any] = {
                "ruleId": issue.code,
                "level": "error" if issue.severity == IssueSeverity.ERROR else "warning",
                "message": {"text": issue.message},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
            }
            sarif_results.append(result_entry)

        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "AdapterBridge",
                            "version": __version__,
                            "informationUri": "https://github.com/Talhaasif7/adapterbridge",
                            "rules": list(rules_map.values()),
                        }
                    },
                    "results": sarif_results,
                }
            ],
        }

    def to_pr_comment(self) -> str:
        """Format report into a styled GitHub/GitLab Pull Request comment."""
        status_badge = "**[PASSED]**" if self.is_compatible else "**[FAILED]**"

        lines = [
            f"## AdapterBridge Pre-Flight Check: {status_badge}",
            f"**Checkpoint Path:** `{self.checkpoint_path}` | **Target Engine:** `{self.target_engine.upper()}`",
            "",
            f"> {self.summary}",
            "",
        ]

        if self.issues:
            lines.extend(
                [
                    "### Diagnostic Results",
                    "| Severity | Code | Message | Source |",
                    "|---|---|---|---|",
                ]
            )
            for issue in self.issues:
                severity = issue.severity.value.upper() + (" (unverified)" if issue.status == "unverified" else "")
                source = f"[link]({issue.source})" if issue.source else "-"
                message = issue.message.replace("|", "\\|")
                lines.append(f"| **{severity}** | `{issue.code}` | {message} | {source} |")
            lines.append("")

        lines.append("*Generated automatically by [AdapterBridge](https://github.com/Talhaasif7/adapterbridge)*")
        return "\n".join(lines)


class RemediationAction(str, Enum):
    REMAP_TENSOR_KEY = "remap_tensor_key"
    SET_BASE_MODEL = "set_base_model"
    WRITE_MODELFILE = "write_modelfile"


class RemediationOperation(BaseModel):
    """One change made by 'adapterbridge fix'."""

    model_config = ConfigDict(frozen=True)

    action: RemediationAction
    details: dict[str, Any] = Field(default_factory=dict)


class RemediationPlan(BaseModel):
    """Executable plan produced by a target profile for 'adapterbridge fix'."""

    model_config = ConfigDict(frozen=True)

    output_path: str
    operations: list[RemediationOperation] = Field(default_factory=list)
    summary: str = ""


class VerificationResult(BaseModel):
    """Result of the header-only size and shape check ('adapterbridge verify')."""

    model_config = ConfigDict(frozen=True)

    success: bool
    reason: str
    tensor_parallel_size: int = 1
    memory_estimate_mb: float = 0.0
    sharding_issues: list[str] = Field(default_factory=list)
