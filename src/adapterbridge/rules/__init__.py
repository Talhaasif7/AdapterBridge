"""Engine rules, one JSON file per engine version, each citing engine source at a pinned tag.

There is no network sync: a version is supported only if its file ships in this folder.
"""

import json
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class UnknownRulesError(ValueError):
    """The requested engine version has no rule file."""


class Rule(BaseModel):
    """One engine behaviour. `check` names a function in `adapterbridge.core.checks`."""

    check: str
    code: str
    severity: Literal["error", "warning"]
    status: Literal["verified", "unverified"]
    source: str
    message: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unverified_is_only_a_warning(self) -> "Rule":
        if self.status == "unverified" and self.severity == "error":
            raise ValueError(f"{self.code}: an unverified rule cannot be an error")
        return self


class RuleSet(BaseModel):
    """What was verified about one engine version."""

    engine: str
    version: str
    commit: str
    source_root: str
    supports_adapters: bool
    rank_choices: list[int] | None
    rank_flag: str | None
    rank_default: int | None
    rank_source: str | None
    rules: list[Rule]

    @property
    def target(self) -> str:
        return f"{self.engine}@{self.version}"

    @property
    def max_rank(self) -> int | None:
        """Largest rank the engine can be configured for, or None if it sets no limit."""
        return max(self.rank_choices) if self.rank_choices else None

    def url(self, source: str) -> str:
        return source if source.startswith("https://") else self.source_root + source


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


@lru_cache
def _load_all() -> dict[str, dict[str, RuleSet]]:
    found: dict[str, dict[str, RuleSet]] = {}
    for item in resources.files(__package__).iterdir():
        if item.name.endswith(".json"):
            ruleset = RuleSet(**json.loads(item.read_text("utf-8")))
            found.setdefault(ruleset.engine, {})[ruleset.version] = ruleset
    return found


def available_targets() -> list[str]:
    """Every `engine@version` with a rule file."""
    return [
        f"{engine}@{version}"
        for engine, versions in sorted(_load_all().items())
        for version in sorted(versions, key=_version_key)
    ]


def load_rules(target: str) -> RuleSet:
    """Return the rules for `engine` (its newest file) or `engine@version` (exactly that file)."""
    engine, _, version = str(target).strip().lower().partition("@")
    versions = _load_all().get(engine)
    if versions is None:
        raise UnknownRulesError(f"Unknown engine '{engine}'. Available targets: {', '.join(available_targets())}")
    version = version.removeprefix("v")
    if version in ("", "latest"):
        version = max(versions, key=_version_key)
    if version not in versions:
        known = ", ".join(sorted(versions, key=_version_key))
        raise UnknownRulesError(f"{engine}@{version}: no verified rules for this version. Verified versions: {known}")
    return versions[version]
