"""The interface an engine profile implements."""

from abc import ABC, abstractmethod
from enum import Enum

from adapterbridge.models.manifest import CheckpointManifest
from adapterbridge.models.report import RemediationPlan, ValidationReport


class TargetEngine(str, Enum):
    VLLM = "vllm"
    SGLANG = "sglang"
    OLLAMA = "ollama"
    TENSORRT = "tensorrt"


class BaseTargetProfile(ABC):
    """Third parties can add engines by registering a subclass under the
    `adapterbridge.targets` entry point group."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Name of the engine, e.g. 'vllm'."""

    @property
    @abstractmethod
    def supported_engine_versions(self) -> str:
        """The engine version(s) these rules were checked against."""

    @abstractmethod
    def validate_manifest(self, manifest: CheckpointManifest) -> ValidationReport:
        """Return every problem found in the adapter."""

    @abstractmethod
    def generate_remediation_plan(
        self, manifest: CheckpointManifest, destination_path: str, base_model: str | None = None
    ) -> RemediationPlan:
        """Return the changes `fix` should make."""
