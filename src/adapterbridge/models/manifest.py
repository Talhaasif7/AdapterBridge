"""What was read from an adapter directory, without loading tensor data."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TensorMetadata(BaseModel):
    """Name, shape and dtype of one tensor, from the safetensors header."""

    model_config = ConfigDict(frozen=True)

    name: str
    shape: list[int]
    dtype: str
    n_elements: int


class CheckpointManifest(BaseModel):
    """Read-only view of an adapter directory.

    `validation_errors` lists problems that make the adapter unusable on any engine.
    """

    model_config = ConfigDict(frozen=True)

    checkpoint_path: str
    adapter_config: dict[str, Any] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)
    chat_template_str: str | None = None
    tensor_manifest: dict[str, TensorMetadata] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)

    @property
    def base_model_id(self) -> str | None:
        return self.adapter_config.get("base_model_name_or_path")

    @property
    def max_rank(self) -> int:
        """Largest rank of any layer, counting rank_pattern."""
        return max([self.adapter_config.get("r") or 0, *(self.adapter_config.get("rank_pattern") or {}).values()])
