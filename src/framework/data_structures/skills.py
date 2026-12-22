"""Data structures for skills formatting and metadata scoping."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SkillScope(str, Enum):
    """Defines the visibility or scope of a given skill."""

    PROJECT = "project"
    USER = "user"


class SkillFrontmatter(BaseModel):
    """Parsed frontmatter metadata from a SKILL.md file."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, str] | None = None
    allowed_tools: str | None = Field(default=None, alias="allowed-tools")

    @field_validator("name", "description")
    @classmethod
    def must_be_nonempty(cls, val: str) -> str:
        """Validate that a string field is not empty or whitespace-only."""
        if not val or not val.strip():
            raise ValueError("must not be empty")
        return val