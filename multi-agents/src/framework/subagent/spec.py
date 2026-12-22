"""SubAgentSpec — specification for a named subagent."""

from xml.sax.saxutils import escape

from framework.agent import LLMAgentBuilder
from framework.data_structures.skills import SkillScope

from .constants import CATALOG_SPEC_TEMPLATE


class SubAgentSpec:
    """Specification for a named subagent in a multi-agent system."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        name: str,
        description: str,
        builder: LLMAgentBuilder,
        max_steps: int | None = None,
        skills_scopes: list[SkillScope] | None = None,
        explicit_only_skills: set[str] | None = None,
    ) -> None:
        """Initialize a SubAgentSpec."""
        self.name = name
        self.description = description
        self.builder = builder
        self.max_steps = max_steps
        self.skills_scopes = skills_scopes
        self.explicit_only_skills = explicit_only_skills

    def __repr__(self) -> str:
        """Readable repr listing every field."""
        return (
            f"{type(self).__name__}("
            f"name={self.name!r}, "
            f"description={self.description!r}, "
            f"builder={self.builder!r}, "
            f"max_steps={self.max_steps!r}, "
            f"skills_scopes={self.skills_scopes!r}, "
            f"explicit_only_skills={self.explicit_only_skills!r})"
        )

    def catalog(self) -> str:
        """Return XML entry for this spec in the subagents catalog."""
        return CATALOG_SPEC_TEMPLATE.format(
            name=escape(self.name),
            description=escape(self.description),
        )