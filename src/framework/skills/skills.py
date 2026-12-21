"""Skill construct."""

from pathlib import Path

from ..data_structures.skill import SkillFrontmatter, SkillScope
from ..errors import (
    EmptySkillBodyError,
    InvalidFrontmatterError,
    SkillValidationError,
)
from .constants import CATALOG_SKILL_TEMPLATE, OPTIONAL_SUBDIRS


class Skill:
    """A skill that can be discovered and activated by an LLM agent."""
    def __init__(
        self,
        frontmatter: SkillFrontmatter,
        location: Path,
        scope: SkillScope,
    ):
        """Instantiate a Skill."""
        self.frontmatter = frontmatter
        self.location = location
        self.scope = scope

    def read_body(self) -> str:
        """Return body content as string."""
        try:
            with open(self.location, "r", encoding="utf-8") as f:
                skill_md = f.read()
        except OSError as e:
            raise SkillValidationError(
                f"Failed to read SKILL.md at {self.location}: {e}",
            ) from e

        try:
            _, _, body = skill_md.split("---", 2)
        except ValueError as e:
            raise InvalidFrontmatterError(str(e)) from e

        if not body.strip():
            raise EmptySkillBodyError

        return body.strip()

    @property
    def resources(self) -> list[Path]:
        """Return relative paths of resource files in optional subdirectories."""
        skill_dir = self.location.parent
        files: list[Path] = []
        for subdir in OPTIONAL_SUBDIRS:
            p = skill_dir / subdir
            if p.is_dir():
                files.extend(sorted(p.iterdir()))
        return [f.relative_to(skill_dir) for f in files if f.is_file()]

    def catalog(self) -> str:
        """Returns XML structured string for cataloging skill."""
        return CATALOG_SKILL_TEMPLATE.format(
            name=self.frontmatter.name,
            description=self.frontmatter.description,
            location=self.location.as_posix(),
        )
