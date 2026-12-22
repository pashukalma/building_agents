"""Skill construct."""

from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from ..data_structures.skills import SkillFrontmatter, SkillScope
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
    ) -> None:
        """Instantiate a Skill."""
        self.frontmatter = frontmatter
        self.location = location
        self.scope = scope

    def read_body(self) -> str:
        """Return body content as string."""
        try:
            skill_md = self.location.read_text(encoding="utf-8")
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
                files.extend(
                    sorted(f for f in p.rglob("*") if f.is_file()),
                )
        return [f.relative_to(skill_dir) for f in files]

    def catalog(self) -> str:
        """Return an XML-structured string for cataloging this skill."""
        return CATALOG_SKILL_TEMPLATE.format(
            name=escape(self.frontmatter.name),
            description=escape(self.frontmatter.description),
            location=escape(self.location.as_posix()),
        )