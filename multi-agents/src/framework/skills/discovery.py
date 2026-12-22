"""Functions for skill discovery."""

from pathlib import Path
import warnings

from pydantic import ValidationError
import yaml

from ..data_structures.skills import SkillFrontmatter, SkillScope
from ..errors import (
    EmptySkillBodyError,
    InvalidFrontmatterError,
    MissingSkillMdError,
    NameMismatchWarning,
    NameTooLongWarning,
    SkillShadowedWarning,
    SkillSkippedWarning,
    SkillValidationError,
    SkillValidationWarning,
)
from .constants import MAX_NAME_LENGTH
from .skills import Skill
from .utils import get_skills_path


def validate_skill_dir(
    skill_dir: Path,
) -> tuple[SkillFrontmatter, list[SkillValidationWarning]]:
    """Validate a directory as a skill directory."""
    skill_warnings: list[SkillValidationWarning] = []
    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.is_file():
        raise MissingSkillMdError(
            f"Missing SKILL.md file in skill directory: {skill_dir}",
        )

    try:
        skill_md = skill_md_path.read_text(encoding="utf-8")
    except OSError as e:
        raise SkillValidationError(
            f"Failed to read SKILL.md at {skill_md_path}: {e}",
        ) from e

    try:
        _, frontmatter_str, body = skill_md.split("---", 2)
        frontmatter_data = yaml.safe_load(frontmatter_str)
        if not isinstance(frontmatter_data, dict):
            raise ValueError("Frontmatter must be a YAML mapping.")
        frontmatter = SkillFrontmatter.model_validate(frontmatter_data)
    except (ValueError, ValidationError, yaml.YAMLError) as e:
        raise InvalidFrontmatterError(str(e)) from e

    if not body.strip():
        raise EmptySkillBodyError

    if frontmatter.name != skill_dir.name:
        skill_warnings.append(
            NameMismatchWarning(
                f"Skill name '{frontmatter.name}' does not match "
                f"directory name '{skill_dir.name}'.",
            ),
        )

    if len(frontmatter.name) > MAX_NAME_LENGTH:
        skill_warnings.append(
            NameTooLongWarning(
                f"Skill name '{frontmatter.name}' is {len(frontmatter.name)} "
                f"characters long, which exceeds the maximum allowed length of "
                f"{MAX_NAME_LENGTH}.",
            ),
        )

    return frontmatter, skill_warnings


def discover_skills(scopes: list[SkillScope]) -> dict[str, Skill]:
    """Scan directories for skills across the provided scopes."""
    skills: dict[str, Skill] = {}
    for scope in scopes:
        skills_path = get_skills_path(scope)
        if not skills_path.exists():
            continue

        for skill_dir in sorted(skills_path.iterdir()):
            if not skill_dir.is_dir():
                continue

            try:
                frontmatter, skill_warnings = validate_skill_dir(skill_dir)
            except SkillValidationError as e:
                warnings.warn(
                    str(e),
                    SkillSkippedWarning,
                    stacklevel=2,
                )
                continue

            for w in skill_warnings:
                warnings.warn(str(w), type(w), stacklevel=2)

            if frontmatter.name in skills:
                shadowed_scope = skills[frontmatter.name].scope
                warnings.warn(
                    f"Skill '{frontmatter.name}' ({scope.value} scope) "
                    f"shadows an existing skill of the same name "
                    f"({shadowed_scope.value} scope).",
                    SkillShadowedWarning,
                    stacklevel=2,
                )
            skills[frontmatter.name] = Skill(
                frontmatter=frontmatter,
                location=(skill_dir / "SKILL.md").resolve(),
                scope=scope,
            )

    return skills