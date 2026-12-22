"""Tests for framework.skills.discovery and framework.skills.utils."""

from pathlib import Path
from unittest.mock import patch

import pytest

from framework.data_structures.skills import SkillScope
from framework.errors import (
    EmptySkillBodyError,
    InvalidFrontmatterError,
    MissingSkillMdError,
    NameMismatchWarning,
    NameTooLongWarning,
    SkillShadowedWarning,
    SkillSkippedWarning,
)
from framework.skills.constants import MAX_NAME_LENGTH, SKILL_SUBDIR
from framework.skills.discovery import discover_skills, validate_skill_dir
from framework.skills.utils import get_skills_path


def _write_skill(
    root: Path,
    dir_name: str,
    name: str | None = None,
    description: str = "A test skill",
    body: str = "Do the thing.",
) -> Path:
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_name = name if name is not None else dir_name
    content = (
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n{body}\n"
    )
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


class TestGetSkillsPath:
    def test_project_and_user_scopes(self, tmp_path: Path) -> None:
        with (
            patch("framework.skills.utils.Path.cwd", return_value=tmp_path / "proj"),
            patch("framework.skills.utils.Path.home", return_value=tmp_path / "home"),
        ):
            assert get_skills_path(SkillScope.PROJECT) == (
                tmp_path / "proj" / SKILL_SUBDIR
            )
            assert get_skills_path(SkillScope.USER) == (
                tmp_path / "home" / SKILL_SUBDIR
            )


class TestValidateSkillDir:
    def test_valid_skill_no_warnings(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "my-skill")
        fm, warns = validate_skill_dir(skill_dir)
        assert fm.name == "my-skill"
        assert fm.description == "A test skill"
        assert warns == []

    def test_missing_skill_md_raises(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "empty-dir"
        skill_dir.mkdir()
        with pytest.raises(MissingSkillMdError):
            validate_skill_dir(skill_dir)

    def test_invalid_yaml_frontmatter_raises(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "bad-yaml"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n: [unclosed\n---\nbody",
            encoding="utf-8",
        )
        with pytest.raises(InvalidFrontmatterError):
            validate_skill_dir(skill_dir)

    def test_non_mapping_frontmatter_raises(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "list-yaml"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n- item1\n- item2\n---\nbody",
            encoding="utf-8",
        )
        with pytest.raises(InvalidFrontmatterError, match="mapping"):
            validate_skill_dir(skill_dir)

    def test_empty_body_raises(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "no-body", body="   ")
        with pytest.raises(EmptySkillBodyError):
            validate_skill_dir(skill_dir)

    def test_name_mismatch_and_too_long_warnings(self, tmp_path: Path) -> None:
        long_name = "a" * (MAX_NAME_LENGTH + 5)
        skill_dir = _write_skill(tmp_path, "short-dir", name=long_name)
        fm, warns = validate_skill_dir(skill_dir)
        assert fm.name == long_name
        warn_types = {type(w) for w in warns}
        assert NameMismatchWarning in warn_types
        assert NameTooLongWarning in warn_types


class TestDiscoverSkills:
    def test_discovers_across_scopes_and_warns_on_shadow(
        self,
        tmp_path: Path,
    ) -> None:
        user_dir = tmp_path / "user_skills"
        proj_dir = tmp_path / "proj_skills"
        _write_skill(user_dir, "shared", description="user version")
        _write_skill(proj_dir, "shared", description="project version")
        _write_skill(proj_dir, "unique", description="only in project")
        # Invalid dir should trigger SkillSkippedWarning and be skipped
        (proj_dir / "broken").mkdir()
        # Plain file should be ignored
        (proj_dir / "README.md").write_text("hi", encoding="utf-8")

        def _fake_path(scope: SkillScope) -> Path:
            return user_dir if scope == SkillScope.USER else proj_dir

        with patch("framework.skills.discovery.get_skills_path", side_effect=_fake_path):
            with pytest.warns((SkillShadowedWarning, SkillSkippedWarning)):
                found = discover_skills([SkillScope.USER, SkillScope.PROJECT])

        assert set(found.keys()) == {"shared", "unique"}
        assert found["shared"].scope == SkillScope.PROJECT
        assert found["shared"].frontmatter.description == "project version"

    def test_nonexistent_scope_dir_is_ignored(self, tmp_path: Path) -> None:
        missing = tmp_path / "does-not-exist"
        with patch("framework.skills.discovery.get_skills_path", return_value=missing):
            assert discover_skills([SkillScope.USER]) == {}