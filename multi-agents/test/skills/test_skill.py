"""Tests for framework.skills.skills."""

from pathlib import Path

import pytest

from framework.data_structures.skills import SkillFrontmatter, SkillScope
from framework.errors import (
    EmptySkillBodyError,
    InvalidFrontmatterError,
    SkillValidationError,
)
from framework.skills.skills import Skill


def _make_skill(
    tmp_path: Path,
    content: str,
    name: str = "demo-skill",
    description: str = "Demo description",
    scope: SkillScope = SkillScope.PROJECT,
) -> Skill:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(content, encoding="utf-8")
    fm = SkillFrontmatter(name=name, description=description)
    return Skill(frontmatter=fm, location=skill_md, scope=scope)


class TestSkill:
    def test_read_body_returns_stripped_body(self, tmp_path: Path) -> None:
        skill = _make_skill(
            tmp_path,
            "---\nname: demo-skill\ndescription: desc\n---\n\n  Hello body!  \n",
        )
        assert skill.read_body() == "Hello body!"

    def test_read_body_missing_file_raises(self, tmp_path: Path) -> None:
        fm = SkillFrontmatter(name="ghost", description="Missing")
        skill = Skill(
            frontmatter=fm,
            location=tmp_path / "missing" / "SKILL.md",
            scope=SkillScope.PROJECT,
        )
        with pytest.raises(SkillValidationError, match="Failed to read SKILL.md"):
            skill.read_body()

    def test_read_body_invalid_frontmatter_raises(self, tmp_path: Path) -> None:
        skill = _make_skill(tmp_path, "no delimiters here")
        with pytest.raises(InvalidFrontmatterError):
            skill.read_body()

    def test_read_body_empty_body_raises(self, tmp_path: Path) -> None:
        skill = _make_skill(
            tmp_path,
            "---\nname: demo-skill\ndescription: desc\n---\n   \n",
        )
        with pytest.raises(EmptySkillBodyError):
            skill.read_body()

    def test_resources_discovers_optional_subdirs_sorted(
        self,
        tmp_path: Path,
    ) -> None:
        skill = _make_skill(tmp_path, "---\nname: demo-skill\ndescription: d\n---\nbody")
        skill_dir = skill.location.parent
        (skill_dir / "assets").mkdir()
        (skill_dir / "assets" / "b.txt").write_text("b", encoding="utf-8")
        (skill_dir / "assets" / "a.txt").write_text("a", encoding="utf-8")
        (skill_dir / "scripts").mkdir()
        (skill_dir / "scripts" / "run.py").write_text("print(1)", encoding="utf-8")
        (skill_dir / "other").mkdir()
        (skill_dir / "other" / "ignored.txt").write_text("x", encoding="utf-8")

        rels = [p.as_posix() for p in skill.resources]
        assert rels == [
            "assets/a.txt",
            "assets/b.txt",
            "scripts/run.py",
        ]

    def test_catalog_escapes_xml(self, tmp_path: Path) -> None:
        skill = _make_skill(
            tmp_path,
            "---\nname: demo\ndescription: d\n---\nbody",
            name="a&b",
            description="x < y > z",
        )
        xml = skill.catalog()
        assert "<name>a&amp;b</name>" in xml
        assert "<description>x &lt; y &gt; z</description>" in xml
        assert f"<location>{skill.location.as_posix()}</location>" in xml