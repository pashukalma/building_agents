"""Tests for framework.skills.tools."""

import json
from pathlib import Path

from framework.data_structures import ToolCall
from framework.data_structures.skills import SkillFrontmatter, SkillScope
from framework.skills.skills import Skill
from framework.skills.tools import UseSkillTool


def _make_registry(tmp_path: Path) -> dict[str, Skill]:
    skills: dict[str, Skill] = {}
    for name, body in [("alpha", "Alpha instructions"), ("secret", "Secret instructions")]:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        md = d / "SKILL.md"
        md.write_text(
            f"---\nname: {name}\ndescription: {name} desc\n---\n{body}\n",
            encoding="utf-8",
        )
        skills[name] = Skill(
            frontmatter=SkillFrontmatter(name=name, description=f"{name} desc"),
            location=md,
            scope=SkillScope.PROJECT,
        )
    # Add a resource file to alpha
    (tmp_path / "alpha" / "references").mkdir()
    (tmp_path / "alpha" / "references" / "guide.md").write_text(
        "guide",
        encoding="utf-8",
    )
    return skills


class TestUseSkillTool:
    def test_schema_excludes_explicit_only_skills(self, tmp_path: Path) -> None:
        tool = UseSkillTool(
            skills_registry=_make_registry(tmp_path),
            explicit_only_skills={"secret"},
        )
        assert tool.name == "from_scratch__use_skill"
        assert tool.parameters_json_schema["properties"]["name"]["enum"] == [
            "alpha",
        ]

    def test_activates_visible_skill_with_resources(self, tmp_path: Path) -> None:
        tool = UseSkillTool(skills_registry=_make_registry(tmp_path))
        tc = ToolCall(tool_name=tool.name, arguments={"name": "alpha"})
        res = tool(tc)
        assert not res.error
        assert '<skill_content name="alpha">' in res.content
        assert "Alpha instructions" in res.content
        assert "<file>references/guide.md</file>" in res.content

    def test_explicit_only_skill_still_activatable_by_name(
        self,
        tmp_path: Path,
    ) -> None:
        tool = UseSkillTool(
            skills_registry=_make_registry(tmp_path),
            explicit_only_skills={"secret"},
        )
        tc = ToolCall(tool_name=tool.name, arguments={"name": "secret"})
        res = tool(tc)
        assert not res.error
        assert "Secret instructions" in res.content

    def test_non_string_name_returns_error(self, tmp_path: Path) -> None:
        tool = UseSkillTool(skills_registry=_make_registry(tmp_path))
        tc = ToolCall(tool_name=tool.name, arguments={"name": 123})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValueError"

    def test_unknown_skill_returns_error(self, tmp_path: Path) -> None:
        tool = UseSkillTool(skills_registry=_make_registry(tmp_path))
        tc = ToolCall(tool_name=tool.name, arguments={"name": "missing"})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert "not found" in payload["message"]