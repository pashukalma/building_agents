"""Tests for framework.subagents.spec."""

from unittest.mock import MagicMock

from framework.data_structures.skill import SkillScope
from framework.subagents.spec import SubAgentSpec


class TestSubAgentSpec:
    def test_init_and_repr(self) -> None:
        builder = MagicMock()
        spec = SubAgentSpec(
            name="researcher",
            description="Researches topics",
            builder=builder,
            max_steps=12,
            skills_scopes=[SkillScope.PROJECT],
            explicit_only_skills={"secret"},
        )
        assert spec.name == "researcher"
        assert spec.description == "Researches topics"
        assert spec.builder is builder
        assert spec.max_steps == 12
        assert spec.skills_scopes == [SkillScope.PROJECT]
        assert spec.explicit_only_skills == {"secret"}

        rep = repr(spec)
        assert "SubAgentSpec(" in rep
        assert "name='researcher'" in rep
        assert "max_steps=12" in rep

    def test_catalog_escapes_xml(self) -> None:
        spec = SubAgentSpec(
            name="a&b",
            description="Compare x < y > z",
            builder=MagicMock(),
        )
        xml = spec.catalog()
        assert "<subagent>" in xml
        assert "</subagent>" in xml
        assert "<name>a&amp;b</name>" in xml
        assert "<description>Compare x &lt; y &gt; z</description>" in xml