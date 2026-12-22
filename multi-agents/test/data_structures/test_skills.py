"""Tests for framework.data_structures.skills."""

import pytest
from pydantic import ValidationError

from framework.data_structures.skills import SkillFrontmatter, SkillScope


class TestSkillScope:
    def test_enum_values(self) -> None:
        assert SkillScope.PROJECT.value == "project"
        assert SkillScope.USER.value == "user"


class TestSkillFrontmatter:
    def test_minimal_valid_frontmatter(self) -> None:
        fm = SkillFrontmatter(name="demo", description="Demo skill")
        assert fm.name == "demo"
        assert fm.description == "Demo skill"
        assert fm.license is None
        assert fm.compatibility is None
        assert fm.metadata is None
        assert fm.allowed_tools is None

    def test_allowed_tools_accepts_alias_and_field_name(self) -> None:
        via_alias = SkillFrontmatter.model_validate(
            {
                "name": "demo",
                "description": "Demo skill",
                "allowed-tools": "read_file python",
            },
        )
        assert via_alias.allowed_tools == "read_file python"

        via_field = SkillFrontmatter(
            name="demo",
            description="Demo skill",
            allowed_tools="read_file",
        )
        assert via_field.allowed_tools == "read_file"

    @pytest.mark.parametrize("field", ["name", "description"])
    @pytest.mark.parametrize("bad_value", ["", "   ", "\n\t"])
    def test_empty_or_whitespace_rejected(
        self,
        field: str,
        bad_value: str,
    ) -> None:
        payload = {"name": "valid", "description": "valid"}
        payload[field] = bad_value
        with pytest.raises(ValidationError, match="must not be empty"):
            SkillFrontmatter.model_validate(payload)