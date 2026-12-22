"""Tests for framework.agent.templates."""

import pytest

from framework.agent.templates import LLMAgentTemplates, default_templates
from framework.agent.templates.defaults import (
    DEFAULT_A2A_AGENTS_CATALOG,
    DEFAULT_APPROVAL_REJECTION_FEEDBACK,
    DEFAULT_GET_NEXT_INSTRUCTION_PROMPT,
    DEFAULT_MEMORIES_BLOCK,
    DEFAULT_RUN_STEP_SYSTEM_MESSAGE,
    DEFAULT_RUN_STEP_SYSTEM_MESSAGE_WITHOUT_ROLLOUT,
    DEFAULT_RUN_STEP_USER_MESSAGE,
    DEFAULT_SKILLS_CATALOG,
    DEFAULT_STEP_ROLLOUT_CHAT_MESSAGE,
    DEFAULT_STEP_ROLLOUT_CONTENT_INSTRUCTION,
    DEFAULT_STEP_ROLLOUT_CONTENT_TOOL_CALL_REQUEST,
    DEFAULT_SUBAGENTS_CATALOG,
    DEFAULT_SYSTEM_MESSAGE,
)


class TestLLMAgentTemplates:
    def test_default_templates_has_all_typed_dict_keys(self) -> None:
        expected_keys = set(LLMAgentTemplates.__annotations__.keys())
        assert set(default_templates.keys()) == expected_keys

    def test_default_templates_values_match_defaults(self) -> None:
        assert default_templates["system_message"] == DEFAULT_SYSTEM_MESSAGE
        assert default_templates["get_next_step"] == DEFAULT_GET_NEXT_INSTRUCTION_PROMPT
        assert (
            default_templates["step_rollout_chat_message"]
            == DEFAULT_STEP_ROLLOUT_CHAT_MESSAGE
        )
        assert (
            default_templates["step_rollout_content_instruction"]
            == DEFAULT_STEP_ROLLOUT_CONTENT_INSTRUCTION
        )
        assert (
            default_templates["step_rollout_content_tool_call_request"]
            == DEFAULT_STEP_ROLLOUT_CONTENT_TOOL_CALL_REQUEST
        )
        assert (
            default_templates["run_step_system_message_without_rollout"]
            == DEFAULT_RUN_STEP_SYSTEM_MESSAGE_WITHOUT_ROLLOUT
        )
        assert (
            default_templates["run_step_system_message"]
            == DEFAULT_RUN_STEP_SYSTEM_MESSAGE
        )
        assert (
            default_templates["run_step_user_message"]
            == DEFAULT_RUN_STEP_USER_MESSAGE
        )
        assert default_templates["skills_catalog"] == DEFAULT_SKILLS_CATALOG
        assert default_templates["memories"] == DEFAULT_MEMORIES_BLOCK
        assert (
            default_templates["approval_rejection_feedback"]
            == DEFAULT_APPROVAL_REJECTION_FEEDBACK
        )
        assert default_templates["subagents_catalog"] == DEFAULT_SUBAGENTS_CATALOG
        assert default_templates["a2a_agents_catalog"] == DEFAULT_A2A_AGENTS_CATALOG

    @pytest.mark.parametrize(
        ("key", "kwargs", "expected_substrings"),
        [
            (
                "get_next_step",
                {
                    "current_rollout": "step 1",
                    "current_response": "I need to call some_tool",
                    "instruction": "Do the thing",
                },
                ["<thinking-process>", "step 1", "I need to call some_tool", "Do the thing"],
            ),
            (
                "run_step_user_message",
                {"instruction": "Check logs"},
                ["Check logs"],
            ),
            (
                "step_rollout_chat_message",
                {"actor": " assistant", "content": "Working"},
                [" assistant: Working"],
            ),
            (
                "step_rollout_content_instruction",
                {"instruction": "Read file"},
                ["Read file"],
            ),
            (
                "step_rollout_content_tool_call_request",
                {"called_tools": '{"tool_name": "ping"}'},
                ['{"tool_name": "ping"}'],
            ),
            (
                "run_step_system_message_without_rollout",
                {"llm_agent_system_message": "Base sys"},
                ["Base sys"],
            ),
            (
                "run_step_system_message",
                {"llm_agent_system_message": "Base sys", "current_rollout": "thought 1"},
                ["Base sys", "<my-thinking>", "thought 1"],
            ),
            (
                "skills_catalog",
                {"skills": "<skill>demo</skill>"},
                ["from_scratch__use_skill", "<available_skills>", "<skill>demo</skill>"],
            ),
            (
                "memories",
                {"memories": "<episode>past</episode>"},
                ["<warning>", "<memories>", "<episode>past</episode>"],
            ),
            (
                "subagents_catalog",
                {"subagents": "<subagent>general</subagent>"},
                ["from_scratch__use_subagent", "<available_subagents>", "<subagent>general</subagent>"],
            ),
            (
                "a2a_agents_catalog",
                {"a2a_agents": "<a2a_agent>peer</a2a_agent>"},
                ["from_scratch__use_a2a_agent", "<available_a2a_agents>", "<a2a_agent>peer</a2a_agent>"],
            ),
            (
                "approval_rejection_feedback",
                {"content": "bad draft", "feedback": "Add tests"},
                ["<proposed-result>", "bad draft", "<human-correction>", "Add tests"],
            ),
        ],
    )
    def test_template_formatting(
        self,
        key: str,
        kwargs: dict[str, str],
        expected_substrings: list[str],
    ) -> None:
        rendered = default_templates[key].format(**kwargs)  # type: ignore[literal-required]
        for substring in expected_substrings:
            assert substring in rendered

    def test_system_message_is_nonempty_and_has_no_unfilled_placeholders(self) -> None:
        msg = default_templates["system_message"]
        assert msg.strip()
        assert "{" not in msg
        assert "}" not in msg