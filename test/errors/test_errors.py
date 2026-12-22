"""Tests for framework.errors."""

import pytest

import framework.errors as errors_pkg
from framework.errors import (
    A2AAgentCardMissingInterfaceError,
    A2AError,
    EmptySkillBodyError,
    EpisodeNotFoundError,
    InvalidFrontmatterError,
    LLMAgentBuilderError,
    LLMAgentError,
    LLMAgentsError,
    LLMAgentsWarning,
    MaxResultsExceededWarning,
    MaxStepsReachedError,
    MCPError,
    MCPWarning,
    MemoryStoreError,
    MemoryStoreWarning,
    MissingExtraError,
    MissingMCPServerParamsError,
    MissingSkillMdError,
    NameMismatchWarning,
    NameTooLongWarning,
    NotebookUtilsError,
    RecordMemoryError,
    SkillShadowedWarning,
    SkillsError,
    SkillSkippedWarning,
    SkillsWarning,
    SkillValidationError,
    SkillValidationWarning,
    TaskHandlerError,
    UnsupportedProviderError,
)


class TestErrorHierarchy:
    def test_core_bases(self) -> None:
        assert issubclass(LLMAgentsError, Exception)
        assert issubclass(LLMAgentsWarning, Warning)
        assert issubclass(MissingExtraError, LLMAgentsError)

    @pytest.mark.parametrize(
        ("sub", "base"),
        [
            # a2a
            (A2AError, LLMAgentsError),
            (A2AAgentCardMissingInterfaceError, A2AError),
            # agent
            (LLMAgentError, LLMAgentsError),
            (MaxStepsReachedError, LLMAgentError),
            (LLMAgentBuilderError, LLMAgentError),
            # mcp
            (MCPError, LLMAgentsError),
            (MissingMCPServerParamsError, MCPError),
            # memory_store
            (MemoryStoreError, LLMAgentsError),
            (EpisodeNotFoundError, MemoryStoreError),
            # notebook_utils
            (NotebookUtilsError, LLMAgentsError),
            (UnsupportedProviderError, NotebookUtilsError),
            # skill
            (SkillsError, LLMAgentsError),
            (SkillValidationError, SkillsError),
            (MissingSkillMdError, SkillValidationError),
            (InvalidFrontmatterError, SkillValidationError),
            (EmptySkillBodyError, SkillValidationError),
            # task_handler
            (TaskHandlerError, LLMAgentsError),
            (RecordMemoryError, TaskHandlerError),
        ],
    )
    def test_exception_inheritance(
        self,
        sub: type[Exception],
        base: type[Exception],
    ) -> None:
        assert issubclass(sub, base)
        assert issubclass(sub, LLMAgentsError)

    @pytest.mark.parametrize(
        ("sub", "base"),
        [
            # mcp
            (MCPWarning, LLMAgentsWarning),
            # memory_store
            (MemoryStoreWarning, LLMAgentsWarning),
            (MaxResultsExceededWarning, MemoryStoreWarning),
            # skill
            (SkillsWarning, LLMAgentsWarning),
            (SkillValidationWarning, SkillsWarning),
            (SkillSkippedWarning, SkillsWarning),
            (NameMismatchWarning, SkillValidationWarning),
            (NameTooLongWarning, SkillValidationWarning),
            (SkillShadowedWarning, SkillValidationWarning),
        ],
    )
    def test_warning_inheritance(
        self,
        sub: type[Warning],
        base: type[Warning],
    ) -> None:
        assert issubclass(sub, base)
        assert issubclass(sub, LLMAgentsWarning)

    def test_raise_and_catch_by_base_error(self) -> None:
        with pytest.raises(LLMAgentsError, match="missing episode"):
            raise EpisodeNotFoundError("missing episode")

    def test_emit_and_catch_by_base_warning(self) -> None:
        with pytest.warns(LLMAgentsWarning, match="shadowed"):
            import warnings

            warnings.warn("shadowed", SkillShadowedWarning, stacklevel=1)

    def test_all_exports_are_importable(self) -> None:
        for name in errors_pkg.__all__:
            assert hasattr(errors_pkg, name), f"Missing export: {name}"