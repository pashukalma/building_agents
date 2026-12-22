"""Tests for framework.llms.errors."""

from framework.errors.core import LLMAgentsFromScratchError
from framework.llms.errors import (
    DataConversionError,
    GeminiIntegrationError,
    StructuredOutputError,
)


class TestGeminiErrorHierarchy:
    def test_base_inherits_from_framework_error(self) -> None:
        assert issubclass(GeminiIntegrationError, LLMAgentsFromScratchError)

    def test_subclasses_inherit_from_base(self) -> None:
        assert issubclass(DataConversionError, GeminiIntegrationError)
        assert issubclass(StructuredOutputError, GeminiIntegrationError)

    def test_can_raise_and_catch_by_base(self) -> None:
        err = DataConversionError("bad payload")
        assert isinstance(err, GeminiIntegrationError)
        assert str(err) == "bad payload"