"""Google Gemini (GenAI) API conversion utilities."""

from typing import Any

from google.genai import types

from framework.base.tool import Tool
from framework.data_structures.llm import ChatMessage, ChatRole
from framework.data_structures.tool import ToolCall, ToolCallResult
from framework.llms.errors import DataConversionError


def gemini_candidate_to_chat_message(candidate: Any) -> ChatMessage:
    """Convert a Gemini candidate response to a ChatMessage."""
    content_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    if (
        hasattr(candidate, "content")
        and candidate.content
        and candidate.content.parts
    ):
        for part in candidate.content.parts:
            if part.text:
                content_parts.append(part.text)
            elif part.function_call:
                tool_calls.append(
                    ToolCall(
                        id=part.function_call.id or "",
                        tool_name=part.function_call.name,
                        arguments=(
                            part.function_call.args
                            if isinstance(part.function_call.args, dict)
                            else {}
                        ),
                    ),
                )

    return ChatMessage(
        role=ChatRole.ASSISTANT,
        content="".join(content_parts),
        tool_calls=tool_calls or None,
    )


def chat_message_to_gemini_content(chat_message: ChatMessage) -> types.Content:
    """Convert a ChatMessage to a Gemini Content object."""
    role_map = {
        ChatRole.USER: "user",
        ChatRole.ASSISTANT: "model",
        ChatRole.SYSTEM: "user",
        ChatRole.TOOL: "user",
    }

    parts: list[types.Part] = []
    if chat_message.role == ChatRole.TOOL:
        try:
            tool_call_result = ToolCallResult.model_validate_json(
                chat_message.content,
            )
        except Exception as e:
            raise DataConversionError(
                f"Unable to build ToolCallResult from ChatMessage: {e}",
            ) from e

        parts.append(
            types.Part.from_function_response(
                name=tool_call_result.tool_name or tool_call_result.tool_call_id,
                response={
                    "result": tool_call_result.content or "",
                    "error": tool_call_result.error or "",
                },
            ),
        )
    else:
        if chat_message.content:
            parts.append(types.Part.from_text(text=chat_message.content))
        if chat_message.tool_calls:
            for tc in chat_message.tool_calls:
                parts.append(
                    types.Part.from_function_call(
                        name=tc.tool_name,
                        args=tc.arguments,
                    ),
                )

    return types.Content(
        role=role_map.get(chat_message.role, "user"),
        parts=parts,
    )


def tool_to_gemini_tool(tool: Tool) -> types.Tool:
    """Convert a BaseTool or AsyncBaseTool to a Gemini Tool object."""
    declaration = types.FunctionDeclaration(
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters_json_schema,
    )
    return types.Tool(function_declarations=[declaration])