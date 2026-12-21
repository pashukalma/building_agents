"""Google Gemini LLM Integration."""
from typing import Any, Sequence, cast
from google import genai
from google.genai import types
from google.colab import userdata

from framework.base.llm import LLM, StructuredOutputType
from framework.base.tool import Tool
from framework.data_structures.llm import ChatMessage, ChatRole, CompleteResult
from framework.data_structures.tool import ToolCallResult
from framework.llms.errors import StructuredOutputError
from framework.llms.utils import (
    gemini_candidate_to_chat_message,
    chat_message_to_gemini_content,
    tool_to_gemini_tool
)

class GeminiLLM(LLM):
    """Gemini LLM integration using the official google-genai client."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        **kwargs: Any
    ) -> None:
        """
        Initializes the Gemini client. Reads key from Colab Secrets if not provided.
        """
        self.model = model
        resolved_api_key = api_key or userdata.get('GOOGLE_API_KEY')
        self.client = genai.Client(api_key=resolved_api_key, **kwargs)

    async def complete(self, prompt: str, **kwargs: Any) -> CompleteResult:
        """Sends a plain prompt to Gemini and gets a text result."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            **kwargs
        )
        return CompleteResult(
            response=response.text or "",
            prompt=prompt
        )

    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        """Asks Gemini to output content strictly adhering to a Pydantic Model schema."""
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=mdl
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
            **kwargs
        )
        if not response.text:
            raise StructuredOutputError(f"No structured payload returned for model {mdl.__name__}.")
        return mdl.model_validate_json(response.text)

    def _prepare_contents_and_system(self, chat_history: Sequence[ChatMessage]) -> tuple[list[types.Content], str | None]:
        """Separates the system instructions from Gemini conversation contents."""
        contents = []
        system_prompts = []
        for msg in chat_history:
            if msg.role == ChatRole.SYSTEM:
                system_prompts.append(msg.content)
            else:
                contents.append(chat_message_to_gemini_content(msg))
        system_instruction = "\n".join(system_prompts) if system_prompts else None
        return contents, system_instruction

    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        """Runs a multi-turn conversation step with system instructions and tools."""
        history_list = list(chat_history) if chat_history else []
        contents, system_instruction = self._prepare_contents_and_system(history_list)

        user_msg = ChatMessage(role=ChatRole.USER, content=input)
        contents.append(chat_message_to_gemini_content(user_msg))

        config_args = {}
        if system_instruction:
            config_args["system_instruction"] = system_instruction
        if tools:
            config_args["tools"] = [tool_to_gemini_tool(t) for t in tools]

        config = types.GenerateContentConfig(**config_args) if config_args else None

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
            **kwargs
        )
        assistant_msg = gemini_candidate_to_chat_message(response.candidates[0])
        return user_msg, assistant_msg

    async def continue_chat_with_tool_results(
        self,
        tool_call_results: Sequence[ToolCallResult],
        chat_history: Sequence[ChatMessage],
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[list[ChatMessage], ChatMessage]:
        """Submits tool returns back into the conversation context to keep execution moving."""
        tool_messages = [ChatMessage.from_tool_call_result(tc) for tc in tool_call_results]
        full_history = list(chat_history) + tool_messages

        contents, system_instruction = self._prepare_contents_and_system(full_history)

        config_args = {}
        if system_instruction:
            config_args["system_instruction"] = system_instruction
        if tools:
            config_args["tools"] = [tool_to_gemini_tool(t) for t in tools]

        config = types.GenerateContentConfig(**config_args) if config_args else None

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
            **kwargs
        )
        assistant_msg = gemini_candidate_to_chat_message(response.candidates[0])
        return tool_messages, assistant_msg