"""Reasoning-preserving LangChain adapters for Qwen3 and Gemma4."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from reasoning_support import (
    add_reasoning_to_payload,
    extract_reasoning,
    set_message_reasoning,
)


def thinking_extra_body() -> dict[str, Any]:
    """Return an isolated request body enabling separated reasoning output."""

    return {
        "include_reasoning": True,
        "enable_thinking": True,
        "chat_template_kwargs": {"enable_thinking": True},
    }


class ReasoningChatOpenAI(ChatOpenAI):
    """Preserve vLLM reasoning fields across native tool-call turns."""

    def _create_chat_result(self, response: Any, generation_info: dict | None = None):
        response_dict = response if isinstance(response, dict) else response.model_dump()
        result = super()._create_chat_result(response, generation_info)

        raw_choices = (
            response_dict.get("choices", [])
            if isinstance(response, Mapping)
            else (getattr(response, "choices", None) or response_dict.get("choices", []))
        )
        for choice, generation in zip(raw_choices, result.generations):
            if isinstance(choice, Mapping):
                raw_message = choice.get("message", {})
            else:
                raw_message = getattr(choice, "message", {})
            reasoning = extract_reasoning(raw_message)
            if reasoning is None:
                reasoning = extract_reasoning(choice)
            if reasoning is None:
                reasoning = extract_reasoning(response)
            set_message_reasoning(generation.message, reasoning)
        return result

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        source_messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        payload_messages = payload.get("messages")
        if isinstance(payload_messages, list):
            add_reasoning_to_payload(
                source_messages,
                payload_messages,
                field_name="reasoning",
            )
        return payload


class ReasoningChatTongyi(ChatTongyi):
    """Preserve DashScope reasoning_content across native tool-call turns."""

    @staticmethod
    def _chat_generation_from_qwen_resp(
        resp: Any,
        is_chunk: bool = False,
        is_last_chunk: bool = True,
    ) -> dict[str, Any]:
        result = ChatTongyi._chat_generation_from_qwen_resp(
            resp,
            is_chunk=is_chunk,
            is_last_chunk=is_last_chunk,
        )
        raw_message = resp["output"]["choices"][0]["message"]
        reasoning = extract_reasoning(raw_message)
        set_message_reasoning(result["message"], reasoning)
        return result

    def _invocation_params(
        self,
        messages: list[BaseMessage],
        stop: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        params = super()._invocation_params(messages, stop, **kwargs)
        payload_messages = params.get("messages")
        if isinstance(payload_messages, list):
            add_reasoning_to_payload(
                messages,
                payload_messages,
                field_name="reasoning_content",
            )
        return params
