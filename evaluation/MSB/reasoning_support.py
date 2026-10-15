"""Reasoning-aware LangChain tool-agent helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain.agents.format_scratchpad.tools import format_to_tool_messages
from langchain.agents.output_parsers.tools import (
    ToolsAgentOutputParser,
    parse_ai_message_to_tool_action,
)
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, Generation
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.tools import BaseTool


REASONING_KEYS = ("reasoning", "reasoning_content")
FINAL_MESSAGE_KEY = "_assistant_message"


def extract_reasoning(value: Any) -> str | None:
    """Read reasoning fields, including SDK ``model_extra`` values."""

    for key in REASONING_KEYS:
        if isinstance(value, Mapping):
            reasoning = value.get(key)
        else:
            reasoning = getattr(value, key, None)
        if isinstance(reasoning, str):
            return reasoning

    # OpenAI-compatible SDK models commonly retain unknown provider fields in
    # ``model_extra`` rather than exposing them as direct attributes. This is
    # how reasoning_content is represented by several vLLM-compatible clients.
    if isinstance(value, Mapping):
        model_extra = value.get("model_extra")
    else:
        model_extra = getattr(value, "model_extra", None)
    if isinstance(model_extra, Mapping):
        for key in REASONING_KEYS:
            reasoning = model_extra.get(key)
            if isinstance(reasoning, str):
                return reasoning
    return None


def message_reasoning(message: BaseMessage) -> str | None:
    """Read reasoning stored separately on a LangChain message."""

    reasoning = extract_reasoning(message.additional_kwargs)
    if reasoning is not None:
        return reasoning
    return extract_reasoning(message.response_metadata)


def set_message_reasoning(message: BaseMessage, reasoning: str | None) -> None:
    """Store reasoning canonically while keeping visible content untouched."""

    if reasoning is None:
        return
    message.additional_kwargs.pop("reasoning_content", None)
    message.additional_kwargs["reasoning"] = reasoning


def add_reasoning_to_payload(
    source_messages: Sequence[BaseMessage],
    payload_messages: list[dict[str, Any]],
    *,
    field_name: str,
) -> None:
    """Replay assistant reasoning in provider request history."""

    for source_message, payload_message in zip(source_messages, payload_messages):
        if not isinstance(source_message, AIMessage):
            continue
        reasoning = message_reasoning(source_message)
        if reasoning is not None:
            payload_message[field_name] = reasoning


class ReasoningToolsAgentOutputParser(ToolsAgentOutputParser):
    """Keep the final assistant message so reasoning survives after the last turn."""

    def parse_result(
        self,
        result: list[Generation],
        *,
        partial: bool = False,
    ) -> list[AgentAction] | AgentFinish:
        if not isinstance(result[0], ChatGeneration):
            raise ValueError("This output parser only works on ChatGeneration output")

        message = result[0].message
        parsed = parse_ai_message_to_tool_action(message)
        if isinstance(parsed, AgentFinish):
            return AgentFinish(
                return_values={
                    "output": message.content,
                    "reasoning": message_reasoning(message),
                    FINAL_MESSAGE_KEY: message,
                },
                log=str(message.content),
            )
        return parsed


def create_reasoning_tool_calling_agent(
    llm: Any,
    tools: Sequence[BaseTool],
    prompt: ChatPromptTemplate,
) -> Runnable:
    """Create a native tool agent whose scratchpad preserves reasoning fields."""

    missing_vars = {"agent_scratchpad"}.difference(
        prompt.input_variables + list(prompt.partial_variables)
    )
    if missing_vars:
        raise ValueError(f"Prompt missing required variables: {missing_vars}")
    if not hasattr(llm, "bind_tools"):
        raise ValueError("This function requires an LLM with bind_tools().")

    llm_with_tools = llm.bind_tools(tools)
    return (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda values: format_to_tool_messages(
                values["intermediate_steps"]
            )
        )
        | prompt
        | llm_with_tools
        | ReasoningToolsAgentOutputParser()
    )


def trajectory_messages(
    intermediate_steps: Sequence[tuple[AgentAction, str]],
) -> list[BaseMessage]:
    """Return ordered assistant/tool messages for persistent trajectory history."""

    return format_to_tool_messages(intermediate_steps)
