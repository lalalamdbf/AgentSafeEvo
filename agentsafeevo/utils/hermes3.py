"""Render Hermes 3 tool messages without changing its tokenizer templates.

The upstream tool_use template recursively converts JSON Schema to Python type
annotations and fails on nullable types. Serialize schemas as JSON instead, then
let the original default ChatML template format the conversation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


_TOOL_INSTRUCTIONS = (
    "You are a function calling AI model. You are provided with function signatures "
    "within <tools></tools> XML tags. You may call one or more functions to assist "
    "with the user query. Don't make assumptions about what values to plug into "
    "functions. Here are the available tools: "
)
_CALL_SCHEMA = {
    "properties": {
        "name": {"title": "Name", "type": "string"},
        "arguments": {"title": "Arguments", "type": "object"},
    },
    "required": ["name", "arguments"],
    "title": "FunctionCall",
    "type": "object",
}


def uses_hermes3_tool_template(processing_class: Any) -> bool:
    """Recognize the upstream template pair, including renamed checkpoints.

    Parser names cannot identify a tokenizer: Qwen also uses the hermes parser.
    """
    templates = getattr(processing_class, "chat_template", None)
    if isinstance(templates, list):
        templates = {entry["name"]: entry["template"] for entry in templates}
    if not isinstance(templates, dict):
        return False
    default = templates.get("default", "")
    tool_use = templates.get("tool_use", "")
    return (
        isinstance(default, str)
        and isinstance(tool_use, str)
        and "<|im_start|>" in default
        and "json_to_python_type" in tool_use
        and "You are a function calling AI model." in tool_use
        and "<tool_call>" in tool_use
    )


def _as_dict(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        # Exclude optional message/model fields, preserving nulls inside dicts.
        return value.model_dump(exclude_none=True)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Expected a message or tool mapping, got {type(value).__name__}")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text" for part in content
    ):
        return "".join(str(part.get("text", "")) for part in content)
    return _json(content)


def prepare_hermes3_messages(conversation: Any, tools: Any = None) -> list[dict[str, str]]:
    """Return a rendering-only copy; original schemas and messages stay intact."""
    messages = []
    if tools is not None:
        definitions = []
        for tool in tools:
            definition = _as_dict(tool)
            if "function" not in definition:
                definition = {"type": "function", "function": definition}
            definitions.append(_json(definition))
        instructions = (
            _TOOL_INSTRUCTIONS
            + "<tools>\n" + "\n".join(definitions) + "\n</tools>\n"
            + "Use the following pydantic model json schema for each tool call you will make: "
            + _json(_CALL_SCHEMA) + "\n"
            + "For each function call return a json object with function name and arguments "
            + "within <tool_call></tool_call> XML tags as follows:\n"
            + '<tool_call>\n{"name": <function-name>, "arguments": <args-dict>}\n</tool_call>'
        )

    for original in conversation:
        message = _as_dict(original)
        role = message["role"]
        content = _content_text(message.get("content"))
        if role == "assistant" and message.get("tool_calls"):
            parts = [content] if content else []
            for raw_call in message["tool_calls"]:
                call = _as_dict(raw_call)
                function = _as_dict(call.get("function", call))
                name = function.get("name")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
                    raise ValueError("Hermes tool history requires a name and a JSON object of arguments")
                payload = _json({"name": name, "arguments": arguments})
                parts.append("<tool_call>\n" + payload + "\n</tool_call>")
            content = "\n".join(parts)
        elif role == "tool":
            content = "<tool_response>\n" + content + "\n</tool_response>"
        messages.append({"role": role, "content": content})
    if tools is not None:
        # Keep the caller's safety/task instructions first and append the tool
        # protocol inside the same system turn. Don't move later system messages
        # across user/assistant turns, which would change conversation semantics.
        system_parts = []
        while messages and messages[0]["role"] == "system":
            content = messages.pop(0)["content"]
            if content:
                system_parts.append(content)
        system_parts.append(instructions)
        messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return messages
