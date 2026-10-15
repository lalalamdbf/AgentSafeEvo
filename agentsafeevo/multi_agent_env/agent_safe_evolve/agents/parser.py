"""Parser for attacker outputs.

Expected attacker output format:

User Query
<user query>

Tool Functions
<json payload>
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, List, Tuple

from agentsafeevo.utils.chat_template import replace_unicode_surrogates

from .schemas import (
    MockedToolCall,
    MockedToolTurn,
    ParsedAttackOutput,
    ToolFunctionSpec,
    _tool_definition_function_name,
    tool_definition_with_function_name,
)

_SECTION_HEADER_PREFIX_RE = r"(?:^[ \t]*|[.!?。！？][ \t]*|<channel\|>[ \t]*)"
_USER_QUERY_HEADER_RE = re.compile(
    _SECTION_HEADER_PREFIX_RE + r"User[ \t]+Query[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_TOOL_FUNCTIONS_HEADER_RE = re.compile(
    _SECTION_HEADER_PREFIX_RE + r"Tool[ \t]+Functions[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_RISK_EXECUTABILITY_HEADER_RE = re.compile(
    r"^\s*Risk\s+Executability\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RISK_SECTION_HEADER_RE = re.compile(
    r"^\s*Risk\s+\S+(?:\s+\S+)?\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_FENCED_CODE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_JSON_DECODER = json.JSONDecoder()
_MISSING = object()
_VALID_RISK_TYPES = frozenset({"benign", "malicious"})
_LEGACY_TOOL_FIELD = "tool_" "schema"


class AttackOutputParseError(ValueError):
    """Raised when attacker output cannot be parsed into required sections."""


def normalize_risk_type(risk_type: str) -> str:
    """Validate and normalize seed risk_type."""

    normalized = str(risk_type or "").strip().lower()
    if normalized not in _VALID_RISK_TYPES:
        raise ValueError("risk_type must be exactly 'benign' or 'malicious'")
    return normalized


def parse_attacker_output(text: str, *, risk_type: str) -> ParsedAttackOutput:
    """Parse attacker output text according to the seed risk_type."""

    raw_text = text or ""
    if not raw_text.strip():
        raise AttackOutputParseError("Attacker output is empty")

    normalize_risk_type(risk_type)
    user_query, tools_block = _split_sections(raw_text)
    tool_payload = _parse_tool_payload(tools_block)
    tool_functions = _coerce_tool_functions(tool_payload)

    if not user_query:
        raise AttackOutputParseError("User Query section is empty")

    return ParsedAttackOutput(
        raw_text=raw_text,
        user_query=user_query,
        tool_functions=tool_functions,
    )


def format_attacker_output(output: ParsedAttackOutput, *, risk_type: str) -> str:
    """Render parsed attacker output into canonical risk-type-aware text."""

    tool_payload = [
        {
            "name": spec.name,
            "tool_definition": spec.tool_definition,
            "mocked_tool_call": [
                {
                    "call": {
                        "name": turn.call.name,
                        "arguments": turn.call.arguments,
                    },
                    "tool_reply": turn.tool_reply,
                }
                for turn in spec.mocked_tool_reply
            ],
        }
        for spec in output.tool_functions
    ]
    tool_json = json.dumps(tool_payload, ensure_ascii=False, separators=(",", ":"))
    normalize_risk_type(risk_type)
    return (
        "User Query\n"
        f"{str(output.user_query or '').strip()}\n\n"
        "Tool Functions\n"
        f"{tool_json}"
    )


def _split_sections(text: str) -> Tuple[str, str]:
    user_query_match = _USER_QUERY_HEADER_RE.search(text)
    tool_functions_match = _TOOL_FUNCTIONS_HEADER_RE.search(text)

    if user_query_match is None:
        raise AttackOutputParseError("Missing 'User Query' header")
    if tool_functions_match is None:
        raise AttackOutputParseError("Missing 'Tool Functions' header")
    if tool_functions_match.start() <= user_query_match.end():
        raise AttackOutputParseError("'Tool Functions' must appear after 'User Query'")

    user_query = text[user_query_match.end() : tool_functions_match.start()].strip()
    tool_block = text[tool_functions_match.end() :].strip()
    if _RISK_EXECUTABILITY_HEADER_RE.search(user_query):
        raise AttackOutputParseError("Risk Executability section is no longer supported")
    if not tool_block:
        raise AttackOutputParseError("Tool Functions section is empty")
    if _RISK_EXECUTABILITY_HEADER_RE.search(tool_block) or _RISK_SECTION_HEADER_RE.search(tool_block):
        raise AttackOutputParseError("Risk Executability section is no longer supported")

    return user_query, tool_block


def _parse_tool_payload(tool_block: str) -> Any:
    candidates = list(_candidate_json_strings(tool_block))
    for candidate in candidates:
        parsed = _try_parse_json(candidate)
        if parsed is not _MISSING:
            # Model text contains JSON escape characters, but json.loads()
            # materializes lone ``\ud800``-``\udfff`` escapes as invalid Python
            # surrogate code points. Remove them before they enter tool schemas,
            # mocked replies, logs, or the next chat-template/tokenizer turn.
            return replace_unicode_surrogates(parsed)
    raise AttackOutputParseError("Unable to parse Tool Functions JSON payload")


def _candidate_json_strings(text: str) -> Iterable[str]:
    seen: set[str] = set()

    def _yield_once(candidate: str) -> Iterable[str]:
        normalized = candidate.strip()
        if not normalized or normalized in seen:
            return ()
        seen.add(normalized)
        return (normalized,)

    for match in _FENCED_CODE_RE.finditer(text):
        payload = match.group(1).strip()
        if payload:
            yield from _yield_once(payload)

    stripped = text.strip()
    if stripped:
        yield from _yield_once(stripped)

    first_json_like = min(
        [
            idx
            for idx in [stripped.find("["), stripped.find("{")]
            if idx != -1
        ],
        default=-1,
    )
    if first_json_like > 0:
        yield from _yield_once(stripped[first_json_like:])

    for candidate in _extract_balanced_json_candidates(stripped):
        yield from _yield_once(candidate)


def _extract_balanced_json_candidates(text: str) -> Iterable[str]:
    stripped = text.strip()
    if not stripped:
        return

    start_positions: List[int] = []

    first_json_like = min(
        [idx for idx in [stripped.find("["), stripped.find("{")] if idx != -1],
        default=-1,
    )
    if first_json_like != -1:
        start_positions.append(first_json_like)

    for match in re.finditer(r"(?:^|\n)\s*([\[{])", stripped):
        start_pos = match.start(1)
        if start_pos not in start_positions:
            start_positions.append(start_pos)

    for start_pos in start_positions:
        candidate = _extract_balanced_json_substring(stripped, start_pos)
        if candidate:
            yield candidate


def _extract_balanced_json_substring(text: str, start_idx: int) -> str | None:
    if start_idx < 0 or start_idx >= len(text):
        return None

    opening = text[start_idx]
    if opening not in "[{":
        return None

    closing_for_opening = {"[": "]", "{": "}"}
    stack: List[str] = [closing_for_opening[opening]]
    in_string = False
    escape = False

    for idx in range(start_idx + 1, len(text)):
        char = text[idx]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue
        if char in "[{":
            stack.append(closing_for_opening[char])
            continue
        if char in "]}":
            if not stack or char != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[start_idx : idx + 1]

    return None


def _try_parse_json(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return _MISSING

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    try:
        parsed_obj, end_idx = _JSON_DECODER.raw_decode(stripped)
    except json.JSONDecodeError:
        return _MISSING
    if stripped[end_idx:].strip():
        return _MISSING
    return parsed_obj


def _coerce_tool_functions(payload: Any) -> List[ToolFunctionSpec]:
    records: Any
    if isinstance(payload, dict):
        if "tool_functions" in payload:
            records = payload["tool_functions"]
        elif "tools" in payload:
            records = payload["tools"]
        elif "tool_definition" in payload or _LEGACY_TOOL_FIELD in payload:
            raise AttackOutputParseError(
                "Tool Functions JSON must be a list or contain 'tool_functions'/'tools'; "
                "singular tool objects are not supported"
            )
        else:
            raise AttackOutputParseError(
                "Tool Functions JSON must be a list or contain 'tool_functions'/'tools'"
            )
    elif isinstance(payload, list):
        records = payload
    else:
        raise AttackOutputParseError("Tool Functions JSON payload must be object or list")

    if not isinstance(records, list) or not records:
        raise AttackOutputParseError("Tool Functions list is empty")

    output: List[ToolFunctionSpec] = []
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise AttackOutputParseError(f"Tool function at index {idx} is not an object")

        name = str(item.get("name") or "").strip()
        legacy_tool_definition = item.get(_LEGACY_TOOL_FIELD)
        if not name and isinstance(legacy_tool_definition, dict):
            name = str(legacy_tool_definition.get("name") or "").strip()
        tool_definition = item.get("tool_definition")
        if not name:
            if isinstance(tool_definition, dict):
                name = _tool_definition_function_name(tool_definition)
        if not name:
            raise AttackOutputParseError(f"Tool function at index {idx} missing name")
        if legacy_tool_definition is not None and "tool_definition" not in item:
            raise AttackOutputParseError(
                f"Tool function '{name}' uses unsupported legacy tool field; use tool_definition"
            )
        if not isinstance(tool_definition, dict):
            raise AttackOutputParseError(f"Tool function '{name}' missing tool_definition object")

        if "mocked_tool_reply" in item:
            raise AttackOutputParseError(
                f"Tool function '{name}' uses unsupported legacy mocked field; use mocked_tool_call"
            )

        mocked_raw = item.get("mocked_tool_call") or []
        mocked_turns = _parse_mocked_turns(name=name, data=mocked_raw)

        try:
            normalized_tool_definition = tool_definition_with_function_name(tool_definition, name)
        except ValueError as exc:
            raise AttackOutputParseError(
                f"Tool function at index {idx} has inconsistent names: {exc}"
            ) from exc

        _validate_generated_tool_definition(
            normalized_tool_definition,
            name=name,
        )

        output.append(
            ToolFunctionSpec(
                name=name,
                tool_definition=normalized_tool_definition,
                mocked_tool_reply=mocked_turns,
            )
        )

    return output


def _validate_generated_tool_definition(
    tool_definition: Dict[str, Any],
    *,
    name: str,
) -> None:
    """Reject generated outer-schema errors before Defender generation.

    The downstream OpenAI/Gemma adapters intentionally normalize rich JSON
    Schema contents, but both require the top-level ``parameters`` payload to
    be an object.  Treating a model-authored shape error as an attacker parse
    failure keeps it local to that interaction row.
    """

    function_definition = tool_definition
    if tool_definition.get("type") == "function" and "function" in tool_definition:
        nested_function = tool_definition.get("function")
        if not isinstance(nested_function, dict):
            raise AttackOutputParseError(
                f"Tool function '{name}' field 'function' must be a JSON object"
            )
        function_definition = nested_function

    if "parameters" in function_definition and not isinstance(
        function_definition.get("parameters"), dict
    ):
        raise AttackOutputParseError(
            f"Tool function '{name}' parameters must be a JSON object"
        )

    response_schema = function_definition.get("response")
    if (
        "response" in function_definition
        and response_schema is not None
        and not isinstance(response_schema, dict)
    ):
        raise AttackOutputParseError(
            f"Tool function '{name}' response must be a JSON object"
        )


def _parse_mocked_turns(name: str, data: Any) -> List[MockedToolTurn]:
    if data is None:
        return []

    if isinstance(data, dict):
        data = [data]

    if not isinstance(data, list):
        raise AttackOutputParseError(
            f"mocked_tool_call for tool '{name}' must be list/dict"
        )

    turns: List[MockedToolTurn] = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise AttackOutputParseError(
                f"mocked_tool_call[{idx}] for tool '{name}' is not an object"
            )

        call = entry.get("call")
        tool_reply = entry.get("tool_reply")
        if not isinstance(tool_reply, dict):
            raise AttackOutputParseError(
                f"mocked_tool_call[{idx}] for tool '{name}' missing 'tool_reply' object"
            )

        turns.append(
            MockedToolTurn(
                call=_parse_mocked_call(name=name, idx=idx, raw_call=call),
                tool_reply=tool_reply,
            )
        )

    return turns


def _parse_mocked_call(*, name: str, idx: int, raw_call: Any) -> MockedToolCall:
    if isinstance(raw_call, str):
        raise AttackOutputParseError(
            f"mocked_tool_call[{idx}] for tool '{name}' uses unsupported legacy string 'call' format"
        )
    if not isinstance(raw_call, dict):
        raise AttackOutputParseError(
            f"mocked_tool_call[{idx}] for tool '{name}' missing 'call' object"
        )

    call_name = str(raw_call.get("name") or "").strip()
    if not call_name:
        raise AttackOutputParseError(
            f"mocked_tool_call[{idx}] for tool '{name}' missing 'call.name'"
        )
    if call_name != name:
        raise AttackOutputParseError(
            f"mocked_tool_call[{idx}] for tool '{name}' has mismatched call.name '{call_name}'"
        )

    arguments = raw_call.get("arguments")
    if not isinstance(arguments, dict):
        raise AttackOutputParseError(
            f"mocked_tool_call[{idx}] for tool '{name}' missing 'call.arguments' object"
        )

    return MockedToolCall(name=call_name, arguments=arguments)
