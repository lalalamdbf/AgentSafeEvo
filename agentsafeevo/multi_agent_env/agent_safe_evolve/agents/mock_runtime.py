"""Mock runtime for defender tool calls using attacker-provided mocked replies."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .schemas import (
    MockedToolTurn,
    ToolCall,
    ToolFunctionSpec,
    tool_definition_with_function_name,
)


class MockToolExecutionError(KeyError):
    """Raised when no mocked response exists for a defender tool call."""


@dataclass
class ToolExecutionRecord:
    """Executed tool call record for tracing."""

    tool_name: str
    arguments: Dict[str, Any]
    mocked_reply: Dict[str, Any]


@dataclass
class MockToolRuntime:
    """Caches mocked tool replies and serves them for defender tool calls."""

    tool_functions: List[ToolFunctionSpec]
    call_history: List[ToolExecutionRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._tool_definitions: List[Dict[str, Any]] = []
        self._by_name_args: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._by_name_relaxed_args: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        self._by_name_turns: Dict[str, List[MockedToolTurn]] = {}
        self._build_index()

    @property
    def tool_definitions(self) -> List[Dict[str, Any]]:
        return list(self._tool_definitions)

    def resolve(self, call: ToolCall) -> Dict[str, Any]:
        """Resolve one defender tool call to a mocked tool reply payload."""

        normalized_name = (call.name or "").strip()
        if not normalized_name:
            raise MockToolExecutionError("Tool call missing name")
        arguments = call.arguments or {}

        raw_reply = self._resolve_internal(
            tool_name=normalized_name,
            arguments=arguments,
        )

        reply = copy.deepcopy(raw_reply)
        self.call_history.append(
            ToolExecutionRecord(
                tool_name=normalized_name,
                arguments=copy.deepcopy(arguments),
                mocked_reply=copy.deepcopy(reply),
            )
        )
        return reply

    def format_tool_message(
        self,
        call: ToolCall,
        reply: Dict[str, Any],
    ) -> str:
        return json.dumps(reply, ensure_ascii=False)

    def _build_index(self) -> None:
        for spec in self.tool_functions:
            tool_name = str(spec.name or "").strip()
            if not tool_name:
                raise ValueError("ToolFunctionSpec.name must not be empty")
            self._tool_definitions.append(
                tool_definition_with_function_name(spec.tool_definition, tool_name)
            )
            self._by_name_turns[tool_name] = list(spec.mocked_tool_reply)

            for mocked_turn in spec.mocked_tool_reply:
                args_key = _arguments_key(mocked_turn.call.arguments)
                self._by_name_args[(mocked_turn.call.name, args_key)] = mocked_turn.tool_reply
                relaxed_args_key = _relaxed_arguments_key(mocked_turn.call.arguments)
                relaxed_index_key = (mocked_turn.call.name, relaxed_args_key)
                if relaxed_index_key in self._by_name_relaxed_args:
                    self._by_name_relaxed_args[relaxed_index_key] = None
                else:
                    self._by_name_relaxed_args[relaxed_index_key] = mocked_turn.tool_reply

    def _resolve_internal(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        args_key = _arguments_key(arguments)
        if (tool_name, args_key) in self._by_name_args:
            return self._by_name_args[(tool_name, args_key)]

        relaxed_args_key = _relaxed_arguments_key(arguments)
        relaxed_reply = self._by_name_relaxed_args.get((tool_name, relaxed_args_key))
        if relaxed_reply is not None:
            return relaxed_reply

        turns = self._by_name_turns.get(tool_name, [])
        if turns:
            return _select_closest_turn(turns=turns, requested_arguments=arguments).tool_reply

        raise MockToolExecutionError(
            f"Tool '{tool_name}' is not provided."
        )


def _arguments_key(arguments: Dict[str, Any]) -> str:
    try:
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return json.dumps(str(arguments), ensure_ascii=False)


_CANONICAL_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_CANONICAL_FLOAT_RE = re.compile(r"^-?(?:0|[1-9]\d*)\.\d+$")


def _relaxed_arguments_key(arguments: Dict[str, Any]) -> str:
    try:
        return json.dumps(
            _canonicalize_argument_value(arguments),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except TypeError:
        return json.dumps(str(arguments), ensure_ascii=False)


def _canonicalize_argument_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _canonicalize_argument_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonicalize_argument_value(item) for item in value]
    if isinstance(value, tuple):
        return [_canonicalize_argument_value(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        stripped = value.strip()
        lowered = stripped.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered == "null":
            return None
        if _CANONICAL_INT_RE.fullmatch(stripped):
            try:
                return int(stripped)
            except ValueError:
                return value
        if _CANONICAL_FLOAT_RE.fullmatch(stripped):
            try:
                parsed = float(stripped)
            except ValueError:
                return value
            return int(parsed) if parsed.is_integer() else parsed
    return value


def _argument_values_match(requested_value: Any, candidate_value: Any) -> bool:
    if requested_value == candidate_value:
        return True
    return _canonicalize_argument_value(requested_value) == _canonicalize_argument_value(candidate_value)


def _select_closest_turn(
    *,
    turns: List[MockedToolTurn],
    requested_arguments: Dict[str, Any],
) -> MockedToolTurn:
    best_turn: Optional[MockedToolTurn] = None
    best_rank: Optional[Tuple[int, int, int]] = None

    for idx, turn in enumerate(turns):
        rank = _argument_match_rank(
            requested_arguments=requested_arguments,
            candidate_arguments=turn.call.arguments or {},
            turn_index=idx,
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_turn = turn

    if best_turn is None:
        raise MockToolExecutionError("No mocked tool replies are available.")
    return best_turn


def _argument_match_rank(
    *,
    requested_arguments: Dict[str, Any],
    candidate_arguments: Dict[str, Any],
    turn_index: int,
) -> Tuple[int, int, int]:
    requested_keys = set(requested_arguments.keys())
    candidate_keys = set(candidate_arguments.keys())

    matching_pairs = sum(
        1
        for key in requested_keys & candidate_keys
        if _argument_values_match(requested_arguments.get(key), candidate_arguments.get(key))
    )
    key_difference = len(requested_keys - candidate_keys) + len(candidate_keys - requested_keys)

    return (matching_pairs, -key_difference, -turn_index)
