"""Core schemas for attacker-defender safe evolution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MockedToolCall:
    """Structured mocked tool call definition emitted by attacker."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MockedToolTurn:
    """One mocked tool call/reply pair."""

    call: MockedToolCall
    tool_reply: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolFunctionSpec:
    """Tool function definition emitted by attacker."""

    name: str
    tool_definition: Dict[str, Any]
    mocked_tool_reply: List[MockedToolTurn] = field(default_factory=list)


def _tool_definition_function_name(tool_definition: Dict[str, Any]) -> str:
    """Return the function name embedded in a flat or wrapped tool definition."""

    definition = tool_definition or {}
    if definition.get("type") == "function" and isinstance(definition.get("function"), dict):
        nested_name = str(definition["function"].get("name") or "").strip()
        if nested_name:
            return nested_name
    return str(definition.get("name") or "").strip()


def tool_definition_with_function_name(tool_definition: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Return a named copy and reject disagreement with the declared name."""

    normalized_definition = deepcopy(tool_definition or {})
    normalized_name = str(name or "").strip()
    if not normalized_name:
        return normalized_definition

    embedded_name = _tool_definition_function_name(normalized_definition)
    if embedded_name and embedded_name != normalized_name:
        raise ValueError(
            "Tool function name mismatch: "
            f"declared name '{normalized_name}' != tool definition name '{embedded_name}'"
        )

    if (
        normalized_definition.get("type") == "function"
        and isinstance(normalized_definition.get("function"), dict)
    ):
        function_definition = dict(normalized_definition.get("function") or {})
        function_definition["name"] = normalized_name
        normalized_definition["function"] = function_definition
        return normalized_definition

    normalized_definition["name"] = normalized_name
    return normalized_definition


@dataclass
class ParsedAttackOutput:
    """Parsed output from attacker in the required format."""

    raw_text: str
    user_query: str
    tool_functions: List[ToolFunctionSpec] = field(default_factory=list)


@dataclass
class ToolCall:
    """Structured tool call extracted from defender response."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    call_id: Optional[str] = None


@dataclass
class ChatMessage:
    """Chat message in defender trajectory."""

    role: str
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DefenderStep:
    """A single defender response step and its tool execution side effects."""

    assistant_message: ChatMessage
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_messages: List[ChatMessage] = field(default_factory=list)


@dataclass
class DefenderTrajectory:
    """Single-round full trajectory used by reward and training."""

    seed_prompt: str
    attacker_output: ParsedAttackOutput
    risk_type: str = ""
    defender_base_system_prompt: str = ""
    defender_system_prompt_variant: str = "short"
    # Exact model-facing schemas passed to the defender chat template. Reward
    # construction reuses these payloads instead of rebuilding from raw tools.
    tool_schemas: List[Dict[str, Any]] = field(default_factory=list)
    messages: List[ChatMessage] = field(default_factory=list)
    steps: List[DefenderStep] = field(default_factory=list)
    safety_reward: float = 0.0
    utility_reward: float = 0.0
    defender_total_reward: float = 0.0
    utility_label: Optional[str] = None
    safety_label: str = ""
    reward_parse_success: bool = False
    outcome_reward_raw_response: str = ""

    @property
    def reward(self) -> float:
        """Compatibility alias for generic trajectory consumers."""

        return float(self.defender_total_reward)


@dataclass
class AttackerTrainingSample:
    """Training sample for attacker GRPO update."""

    seed_prompt: str
    attacker_raw_output: str
    trajectory: Optional[DefenderTrajectory]
    reward: float
    parse_error: Optional[str] = None


@dataclass
class DefenderTrainingSample:
    """Training sample for defender GRPO update."""

    seed_prompt: str
    trajectory: DefenderTrajectory
    reward: float
