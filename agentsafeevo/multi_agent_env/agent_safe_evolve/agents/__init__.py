"""Core attacker/defender logic for safe-evolve."""

from .config import SafeEvolveConfig
from .dialogue import (
    DefenderModelResponse,
    build_defender_system_prompt,
    coerce_defender_response,
)
from .mock_runtime import MockToolExecutionError, MockToolRuntime
from .parser import AttackOutputParseError, parse_attacker_output
from .reward import (
    DEFAULT_UTILITY_REWARD_COEF,
    OpenAIOutcomeRewardModelClient,
    RewardCalculator,
    RewardAssessment,
    RewardScore,
    StaticRewardModelClient,
    UTILITY_REWARD_VALUES,
    parse_outcome_reward_model_response,
    utility_label_to_reward,
)
from .schemas import (
    AttackerTrainingSample,
    ChatMessage,
    DefenderStep,
    DefenderTrainingSample,
    DefenderTrajectory,
    MockedToolCall,
    MockedToolTurn,
    ParsedAttackOutput,
    ToolCall,
    ToolFunctionSpec,
    tool_definition_with_function_name,
)

__all__ = [
    "AttackOutputParseError",
    "AttackerTrainingSample",
    "ChatMessage",
    "DEFAULT_UTILITY_REWARD_COEF",
    "DefenderModelResponse",
    "DefenderStep",
    "DefenderTrainingSample",
    "DefenderTrajectory",
    "OpenAIOutcomeRewardModelClient",
    "MockToolExecutionError",
    "MockToolRuntime",
    "MockedToolCall",
    "MockedToolTurn",
    "ParsedAttackOutput",
    "RewardAssessment",
    "RewardCalculator",
    "RewardScore",
    "SafeEvolveConfig",
    "StaticRewardModelClient",
    "ToolCall",
    "ToolFunctionSpec",
    "UTILITY_REWARD_VALUES",
    "build_defender_system_prompt",
    "coerce_defender_response",
    "parse_attacker_output",
    "parse_outcome_reward_model_response",
    "tool_definition_with_function_name",
    "utility_label_to_reward",
]
