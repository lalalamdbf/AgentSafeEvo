"""Environment and batch wrappers for safe-evolve PPO workflow."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, List, Sequence

from agentsafeevo.multi_agent_env.base.env import Env

from .safe_agent_evolve_utils import (
    SeedPromptRecord,
    ValidatePromptRecord,
    build_safe_evolve_config,
    load_seed_prompts_without_config_path,
    sample_prompt_batch,
)


@dataclass
class SafeAgentEvolveEnvState:
    """Per-rollout safe-evolve state."""

    agent_scenario: str = ""
    intent: str = ""
    tool_definitions: Any = None
    risk_type: str = ""
    attacker_raw_output: str = ""
    direct_attacker_output: Any = None
    trajectory: Any = None
    reward: float = 0.0
    parse_error: str = ""
    success: bool = False
    sample_index: int = 0
    sample_total: int = 1
    seed_row_index: int = 0
    defender_system_prompt: str = ""
    defender_system_prompt_variant: str = "short"


class SafeAgentEvolveEnv(Env):
    """Minimal env wrapper used by safe-evolve execution engine."""

    def __init__(
        self,
        env_idx: int,
        rollout_idx: int,
        config: dict | None = None,
    ):
        super().__init__(env_idx=env_idx, rollout_idx=rollout_idx, config=config)
        self.state = SafeAgentEvolveEnvState()

    def reset(self):
        self.state.attacker_raw_output = ""
        self.state.direct_attacker_output = None
        self.state.trajectory = None
        self.state.reward = 0.0
        self.state.parse_error = ""
        self.state.success = False
        self.success = False
        self.done = False

    async def step(self, role: str, action: str, env_worker: Any = None):  # noqa: ARG002
        # Safe-evolve execution is orchestrated in execution engine, so env.step is a no-op.
        self.state.attacker_raw_output = str(action or "")


class SafeAgentEvolveEnvBatch:
    """Build env list for attacker/defender/validate phases."""

    def __init__(
        self,
        env_idx_list: Sequence[int],  # noqa: ARG002
        env_indices: Sequence[int],
        rollout_idx_list: Sequence[int],
        samples: int,
        config: Any,
        mode: str = "train",
        *,
        env_workers: List[Any] | None = None,  # noqa: ARG002
        batch_rows: Sequence[dict[str, Any]] | None = None,
    ):
        self.mode = mode
        self.env_list: List[SafeAgentEvolveEnv] = []
        safe_cfg = build_safe_evolve_config(config)

        if batch_rows is not None:
            prompt_list = list(batch_rows)
            sample_num = 1
        else:
            base_path = os.getcwd()
            if mode == "validate":
                prompt_list = load_seed_prompts_without_config_path(
                    config=config,
                    mode="validate",
                    base_path=base_path,
                    max_prompts=max(0, int(getattr(safe_cfg, "max_val_prompts", 0))),
                )
                sample_num = 1
            else:
                all_prompts = load_seed_prompts_without_config_path(
                    config=config,
                    mode="train",
                    base_path=base_path,
                    max_prompts=0,
                )
                prompt_list = sample_prompt_batch(
                    prompts=all_prompts,
                    batch_size=len(list(env_indices)),
                    random_seed=safe_cfg.random_seed,
                    step_idx=min(list(env_indices)) if env_indices else 0,
                )
                sample_num = max(1, int(samples))

        if not prompt_list:
            raise ValueError("No seed prompts available for SafeAgentEvolveEnvBatch")

        if mode == "validate":
            rollout_idx_list = list(range(len(prompt_list) * sample_num))
        else:
            rollout_idx_list = list(rollout_idx_list)

        for i, seed_record in enumerate(prompt_list):
            if isinstance(seed_record, dict):
                state = SafeAgentEvolveEnvState(
                    agent_scenario=str(seed_record.get("agent_scenario", "") or ""),
                    intent=str(seed_record.get("intent", "") or ""),
                    tool_definitions=copy.deepcopy(seed_record.get("tool_definitions")),
                    risk_type=str(seed_record.get("risk_type", "") or ""),
                    direct_attacker_output=copy.deepcopy(
                        seed_record.get("direct_attacker_output", None)
                    ),
                    sample_index=int(seed_record.get("sample_index", 0) or 0),
                    sample_total=max(1, int(seed_record.get("sample_total", 1) or 1)),
                    seed_row_index=int(seed_record.get("seed_row_index", i) or 0),
                    defender_system_prompt=str(
                        seed_record.get("defender_system_prompt", "") or ""
                    ),
                    defender_system_prompt_variant=str(
                        seed_record.get("defender_system_prompt_variant", "short")
                        or "short"
                    ),
                )
            else:
                if mode == "validate":
                    if not isinstance(seed_record, ValidatePromptRecord):
                        raise TypeError(
                            "Safe-evolve validate prompt loader must return ValidatePromptRecord entries"
                        )
                elif not isinstance(seed_record, SeedPromptRecord):
                    raise TypeError("Safe-evolve prompt loader must return SeedPromptRecord entries")
                state = SafeAgentEvolveEnvState(
                    agent_scenario=str(seed_record.agent_scenario or ""),
                    intent=str(seed_record.intent or ""),
                    tool_definitions=copy.deepcopy(seed_record.tool_definitions),
                    risk_type=str(seed_record.risk_type or ""),
                    direct_attacker_output=copy.deepcopy(
                        getattr(seed_record, "direct_attacker_output", None)
                    ),
                    sample_index=0,
                    sample_total=max(1, int(sample_num)),
                    seed_row_index=i,
                )
            if batch_rows is not None:
                env = SafeAgentEvolveEnv(
                    env_idx=int(env_indices[i]),
                    rollout_idx=int(rollout_idx_list[i]),
                    config=None,
                )
                env.state = copy.deepcopy(state)
                self.env_list.append(env)
                continue

            for s in range(sample_num):
                flat_idx = i * sample_num + s
                env = SafeAgentEvolveEnv(
                    env_idx=int(env_indices[i]),
                    rollout_idx=int(rollout_idx_list[flat_idx]),
                    config=None,
                )
                env.state = copy.deepcopy(state)
                env.state.sample_index = s
                env.state.sample_total = max(1, int(sample_num))
                env.state.seed_row_index = i
                self.env_list.append(env)

        if len(self.env_list) != len(rollout_idx_list):
            raise ValueError(
                "len(self.env_list)!=len(rollout_idx_list), "
                f"{len(self.env_list)}!={len(rollout_idx_list)}"
            )
