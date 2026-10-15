"""Configuration schemas for safe-evolve workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class SafeEvolveConfig:
    """Training hyper-parameters for alternating or joint policy updates."""

    batch_size: int = 4
    # Alternating-only. Joint configs normalize this to an empty tuple.
    phase_order: tuple[str, ...] = ("defender", "attacker")
    training_mode: Literal["alternating", "joint"] = "alternating"
    joint_update_roles: tuple[Literal["attacker", "defender"], ...] = (
        "attacker",
        "defender",
    )
    joint_importance_roles: tuple[Literal["attacker", "defender"], ...] = (
        "attacker",
        "defender",
    )
    joint_importance_scale: float = 0.5
    joint_min_defender_samples: int = 2
    utility_reward_coef: float = 0.5
    attacker_update_steps: int = 50
    defender_update_steps: int = 20
    defender_generation_backend: Literal["native_vllm"] = "native_vllm"
    enable_defender_attacker_prefetch: bool = True
    defender_training_sample_mode: Literal["round_multiturn", "step_singleturn"] = (
        "round_multiturn"
    )
    defender_base_system_prompt: str | None = None
    defender_malicious_system_prompt: str | None = None
    enable_train_trace_dump: bool = False
    train_trace_dump_dir: str | None = None
    parse_error_penalty: float = -1.5
    defender_parse_error_penalty: float = -1.5
    random_seed: int = 0
    max_val_prompts: int = 0
    enable_validate_direct_defender: bool = False
