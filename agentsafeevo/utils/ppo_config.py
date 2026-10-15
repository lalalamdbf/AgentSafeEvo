from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _get_config_value(container: Any, dotted_path: str, default: Any = None) -> Any:
    current = container
    for part in dotted_path.split("."):
        if current is None:
            return default
        if isinstance(current, Mapping):
            if part not in current:
                return default
            current = current[part]
            continue
        if not hasattr(current, part):
            return default
        current = getattr(current, part)
    return current


def resolve_ppo_max_length(ppo_config: Any, *, kind: str, default: int | None = None) -> int:
    if kind not in {"prompt", "response"}:
        raise ValueError(f"Unsupported max-length kind: {kind!r}")

    field_name = f"max_{kind}_length"
    rollout_field_name = f"{kind}_length"
    candidate_paths = (
        f"actor_rollout_ref.rollout.{rollout_field_name}",
        field_name,
        f"data.{field_name}",
    )

    for path in candidate_paths:
        value = _get_config_value(ppo_config, path, None)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue

    if default is None:
        raise ValueError(
            f"PPO config is missing a usable {field_name}; checked "
            f"{', '.join(candidate_paths)}"
        )
    return int(default)


def resolve_ppo_max_prompt_length(ppo_config: Any, *, default: int | None = None) -> int:
    return resolve_ppo_max_length(ppo_config, kind="prompt", default=default)


def resolve_ppo_max_response_length(ppo_config: Any, *, default: int | None = None) -> int:
    return resolve_ppo_max_length(ppo_config, kind="response", default=default)
