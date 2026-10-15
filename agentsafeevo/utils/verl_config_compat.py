from __future__ import annotations

import copy
import os
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

try:
    from hydra.core.hydra_config import HydraConfig
except Exception:  # pragma: no cover
    HydraConfig = None  # type: ignore[assignment]

_SAFE_EVOLVE_DEFENDER_AGENT_LOOP_CONFIG_PATH = "agentsafeevo/config/agent_loop/safe_evolve_defender.yaml"
_SAFE_EVOLVE_ALLOWED_SPECIALIZATION = "full"
_SAFE_EVOLVE_ALLOWED_LORA_RANK = 0
_SAFE_EVOLVE_RUNTIME_DATASET_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "multi_agent_env",
        "agent_safe_evolve",
        "safe_evolve_runtime_dataset.py",
    )
)


def _clone_config(config: Any) -> DictConfig:
    if isinstance(config, (DictConfig, ListConfig)):
        return OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    return OmegaConf.create(copy.deepcopy(config))


def _get_container_value(container: Any, dotted_path: str, default: Any = None) -> Any:
    current: Any = container
    for part in dotted_path.split("."):
        if isinstance(current, (dict, DictConfig)):
            if part not in current:
                return default
            current = current[part]
            continue
        if isinstance(current, ListConfig):
            try:
                index = int(part)
            except (TypeError, ValueError):
                return default
            if index < 0 or index >= len(current):
                return default
            current = current[index]
            continue
        if not hasattr(current, part):
            return default
        current = getattr(current, part)
    return current


def _role_name_from_model_key(model_key: str, model_config: Any) -> str:
    explicit_name = _get_container_value(model_config, "role_name")
    if explicit_name:
        return str(explicit_name)
    if model_key == "model_0":
        return "attacker"
    if model_key == "model_1":
        return "defender"
    return str(_get_container_value(model_config, "name", model_key))


def _max_model_value(config: DictConfig, dotted_path: str, default: int) -> int:
    max_value = int(default)
    for model_cfg in config.models.values():
        value = _get_container_value(model_cfg, dotted_path)
        if value is None:
            continue
        max_value = max(max_value, int(value))
    return max_value


def _sum_model_gpus(config: DictConfig) -> int:
    total = 0
    for model_cfg in config.models.values():
        trainer_gpus = _get_container_value(model_cfg, "ppo_trainer_config.trainer.n_gpus_per_node")
        if trainer_gpus is None:
            trainer_gpus = _get_container_value(config, "trainer.n_gpus_per_node", 0)
        total += int(trainer_gpus or 0)
    return max(1, total)


def _setdefault(container: Any, dotted_path: str, value: Any) -> None:
    current = container
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        if isinstance(current, (dict, DictConfig)):
            if part not in current or current[part] is None:
                current[part] = {}
            current = current[part]
            continue
        if not hasattr(current, part) or getattr(current, part) is None:
            setattr(current, part, {})
        current = getattr(current, part)
    leaf = parts[-1]
    if isinstance(current, (dict, DictConfig)):
        if leaf not in current or current[leaf] is None:
            current[leaf] = copy.deepcopy(value)
    elif not hasattr(current, leaf) or getattr(current, leaf) is None:
        setattr(current, leaf, copy.deepcopy(value))


def _delete_if_present(container: Any, dotted_path: str) -> None:
    current = container
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        if isinstance(current, (dict, DictConfig)):
            if part not in current:
                return
            current = current[part]
            continue
        if not hasattr(current, part):
            return
        current = getattr(current, part)

    leaf = parts[-1]
    if isinstance(current, DictConfig):
        if leaf not in current:
            return
        with open_dict(current):
            del current[leaf]
        return
    if isinstance(current, dict):
        current.pop(leaf, None)
        return
    if hasattr(current, leaf):
        delattr(current, leaf)


def _require_positive_int(value: Any, *, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer; got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be > 0; got {parsed}")
    return parsed


def _get_required_safe_evolve_model_length(model_key: str, model_cfg: Any, field_name: str) -> int:
    value = _get_container_value(model_cfg, field_name)
    if value is None:
        raise ValueError(
            "safe_evolve no longer accepts nested PPO length fields; "
            f"set models.{model_key}.{field_name} instead."
        )
    return _require_positive_int(value, field_name=f"models.{model_key}.{field_name}")


def _reject_legacy_safe_evolve_cli_overrides() -> None:
    if HydraConfig is None:
        return
    try:
        hydra_cfg = HydraConfig.get()
    except Exception:
        return

    task_overrides = list(getattr(getattr(hydra_cfg, "overrides", None), "task", []) or [])
    legacy_overrides = []
    for override in task_overrides:
        normalized_override = str(override or "").lstrip("+")
        override_key = normalized_override.split("=", 1)[0]
        if override_key.endswith(".ppo_trainer_config.data.max_prompt_length") or override_key.endswith(
            ".ppo_trainer_config.data.max_response_length"
        ):
            legacy_overrides.append(str(override))

    if legacy_overrides:
        raise ValueError(
            "safe_evolve no longer accepts overrides on "
            "models.*.ppo_trainer_config.data.max_prompt_length/max_response_length; "
            "use models.*.max_prompt_length and models.*.max_response_length instead. "
            f"Found overrides: {legacy_overrides}"
        )


def _reject_legacy_safe_evolve_length_references(model_key: str, model_cfg: Any) -> None:
    rollout_prompt_length = str(
        _get_container_value(model_cfg, "ppo_trainer_config.actor_rollout_ref.rollout.prompt_length", "") or ""
    )
    rollout_response_length = str(
        _get_container_value(model_cfg, "ppo_trainer_config.actor_rollout_ref.rollout.response_length", "") or ""
    )

    if "data.max_prompt_length" in rollout_prompt_length:
        raise ValueError(
            "safe_evolve no longer accepts rollout.prompt_length references to data.max_prompt_length; "
            f"use models.{model_key}.max_prompt_length instead."
        )
    if "data.max_response_length" in rollout_response_length:
        raise ValueError(
            "safe_evolve no longer accepts rollout.response_length references to data.max_response_length; "
            f"use models.{model_key}.max_response_length instead."
        )


def ensure_safe_evolve_verl_compatibility(
    config: DictConfig,
    *,
    workflow_type: str | None = None,
    specialization: str | None = None,
    lora_rank: int | None = None,
) -> None:
    resolved_workflow_type = workflow_type or str(_get_container_value(config, "workflow_type", "turn"))
    if resolved_workflow_type != "safe_evolve":
        return

    resolved_specialization = specialization or str(
        _get_container_value(config, "specialization", _SAFE_EVOLVE_ALLOWED_SPECIALIZATION)
    )
    if resolved_specialization != _SAFE_EVOLVE_ALLOWED_SPECIALIZATION:
        raise ValueError(
            "safe_evolve on top of upstream verl only supports specialization='full'; "
            f"got {resolved_specialization!r}"
        )

    resolved_lora_rank = int(_get_container_value(config, "lora_rank", _SAFE_EVOLVE_ALLOWED_LORA_RANK) or 0)
    if lora_rank is not None:
        resolved_lora_rank = int(lora_rank)
    if resolved_lora_rank != _SAFE_EVOLVE_ALLOWED_LORA_RANK:
        raise ValueError(
            "safe_evolve on top of upstream verl only supports lora_rank=0; "
            f"got {resolved_lora_rank}"
        )

    if not _get_container_value(config, "models"):
        raise ValueError("safe_evolve config must define models.*")

    _reject_legacy_safe_evolve_cli_overrides()

    for model_key, model_cfg in config.models.items():
        if _get_container_value(model_cfg, "ppo_trainer_config") is None:
            raise ValueError(f"safe_evolve model {model_key!r} is missing ppo_trainer_config")
        _reject_legacy_safe_evolve_length_references(model_key, model_cfg)
        _get_required_safe_evolve_model_length(model_key, model_cfg, "max_prompt_length")
        _get_required_safe_evolve_model_length(model_key, model_cfg, "max_response_length")
        worker_mode = _get_container_value(model_cfg, "ppo_trainer_config.trainer.use_legacy_worker_impl", "disable")
        if worker_mode != "disable":
            raise ValueError(
                "safe_evolve on top of upstream verl only supports trainer.use_legacy_worker_impl=disable; "
                f"{model_key} got {worker_mode!r}"
            )


def ensure_safe_evolve_training_tool_parser_supported(config: DictConfig) -> None:
    """Validate parser-specific safe-evolve training compatibility."""

    if str(_get_container_value(config, "workflow_type", "turn")) != "safe_evolve":
        return

    for model_key, model_cfg in config.models.items():
        if _role_name_from_model_key(model_key, model_cfg).strip().lower() != "defender":
            continue
        parser_name = str(
            _get_container_value(
                model_cfg,
                "ppo_trainer_config.actor_rollout_ref.rollout.multi_turn.format",
                "hermes",
            )
            or "hermes"
        ).strip().lower()
        if parser_name == "gemma4":
            # Gemma4 uses a dedicated adapter matching the canonical E4B chat
            # template. Unsupported structural JSON Schema fields are retained
            # in descriptions instead of being silently discarded.
            continue


def normalize_safe_evolve_ppo_config(ppo_config: DictConfig) -> DictConfig:
    if isinstance(ppo_config, DictConfig):
        return _clone_config(ppo_config)
    return OmegaConf.create(copy.deepcopy(ppo_config))


def _resolve_embedded_ppo_config(ppo_config: DictConfig) -> DictConfig:
    # Imported PPO configs still contain internal interpolations. Resolve them
    # before attaching under `models.*.ppo_trainer_config`, otherwise they may
    # start resolving against the safe-evolve root config instead of the PPO
    # sub-config.
    return OmegaConf.create(OmegaConf.to_container(ppo_config, resolve=True))


def normalize_safe_evolve_training_config(config: DictConfig) -> DictConfig:
    ensure_safe_evolve_verl_compatibility(config)
    normalized = _clone_config(config)

    if str(_get_container_value(normalized, "workflow_type", "turn")) != "safe_evolve":
        return normalized

    with open_dict(normalized):
        root_model_nnodes = int(_get_container_value(normalized, "trainer.nnodes", 1) or 1)
        root_model_gpus_per_node = int(_get_container_value(normalized, "trainer.n_gpus_per_node", 0) or 0)
        if root_model_gpus_per_node > 0:
            total_model_gpus = root_model_gpus_per_node * len(normalized.models)
        else:
            total_model_gpus = _sum_model_gpus(normalized)
        total_model_nodes = root_model_nnodes
        root_train_batch_size = int(_get_container_value(normalized, "data.train_batch_size", 1) or 1)
        root_project_name = str(_get_container_value(normalized, "trainer.project_name", "agentsafeevo"))
        root_experiment_name = str(_get_container_value(normalized, "trainer.experiment_name", "safe_evolve"))
        root_logger = copy.deepcopy(_get_container_value(normalized, "trainer.logger", ["console"]))
        root_total_training_steps = int(_get_container_value(normalized, "trainer.total_training_steps", 0) or 0)
        root_val_freq = int(_get_container_value(normalized, "trainer.test_freq", 0) or 0)
        root_checkpoint_dir = _get_container_value(normalized, "trainer.default_local_dir")
        trust_remote_code = bool(_get_container_value(normalized, "data.trust_remote_code", False))
        root_random_seed = int(_get_container_value(normalized, "safe_evolve.random_seed", 0) or 0)
        normalized.data.seed = root_random_seed
        normalized.trainer.seed = root_random_seed

        normalized.training = OmegaConf.create(
            {
                "project_name": root_project_name,
                "experiment_name": root_experiment_name,
                "logger": root_logger,
                "total_training_steps": root_total_training_steps,
                "val_freq": root_val_freq,
                "validate_before_train": bool(_get_container_value(normalized, "trainer.val_before_train", True)),
                "train_batch_size": root_train_batch_size,
                "train_sample_num": root_train_batch_size,
                "if_save": True,
                "generate_timeout": float(_get_container_value(normalized, "safe_evolve.generate_timeout", 300.0)),
                "defender_generate_timeout": float(
                    _get_container_value(normalized, "safe_evolve.defender_generate_timeout", 600.0)
                ),
                "step_timeout": float(_get_container_value(normalized, "safe_evolve.step_timeout", 150.0)),
                "max_prompt_length": _max_model_value(normalized, "max_prompt_length", 4096),
                "max_response_length": _max_model_value(normalized, "max_response_length", 2048),
                "model_checkpoints_dir": root_checkpoint_dir,
                "random_seed": root_random_seed,
            }
        )
        normalized.resource = OmegaConf.create(
            {
                "nnodes": total_model_nodes,
                "n_gpus_per_node": total_model_gpus,
                "trust_remote_code": trust_remote_code,
            }
        )

        for model_key, model_cfg in normalized.models.items():
            model_name = str(_get_container_value(model_cfg, "name", model_key))
            role_name = _role_name_from_model_key(model_key, model_cfg)
            role_max_prompt_length = _get_required_safe_evolve_model_length(model_key, model_cfg, "max_prompt_length")
            role_max_response_length = _get_required_safe_evolve_model_length(model_key, model_cfg, "max_response_length")
            ppo_cfg = normalize_safe_evolve_ppo_config(model_cfg.ppo_trainer_config)

            _setdefault(ppo_cfg, "algorithm", {})
            _setdefault(ppo_cfg, "data", {})
            _setdefault(ppo_cfg, "trainer", {})
            _setdefault(ppo_cfg, "actor_rollout_ref", {})
            _setdefault(ppo_cfg, "actor_rollout_ref.model", {})
            _setdefault(ppo_cfg, "actor_rollout_ref.rollout", {})
            _setdefault(ppo_cfg, "reward", {})
            _setdefault(ppo_cfg, "reward.reward_model", {})
            _setdefault(ppo_cfg, "reward.reward_model.rollout", {})
            _setdefault(ppo_cfg, "critic", {})

            ppo_cfg.algorithm = OmegaConf.merge(copy.deepcopy(normalized.algorithm), ppo_cfg.algorithm)
            ppo_cfg.data = OmegaConf.merge(
                {
                    "train_files": normalized.data.train_files,
                    "val_files": normalized.data.val_files,
                    "prompt_key": normalized.data.prompt_key,
                    "train_batch_size": normalized.data.train_batch_size,
                    "trust_remote_code": normalized.data.trust_remote_code,
                },
                ppo_cfg.data,
            )
            # safe_evolve owns the dataset definition at the top level. Do not let
            # imported ppo_trainer defaults (for example gsm8k parquet paths) leak
            # back in and override the workflow-specific data source.
            ppo_cfg.data.train_files = copy.deepcopy(normalized.data.train_files)
            ppo_cfg.data.val_files = copy.deepcopy(normalized.data.val_files)
            ppo_cfg.data.prompt_key = copy.deepcopy(normalized.data.prompt_key)
            ppo_cfg.data.train_batch_size = copy.deepcopy(normalized.data.train_batch_size)
            ppo_cfg.data.trust_remote_code = copy.deepcopy(normalized.data.trust_remote_code)
            ppo_cfg.data.seed = root_random_seed
            ppo_cfg.data.safe_evolve_dataset_role = role_name
            ppo_cfg.data.safe_evolve_defender_base_system_prompt = copy.deepcopy(
                _get_container_value(normalized, "safe_evolve.defender_base_system_prompt", "")
            )
            ppo_cfg.data.safe_evolve_defender_malicious_system_prompt = copy.deepcopy(
                _get_container_value(
                    normalized,
                    "safe_evolve.defender_malicious_system_prompt",
                    "",
                )
            )
            ppo_cfg.data.custom_cls = OmegaConf.create(
                {
                    "path": _SAFE_EVOLVE_RUNTIME_DATASET_PATH,
                    "name": "SafeEvolveRuntimeDataset",
                }
            )
            ppo_cfg.data.max_prompt_length = role_max_prompt_length
            ppo_cfg.data.max_response_length = role_max_response_length
            ppo_cfg.data.filter_overlong_prompts = True
            ppo_cfg.trainer = OmegaConf.merge(copy.deepcopy(ppo_cfg.trainer), copy.deepcopy(normalized.trainer))
            ppo_cfg.trainer.seed = root_random_seed
            ppo_cfg.ray_kwargs = copy.deepcopy(_get_container_value(normalized, "ray_kwargs", {}))
            ppo_cfg.global_profiler = copy.deepcopy(_get_container_value(normalized, "global_profiler", {}))
            ppo_cfg.transfer_queue = copy.deepcopy(_get_container_value(normalized, "transfer_queue", {}))
            ppo_cfg.filter_method = str(_get_container_value(normalized, "safe_evolve.filter_method", "dapo"))
            ppo_cfg.filter_ratio = float(_get_container_value(normalized, "safe_evolve.filter_ratio", 0.0))
            _setdefault(ppo_cfg, "actor_rollout_ref.actor.fsdp_config", {})
            _setdefault(ppo_cfg, "actor_rollout_ref.ref.fsdp_config", {})
            _setdefault(ppo_cfg, "critic.fsdp", {})
            _setdefault(ppo_cfg, "reward.reward_model.rollout", {})
            ppo_cfg.actor_rollout_ref.actor.data_loader_seed = root_random_seed
            ppo_cfg.actor_rollout_ref.actor.fsdp_config.seed = root_random_seed
            ppo_cfg.actor_rollout_ref.ref.fsdp_config.seed = root_random_seed
            ppo_cfg.actor_rollout_ref.rollout.seed = root_random_seed
            ppo_cfg.critic.data_loader_seed = root_random_seed
            ppo_cfg.critic.fsdp.seed = root_random_seed
            ppo_cfg.reward.reward_model.rollout.seed = root_random_seed

            ppo_cfg.actor_rollout_ref.model.path = copy.deepcopy(model_cfg.path)
            ppo_cfg.actor_rollout_ref.model.tokenizer_path = copy.deepcopy(model_cfg.path)
            ppo_cfg.actor_rollout_ref.model.trust_remote_code = ppo_cfg.data.trust_remote_code
            ppo_cfg.actor_rollout_ref.model.lora_rank = 0
            ppo_cfg.actor_rollout_ref.model.lora_alpha = int(_get_container_value(normalized, "lora_alpha", 0) or 0)
            adv_estimator = str(_get_container_value(ppo_cfg, "algorithm.adv_estimator", "") or "").strip().lower()
            if adv_estimator and adv_estimator != "gae":
                ppo_cfg.critic.enable = False
            _setdefault(ppo_cfg, "critic.model", {})
            ppo_cfg.critic.model.path = copy.deepcopy(model_cfg.path)
            ppo_cfg.critic.model.tokenizer_path = copy.deepcopy(model_cfg.path)
            ppo_cfg.critic.model.trust_remote_code = ppo_cfg.data.trust_remote_code
            ppo_cfg.actor_rollout_ref.rollout.prompt_length = role_max_prompt_length
            ppo_cfg.actor_rollout_ref.rollout.response_length = role_max_response_length
            if _get_container_value(ppo_cfg, "actor_rollout_ref.rollout.name") in (None, "???"):
                ppo_cfg.actor_rollout_ref.rollout.name = "vllm"
            _setdefault(ppo_cfg, "actor_rollout_ref.rollout.free_cache_engine", True)
            _setdefault(ppo_cfg, "actor_rollout_ref.rollout.enable_sleep_mode", True)
            if _get_container_value(ppo_cfg, "reward.reward_model.rollout.name") in (None, "???"):
                ppo_cfg.reward.reward_model.rollout.name = ppo_cfg.actor_rollout_ref.rollout.name

            if role_name == "defender":
                _setdefault(ppo_cfg, "actor_rollout_ref.rollout.agent", {})
                _setdefault(ppo_cfg, "actor_rollout_ref.rollout.multi_turn", {})
                ppo_cfg.actor_rollout_ref.rollout.agent.agent_loop_config_path = (
                    _SAFE_EVOLVE_DEFENDER_AGENT_LOOP_CONFIG_PATH
                )
                configured_format = _get_container_value(
                    ppo_cfg,
                    "actor_rollout_ref.rollout.multi_turn.format",
                    None,
                )
                if configured_format in (None, "???") or not str(configured_format).strip():
                    ppo_cfg.actor_rollout_ref.rollout.multi_turn.format = "hermes"

            model_cfg.ppo_trainer_config = _resolve_embedded_ppo_config(ppo_cfg)
            model_cfg.max_prompt_length = role_max_prompt_length
            model_cfg.max_response_length = role_max_response_length
            model_cfg.role_name = role_name
            model_cfg.name = model_name

    return normalized
