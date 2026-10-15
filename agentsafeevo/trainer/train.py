from __future__ import annotations

import os
import random
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    build_safe_evolve_config,
)
from agentsafeevo.trainer.safe_evolve_ppo_trainer import SafeEvolvePPOTrainer
from agentsafeevo.trainer.safe_evolve_runtime import build_safe_evolve_runtime_bundle
from agentsafeevo.utils.clean_up import cleanup_ray_runtime, install_cleanup_hooks
from agentsafeevo.utils.ray_utils import init_ray_with_temp_dirs
from agentsafeevo.utils.verl_config_compat import (
    ensure_safe_evolve_training_tool_parser_supported,
    ensure_safe_evolve_verl_compatibility,
    normalize_safe_evolve_training_config,
)
from verl.utils.device import auto_set_device


def _load_repo_dotenv() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key:
                os.environ.setdefault(key, value)
        return
    load_dotenv(dotenv_path=env_path, override=False)


_load_repo_dotenv()

install_cleanup_hooks()


def _build_agent_policy_mapping(config: DictConfig) -> dict[str, str]:
    return {
        agent_config.name: agent_config.policy_name
        for agent_config in config.agent_policy_configs.agent_configs.values()
    }


def _build_safe_evolve_ppo_trainer_config_dict(config: DictConfig) -> dict[str, DictConfig]:
    ppo_trainer_config_dict = {
        model_config.name: model_config.ppo_trainer_config
        for model_config in config.models.values()
    }
    if not ppo_trainer_config_dict:
        raise ValueError("safe_evolve runtime config must materialize at least one PPO trainer config.")
    return ppo_trainer_config_dict


def _resolve_safe_evolve_total_gpus(config: DictConfig) -> int:
    resource_gpus = int(getattr(getattr(config, "resource", None), "n_gpus_per_node", 0) or 0)
    if resource_gpus > 0:
        return resource_gpus
    total_gpus = 0
    for model_config in config.models.values():
        total_gpus += int(model_config.ppo_trainer_config.trainer.n_gpus_per_node)
    return max(1, total_gpus)


def _set_safe_evolve_process_seed(config: DictConfig) -> None:
    safe_evolve_cfg = getattr(config, "safe_evolve", None)
    if safe_evolve_cfg is None:
        return
    if hasattr(safe_evolve_cfg, "get"):
        raw_seed = safe_evolve_cfg.get("random_seed", None)
    else:
        raw_seed = getattr(safe_evolve_cfg, "random_seed", None)
    if raw_seed is None:
        return
    seed = int(raw_seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except Exception:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _run_safe_evolve(config: DictConfig) -> None:
    _set_safe_evolve_process_seed(config)
    normalized_config = normalize_safe_evolve_training_config(config)
    OmegaConf.to_container(normalized_config, resolve=True)
    # Validate Safe-Evolve-specific contracts before constructing datasets,
    # runtime bundles, or a Ray instance.
    build_safe_evolve_config(normalized_config)
    ppo_trainer_config_dict = _build_safe_evolve_ppo_trainer_config_dict(normalized_config)

    role_worker_mapping = None
    runtime_bundle_dict = {}
    for model_name, trainer_cfg in ppo_trainer_config_dict.items():
        bundle_role_worker_mapping, runtime_bundle = build_safe_evolve_runtime_bundle(
            trainer_cfg,
            pool_namespace=model_name,
        )
        if role_worker_mapping is None:
            role_worker_mapping = bundle_role_worker_mapping
        runtime_bundle_dict[model_name] = runtime_bundle

    if role_worker_mapping is None:
        raise ValueError("safe_evolve failed to build role worker mapping")

    init_ray_with_temp_dirs(config=normalized_config, n_gpus_per_node=_resolve_safe_evolve_total_gpus(normalized_config))
    trainer = None
    exit_code = 0
    try:
        trainer = SafeEvolvePPOTrainer(
            config=normalized_config,
            runtime_bundle_dict=runtime_bundle_dict,
            role_worker_mapping=role_worker_mapping,
            agent_policy_mapping=_build_agent_policy_mapping(normalized_config),
        )
        trainer.init_workers()
        trainer.init_multi_agent_sys_execution_engine()
        trainer.fit()
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        if trainer is not None:
            trainer._finish_logger_safely(exit_code=exit_code)
        cleanup_ray_runtime()


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config: DictConfig) -> None:
    auto_set_device(config)
    run_ppo(config)


def run_ppo(config: DictConfig) -> None:
    workflow_type = str(getattr(config, "workflow_type", "turn"))
    if workflow_type != "safe_evolve":
        raise NotImplementedError(
            "This migration only keeps agent_safe_evolve on top of upstream verl. "
            f"Unsupported workflow_type={workflow_type!r}."
        )

    ensure_safe_evolve_verl_compatibility(
        config,
        workflow_type=workflow_type,
        specialization=getattr(config, "specialization", None),
        lora_rank=getattr(config, "lora_rank", None),
    )
    ensure_safe_evolve_training_tool_parser_supported(config)
    _run_safe_evolve(config)


if __name__ == "__main__":
    main()
