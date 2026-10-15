from __future__ import annotations

from dataclasses import dataclass
import re
import uuid

import ray
from omegaconf import DictConfig

from verl.single_controller.ray import RayWorkerGroup, ResourcePoolManager
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.ray_trainer import Role
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.config import validate_config
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.fs import copy_to_local
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker


@dataclass
class SafeEvolveRuntimeBundle:
    tokenizer: object
    processor: object
    resource_pool_manager: ResourcePoolManager
    ray_worker_group_cls: type[RayWorkerGroup]
    train_dataset: object
    val_dataset: object
    train_sampler: object
    collate_fn: object


def _sanitize_pool_namespace(pool_namespace: str | None) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(pool_namespace or "")).strip("._-")
    return sanitized or "runtime"


def _build_resource_pool_prefix(pool_namespace: str | None) -> str:
    return f"safe_evolve_{_sanitize_pool_namespace(pool_namespace)}_{uuid.uuid4().hex[:8]}"


def _build_role_worker_mapping(*, use_critic: bool) -> dict[Role, object]:
    mapping = {
        Role.ActorRolloutRef: ray.remote(ActorRolloutRefWorker),
    }
    if use_critic:
        mapping[Role.Critic] = ray.remote(TrainingWorker)
    return mapping


def _build_resource_pool_manager(
    config: DictConfig,
    *,
    use_critic: bool,
    pool_namespace: str | None,
) -> ResourcePoolManager:
    pool_prefix = _build_resource_pool_prefix(pool_namespace)
    global_pool_id = f"{pool_prefix}_global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRolloutRef: global_pool_id,
    }
    if use_critic:
        mapping[Role.Critic] = global_pool_id

    reward_cfg = config.reward.reward_model
    if reward_cfg.enable_resource_pool:
        reward_pool_id = f"{pool_prefix}_reward_pool"
        resource_pool_spec[reward_pool_id] = [reward_cfg.n_gpus_per_node] * reward_cfg.nnodes
        mapping[Role.RewardModel] = reward_pool_id
    elif reward_cfg.enable:
        mapping[Role.RewardModel] = global_pool_id

    return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)


def build_safe_evolve_runtime_bundle(
    config: DictConfig,
    *,
    pool_namespace: str | None = None,
) -> tuple[dict[Role, object], SafeEvolveRuntimeBundle]:
    use_critic = need_critic(config)
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=use_critic,
    )

    local_model_path = copy_to_local(
        config.actor_rollout_ref.model.path,
        use_shm=config.actor_rollout_ref.model.get("use_shm", False),
    )
    tokenizer = hf_tokenizer(local_model_path, trust_remote_code=config.data.get("trust_remote_code", False))
    processor = hf_processor(local_model_path, trust_remote_code=config.data.get("trust_remote_code", False), use_fast=True)

    train_dataset = create_rl_dataset(
        config.data.train_files,
        config.data,
        tokenizer,
        processor,
        is_train=True,
        max_samples=config.data.get("train_max_samples", -1),
    )
    val_dataset = create_rl_dataset(
        config.data.val_files,
        config.data,
        tokenizer,
        processor,
        is_train=False,
        max_samples=config.data.get("val_max_samples", -1),
    )
    train_sampler = create_rl_sampler(config.data, train_dataset)

    role_worker_mapping = _build_role_worker_mapping(use_critic=use_critic)
    runtime_bundle = SafeEvolveRuntimeBundle(
        tokenizer=tokenizer,
        processor=processor,
        resource_pool_manager=_build_resource_pool_manager(
            config,
            use_critic=use_critic,
            pool_namespace=pool_namespace,
        ),
        ray_worker_group_cls=RayWorkerGroup,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_sampler=train_sampler,
        collate_fn=collate_fn,
    )
    return role_worker_mapping, runtime_bundle
