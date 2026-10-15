import asyncio
import inspect
import json
import logging
import math
import os
import uuid
from copy import deepcopy
from functools import reduce
from pprint import pprint
from queue import Queue
from threading import Thread
from tqdm import tqdm
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from concurrent.futures import ThreadPoolExecutor, as_completed
from verl.trainer.ppo.ray_trainer import (

    RayWorkerGroup,
    RayPPOTrainer,
    ResourcePoolManager,
    Role,
    WorkerType,
    compute_advantage,
    compute_data_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo import core_algos
from verl.utils.torch_functional import masked_mean
from verl.utils.torch_functional import pad_sequence_to_length
from typing import Any, Dict
from agentsafeevo.utils.performance import simple_timer,colorful_print
from agentsafeevo.utils.clean_up import cleanup_old_image_folders
from agentsafeevo.utils.ppo_config import resolve_ppo_max_prompt_length, resolve_ppo_max_response_length
import ray
from verl.utils.ray_utils import sanitize_rollout_server_name_scope

logger = logging.getLogger(__name__)


def _resolve_response_mask(data: DataProto, *, multi_turn: bool) -> torch.Tensor:
    responses = data.batch["responses"]
    response_length = responses.size(1)

    if multi_turn and "loss_mask" in data.batch:
        return data.batch["loss_mask"][:, -response_length:]
    if "response_mask" in data.batch:
        return data.batch["response_mask"]
    if "attention_mask" not in data.batch:
        raise KeyError("Expected response_mask, loss_mask, or attention_mask in batch.")
    return data.batch["attention_mask"][:, -response_length:]


def _pad_batch_for_worker_micro_batch(
    batch: DataProto,
    *,
    worker_group: Any,
    micro_batch_size_per_gpu: Any,
) -> tuple[DataProto, int]:
    """Temporarily pad a batch for one worker-side computation."""
    try:
        world_size = int(getattr(worker_group, "world_size", 1) or 1)
    except Exception:
        world_size = 1

    try:
        micro_batch_size = int(micro_batch_size_per_gpu) if micro_batch_size_per_gpu is not None else 1
    except (TypeError, ValueError):
        micro_batch_size = 1

    size_divisor = max(1, world_size) * max(1, micro_batch_size)
    if size_divisor <= 1:
        return batch, 0

    batch, pad_size = pad_dataproto_to_divisor(batch, size_divisor)
    if pad_size > 0 and "joint_importance_weight" in batch.non_tensor_batch:
        from agentsafeevo.multi_agent_env.agent_safe_evolve.joint_training import (
            mask_joint_padding_rows,
        )

        batch = mask_joint_padding_rows(batch, pad_size)
    return batch, int(pad_size)


def _compute_and_union_with_temporary_worker_padding(
    batch: DataProto,
    *,
    worker_group: Any,
    micro_batch_size_per_gpu: Any,
    compute_output: Any,
) -> DataProto:
    """Run a worker computation on aligned shards, then restore real rows.

    Padding is an RPC/sharding detail only.  Removing it immediately after the
    returned tensors are unioned prevents synthetic rows from changing GRPO's
    advantage statistics, PPO mini-batch size, or optimizer-step count.
    """

    padded_batch, pad_size = _pad_batch_for_worker_micro_batch(
        batch,
        worker_group=worker_group,
        micro_batch_size_per_gpu=micro_batch_size_per_gpu,
    )
    worker_output = compute_output(padded_batch)
    padded_batch = padded_batch.union(worker_output)
    return unpad_dataproto(padded_batch, pad_size=pad_size)


def _resolve_batch_pad_length(
    batch_tensor: torch.Tensor,
    *,
    configured_max_length: int,
) -> int:
    """Pad to the batch-local max length for the legacy rebuild fallback."""
    try:
        current_max_length = int(batch_tensor.shape[-1])
    except Exception:
        current_max_length = int(configured_max_length)

    if current_max_length <= 0:
        current_max_length = int(configured_max_length)

    return max(1, min(int(configured_max_length), current_max_length))


def _resolve_batch_left_padded_width(
    mask_tensor: torch.Tensor,
    *,
    current_width: int,
) -> int:
    """Resolve the trailing width needed to preserve a left-padded validity mask."""
    if not torch.is_tensor(mask_tensor) or mask_tensor.dim() != 2:
        raise ValueError("Expected a rank-2 tensor mask.")

    width = max(0, min(int(current_width), int(mask_tensor.shape[-1])))
    if width <= 0:
        raise ValueError("Expected a positive current width.")

    validity_mask = mask_tensor[:, :width].to(dtype=torch.bool)
    positions = torch.arange(width, device=mask_tensor.device, dtype=torch.long).unsqueeze(0)
    first_valid_positions = torch.where(
        validity_mask,
        positions,
        torch.full_like(positions, width),
    ).amin(dim=-1)
    effective_lengths = width - first_valid_positions
    effective_width = int(effective_lengths.max().item()) if effective_lengths.numel() > 0 else 0
    return max(1, min(width, effective_width))


def _last_valid_token_positions(mask_tensor: torch.Tensor) -> torch.Tensor:
    """Return each row's last true position, or -1 when the row is empty."""
    if not torch.is_tensor(mask_tensor) or mask_tensor.dim() != 2:
        raise ValueError("Expected a rank-2 tensor mask.")
    positions = torch.arange(
        mask_tensor.shape[-1],
        device=mask_tensor.device,
        dtype=torch.long,
    ).unsqueeze(0)
    return torch.where(
        mask_tensor.to(dtype=torch.bool),
        positions,
        torch.full_like(positions, -1),
    ).amax(dim=-1)


def _resolve_batch_right_padded_width(
    mask_tensor: torch.Tensor,
    *,
    current_width: int,
) -> int:
    """Resolve width by the last valid position, preserving internal mask gaps."""
    if not torch.is_tensor(mask_tensor) or mask_tensor.dim() != 2:
        raise ValueError("Expected a rank-2 tensor mask.")
    width = max(0, min(int(current_width), int(mask_tensor.shape[-1])))
    if width <= 0:
        raise ValueError("Expected a positive current width.")
    last_positions = _last_valid_token_positions(mask_tensor[:, :width])
    effective_width = (
        int(last_positions.max().item()) + 1
        if last_positions.numel() > 0
        else 0
    )
    return max(1, min(width, effective_width))


def _trim_rectangular_batch_for_safe_evolve_update(
    batch: DataProto,
) -> bool:
    """Trim rectangular batches while preserving the rollout-provided attention mask."""
    batch_tensors = getattr(batch, "batch", None)
    if batch_tensors is None:
        return False

    try:
        prompts = batch_tensors["prompts"]
        responses = batch_tensors["responses"]
    except Exception:
        return False

    if not all(torch.is_tensor(tensor) and tensor.dim() == 2 for tensor in (prompts, responses)):
        return False
    if prompts.shape[0] != responses.shape[0]:
        return False

    original_prompt_width = int(prompts.shape[-1])
    original_response_width = int(responses.shape[-1])
    if original_prompt_width <= 0 or original_response_width <= 0:
        return False

    try:
        original_attention_mask = batch_tensors["attention_mask"]
        expected_full_width = original_prompt_width + original_response_width
        if (
            not torch.is_tensor(original_attention_mask)
            or original_attention_mask.dim() != 2
            or int(original_attention_mask.shape[0]) != int(responses.shape[0])
            or int(original_attention_mask.shape[-1]) != expected_full_width
        ):
            return False

        prompt_attention_mask = original_attention_mask[:, :original_prompt_width]
        response_attention_mask = original_attention_mask[
            :, original_prompt_width:expected_full_width
        ]
        prompt_width = _resolve_batch_left_padded_width(
            prompt_attention_mask,
            current_width=original_prompt_width,
        )
        response_width = _resolve_batch_right_padded_width(
            response_attention_mask,
            current_width=original_response_width,
        )

        if "response_mask" in batch_tensors:
            response_mask = batch_tensors["response_mask"]
            if (
                not torch.is_tensor(response_mask)
                or response_mask.dim() != 2
                or tuple(response_mask.shape) != tuple(responses.shape)
            ):
                return False
            trimmed_response_mask = response_mask[:, :response_width]
        else:
            trimmed_response_mask = response_attention_mask[:, :response_width].to(
                dtype=torch.long
            )
    except Exception:
        return False

    trimmed_prompts = prompts[:, -prompt_width:]
    trimmed_responses = responses[:, :response_width]
    attention_mask = torch.cat(
        (
            prompt_attention_mask[:, -prompt_width:],
            response_attention_mask[:, :response_width],
        ),
        dim=-1,
    )

    trimmed_loss_mask = None
    if "loss_mask" in batch_tensors:
        loss_mask = batch_tensors["loss_mask"]
        expected_width = original_prompt_width + original_response_width
        if (
            not torch.is_tensor(loss_mask)
            or loss_mask.dim() != 2
            or int(loss_mask.shape[0]) != int(prompts.shape[0])
            or int(loss_mask.shape[-1]) != expected_width
        ):
            return False
        prompt_loss_mask = loss_mask[:, :original_prompt_width][:, -prompt_width:]
        response_loss_mask = loss_mask[:, original_prompt_width:expected_width][:, :response_width]
        trimmed_loss_mask = torch.cat((prompt_loss_mask, response_loss_mask), dim=-1)

    input_ids = torch.cat((trimmed_prompts, trimmed_responses), dim=-1)
    position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

    batch_tensors["prompts"] = trimmed_prompts
    batch_tensors["responses"] = trimmed_responses
    batch_tensors["input_ids"] = input_ids
    batch_tensors["attention_mask"] = attention_mask
    batch_tensors["position_ids"] = position_ids
    batch_tensors["response_mask"] = trimmed_response_mask
    if trimmed_loss_mask is not None:
        batch_tensors["loss_mask"] = trimmed_loss_mask
    return True


def _rebuild_padded_batch_for_safe_evolve_update(
    batch: DataProto,
    *,
    pad_token_id: int,
    max_prompt_length: int,
    max_response_length: int,
) -> None:
    """Rebuild irregular batches while preserving rollout attention-mask semantics."""
    if "attention_mask" not in batch.batch.keys():
        raise KeyError("safe-evolve update requires the rollout attention_mask")

    prompt_attention_masks = []
    response_attention_masks = []
    for prompt_tensor, response_tensor, full_attention_mask in zip(
        batch.batch["prompts"],
        batch.batch["responses"],
        batch.batch["attention_mask"],
        strict=True,
    ):
        if not all(
            torch.is_tensor(tensor) and tensor.dim() == 1
            for tensor in (prompt_tensor, response_tensor, full_attention_mask)
        ):
            raise ValueError("Expected rank-1 prompt, response, and attention-mask rows.")
        prompt_len = int(prompt_tensor.shape[-1])
        response_len = int(response_tensor.shape[-1])
        if int(full_attention_mask.shape[-1]) != prompt_len + response_len:
            raise ValueError(
                "Rollout attention-mask width must equal prompt width plus response width."
            )
        prompt_attention_masks.append(full_attention_mask[:prompt_len])
        response_attention_masks.append(
            full_attention_mask[prompt_len : prompt_len + response_len]
        )

    prompts_batch = torch.nn.utils.rnn.pad_sequence(
        [torch.flip(i, dims=[0]) for i in batch.batch["prompts"]],
        batch_first=True,
        padding_value=pad_token_id,
    ).flip(dims=[1])
    responses_batch = torch.nn.utils.rnn.pad_sequence(
        [i for i in batch.batch["responses"]],
        batch_first=True,
        padding_value=pad_token_id,
    )
    prompt_attention_mask_batch = torch.nn.utils.rnn.pad_sequence(
        [torch.flip(mask, dims=[0]) for mask in prompt_attention_masks],
        batch_first=True,
        padding_value=0,
    ).flip(dims=[1])
    response_attention_mask_batch = torch.nn.utils.rnn.pad_sequence(
        response_attention_masks,
        batch_first=True,
        padding_value=0,
    )

    if "response_mask" in batch.batch.keys():
        response_mask_batch = torch.nn.utils.rnn.pad_sequence(
            [i for i in batch.batch["response_mask"]],
            batch_first=True,
            padding_value=0,
        )
    else:
        response_mask_batch = None

    loss_mask_batch = None
    if "loss_mask" in batch.batch.keys():
        prompt_loss_masks = []
        response_loss_masks = []
        for prompt_tensor, response_tensor, full_loss_mask in zip(
            batch.batch["prompts"],
            batch.batch["responses"],
            batch.batch["loss_mask"],
        ):
            prompt_len = int(prompt_tensor.shape[-1])
            response_len = int(response_tensor.shape[-1])
            prompt_loss_masks.append(full_loss_mask[:prompt_len])
            response_loss_masks.append(full_loss_mask[prompt_len : prompt_len + response_len])

        prompt_loss_mask_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(mask, dims=[0]) for mask in prompt_loss_masks],
            batch_first=True,
            padding_value=0,
        ).flip(dims=[1])
        response_loss_mask_batch = torch.nn.utils.rnn.pad_sequence(
            [mask for mask in response_loss_masks],
            batch_first=True,
            padding_value=0,
        )

    prompt_pad_length = _resolve_batch_pad_length(
        prompts_batch,
        configured_max_length=max_prompt_length,
    )
    response_pad_length = _resolve_batch_pad_length(
        responses_batch,
        configured_max_length=max_response_length,
    )

    prompts_batch = pad_sequence_to_length(
        prompts_batch,
        prompt_pad_length,
        pad_token_id,
        left_pad=True,
    )
    responses_batch = pad_sequence_to_length(
        responses_batch,
        response_pad_length,
        pad_token_id,
        left_pad=False,
    )
    prompt_attention_mask_batch = pad_sequence_to_length(
        prompt_attention_mask_batch,
        prompt_pad_length,
        0,
        left_pad=True,
    )
    response_attention_mask_batch = pad_sequence_to_length(
        response_attention_mask_batch,
        response_pad_length,
        0,
        left_pad=False,
    )
    if response_mask_batch is not None:
        response_mask_batch = pad_sequence_to_length(
            response_mask_batch,
            response_pad_length,
            0,
            left_pad=False,
        )
    if "loss_mask" in batch.batch.keys():
        prompt_loss_mask_batch = pad_sequence_to_length(
            prompt_loss_mask_batch,
            prompt_pad_length,
            0,
            left_pad=True,
        )
        response_loss_mask_batch = pad_sequence_to_length(
            response_loss_mask_batch,
            response_pad_length,
            0,
            left_pad=False,
        )
        loss_mask_batch = torch.cat((prompt_loss_mask_batch, response_loss_mask_batch), dim=1)

    input_ids_batch = torch.cat([prompts_batch, responses_batch], dim=1)
    attention_mask_batch = torch.cat(
        [prompt_attention_mask_batch, response_attention_mask_batch],
        dim=1,
    )
    position_ids = (torch.cumsum(attention_mask_batch, dim=1) - 1) * attention_mask_batch

    batch.batch["prompts"] = prompts_batch
    batch.batch["responses"] = responses_batch
    batch.batch["input_ids"] = input_ids_batch
    batch.batch["attention_mask"] = attention_mask_batch
    batch.batch["position_ids"] = position_ids
    if loss_mask_batch is not None:
        batch.batch["loss_mask"] = loss_mask_batch
    if response_mask_batch is None:
        response_mask_batch = response_attention_mask_batch.to(attention_mask_batch.dtype)
    batch.batch["response_mask"] = response_mask_batch

def _resolve_effective_ppo_mini_batch_size(
    *,
    configured_mini_batch_size: int,
    rollout_n: int,
    actual_global_batch_size: int,
    actor_dp_size: int,
) -> int:
    """Resolve the effective PPO mini-batch size for the current actor update.

    The configured actor mini-batch size is expressed before rollout-group expansion,
    so we scale it by ``rollout_n`` to obtain the target trajectory mini-batch size.
    When filtering reduces the number of retained samples, we keep that target when
    possible and allow the final mini-batch to be smaller instead of collapsing the
    whole update into a single giant batch.
    """
    actor_dp_size = max(1, int(actor_dp_size))
    actual_global_batch_size = max(0, int(actual_global_batch_size))
    configured_mini_batch_size = max(1, int(configured_mini_batch_size))
    rollout_n = max(1, int(rollout_n))

    if actual_global_batch_size == 0:
        return actor_dp_size

    target_mini_batch_size = configured_mini_batch_size * rollout_n
    capped_target = min(target_mini_batch_size, actual_global_batch_size)
    adjusted_mini_batch_size = max(actor_dp_size, (capped_target // actor_dp_size) * actor_dp_size)
    return min(adjusted_mini_batch_size, actual_global_batch_size)


def _run_actor_update(ppo_trainer: Any, batch: DataProto, *, multi_turn: bool) -> DataProto:
    if not hasattr(batch, "to_tensordict"):
        return ppo_trainer.actor_rollout_wg.update_actor(batch)

    from verl.trainer.distillation.losses import is_distillation_enabled
    from verl.utils import tensordict_utils as tu
    from verl.utils.py_functional import rename_dict
    from verl.workers.utils.padding import left_right_2_no_padding

    rollout_config = ppo_trainer.config.actor_rollout_ref.rollout
    batch.meta_info["multi_turn"] = multi_turn
    batch.meta_info["temperature"] = rollout_config.temperature

    batch_td = batch.to_tensordict()
    batch_td = left_right_2_no_padding(batch_td)

    calculate_entropy = ppo_trainer.config.actor_rollout_ref.actor.calculate_entropy or (
        ppo_trainer.config.actor_rollout_ref.actor.entropy_coeff != 0.0
    )
    distillation_config = None
    if hasattr(ppo_trainer.config, "get"):
        distillation_config = ppo_trainer.config.get("distillation")
    elif hasattr(ppo_trainer.config, "distillation"):
        distillation_config = ppo_trainer.config.distillation
    distillation_runtime_config = getattr(ppo_trainer, "distillation_config", None)
    distillation_use_topk = (
        distillation_runtime_config.distillation_loss.loss_settings.use_topk
        if distillation_runtime_config is not None and is_distillation_enabled(distillation_config)
        else False
    )
    actual_global_batch_size = int(batch_td.batch_size[0])
    actor_dp_size = 1
    try:
        actor_dp_size = int(ppo_trainer.actor_rollout_wg.world_size)
    except Exception:
        actor_dp_size = 1
    adjusted_mini_batch_size = _resolve_effective_ppo_mini_batch_size(
        configured_mini_batch_size=ppo_trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size,
        rollout_n=ppo_trainer.config.actor_rollout_ref.rollout.n,
        actual_global_batch_size=actual_global_batch_size,
        actor_dp_size=actor_dp_size,
    )
    ppo_epochs = ppo_trainer.config.actor_rollout_ref.actor.ppo_epochs
    seed = ppo_trainer.config.actor_rollout_ref.actor.data_loader_seed
    shuffle = ppo_trainer.config.actor_rollout_ref.actor.shuffle

    tu.assign_non_tensor(
        batch_td,
        calculate_entropy=calculate_entropy,
        distillation_use_topk=distillation_use_topk,
        global_batch_size=actual_global_batch_size,
        mini_batch_size=adjusted_mini_batch_size,
        epochs=ppo_epochs,
        seed=seed,
        dataloader_kwargs={"shuffle": shuffle},
        compute_loss=True,
    )

    actor_output = ppo_trainer.actor_rollout_wg.update_actor(batch_td)
    actor_output = tu.get(actor_output, "metrics")
    actor_output = rename_dict(actor_output, "actor/")
    if "actor/mfu" in actor_output:
        actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")
    return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})


def _load_joint_training_module():
    """Load the optional joint-training helper only for joint batches."""

    from agentsafeevo.multi_agent_env.agent_safe_evolve import joint_training

    return joint_training


def _apply_joint_importance_after_native_advantage(
    batch: DataProto,
) -> DataProto:
    """Apply joint importance to both roles without changing ordinary PPO batches."""

    meta_info = getattr(batch, "meta_info", None)
    if not isinstance(meta_info, dict):
        return batch
    role = str(meta_info.get("joint_training_role", "") or "").strip().lower()
    if role not in {"attacker", "defender"}:
        return batch

    joint_training = _load_joint_training_module()
    return joint_training.apply_joint_importance_to_advantages(batch, role=role)


def _compute_native_advantage_for_policy_update(batch: DataProto, **kwargs) -> DataProto:
    """Run the configured estimator, then apply the optional joint-only hook."""

    batch = compute_advantage(batch, **kwargs)
    return _apply_joint_importance_after_native_advantage(batch)


def apply_kl_penalty(
    data: DataProto,
    kl_ctrl: core_algos.AdaptiveKLController,
    kl_penalty: str = "kl",
    multi_turn: bool = False,
):
    response_mask = _resolve_response_mask(data, multi_turn=multi_turn)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"],
        data.batch["ref_log_prob"],
        kl_penalty=kl_penalty,
    )
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld
    current_kl = masked_mean(kld, mask=response_mask, axis=-1)
    current_kl = torch.mean(current_kl, dim=0).item()

    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {
        "actor/reward_kl_penalty": current_kl,
        "actor/reward_kl_penalty_coeff": beta,
    }
    return data, metrics


class MultiAgentsPPOTrainer:
    def __init__(
        self,
        config,
        role_worker_mapping: dict[Role, WorkerType],
        tokenizer_dict=None,
        resource_pool_manager: ResourcePoolManager = None,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        agent_policy_mapping: dict = None,
        processor_dict=None,
        runtime_bundle_dict=None,
    ):
        self.config = config
        self.runtime_bundle_dict = runtime_bundle_dict or {}
        if tokenizer_dict is None:
            tokenizer_dict = {
                model_name: bundle.tokenizer for model_name, bundle in self.runtime_bundle_dict.items()
            }
        if processor_dict is None:
            processor_dict = {
                model_name: bundle.processor
                for model_name, bundle in self.runtime_bundle_dict.items()
                if getattr(bundle, "processor", None) is not None
            }
        if resource_pool_manager is None:
            resource_pool_manager = [
                bundle.resource_pool_manager for bundle in self.runtime_bundle_dict.values()
            ]
        self.processor_dict = processor_dict or {}
        self.tokenizer_dict = tokenizer_dict or {}
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.ray_worker_group_cls = ray_worker_group_cls
        
        # Initialize basic attributes
        self.env_success_rate = 0.0
        self.llm_servers = []
        self.ppo_trainer_config_dict = {}
        self.rollout_sample_dict = {}
        self.ppo_trainer_dict = {}
        self.agent_policy_mapping = agent_policy_mapping
        self.agent_lora_mapping = {}
        self.lora_differ_mode = False
        self.lora_num = 1
        # Control variable: whether to use LoRA for generation (False initially for base model)
        self.use_lora_for_generation = False

        # Read agent_untrained configuration
        self.agent_untrained = []
        if hasattr(config, 'multi_agent_interaction') and hasattr(config.multi_agent_interaction, 'agent_untrained'):
            self.agent_untrained = config.multi_agent_interaction.agent_untrained
            colorful_print(f"Agents excluded from training: {self.agent_untrained}", "yellow")

        if config.specialization =="lora":
            self.lora_num = len(self.agent_policy_mapping)
            self.lora_differ_mode = True
            for agent_idx, agent_name in enumerate(self.agent_policy_mapping.keys()):
                    lora_id = agent_idx+1  # Use integer ID directly ( 1, 2, ...)
                    self.agent_lora_mapping[agent_name] = lora_id

        # Step 2: Initialize PPO trainers based on specialization
        self._initialize_ppo_trainers()

    async def _generate_rollouts_with_session_cleanup(self, *, rollout_mode: str):
        try:
            return await self.agent_execution_engine.generate_multiple_rollouts_concurrent(
                self.agent_execution_engine.env_idx_list,
                rollout_mode=rollout_mode,
            )
        finally:
            try:
                from agentsafeevo.trainer.async_generate import cleanup_shared_session

                await cleanup_shared_session()
            except Exception as exc:
                colorful_print(
                    f"Warning: failed to clean up aiohttp shared session after rollout generation: "
                    f"{type(exc).__name__}: {exc}",
                    "yellow",
                )

    def _run_rollout_generation(self, *, rollout_mode: str):
        # Close the shared aiohttp session before asyncio.run() tears down the loop.
        return asyncio.run(self._generate_rollouts_with_session_cleanup(rollout_mode=rollout_mode))

    def _sleep_rollout_replicas_after_generation(self) -> None:
        """Mirror standard verl training lifecycle: sleep rollout replicas after generation."""
        for trainer in self.ppo_trainer_dict.values():
            checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
            if checkpoint_manager is None:
                continue
            checkpoint_manager.sleep_replicas()

    def _initialize_ppo_trainers(self):
        if self.config.specialization != "full":
            raise NotImplementedError("AgentSafeEvo supports full-model training only.")
        self._create_multiple_ppo_trainers()

    @staticmethod
    def _maybe_set_rollout_field(rollout_cfg, field_name, value):
        try:
            if field_name in rollout_cfg:
                rollout_cfg[field_name] = value
                return True
        except Exception:
            pass

        try:
            getattr(rollout_cfg, field_name)
        except Exception:
            return False

        setattr(rollout_cfg, field_name, value)
        return True

    @staticmethod
    def _build_rollout_server_name_scope(experiment_name: Any, model_name: Any) -> str:
        sanitized_experiment_name = sanitize_rollout_server_name_scope(experiment_name, fallback="trainer")
        sanitized_model_name = sanitize_rollout_server_name_scope(model_name, fallback="model")
        return f"{sanitized_experiment_name}_{sanitized_model_name}"

    @staticmethod
    def _inject_rollout_scope_field(rollout_cfg, field_name: str, value: Any) -> bool:
        try:
            if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(rollout_cfg):
                with open_dict(rollout_cfg):
                    rollout_cfg[field_name] = value
                return True
        except Exception:
            pass
        return MultiAgentsPPOTrainer._maybe_set_rollout_field(rollout_cfg, field_name, value)

    def _configure_rollout_server_name_scope(self, ppo_config, model_name: str) -> None:
        if len(getattr(self.config, "models", {})) <= 1:
            return
        rollout_cfg = ppo_config.actor_rollout_ref.rollout
        trainer_cfg = getattr(ppo_config, "trainer", None)
        experiment_name = getattr(trainer_cfg, "experiment_name", None)
        if experiment_name is None and hasattr(self.config, "training"):
            experiment_name = getattr(self.config.training, "experiment_name", None)
        server_name_scope = self._build_rollout_server_name_scope(experiment_name, model_name)
        self._inject_rollout_scope_field(rollout_cfg, "server_name_scope", server_name_scope)

    def _configure_rollout_lora_runtime(self, ppo_config, *, lora_rank: int):
        rollout_cfg = ppo_config.actor_rollout_ref.rollout
        enable_lora = lora_rank > 0

        self._maybe_set_rollout_field(rollout_cfg, "enable_lora", enable_lora)
        self._maybe_set_rollout_field(
            rollout_cfg,
            "max_loras",
            self.lora_num if enable_lora and hasattr(self, "lora_num") else 0,
        )
        self._maybe_set_rollout_field(rollout_cfg, "max_lora_rank", lora_rank if enable_lora else 0)

    def _uses_model_local_safe_evolve_config(self) -> bool:
        return getattr(self.config, "workflow_type", "turn") == "safe_evolve"

    @staticmethod
    def _clone_cfg_value(value: Any) -> Any:
        try:
            if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(value):
                return OmegaConf.create(OmegaConf.to_container(value, resolve=False))
        except Exception:
            pass
        return deepcopy(value)

    @staticmethod
    def _set_cfg_field(cfg_obj: Any, field_name: str, value: Any) -> None:
        try:
            if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(cfg_obj):
                with open_dict(cfg_obj):
                    cfg_obj[field_name] = value
                return
        except Exception:
            pass
        if isinstance(cfg_obj, dict):
            cfg_obj[field_name] = value
            return
        setattr(cfg_obj, field_name, value)

    @staticmethod
    def _get_cfg_field(cfg_obj: Any, field_name: str) -> Any:
        if isinstance(cfg_obj, dict):
            return cfg_obj[field_name]
        return getattr(cfg_obj, field_name)

    @staticmethod
    def _get_optional_cfg_field(cfg_obj: Any, field_name: str, default: Any = None) -> Any:
        if cfg_obj is None:
            return default
        if isinstance(cfg_obj, dict):
            return cfg_obj.get(field_name, default)
        try:
            return getattr(cfg_obj, field_name)
        except AttributeError:
            return default

    @staticmethod
    def _coerce_bool_cfg_value(value: Any, *, default: bool = False) -> bool:
        if value is None:
            return bool(default)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off", ""}:
                return False
        return bool(value)

    @classmethod
    def _normalize_policy_name_filter(cls, raw_value: Any) -> set[str] | None:
        if raw_value is None:
            return None

        if isinstance(raw_value, str):
            normalized = raw_value.strip()
            if not normalized or normalized.lower() in {"all", "none", "null"}:
                return None
            items = normalized.split(",")
        else:
            try:
                items = list(raw_value)
            except TypeError:
                items = [raw_value]

        normalized_items = {str(item).strip() for item in items if str(item).strip()}
        return normalized_items

    def _checkpoint_policy_name_filter(self) -> set[str] | None:
        trainer_cfg = self._get_optional_cfg_field(getattr(self, "config", None), "trainer")
        raw_value = self._get_optional_cfg_field(trainer_cfg, "checkpoint_policy_names")
        if raw_value is None:
            raw_value = self._get_optional_cfg_field(trainer_cfg, "checkpoint_save_policy_names")
        return self._normalize_policy_name_filter(raw_value)

    def _partial_policy_resume_enabled(self) -> bool:
        trainer_cfg = self._get_optional_cfg_field(getattr(self, "config", None), "trainer")
        return self._coerce_bool_cfg_value(
            self._get_optional_cfg_field(trainer_cfg, "allow_partial_policy_resume"),
            default=False,
        )

    @staticmethod
    def _iter_cfg_field_names(cfg_obj: Any) -> list[str]:
        if cfg_obj is None:
            return []
        if isinstance(cfg_obj, dict):
            return list(cfg_obj.keys())
        keys = getattr(cfg_obj, "keys", None)
        if callable(keys):
            try:
                return list(keys())
            except TypeError:
                return []
        return []

    def _sync_shared_safe_evolve_config(self, ppo_config) -> None:
        if not self._uses_model_local_safe_evolve_config():
            return

        shared_algorithm = getattr(self.config, "algorithm", None)
        if shared_algorithm is not None:
            ppo_algorithm = getattr(ppo_config, "algorithm", None)
            if ppo_algorithm is None:
                self._set_cfg_field(ppo_config, "algorithm", self._clone_cfg_value(shared_algorithm))
            else:
                for field_name in self._iter_cfg_field_names(shared_algorithm):
                    self._set_cfg_field(
                        ppo_algorithm,
                        field_name,
                        self._clone_cfg_value(self._get_cfg_field(shared_algorithm, field_name)),
                    )

        shared_data = getattr(self.config, "data", None)
        ppo_data = getattr(ppo_config, "data", None)
        if shared_data is not None and ppo_data is not None:
            for field_name in ("train_batch_size",):
                if hasattr(shared_data, field_name) or (isinstance(shared_data, dict) and field_name in shared_data):
                    self._set_cfg_field(
                        ppo_data,
                        field_name,
                        self._clone_cfg_value(self._get_cfg_field(shared_data, field_name)),
                    )

        shared_trainer = getattr(self.config, "trainer", None)
        ppo_trainer_cfg = getattr(ppo_config, "trainer", None)
        if shared_trainer is not None and ppo_trainer_cfg is not None:
            trainer_field_names = (
                "project_name",
                "experiment_name",
                "logger",
                "total_training_steps",
                "nnodes",
                "n_gpus_per_node",
                "save_freq",
                "test_freq",
                "critic_warmup",
                "val_before_train",
                "ray_wait_register_center_timeout",
                "validation_data_dir",
                "default_local_dir",
                "default_hdfs_dir",
                "max_actor_ckpt_to_keep",
            )
            for field_name in trainer_field_names:
                if hasattr(shared_trainer, field_name) or (
                    isinstance(shared_trainer, dict) and field_name in shared_trainer
                ):
                    self._set_cfg_field(
                        ppo_trainer_cfg,
                        field_name,
                        self._clone_cfg_value(self._get_cfg_field(shared_trainer, field_name)),
                    )




    @staticmethod
    def _append_checkpoint_namespace(base_dir, namespace):
        if not base_dir:
            return base_dir
        base_dir = str(base_dir)
        namespace = str(namespace)
        normalized_base_dir = os.path.normpath(base_dir)
        if os.path.basename(normalized_base_dir) == namespace:
            return base_dir
        return os.path.join(base_dir, namespace)

    def _configure_model_checkpoint_paths(self, ppo_config, model_name):
        trainer_cfg = getattr(ppo_config, "trainer", None)
        if trainer_cfg is None:
            return

        checkpoint_dir = getattr(ppo_config, "checkpoint_dir", None)
        trainer_default_local_dir = getattr(trainer_cfg, "default_local_dir", None)
        if checkpoint_dir:
            if trainer_default_local_dir and os.path.normpath(str(checkpoint_dir)) != os.path.normpath(
                str(trainer_default_local_dir)
            ):
                logger.warning(
                    "Model %s sets both checkpoint_dir=%s and trainer.default_local_dir=%s; "
                    "checkpoint_dir takes precedence for verl 0.8 compatibility.",
                    model_name,
                    checkpoint_dir,
                    trainer_default_local_dir,
                )
            mapped_local_dir = checkpoint_dir
        else:
            mapped_local_dir = getattr(getattr(self.config, "training", None), "model_checkpoints_dir", None)
            if not mapped_local_dir:
                mapped_local_dir = trainer_default_local_dir

        if mapped_local_dir:
            if checkpoint_dir:
                trainer_cfg.default_local_dir = mapped_local_dir
            else:
                trainer_cfg.default_local_dir = self._append_checkpoint_namespace(mapped_local_dir, model_name)

        base_hdfs_dir = getattr(trainer_cfg, "default_hdfs_dir", None)
        if base_hdfs_dir:
            trainer_cfg.default_hdfs_dir = self._append_checkpoint_namespace(base_hdfs_dir, model_name)

    @staticmethod
    def _merge_trainer_metrics_for_logging(
        metrics: Dict[str, Any],
        *,
        model_name: str,
        trainer_metrics: Dict[str, Any] | None,
    ) -> None:
        if not trainer_metrics:
            return
        for metric_name, metric_value in trainer_metrics.items():
            metrics[f"{model_name}_{metric_name}"] = metric_value

    @staticmethod
    def _build_step_metric_summary(
        metrics: Dict[str, Any],
        *,
        model_names: list[str],
    ) -> str:
        def _format_metric(value: Any) -> str | None:
            tensor_type = getattr(torch, "Tensor", None)
            if tensor_type is not None and isinstance(value, tensor_type):
                if value.numel() == 0:
                    return None
                value = value.detach().float().mean().item()
            ndarray_type = getattr(np, "ndarray", None)
            if ndarray_type is not None and isinstance(value, ndarray_type):
                if value.size == 0:
                    return None
                value = float(value.astype(np.float64).mean())
            elif isinstance(value, (list, tuple)):
                if not value:
                    return None
                value = float(np.asarray(value, dtype=np.float64).mean())
            number_type = getattr(np, "number", ())
            if not isinstance(value, (int, float, number_type)):
                return None
            return f"{float(value):.4f}"

        summary_chunks = []
        for model_name in model_names:
            model_parts = []
            metric_specs = [
                ("actor/pg_loss", "pg_loss"),
                ("actor/kl_loss", "kl_loss"),
                ("actor/reward_kl_penalty", "reward_kl"),
            ]
            for metric_key, label in metric_specs:
                formatted = _format_metric(metrics.get(f"{model_name}_{metric_key}"))
                if formatted is not None:
                    model_parts.append(f"{label}={formatted}")

            entropy_value = metrics.get(f"{model_name}_actor/entropy_loss")
            formatted_entropy = _format_metric(entropy_value)
            if formatted_entropy is not None:
                model_parts.append(f"entropy={formatted_entropy}")

            if model_parts:
                summary_chunks.append(f"{model_name}: " + ", ".join(model_parts))
        return " | ".join(summary_chunks)

    def _create_multiple_ppo_trainers(self):
        """Create multiple PPO trainers for full/other specialization modes"""
        config = self.config
        
        for i, (model_key, model_config) in enumerate(config.models.items()):
            model_name = model_config.name
            
            if not hasattr(model_config, 'ppo_trainer_config'):
                continue
            
            ppo_config = model_config.ppo_trainer_config
            self._sync_shared_safe_evolve_config(ppo_config)
            self.ppo_trainer_config_dict[model_name] = ppo_config
            ppo_config.actor_rollout_ref.model.lora_rank = config.get("lora_rank", 0)
            ppo_config.actor_rollout_ref.model.lora_alpha = config.get("lora_alpha", 16)
            if not self._uses_model_local_safe_evolve_config():
                ppo_config.data["train_batch_size"] = config.training.train_batch_size
                if hasattr(config.training, "project_name"):
                    ppo_config.trainer.project_name = config.training.project_name
                ppo_config.trainer.experiment_name = config.training.experiment_name
            self._configure_rollout_server_name_scope(ppo_config, model_name)
            self._configure_model_checkpoint_paths(ppo_config, model_name)
            runtime_bundle = getattr(self, "runtime_bundle_dict", {}).get(model_name)
            
            if ppo_config.actor_rollout_ref.model.lora_rank > 0:
                self._configure_rollout_lora_runtime(
                    ppo_config,
                    lora_rank=config.get("lora_rank", 0),
                )
            else:
                self._configure_rollout_lora_runtime(ppo_config, lora_rank=0)
            
            ppo_trainer = RayPPOTrainer(
                config=ppo_config,
                tokenizer=self.tokenizer_dict[model_name],
                processor=getattr(self, "processor_dict", {}).get(model_name),
                role_worker_mapping=self.role_worker_mapping,
                resource_pool_manager=(
                    runtime_bundle.resource_pool_manager if runtime_bundle is not None else self.resource_pool_manager[i]
                ),
                ray_worker_group_cls=(
                    runtime_bundle.ray_worker_group_cls if runtime_bundle is not None else self.ray_worker_group_cls
                ),
                train_dataset=getattr(runtime_bundle, "train_dataset", None),
                val_dataset=getattr(runtime_bundle, "val_dataset", None),
                collate_fn=getattr(runtime_bundle, "collate_fn", None),
                train_sampler=getattr(runtime_bundle, "train_sampler", None),
            )
            ppo_trainer.global_steps = 0
            
            self.ppo_trainer_dict[model_name] = ppo_trainer







    def init_workers(self):
  
     
        colorful_print("Initializing workers for all PPO trainers...", "cyan")
        if not self.ppo_trainer_dict:
            colorful_print("No PPO trainers to initialize", "yellow")
            return

        if self.lora_differ_mode or self.lora_num != 1:
            raise NotImplementedError(
                "Upstream verl migration only supports safe_evolve full-model training with lora_rank=0."
            )

        colorful_print(f"Initializing {len(self.ppo_trainer_dict)} trainers sequentially (each trainer spawns workers in parallel)...", "blue")
        
        for idx, (model_name, trainer) in enumerate(self.ppo_trainer_dict.items(), 1):
            colorful_print(f"[{idx}/{len(self.ppo_trainer_dict)}] Initializing workers for: {model_name}", "blue")
            trainer.init_workers()
            colorful_print(f"✓ [{idx}/{len(self.ppo_trainer_dict)}] Successfully initialized: {model_name}", "green")
        
        colorful_print(f"All {len(self.ppo_trainer_dict)} trainers initialized successfully!", "green")
        


    def _update_parameters(self, batch, ppo_trainer, timing_raw):


        # Initialize metrics dictionary if not exists
        if not hasattr(batch, 'meta_info'):
            batch.meta_info = {}
        if 'metrics' not in batch.meta_info:
            batch.meta_info['metrics'] = {}

        # Filter out data from untrained agents
        if self.agent_untrained and len(self.agent_untrained) > 0:
            if 'agent_name' in batch.non_tensor_batch:
                agent_names = batch.non_tensor_batch['agent_name']
                # Keep only samples from agents that are not in agent_untrained list
                keep_indices = [i for i, name in enumerate(agent_names) if name not in self.agent_untrained]

                if len(keep_indices) < len(agent_names):
                    colorful_print(f"Filtering training data: keeping {len(keep_indices)}/{len(agent_names)} samples (excluding agents: {self.agent_untrained})", "yellow")
                    batch = batch.select_idxs(keep_indices)

                    # If all samples are filtered out, return early
                    if len(keep_indices) == 0:
                        colorful_print("Warning: All samples filtered out, skipping parameter update", "red")
                        return batch

        multi_turn = "loss_mask" in batch.batch.keys()
        trainer_max_prompt_length = resolve_ppo_max_prompt_length(ppo_trainer.config)
        trainer_max_response_length = resolve_ppo_max_response_length(ppo_trainer.config)
        batch_trimmed = _trim_rectangular_batch_for_safe_evolve_update(
            batch,
        )
        if not batch_trimmed:
            _rebuild_padded_batch_for_safe_evolve_update(
                batch,
                pad_token_id=ppo_trainer.tokenizer.pad_token_id,
                max_prompt_length=trainer_max_prompt_length,
                max_response_length=trainer_max_response_length,
            )
        # compute global_valid tokens
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

        # Add reward tensor calculation
        reward_tensor = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
        
        responses_batch = batch.batch["responses"]
        response_attention_mask = batch.batch["attention_mask"][
            :, -responses_batch.shape[-1] :
        ].to(dtype=torch.bool)
        last_valid_positions = _last_valid_token_positions(response_attention_mask)
        valid_sequences_mask = last_valid_positions >= 0
        
        if valid_sequences_mask.any():
            valid_batch_indices = torch.where(valid_sequences_mask)[0]
            valid_last_positions = last_valid_positions[valid_batch_indices]
            
            # Get rewards for valid sequences
            rewards_tensor = torch.tensor([batch.non_tensor_batch["reward"][i] for i in valid_batch_indices.tolist()], 
                                        dtype=torch.float32, device=reward_tensor.device)
            
            # Place rewards at the last valid token position for each sequence
            reward_tensor[valid_batch_indices, valid_last_positions] = rewards_tensor

        batch.batch["token_level_scores"] = reward_tensor
        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

        # FSDP log-prob/value paths read temperature from DataProto.meta_info via to_tensordict().
        batch.meta_info["temperature"] = ppo_trainer.config.actor_rollout_ref.rollout.temperature


        # recompute old_log_probs
        with simple_timer("old_log_prob", timing_raw):
            def _compute_old_log_prob(candidate_batch):
                if hasattr(ppo_trainer, "_compute_old_log_prob"):
                    old_log_prob, _ = ppo_trainer._compute_old_log_prob(candidate_batch)
                    return old_log_prob
                return ppo_trainer.actor_rollout_wg.compute_log_prob(candidate_batch)

            batch = _compute_and_union_with_temporary_worker_padding(
                batch,
                worker_group=getattr(ppo_trainer, "actor_rollout_wg", None),
                micro_batch_size_per_gpu=getattr(
                    ppo_trainer.config.actor_rollout_ref.rollout,
                    "log_prob_micro_batch_size_per_gpu",
                    None,
                ),
                compute_output=_compute_old_log_prob,
            )


        # Compute reference log_prob if needed for KL loss or KL in reward
        need_ref_log_prob = ppo_trainer.use_reference_policy or ppo_trainer.config.algorithm.use_kl_in_reward
        if need_ref_log_prob:
            # compute reference log_prob
            with simple_timer("ref", timing_raw):
                ref_worker_group = (
                    getattr(ppo_trainer, "actor_rollout_wg", None)
                    if getattr(ppo_trainer, "ref_in_actor", False)
                    else getattr(ppo_trainer, "ref_policy_wg", None)
                )
                ref_log_prob_micro_batch_size_per_gpu = getattr(
                    ppo_trainer.config.actor_rollout_ref.rollout,
                    "log_prob_micro_batch_size_per_gpu",
                    None,
                )
                if not getattr(ppo_trainer, "ref_in_actor", False):
                    ref_log_prob_micro_batch_size_per_gpu = getattr(
                        ppo_trainer.config.actor_rollout_ref.ref,
                        "log_prob_micro_batch_size_per_gpu",
                        ref_log_prob_micro_batch_size_per_gpu,
                    )
                def _compute_ref_log_prob(candidate_batch):
                    if hasattr(ppo_trainer, "_compute_ref_log_prob"):
                        return ppo_trainer._compute_ref_log_prob(candidate_batch)
                    if not ppo_trainer.ref_in_actor:
                        return ppo_trainer.ref_policy_wg.compute_ref_log_prob(candidate_batch)
                    return ppo_trainer.actor_rollout_wg.compute_ref_log_prob(candidate_batch)

                batch = _compute_and_union_with_temporary_worker_padding(
                    batch,
                    worker_group=ref_worker_group,
                    micro_batch_size_per_gpu=ref_log_prob_micro_batch_size_per_gpu,
                    compute_output=_compute_ref_log_prob,
                )

            # compute values
        if ppo_trainer.use_critic:
            with simple_timer("values", timing_raw):
                if hasattr(ppo_trainer, "_compute_values"):
                    values = ppo_trainer._compute_values(batch)
                else:
                    values = ppo_trainer.critic_wg.compute_values(batch)
                batch = batch.union(values)

        # Apply KL penalty to rewards if enabled
        if ppo_trainer.config.algorithm.use_kl_in_reward:
            with simple_timer("kl_penalty", timing_raw):
                # Get or create KL controller
                if not hasattr(ppo_trainer, 'kl_ctrl_in_reward'):
                    ppo_trainer.kl_ctrl_in_reward = core_algos.get_kl_controller(
                        ppo_trainer.config.algorithm.kl_ctrl
                    )
                batch, kl_metrics = apply_kl_penalty(
                    batch,
                    kl_ctrl=ppo_trainer.kl_ctrl_in_reward,
                    kl_penalty=ppo_trainer.config.algorithm.kl_penalty,
                    multi_turn=multi_turn,
                )
                batch.meta_info["metrics"].update(kl_metrics)
                colorful_print(f"Applied KL penalty: {kl_metrics}", "cyan")

        with simple_timer("adv", timing_raw):

            # compute advantages, executed on the driver process

            norm_adv_by_std_in_grpo = ppo_trainer.config.algorithm.get(
                "norm_adv_by_std_in_grpo", True
            )  # GRPO adv normalization factor

            batch = _compute_native_advantage_for_policy_update(
                batch,
                adv_estimator=ppo_trainer.config.algorithm.adv_estimator,
                gamma=ppo_trainer.config.algorithm.gamma,
                lam=ppo_trainer.config.algorithm.lam,
                num_repeat=ppo_trainer.config.actor_rollout_ref.rollout.n,
                multi_turn=multi_turn,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=ppo_trainer.config.algorithm,
            )

        # update critic
        if ppo_trainer.use_critic:
            with simple_timer("update_critic", timing_raw):
                critic_output = ppo_trainer.critic_wg.update_critic(batch)
            critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
            batch.meta_info["metrics"].update(critic_output_metrics)

      
        # update actor
        with simple_timer("update_actor", timing_raw):
            batch.meta_info["multi_turn"] = multi_turn
            
            if self.lora_differ_mode:
                agent_names = batch.non_tensor_batch['agent_name']
                unique_agents = sorted(set(agent_names))

                # Filter out untrained agents from unique_agents list
                if self.agent_untrained:
                    unique_agents = [agent for agent in unique_agents if agent not in self.agent_untrained]
                    if len(unique_agents) < len(set(agent_names)):
                        colorful_print(f"LoRA mode: Excluding untrained agents {self.agent_untrained} from training", "yellow")

                agent_batch_dict = {}
                for agent_name in unique_agents:
                    agent_mask = np.array([name == agent_name for name in agent_names])
                    agent_indices = np.where(agent_mask)[0].tolist()
                    # Construct sub-batch for each agent and align to dp world size if needed to avoid blocking in distributed updates
                    sub_batch = batch.select_idxs(agent_indices)
                    try:
                        dp_world_size = ppo_trainer.actor_rollout_wg.world_size
                    except Exception:
                        dp_world_size = 1
                    if dp_world_size > 1:
                        sub_batch, _ = pad_dataproto_to_divisor(sub_batch, dp_world_size)
                    agent_batch_dict[agent_name] = sub_batch
                    colorful_print(f"Agent {agent_name}: {len(agent_indices)} samples (training enabled)", "cyan")
                
                # Collect metrics from all agents
                all_actor_metrics_list = []
                for agent_name, agent_batch in agent_batch_dict.items():
                    colorful_print(f"Updating LoRA for agent: {agent_name}", "green")
                    agent_output = _run_actor_update(ppo_trainer, agent_batch, multi_turn=multi_turn)
                    all_actor_metrics_list.append(agent_output.meta_info["metrics"])
                
                # Merge metrics from multiple agents
                # Convert List[Dict[str, value]] to Dict[str, List[value]]
                if all_actor_metrics_list:
                    from collections import defaultdict
                    merged_metrics = defaultdict(list)
                    for metrics_dict in all_actor_metrics_list:
                        for key, value in metrics_dict.items():
                            # Ensure value is a scalar before appending
                            if isinstance(value, (list, tuple, np.ndarray)):
                                # If value is already a collection, take its mean
                                merged_metrics[key].append(float(np.mean(value)))
                            else:
                                merged_metrics[key].append(float(value))
                    # Now reduce the merged metrics
                    actor_output_metrics = reduce_metrics(dict(merged_metrics))
                else:
                    actor_output_metrics = {}
            else:
                actor_output = _run_actor_update(ppo_trainer, batch, multi_turn=multi_turn)
                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                
            batch.meta_info["metrics"].update(actor_output_metrics)
            self._sync_rollout_weights_for_trainer(ppo_trainer)

        # Log rollout generations if enabled
        rollout_data_dir = ppo_trainer.config.trainer.get("rollout_data_dir", None)
        if rollout_data_dir:
            joint_training_role = str(
                batch.meta_info.get("joint_training_role", "") or ""
            ).strip().lower()
            if joint_training_role in {"attacker", "defender"}:
                # Joint policy updates may dump concurrently at the same global
                # step. Keep each role in its own directory so the two
                # ``<global_step>.jsonl`` files cannot overwrite one another.
                rollout_data_dir = os.path.join(
                    str(rollout_data_dir),
                    joint_training_role,
                )
            with simple_timer("dump_rollout_generations", timing_raw):
                reward_extra_infos_dict: dict[str, list] = {}
                inputs = ppo_trainer.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                outputs = ppo_trainer.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                if "request_id" in batch.non_tensor_batch:
                    reward_extra_infos_dict.setdefault(
                        "request_id",
                        batch.non_tensor_batch["request_id"].tolist(),
                    )
                ppo_trainer._dump_generations(
                    inputs=inputs,
                    outputs=outputs,
                    gts=[None] * len(inputs),
                    scores=scores,
                    reward_extra_infos_dict=reward_extra_infos_dict,
                    dump_path=rollout_data_dir,
                )

        # Return the potentially updated batch so caller can keep latest fields
        return batch

    

    def _initialize_logger_safely(self):
        from verl.utils.tracking import Tracking
        from datetime import datetime
        import os
        
        # Generate log path: logs/experiment_name/date/time
        current_time = datetime.now()
        date_str = current_time.strftime("%m-%d")
        time_str = current_time.strftime("%H-%M-%S")
        
        experiment_name = self.config.training.experiment_name
        log_dir = os.path.join("logs", experiment_name, date_str, time_str)
        os.makedirs(log_dir, exist_ok=True)
        
        logger = Tracking(
            project_name=self.config.training.project_name,
            experiment_name=experiment_name,
            default_backend=self.config.training.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self._tracking_logger = logger
        
        colorful_print(f"Logger initialized with log_dir: {log_dir}", "cyan")
        return logger

    def _finish_logger_safely(self, *, exit_code: int = 0):
        tracking_logger = getattr(self, "_tracking_logger", None)
        if tracking_logger is None:
            return
        finish = getattr(tracking_logger, "finish", None)
        if callable(finish):
            try:
                finish(exit_code=exit_code)
            except TypeError:
                finish()
            except Exception as exc:
                colorful_print(
                    f"Warning: failed to finish tracking logger: {type(exc).__name__}: {exc}",
                    "yellow",
                )
        self._tracking_logger = None

    def _select_pre_training_validation_metrics(
        self,
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Select validation metrics exposed to the logger before training."""

        return dict(metrics or {})

    def _run_pre_training_validation(self, logger):
        if not getattr(self.config.training, "validate_before_train", True):
            return {}

        current_step = max(0, int(getattr(self, "global_steps", 0)))
        use_lora_for_generation = bool(self.lora_differ_mode and current_step > 0)
        self.use_lora_for_generation = use_lora_for_generation
        self.agent_execution_engine.use_lora_for_generation = use_lora_for_generation

        if self.lora_differ_mode:
            model_scope = "LoRA adapters" if use_lora_for_generation else "base model"
            colorful_print(
                f"Pre-train validation will use {model_scope}",
                "yellow",
            )

        if current_step == 0:
            colorful_print("Running validation before training starts", "cyan")
        else:
            colorful_print(f"Running validation before resuming training at step {current_step}", "cyan")

        previous_skip_flag = bool(getattr(self, "_skip_validation_checkpoint_save", False))
        self._skip_validation_checkpoint_save = True
        try:
            val_metrics = dict(self._validate(global_steps=current_step) or {})
        finally:
            self._skip_validation_checkpoint_save = previous_skip_flag
        val_metrics["validation/pre_train"] = 1.0
        val_metrics["training/global_step"] = current_step
        logged_metrics = self._select_pre_training_validation_metrics(val_metrics)

        try:
            logger.log(data=logged_metrics, step=current_step)
        except Exception as e:
            pprint(f"Warning: Failed to log pre-train validation metrics: {type(e).__name__}: {e}")
            pprint(f"Pre-train validation metrics that failed to log: {list(logged_metrics.keys())}")

        return val_metrics

    @staticmethod
    def _sync_rollout_weights_for_trainer(trainer, *, step: int | None = None) -> None:
        current_step = max(0, int(getattr(trainer, "global_steps", 0) if step is None else step))
        trainer.global_steps = current_step
        checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
        if checkpoint_manager is None:
            return
        checkpoint_manager.update_weights(current_step)

    def _sync_rollout_weights_before_generation(self) -> None:
        """Mirror standard verl startup: sync rollout weights before any validation/generation."""
        current_step = max(0, int(getattr(self, "global_steps", 0) or 0))
        for trainer in self.ppo_trainer_dict.values():
            self._sync_rollout_weights_for_trainer(trainer, step=current_step)

    def _load_all_policy_checkpoints(self) -> int:
        loaded_steps = {}
        for policy_name, trainer in self.ppo_trainer_dict.items():
            load_checkpoint = getattr(trainer, "_load_checkpoint", None)
            loaded_step = load_checkpoint() if callable(load_checkpoint) else None
            if loaded_step is None:
                loaded_step = getattr(trainer, "global_steps", 0)
            try:
                loaded_step = max(0, int(loaded_step or 0))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid loaded checkpoint step for policy {policy_name}: {loaded_step!r}"
                ) from exc
            loaded_steps[str(policy_name)] = loaded_step

        non_zero_steps = {step for step in loaded_steps.values() if step > 0}
        if not non_zero_steps:
            self.global_steps = 0
            for trainer in self.ppo_trainer_dict.values():
                trainer.global_steps = 0
            return 0

        zero_step_policy_names = [
            policy_name for policy_name, step in loaded_steps.items() if step == 0
        ]
        allow_partial_policy_resume = self._partial_policy_resume_enabled()
        if len(non_zero_steps) != 1 or (zero_step_policy_names and not allow_partial_policy_resume):
            step_summary = ", ".join(
                f"{policy_name}={step}" for policy_name, step in loaded_steps.items()
            )
            raise RuntimeError(
                "Inconsistent policy checkpoint steps; all policy trainers must resume "
                f"from the same non-zero global step. Loaded steps: {step_summary}"
            )

        loaded_global_step = next(iter(non_zero_steps))
        if zero_step_policy_names:
            colorful_print(
                "Partial policy resume enabled; loaded global step "
                f"{loaded_global_step} and left these policies at their configured model weights: "
                f"{', '.join(zero_step_policy_names)}",
                "yellow",
            )
        self.global_steps = loaded_global_step
        for trainer in self.ppo_trainer_dict.values():
            trainer.global_steps = loaded_global_step
        return loaded_global_step



    def _build_checkpoint_save_jobs(self):
        save_jobs = []
        spec = self.config.specialization

        if spec == "prompt":
            for _, trainer in self.ppo_trainer_dict.items():
                save_jobs.append(("shared_model", trainer))
        elif spec == "lora":
            for agent_name, policy_name in self.agent_policy_mapping.items():
                trainer = self.ppo_trainer_dict[policy_name]
                save_jobs.append((agent_name, trainer))
        elif spec == "full":
            num_base_models = len(self.config.base_models) if hasattr(self.config, "base_models") else 0
            if num_base_models == 1:
                for agent_name, policy_name in self.agent_policy_mapping.items():
                    trainer = self.ppo_trainer_dict[policy_name]
                    save_jobs.append((agent_name, trainer))
            else:
                for model_name, trainer in self.ppo_trainer_dict.items():
                    save_jobs.append((model_name, trainer))
        else:
            for model_name, trainer in self.ppo_trainer_dict.items():
                save_jobs.append((model_name, trainer))

        checkpoint_policy_names = self._checkpoint_policy_name_filter()
        if checkpoint_policy_names is not None:
            policy_name_by_trainer_id = {
                id(trainer): str(policy_name)
                for policy_name, trainer in self.ppo_trainer_dict.items()
            }
            unfiltered_save_jobs = list(save_jobs)
            save_jobs = [
                (job_name, trainer)
                for job_name, trainer in unfiltered_save_jobs
                if str(job_name) in checkpoint_policy_names
                or policy_name_by_trainer_id.get(id(trainer)) in checkpoint_policy_names
            ]
            if not save_jobs:
                requested = ", ".join(sorted(checkpoint_policy_names))
                available = ", ".join(str(job_name) for job_name, _ in unfiltered_save_jobs)
                raise ValueError(
                    "trainer.checkpoint_policy_names did not match any checkpoint save jobs: "
                    f"requested=[{requested}], available=[{available}]"
                )

        return save_jobs

    def _save_checkpoint_for_validation_step(self, *, step=None, reason: str = "validation"):
        if_save = getattr(self.config.training, 'if_save', True)
        if step is None:
            current_step = max(0, int(getattr(self, "global_steps", 0)))
        else:
            current_step = max(0, int(step))

        if not if_save:
            colorful_print(
                f"Checkpoint saving disabled (if_save=False). Validation checkpoint at step {current_step} skipped.",
                "yellow",
            )
            return

        save_base = self.config.specialization != "lora"
        save_jobs = self._build_checkpoint_save_jobs()

        normalized_reason = str(reason or "checkpoint").strip().lower()
        reason_messages = {
            "validation": f"Validation completed at step {current_step}",
            "phase-switch": f"Phase-switch checkpoint triggered at step {current_step}",
            "final": f"Final checkpoint triggered at step {current_step}",
        }
        checkpoint_message = reason_messages.get(
            normalized_reason,
            f"Checkpoint triggered at step {current_step}",
        )
        colorful_print(
            f"{checkpoint_message}, saving {len(save_jobs)} checkpoint(s)...",
            "green",
        )

        unique_trainers = []
        seen_trainer_ids = set()
        for _, trainer in save_jobs:
            trainer_id = id(trainer)
            if trainer_id in seen_trainer_ids:
                continue
            seen_trainer_ids.add(trainer_id)
            unique_trainers.append(trainer)

        policy_names_by_trainer_id = {}
        for policy_name, trainer in self.ppo_trainer_dict.items():
            policy_names_by_trainer_id.setdefault(id(trainer), []).append(policy_name)
        rollout_state = getattr(self, "_rollout_generation_state", {})
        sleeping_state = getattr(self, "_ROLLOUT_STATE_SLEEPING", None)
        ready_state = getattr(self, "_ROLLOUT_STATE_READY", None)

        restore_trainers = []
        checkpoint_error = None
        try:
            for trainer in unique_trainers:
                checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
                sleep_replicas = getattr(checkpoint_manager, "sleep_replicas", None)
                if callable(sleep_replicas):
                    restore_trainers.append(trainer)
                    policy_names = policy_names_by_trainer_id.get(id(trainer), [])
                    # A policy with no trainable samples stays asleep after generation.
                    # vLLM level-2 sleep cannot safely copy its already-unmapped buffers.
                    already_sleeping = (
                        sleeping_state is not None
                        and bool(policy_names)
                        and all(rollout_state.get(name) == sleeping_state for name in policy_names)
                    )
                    if not already_sleeping:
                        sleep_replicas()

            # Save each trainer's checkpoint while all rollout replicas stay asleep.
            for _, trainer in save_jobs:
                trainer.global_steps = current_step
                save_checkpoint = getattr(trainer, "_save_checkpoint")
                try:
                    signature = inspect.signature(save_checkpoint)
                except (TypeError, ValueError):
                    signature = None

                if signature is not None and "save_base" in signature.parameters:
                    save_checkpoint(save_base=save_base)
                else:
                    save_checkpoint()
        except BaseException as exc:
            checkpoint_error = exc
            raise
        finally:
            for trainer in restore_trainers:
                trainer.global_steps = current_step
                checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
                update_weights = getattr(checkpoint_manager, "update_weights", None)
                if callable(update_weights):
                    try:
                        update_weights(current_step)
                        if ready_state is not None:
                            for policy_name in policy_names_by_trainer_id.get(id(trainer), []):
                                rollout_state[policy_name] = ready_state
                    except Exception as exc:
                        if checkpoint_error is None:
                            raise
                        colorful_print(
                            f"Warning: failed to restore rollout after checkpoint error: "
                            f"{type(exc).__name__}: {exc}",
                            "yellow",
                        )



    
    def _pad_dataproto_to_world_size(self, batch, world_sizes):
        batch, pad_size = pad_dataproto_to_divisor(batch, world_sizes)

        # for the padded dataproto, make the traj mask to 0. is_last_step also False
        return batch
    
    def _assign_consistent_uids(
        self,
        data_proto,
        filter_ratio=0.0,
        mode="mean",
        sample_num=1,
        rollout_mode="tree",
        group_by_turn=True,
    ):
        """
        Assign consistent UIDs to data and optionally filter based on rewards.
        
        Args:
            data_proto: DataProto object containing trajectory data
            filter_ratio: Ratio of samples to filter (0.0 to 1.0)
            mode: Filtering mode - "mean", "std", "dapo", or "uid"
            sample_num: Number of samples per environment
            group_by_turn: Whether UID groups should include turn index
        
        Returns:
            Filtered DataProto object
        """
        import uuid
        import numpy as np
        from collections import defaultdict
        
        uid_mapping = {}
        all_rewards = []
        uid_reward_groups = defaultdict(list)

        non_tensor_batch = data_proto.non_tensor_batch
        
        if not all(key in non_tensor_batch for key in ["env_idx", "turn_idx", "agent_idx"]):
            # If required keys are missing, just assign random UIDs and return
            data_proto.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(data_proto))], dtype=object
            )
            return data_proto
        
        rollout_indices = non_tensor_batch["env_idx"]
        turn_indices = non_tensor_batch["turn_idx"] 
        agent_indices = non_tensor_batch["agent_idx"]
        seed_row_indices = non_tensor_batch.get("seed_row_index")
        rewards = non_tensor_batch.get("reward", [])
        
        print(
            f"[DEBUG UID] Input: len={len(data_proto)}, rollout_mode={rollout_mode}, "
            f"sample_num={sample_num}, group_by_turn={group_by_turn}"
        )
        print(f"[DEBUG UID] Rewards: len={len(rewards)}, mean={np.mean(rewards) if len(rewards) > 0 else 'N/A'}, nonzero={np.count_nonzero(rewards) if len(rewards) > 0 else 0}")
        
        uids = []
        for i in range(len(data_proto)):
            if seed_row_indices is not None:
                base_seed_idx = int(seed_row_indices[i])
                if group_by_turn:
                    key = (base_seed_idx, turn_indices[i], agent_indices[i])
                else:
                    key = (base_seed_idx, agent_indices[i])
            elif rollout_mode == "no_tree":
                key = (rollout_indices[i],)
            else:
                base_env_idx = rollout_indices[i] // sample_num
                if group_by_turn:
                    key = (base_env_idx, turn_indices[i], agent_indices[i])
                else:
                    key = (base_env_idx, agent_indices[i])
            if key not in uid_mapping:
                uid_mapping[key] = str(uuid.uuid4())
            uid = uid_mapping[key]
            uids.append(uid)
            
            if len(rewards) > 0 and filter_ratio > 0:
                reward_val = float(rewards[i]) if rewards[i] is not None else 0.0
                uid_reward_groups[uid].append((i, reward_val))
            
            if len(rewards) > 0:
                reward_val = float(rewards[i]) if rewards[i] is not None else 0.0
                all_rewards.append(reward_val)
        
        data_proto.non_tensor_batch["uid"] = np.array(uids, dtype=object)
    
        
        def range_normalized_variance(rewards_in_group):
            """Calculate variance normalized by the range squared"""
            rewards_in_group = np.asarray(rewards_in_group, dtype=float)
            rng = np.max(rewards_in_group) - np.min(rewards_in_group)
            if rng == 0:
                return 0.0
            return np.var(rewards_in_group, ddof=0) / (rng ** 2)
        
        sample_to_remove = set()
        if rollout_mode == "no_tree":
            # For no_tree mode, keep only samples with maximum turn_indices for each env
            env_max_turn = {}
            for i in range(len(data_proto)):
                env_id = rollout_indices[i]
                turn_id = turn_indices[i]
                if env_id not in env_max_turn:
                    env_max_turn[env_id] = turn_id
                else:
                    env_max_turn[env_id] = max(env_max_turn[env_id], turn_id)
            
            # Mark samples with non-maximum turn_indices for removal
            for i in range(len(data_proto)):
                env_id = rollout_indices[i]
                turn_id = turn_indices[i]
                if turn_id < env_max_turn[env_id]:
                    sample_to_remove.add(i)
            
            print(f"[DEBUG UID] no_tree mode: removing {len(sample_to_remove)} samples out of {len(data_proto)}")
            colorful_print(f"no_tree mode: keeping only max turn_indices samples, removing {len(sample_to_remove)} samples", "yellow")
        elif mode == "dapo":
            uids_to_remove = []
            for uid, samples in uid_reward_groups.items():
                rewards_in_group = [s[1] for s in samples]
                variance = range_normalized_variance(rewards_in_group)
                if variance==0:
                    uids_to_remove.append(uid)
            for uid in uids_to_remove:
                if uid in uid_reward_groups:
                    for sample_idx, reward_val in uid_reward_groups[uid]:
                        sample_to_remove.add(sample_idx)

        elif filter_ratio > 0:
            # Calculate the variance of each uid group
            
            if mode == "std":
                uid_variances = {}
                for uid, samples in uid_reward_groups.items():
                    if len(samples) > 1:
                        rewards_in_group = [s[1] for s in samples]
                        variance = range_normalized_variance(rewards_in_group)
                        uid_variances[uid] = variance
                    else:
                        uid_variances[uid] = 0.0
                
                if uid_variances:
                    total_uids = len(uid_variances)
                    num_to_remove = int(total_uids * filter_ratio)
                    
                    if num_to_remove > 0:
                        sorted_uids = sorted(uid_variances.items(), key=lambda x: x[1])
                        uids_to_remove = [uid for uid, variance in sorted_uids[:num_to_remove]]
                        
                        for uid in uids_to_remove:
                            if uid in uid_reward_groups:
                                for sample_idx, reward_val in uid_reward_groups[uid]:
                                    sample_to_remove.add(sample_idx)
            elif mode == "mean":
                uid_means = {}
                for uid, samples in uid_reward_groups.items():
                    if len(samples) > 1:
                        rewards_in_group = [s[1] for s in samples]
                        mean = np.mean(rewards_in_group)
                        uid_means[uid] = mean
                    else:
                        uid_means[uid] = 0.0
                        
                if uid_means:
                    total_uids = len(uid_means)
                    num_to_remove = int(total_uids * filter_ratio)
                    
                    if num_to_remove > 0:
                        sorted_uids = sorted(uid_means.items(), key=lambda x: x[1])
                        uids_to_remove = [uid for uid, mean in sorted_uids[:num_to_remove]]
                        
                        for uid in uids_to_remove:
                            if uid in uid_reward_groups:
                                for sample_idx, reward_val in uid_reward_groups[uid]:
                                    sample_to_remove.add(sample_idx)
            elif mode=="uid":
                if filter_ratio > 0:
                    for uid, samples in uid_reward_groups.items():
                        if len(samples) > 1:
                            rewards_in_group = [s[1] for s in samples]
                            group_mean = np.mean(rewards_in_group)
                            samples_with_deviation = [(s[0], abs(s[1] - group_mean)) for s in samples]
                            samples_with_deviation.sort(key=lambda x: x[1], reverse=True)
                            num_to_remove = int(len(samples_with_deviation) * filter_ratio)
                            for i in range(num_to_remove):
                                sample_idx, _ = samples_with_deviation[i]
                                sample_to_remove.add(sample_idx)
        
        if sample_to_remove and len(sample_to_remove) > 0:
            keep_indices = [i for i in range(len(data_proto)) 
                           if i not in sample_to_remove]
            
            if len(keep_indices) < len(data_proto):
                # Use DataProto's built-in select_idxs method for more robust filtering
                data_proto = data_proto.select_idxs(keep_indices)
        
        if all_rewards:
            summary = {
                "total_samples": len(all_rewards),
                "mean_reward": float(np.mean(all_rewards)),
                "std_reward": float(np.std(all_rewards)),
                "filtered_samples": len(sample_to_remove) if filter_ratio > 0 else 0,
                "remain_samples": len(data_proto)
            }
            
            print(f"[DEBUG UID] Output: total_samples={len(all_rewards)}, mean_reward={np.mean(all_rewards):.4f}, remain_samples={len(data_proto)}, removed={len(sample_to_remove)}")
            colorful_print(f"UID assignment summary: {summary}", "green")
        
        return data_proto
    
    def _cleanup_llm_servers(self, servers):
       
        for server in servers:
            try:
                ray.kill(server)
                colorful_print(f"Killed LLM server: {server}", "yellow")
            except Exception as e:
                colorful_print(f"Error killing LLM server {server}: {e}", "red")
    
    def cleanup(self):
        """Clean up all resources including trainers and resource pools"""
        try:
            colorful_print("Starting MultiAgentsPPOTrainer cleanup...", "yellow")

            # Clean up execution engine
            if hasattr(self, 'agent_execution_engine') and self.agent_execution_engine is not None:
                try:
                    if hasattr(self.agent_execution_engine, 'cleanup'):
                        self.agent_execution_engine.cleanup()
                    colorful_print("Cleaned up agent_execution_engine", "yellow")
                except Exception as e:
                    colorful_print(f"Error cleaning up agent_execution_engine: {e}", "red")

            # Clean up aiohttp sessions
            try:
                from agentsafeevo.trainer.async_generate import cleanup_shared_session

                # Try to get the current event loop, or create a new one if needed
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_closed():
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                # Run the cleanup coroutine
                loop.run_until_complete(cleanup_shared_session())
                colorful_print("Cleaned up aiohttp shared session", "yellow")
            except Exception as e:
                colorful_print(f"Error cleaning up aiohttp session: {e}", "yellow")

            # Clean up LLM servers
            if hasattr(self, 'llm_servers') and self.llm_servers:
                colorful_print("Cleaning up LLM servers...", "yellow")
                self._cleanup_llm_servers(self.llm_servers)
                self.llm_servers.clear()

            # Clean up PPO trainers
            if hasattr(self, 'ppo_trainer_dict'):
                colorful_print(f"Cleaning up {len(self.ppo_trainer_dict)} PPO trainers...", "yellow")
                for model_name, trainer in self.ppo_trainer_dict.items():
                    try:
                        # Call the trainer's cleanup method
                        if hasattr(trainer, 'cleanup'):
                            trainer.cleanup()
                        colorful_print(f"Cleaned up trainer for model: {model_name}", "yellow")
                    except Exception as e:
                        colorful_print(f"Error cleaning up trainer for {model_name}: {e}", "red")
                self.ppo_trainer_dict.clear()

            # Clean up resource pool managers
            if hasattr(self, 'resource_pool_manager') and self.resource_pool_manager is not None:
                try:
                    if isinstance(self.resource_pool_manager, list):
                        colorful_print(f"Cleaning up {len(self.resource_pool_manager)} resource pool managers...", "yellow")
                        for i, manager in enumerate(self.resource_pool_manager):
                            try:
                                if hasattr(manager, 'cleanup'):
                                    manager.cleanup()
                                colorful_print(f"Cleaned up resource pool manager {i}", "yellow")
                            except Exception as e:
                                colorful_print(f"Error cleaning up resource pool manager {i}: {e}", "red")
                    else:
                        if hasattr(self.resource_pool_manager, 'cleanup'):
                            self.resource_pool_manager.cleanup()
                        colorful_print("Cleaned up resource_pool_manager", "yellow")
                except Exception as e:
                    colorful_print(f"Error cleaning up resource_pool_manager: {e}", "red")

            colorful_print("Multi-agent trainer cleanup completed", "green")
        except Exception as e:
            colorful_print(f"Error during cleanup: {e}", "red")
