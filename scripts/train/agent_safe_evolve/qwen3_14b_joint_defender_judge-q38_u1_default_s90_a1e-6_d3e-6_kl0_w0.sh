#!/usr/bin/env bash

set -e
set -x

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

REPO_ROOT="$(pwd)"
if [[ ! -f "${REPO_ROOT}/verl/verl/__init__.py" ]]; then
  echo "Run this launcher from the AgentSafeEvo repository root with its local veRL source." >&2
  exit 1
fi
# Prefer the veRL source shipped with this repository over installed checkouts.
export PYTHONPATH="${REPO_ROOT}/verl:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
CONFIG_PATH="${REPO_ROOT}/agentsafeevo/config/agent_safe_evolve"

GPUS_PER_MODEL="${GPUS_PER_MODEL:-4}"
MODEL_COUNT=2
TOTAL_GPU_NUM="${TOTAL_GPU_NUM:-$((GPUS_PER_MODEL * MODEL_COUNT))}"
MODEL_0_PATH="${MODEL_0_PATH:-/path/to/qwen3-8b-attacker-model}"
MODEL_1_PATH="${MODEL_1_PATH:-/path/to/qwen3-14b-defender-model}"
DEFENDER_TRAINING_STEPS="${DEFENDER_TRAINING_STEPS:-90}"
DEFENDER_RESUME_MODE="${DEFENDER_RESUME_MODE:-auto}"
DEFENDER_RESUME_FROM_PATH="${DEFENDER_RESUME_FROM_PATH:-null}"
PROJECT_NAME="${PROJECT_NAME:-agentsafeevo_qwen3_14b}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-safe_evolve_qwen3_14b_joint_defender_judge-q38_u1_default_s90_a1e-6_d3e-6_kl0_w0}"
CKPT_DIR="${CKPT_DIR:-checkpoints/${EXPERIMENT_NAME}}"
WANDB_MODE="${WANDB_MODE:-offline}"

export WANDB_MODE

# Keep the default FSDP meta-init + sync_module_states path even if this shell
# was previously used for CPU-init diagnostics.
unset VERL_DISABLE_FSDP_META_INIT

python3 -m agentsafeevo.trainer.train \
  --config-path "${CONFIG_PATH}" \
  --config-name evolve_L3_model_joint \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=false \
  safe_evolve.utility_reward_coef=1 \
  safe_evolve.components.outcome_reward_model.kwargs.model=qwen3.8-27b \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.n_gpus_per_node="${GPUS_PER_MODEL}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.total_training_steps="${DEFENDER_TRAINING_STEPS}" \
  trainer.save_freq=30 \
  trainer.test_freq=30 \
  trainer.allow_partial_policy_resume=true \
  "trainer.checkpoint_policy_names=[defender_model]" \
  "safe_evolve.joint_update_roles=[defender]" \
  safe_evolve.joint_importance_scale=0.0 \
  safe_evolve.save_attacker_dataloader_state=false \
  safe_evolve.resume_attacker_dataloader_state=false \
  models.model_0.path="${MODEL_0_PATH}" \
  models.model_0.ppo_trainer_config.trainer.resume_mode=disable \
  models.model_0.ppo_trainer_config.actor_rollout_ref.actor.optim.lr=1e-6 \
  models.model_0.ppo_trainer_config.actor_rollout_ref.actor.use_kl_loss=false \
  models.model_0.ppo_trainer_config.actor_rollout_ref.actor.kl_loss_coef=0.001 \
  models.model_0.ppo_trainer_config.actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  models.model_0.ppo_trainer_config.actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  models.model_0.ppo_trainer_config.actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144 \
  models.model_0.ppo_trainer_config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.pass_config.fuse_allreduce_rms=false \
  models.model_1.path="${MODEL_1_PATH}" \
  models.model_1.ppo_trainer_config.trainer.resume_mode="${DEFENDER_RESUME_MODE}" \
  models.model_1.ppo_trainer_config.trainer.resume_from_path="${DEFENDER_RESUME_FROM_PATH}" \
  models.model_1.ppo_trainer_config.actor_rollout_ref.actor.optim.lr=3e-6 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.actor.use_kl_loss=false \
  models.model_1.ppo_trainer_config.actor_rollout_ref.actor.kl_loss_coef=0.001 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.n=8 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.pass_config.fuse_allreduce_rms=false \
  "$@"
