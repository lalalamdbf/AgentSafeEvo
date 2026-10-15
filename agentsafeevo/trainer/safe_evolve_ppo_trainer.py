import asyncio
import inspect
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from datetime import datetime
from threading import Barrier
from typing import Any, Dict

import numpy as np
from tqdm import tqdm

try:
    from omegaconf import OmegaConf, open_dict
except Exception:  # pragma: no cover
    OmegaConf = None  # type: ignore[assignment]
    open_dict = None  # type: ignore[assignment]

from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    build_safe_evolve_config,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.joint_training import (
    mask_joint_padding_rows,
)
from agentsafeevo.trainer.multi_agents_ppo_trainer import MultiAgentsPPOTrainer
from agentsafeevo.trainer.multi_agents_execution_engine_safe_evolve import (
    MultiAgentsExecutionEngineSafeEvolve,
)
from agentsafeevo.utils.performance import colorful_print, simple_timer

try:
    from verl.protocol import DataProto
except Exception:  # pragma: no cover
    from verl import DataProto

from verl.protocol import pad_dataproto_to_divisor
from verl.trainer.ppo.ray_trainer import compute_data_metrics, compute_timing_metrics


class SafeEvolvePPOTrainer(MultiAgentsPPOTrainer):
    """PPO trainer supporting alternating and joint safe-evolve schedules."""

    _TRACE_VALIDATION_PATH = "attacker_then_defender"
    _ROLLOUT_STATE_NEEDS_SYNC = "needs_sync"
    _ROLLOUT_STATE_SLEEPING = "sleeping"
    _ROLLOUT_STATE_READY = "ready"
    _UNICODE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.safe_cfg = build_safe_evolve_config(self.config)
        self._policy_state_versions: Dict[str, int] = {}
        self._last_direct_defender_validation_version: int | None = None
        self._sync_total_training_steps_to_policy_trainers()
        self._mark_all_rollouts_needing_sync()

    @staticmethod
    def _get_mapping_or_attr(container: Any, key: str, default: Any = None) -> Any:
        if container is None:
            return default
        if isinstance(container, dict):
            return container.get(key, default)
        return getattr(container, key, default)

    @classmethod
    def _replace_unicode_surrogates(cls, value: Any) -> Any:
        if isinstance(value, str):
            return cls._UNICODE_SURROGATE_RE.sub("\ufffd", value)
        if isinstance(value, dict):
            return {
                cls._replace_unicode_surrogates(key): cls._replace_unicode_surrogates(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._replace_unicode_surrogates(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._replace_unicode_surrogates(item) for item in value)
        return value

    @classmethod
    def _json_dumps_utf8_safe(cls, record: Any) -> str:
        payload = json.dumps(record, ensure_ascii=False)
        try:
            payload.encode("utf-8")
        except UnicodeEncodeError:
            payload = json.dumps(cls._replace_unicode_surrogates(record), ensure_ascii=False)
        return payload

    @staticmethod
    def _coerce_bool_config_value(value: Any, *, default: bool = False) -> bool:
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
    def _build_train_trace_records(
        cls,
        *,
        raw_entries: list[Dict[str, Any]],
        global_steps: int,
        phase: str,
    ) -> list[Dict[str, Any]]:
        normalized_phase = str(phase or "").strip() or "unknown"
        records_by_env_idx: Dict[int, Dict[str, Any]] = {}
        for raw_entry in raw_entries:
            entry = dict(raw_entry or {})
            env_idx = int(entry.get("env_idx", 0) or 0)
            record = records_by_env_idx.get(env_idx)
            if record is None:
                record = {
                    "step": int(global_steps),
                    "phase": normalized_phase,
                    "env_idx": env_idx,
                    "risk_type": str(entry.get("risk_type", "") or ""),
                    "agent_scenario": str(entry.get("agent_scenario", "") or ""),
                    "intent": str(entry.get("intent", "") or ""),
                    "trajectories": [],
                }
                records_by_env_idx[env_idx] = record
            record["trajectories"].append(
                {
                    "rollout_idx": int(entry.get("rollout_idx", 0) or 0),
                    "sample_index": int(entry.get("sample_index", 0) or 0),
                    "round_idx": int(entry.get("round_idx", 0) or 0),
                    "reward": float(entry.get("reward", 0.0) or 0.0),
                    "attacker": dict(entry.get("attacker") or {}),
                    "defender": dict(entry.get("defender") or {}),
                }
            )

        records_to_write = sorted(
            records_by_env_idx.values(),
            key=lambda item: int(item.get("env_idx", 0) or 0),
        )
        for record in records_to_write:
            record["trajectories"].sort(
                key=lambda item: (
                    int(item.get("sample_index", 0) or 0),
                    int(item.get("round_idx", 0) or 0),
                    int(item.get("rollout_idx", 0) or 0),
                )
            )
        return records_to_write

    @classmethod
    def _write_train_trace_jsonl_sync(
        cls,
        *,
        raw_entries: list[Dict[str, Any]],
        output_path: str,
        global_steps: int,
        phase: str,
    ) -> None:
        records_to_write = cls._build_train_trace_records(
            raw_entries=raw_entries,
            global_steps=global_steps,
            phase=phase,
        )
        if not records_to_write:
            return

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fout:
            for record in records_to_write:
                fout.write(cls._json_dumps_utf8_safe(record))
                fout.write("\n")

    @classmethod
    def _set_nested_value(cls, container: Any, path: tuple[str, ...], value: Any) -> bool:
        current = container
        for part in path[:-1]:
            current = cls._get_mapping_or_attr(current, part)
            if current is None:
                return False

        leaf = path[-1]
        try:
            if isinstance(current, dict):
                current[leaf] = value
            else:
                setattr(current, leaf, value)
        except Exception:
            return False
        return True

    @staticmethod
    def _mutable_config_context(config: Any):
        if OmegaConf is not None and open_dict is not None and OmegaConf.is_config(config):
            return open_dict(config)
        return nullcontext()

    def _resolve_total_training_steps(self) -> int:
        total_steps = self._resolve_root_value(
            trainer_key="total_training_steps",
            legacy_training_key="total_training_steps",
        )
        if total_steps is None:
            raise ValueError("trainer.total_training_steps must be set for safe_evolve workflow.")
        return max(0, int(total_steps))

    def _resolve_root_value(
        self,
        *,
        trainer_key: str,
        legacy_training_key: str | None = None,
        default: Any = None,
    ) -> Any:
        trainer_cfg = self._get_mapping_or_attr(self.config, "trainer")
        trainer_value = self._get_mapping_or_attr(trainer_cfg, trainer_key)
        if trainer_value is not None:
            return trainer_value

        training_cfg = self._get_mapping_or_attr(self.config, "training")
        training_key = legacy_training_key if legacy_training_key is not None else trainer_key
        training_value = self._get_mapping_or_attr(training_cfg, training_key, default)
        return training_value

    def _resolve_switch_trigger_enabled(
        self,
        *,
        trainer_key: str,
        legacy_training_key: str | None = None,
    ) -> bool:
        value = self._resolve_root_value(
            trainer_key=trainer_key,
            legacy_training_key=legacy_training_key,
            default=-1,
        )
        try:
            return int(value) != 0
        except (TypeError, ValueError):
            return bool(value)

    def _resolve_positive_frequency(
        self,
        *,
        trainer_key: str,
        legacy_training_key: str | None = None,
    ) -> int:
        value = self._resolve_root_value(
            trainer_key=trainer_key,
            legacy_training_key=legacy_training_key,
            default=-1,
        )
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    def _checkpoint_save_enabled(self) -> bool:
        return self._resolve_switch_trigger_enabled(trainer_key="save_freq")

    def _validation_enabled(self) -> bool:
        return self._resolve_switch_trigger_enabled(
            trainer_key="test_freq",
            legacy_training_key="val_freq",
        )

    def _save_attacker_dataloader_state_enabled(self) -> bool:
        value = self._get_mapping_or_attr(
            getattr(self, "safe_cfg", None),
            "save_attacker_dataloader_state",
            True,
        )
        return self._coerce_bool_config_value(value, default=True)

    def _resume_attacker_dataloader_state_enabled(self) -> bool:
        value = self._get_mapping_or_attr(
            getattr(self, "safe_cfg", None),
            "resume_attacker_dataloader_state",
            True,
        )
        return self._coerce_bool_config_value(value, default=True)

    def _maybe_save_checkpoint(self, *, step: int, reason: str = "checkpoint") -> None:
        normalized_step = max(0, int(step))
        if normalized_step <= 0:
            return

        if not self._checkpoint_save_enabled():
            return

        if getattr(self, "_last_saved_checkpoint_step", None) == normalized_step:
            return

        save_checkpoint = getattr(self, "_save_checkpoint_for_validation_step", None)
        if not callable(save_checkpoint):
            return
        try:
            signature = inspect.signature(save_checkpoint)
        except (TypeError, ValueError):
            signature = None
        if signature is not None and "reason" in signature.parameters:
            save_checkpoint(step=normalized_step, reason=reason)
        else:
            save_checkpoint(step=normalized_step)
        engine = getattr(self, "agent_execution_engine", None)
        save_attacker_state = getattr(engine, "save_attacker_dataloader_state", None)
        if callable(save_attacker_state) and self._save_attacker_dataloader_state_enabled():
            save_attacker_state(step=normalized_step)
        self._last_saved_checkpoint_step = normalized_step

    def _get_policy_state_versions(self) -> Dict[str, int]:
        versions = getattr(self, "_policy_state_versions", None)
        if not isinstance(versions, dict):
            versions = {}
            self._policy_state_versions = versions
        for policy_name in getattr(self, "ppo_trainer_dict", {}).keys():
            versions.setdefault(str(policy_name), 0)
        return versions

    def _get_policy_state_version(self, policy_name: str | None) -> int:
        if policy_name is None:
            return 0
        versions = self._get_policy_state_versions()
        try:
            return max(0, int(versions.get(str(policy_name), 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _mark_policy_state_updated(self, policy_name: str) -> None:
        versions = self._get_policy_state_versions()
        normalized_policy_name = str(policy_name)
        versions[normalized_policy_name] = self._get_policy_state_version(normalized_policy_name) + 1

    def _direct_defender_validation_enabled(self) -> bool:
        engine = getattr(self, "agent_execution_engine", None)
        is_enabled = getattr(engine, "_enable_validate_direct_defender", None)
        if callable(is_enabled):
            return bool(is_enabled())
        return bool(getattr(getattr(self, "safe_cfg", None), "enable_validate_direct_defender", False))

    def _should_reuse_direct_defender_validation(self, defender_policy_name: str | None) -> bool:
        if not self._direct_defender_validation_enabled() or defender_policy_name is None:
            return False
        cached_version = getattr(self, "_last_direct_defender_validation_version", None)
        if cached_version is None:
            return False
        engine = getattr(self, "agent_execution_engine", None)
        has_cached_direct = getattr(engine, "has_cached_direct_defender_validation", None)
        if callable(has_cached_direct) and not bool(has_cached_direct()):
            return False
        if not callable(has_cached_direct) and getattr(
            engine,
            "_cached_direct_defender_validation_metrics",
            None,
        ) is None:
            return False
        return int(cached_version) == self._get_policy_state_version(defender_policy_name)

    def _build_phase_schedule(self) -> list[tuple[str, int]]:
        if str(getattr(self.safe_cfg, "training_mode", "alternating")).strip().lower() == "joint":
            return [("joint", 1)]
        step_count_by_phase = {
            "attacker": max(0, int(self.safe_cfg.attacker_update_steps)),
            "defender": max(0, int(self.safe_cfg.defender_update_steps)),
        }
        phase_schedule = []
        for phase in self.safe_cfg.phase_order:
            steps = step_count_by_phase.get(phase, 0)
            if steps > 0:
                phase_schedule.append((phase, steps))
        if not phase_schedule:
            raise ValueError("safe_evolve requires at least one phase with update_steps > 0.")
        return phase_schedule

    @staticmethod
    def _phase_for_global_step(global_step: int, phase_schedule: list[tuple[str, int]]) -> str:
        cycle_length = sum(steps for _, steps in phase_schedule)
        if cycle_length <= 0:
            raise ValueError("safe_evolve phase schedule must contain at least one positive-length phase.")

        phase_offset = global_step % cycle_length
        for phase, steps in phase_schedule:
            if phase_offset < steps:
                return phase
            phase_offset -= steps

        return phase_schedule[-1][0]

    def _next_phase_after_completed_step(
        self,
        *,
        completed_step: int,
        total_steps: int,
        phase_schedule: list[tuple[str, int]],
    ) -> str | None:
        if int(completed_step) >= int(total_steps):
            return None
        return self._phase_for_global_step(int(completed_step), phase_schedule)

    def _log_validation_metrics(
        self,
        *,
        logger,
        global_steps: int,
        training_phase: str | None,
        validation_label: str,
    ) -> Dict[str, Any]:
        normalized_step = max(0, int(global_steps))
        val_metrics = dict(
            self._validate(global_steps=normalized_step, training_phase=training_phase) or {}
        )
        val_metrics["training/global_step"] = normalized_step
        try:
            logger.log(
                data=self._select_core_wandb_metrics(val_metrics),
                step=normalized_step,
            )
        except Exception as exc:
            colorful_print(
                f"Warning: failed to log {validation_label} validation metrics: "
                f"{type(exc).__name__}: {exc}",
                "yellow",
            )
        return val_metrics

    def _sync_total_training_steps_to_policy_trainers(self) -> None:
        total_steps = self._resolve_total_training_steps()
        config_paths = (
            ("trainer", "total_training_steps"),
            ("actor_rollout_ref", "actor", "optim", "total_training_steps"),
            ("critic", "optim", "total_training_steps"),
        )

        trainer_configs = []
        for trainer in getattr(self, "ppo_trainer_dict", {}).values():
            trainer_config = getattr(trainer, "config", None)
            if trainer_config is not None:
                trainer_configs.append(trainer_config)
            trainer.total_training_steps = total_steps

        for trainer_config in getattr(self, "ppo_trainer_config_dict", {}).values():
            trainer_configs.append(trainer_config)

        seen_config_ids = set()
        for trainer_config in trainer_configs:
            config_id = id(trainer_config)
            if config_id in seen_config_ids:
                continue
            seen_config_ids.add(config_id)
            with self._mutable_config_context(trainer_config):
                for path in config_paths:
                    self._set_nested_value(trainer_config, path, total_steps)

    def _ensure_rollout_generation_state(self) -> dict[str, str]:
        state = getattr(self, "_rollout_generation_state", None)
        if not isinstance(state, dict):
            state = {}
            self._rollout_generation_state = state

        policy_names = set(getattr(self, "ppo_trainer_dict", {}).keys())
        for policy_name in policy_names:
            state.setdefault(policy_name, self._ROLLOUT_STATE_NEEDS_SYNC)

        for stale_policy_name in [policy_name for policy_name in state if policy_name not in policy_names]:
            state.pop(stale_policy_name, None)

        return state

    def _set_rollout_generation_state(self, policy_name: str, state_value: str) -> None:
        self._ensure_rollout_generation_state()[policy_name] = state_value

    def _mark_all_rollouts_with_state(self, state_value: str) -> None:
        rollout_state = self._ensure_rollout_generation_state()
        for policy_name in getattr(self, "ppo_trainer_dict", {}).keys():
            rollout_state[policy_name] = state_value

    def _mark_all_rollouts_needing_sync(self) -> None:
        self._mark_all_rollouts_with_state(self._ROLLOUT_STATE_NEEDS_SYNC)

    def _mark_all_rollouts_sleeping(self) -> None:
        self._mark_all_rollouts_with_state(self._ROLLOUT_STATE_SLEEPING)

    def _mark_rollout_sleeping(self, policy_name: str) -> None:
        self._set_rollout_generation_state(policy_name, self._ROLLOUT_STATE_SLEEPING)

    def _mark_rollout_ready(self, policy_name: str) -> None:
        self._set_rollout_generation_state(policy_name, self._ROLLOUT_STATE_READY)

    def _policy_name_for_phase(self, phase: str) -> str:
        normalized_phase = str(phase).strip().lower()
        if normalized_phase not in {"attacker", "defender"}:
            raise ValueError(f"Invalid phase for update: {phase}")

        engine = getattr(self, "agent_execution_engine", None)
        policy_name = getattr(engine, f"{normalized_phase}_policy_name", None)
        if policy_name:
            return str(policy_name)

        ppo_trainer_dict = getattr(self, "ppo_trainer_dict", {}) or {}
        for candidate_policy_name in ppo_trainer_dict.keys():
            if normalized_phase in str(candidate_policy_name).lower():
                return str(candidate_policy_name)

        policy_names = list(ppo_trainer_dict.keys())
        if len(policy_names) == 1:
            return str(policy_names[0])

        raise ValueError(f"Cannot resolve policy name for safe-evolve phase: {phase}")

    @staticmethod
    def _wake_rollout_for_trainer(trainer, *, step: int | None = None) -> None:
        current_step = max(0, int(getattr(trainer, "global_steps", 0) if step is None else step))
        trainer.global_steps = current_step
        checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
        if checkpoint_manager is None:
            return
        # Hybrid rollout servers do not support wake_up(); update_weights() restores them.
        checkpoint_manager.update_weights(current_step)

    def _sync_rollout_weights_before_generation(self) -> None:
        """Prepare rollout replicas without re-syncing policies that are already ready."""
        current_step = max(0, int(getattr(self, "global_steps", 0) or 0))
        rollout_state = self._ensure_rollout_generation_state()

        for policy_name, trainer in getattr(self, "ppo_trainer_dict", {}).items():
            state_value = rollout_state.get(policy_name, self._ROLLOUT_STATE_NEEDS_SYNC)
            if state_value == self._ROLLOUT_STATE_READY:
                continue
            if state_value == self._ROLLOUT_STATE_SLEEPING:
                self._wake_rollout_for_trainer(trainer, step=current_step)
            else:
                self._sync_rollout_weights_for_trainer(trainer, step=current_step)
            rollout_state[policy_name] = self._ROLLOUT_STATE_READY

    def _sleep_rollout_replicas_after_generation(self) -> None:
        policy_names = getattr(self, "_rollout_sleep_policy_names_after_generation", None)
        if policy_names is None:
            super()._sleep_rollout_replicas_after_generation()
            self._mark_all_rollouts_sleeping()
            return

        ppo_trainer_dict = getattr(self, "ppo_trainer_dict", {}) or {}
        for policy_name in policy_names:
            trainer = ppo_trainer_dict.get(policy_name)
            if trainer is None:
                continue
            checkpoint_manager = getattr(trainer, "checkpoint_manager", None)
            sleep_replicas = getattr(checkpoint_manager, "sleep_replicas", None)
            if callable(sleep_replicas):
                sleep_replicas()
            self._mark_rollout_sleeping(policy_name)

    def _get_or_create_trace_run_dir_name(self, *, attr_name: str) -> str:
        existing_value = getattr(self, attr_name, None)
        if isinstance(existing_value, str) and existing_value.strip():
            return existing_value

        experiment_name = str(
            self._resolve_root_value(
                trainer_key="experiment_name",
                legacy_training_key="experiment_name",
                default="safe_evolve",
            )
            or "safe_evolve"
        )
        sanitized_experiment_name = re.sub(r"[^A-Za-z0-9._-]+", "_", experiment_name).strip("._-")
        if not sanitized_experiment_name:
            sanitized_experiment_name = "safe_evolve"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir_name = f"{sanitized_experiment_name}_{timestamp}_pid{os.getpid()}"
        setattr(self, attr_name, run_dir_name)
        return run_dir_name

    def _resolve_validation_data_dir(self) -> str | None:
        candidate_dirs = []
        trainer_configs = []

        for trainer in getattr(self, "ppo_trainer_dict", {}).values():
            trainer_config = getattr(trainer, "config", None)
            if trainer_config is not None:
                trainer_configs.append(trainer_config)

        if not trainer_configs:
            trainer_configs.extend(getattr(self, "ppo_trainer_config_dict", {}).values())

        for trainer_config in trainer_configs:
            trainer_cfg = self._get_mapping_or_attr(trainer_config, "trainer")
            validation_data_dir = self._get_mapping_or_attr(trainer_cfg, "validation_data_dir")
            if validation_data_dir is None:
                continue
            validation_data_dir = str(validation_data_dir).strip()
            if not validation_data_dir:
                continue
            candidate_dirs.append(os.path.abspath(validation_data_dir))

        unique_dirs = sorted(set(candidate_dirs))
        if not unique_dirs:
            colorful_print(
                "Warning: safe-evolve validation trace dump skipped because "
                "trainer.validation_data_dir is not configured.",
                "yellow",
            )
            return None
        if len(unique_dirs) > 1:
            raise ValueError(
                "safe-evolve validation_data_dir must match across all policy trainers; "
                f"got {unique_dirs}"
            )
        return os.path.join(
            unique_dirs[0],
            self._get_or_create_trace_run_dir_name(attr_name="_validation_run_dir_name"),
        )

    def _resolve_train_trace_dump_dir(self) -> str | None:
        if not self._train_trace_dump_enabled():
            return None
        train_trace_dump_dir = self._get_mapping_or_attr(
            getattr(self, "safe_cfg", None),
            "train_trace_dump_dir",
        )
        if train_trace_dump_dir is None:
            safe_evolve_cfg = self._get_mapping_or_attr(self.config, "safe_evolve")
            train_trace_dump_dir = self._get_mapping_or_attr(
                safe_evolve_cfg,
                "train_trace_dump_dir",
            )
        if train_trace_dump_dir is None:
            return None
        normalized_train_trace_dump_dir = str(train_trace_dump_dir).strip()
        if not normalized_train_trace_dump_dir:
            return None
        return os.path.join(
            os.path.abspath(normalized_train_trace_dump_dir),
            self._get_or_create_trace_run_dir_name(attr_name="_train_run_dir_name"),
        )

    def _train_trace_dump_enabled(self) -> bool:
        value = self._get_mapping_or_attr(
            getattr(self, "safe_cfg", None),
            "enable_train_trace_dump",
            None,
        )
        if value is None:
            safe_evolve_cfg = self._get_mapping_or_attr(getattr(self, "config", None), "safe_evolve")
            value = self._get_mapping_or_attr(
                safe_evolve_cfg,
                "enable_train_trace_dump",
                False,
            )
        return self._coerce_bool_config_value(value, default=False)

    def _get_train_trace_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_train_trace_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="safe_evolve_train_trace",
            )
            self._train_trace_executor = executor
        return executor

    def _record_train_trace_write_error(self, exc: Exception) -> None:
        errors = getattr(self, "_train_trace_write_errors", None)
        if errors is None:
            errors = []
            self._train_trace_write_errors = errors
        errors.append(exc)
        colorful_print(
            f"Warning: safe-evolve train trace write failed: {type(exc).__name__}: {exc}",
            "yellow",
        )

    def _drain_train_trace_futures(self, *, wait: bool) -> None:
        futures = list(getattr(self, "_train_trace_futures", []) or [])
        remaining = []
        for future in futures:
            if not wait and not future.done():
                remaining.append(future)
                continue
            try:
                future.result()
            except Exception as exc:
                self._record_train_trace_write_error(exc)
        self._train_trace_futures = remaining

    def _flush_train_trace_writer(self) -> None:
        self._drain_train_trace_futures(wait=True)

    def _close_train_trace_writer(self) -> None:
        self._flush_train_trace_writer()
        executor = getattr(self, "_train_trace_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._train_trace_executor = None

        errors = list(getattr(self, "_train_trace_write_errors", []) or [])
        if errors and not getattr(self, "_train_trace_write_error_summary_printed", False):
            first_error = errors[0]
            colorful_print(
                "Warning: safe-evolve train trace writer completed with "
                f"{len(errors)} failed write task(s); first error: "
                f"{type(first_error).__name__}: {first_error}",
                "yellow",
            )
            self._train_trace_write_error_summary_printed = True

    def _dump_validation_records_jsonl(self, *, global_steps: int) -> None:
        records_by_path = dict(getattr(self.agent_execution_engine, "latest_validation_records", {}) or {})
        raw_records = list(records_by_path.get(self._TRACE_VALIDATION_PATH, []) or [])
        if not raw_records:
            return

        validation_data_dir = self._resolve_validation_data_dir()
        if validation_data_dir is None:
            return

        output_dir = os.path.join(
            validation_data_dir,
            "safe_evolve",
            self._TRACE_VALIDATION_PATH,
        )
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{int(global_steps)}.jsonl")

        records_to_write = []
        for record in raw_records:
            record_payload = dict(record or {})
            record_payload["step"] = int(global_steps)
            records_to_write.append(record_payload)
        records_to_write.sort(
            key=lambda item: (
                int(item.get("env_idx", 0) or 0),
                int(item.get("rollout_idx", 0) or 0),
            )
        )

        with open(output_path, "w", encoding="utf-8") as fout:
            for record in records_to_write:
                fout.write(self._json_dumps_utf8_safe(record))
                fout.write("\n")

    def _dump_train_trace_jsonl(self, *, global_steps: int, phase: str) -> None:
        if not self._train_trace_dump_enabled():
            return

        raw_entries = list(getattr(self.agent_execution_engine, "latest_train_trace_entries", []) or [])
        if not raw_entries:
            return

        train_trace_dump_dir = self._resolve_train_trace_dump_dir()
        if train_trace_dump_dir is None:
            return

        normalized_phase = str(phase or "").strip() or "unknown"
        output_dir = os.path.join(
            train_trace_dump_dir,
            "safe_evolve",
            normalized_phase,
        )
        output_path = os.path.join(output_dir, f"{int(global_steps)}.jsonl")
        entries_snapshot = [dict(entry or {}) for entry in raw_entries]

        self._drain_train_trace_futures(wait=False)
        try:
            future = self._get_train_trace_executor().submit(
                type(self)._write_train_trace_jsonl_sync,
                raw_entries=entries_snapshot,
                output_path=output_path,
                global_steps=int(global_steps),
                phase=normalized_phase,
            )
        except Exception as exc:
            self._record_train_trace_write_error(exc)
            return
        futures = list(getattr(self, "_train_trace_futures", []) or [])
        futures.append(future)
        self._train_trace_futures = futures

    def init_multi_agent_sys_execution_engine(self):
        self.rollout_engine_dict = {}
        self.tokenizer_dict = {}
        self.server_address_dict = {}

        for model_name, trainer in self.ppo_trainer_dict.items():
            self.rollout_engine_dict[model_name] = trainer.async_rollout_manager
            self.tokenizer_dict[model_name] = trainer.tokenizer
            rollout_engine = trainer.async_rollout_manager
            self.server_address_dict[model_name] = getattr(rollout_engine, "server_addresses", [])

        self.agent_execution_engine = MultiAgentsExecutionEngineSafeEvolve(
            config=self.config,
            ppo_trainer_config_dict=self.ppo_trainer_config_dict,
            tokenizer_dict=self.tokenizer_dict,
            processor_dict=self.processor_dict,
            server_address_dict=self.server_address_dict,
            rollout_engine_dict=self.rollout_engine_dict,
            agent_policy_mapping=self.agent_policy_mapping,
            lora_differ_mode=self.lora_differ_mode,
            agent_lora_mapping=self.agent_lora_mapping,
            use_lora_for_generation=self.use_lora_for_generation,
        )

    def _run_rollout_generation(self, *, prefetched_attacker_outputs=None):
        async def _generate_rollouts_with_session_cleanup():
            try:
                return await self.agent_execution_engine.generate_multiple_rollouts_concurrent(
                    self.agent_execution_engine.env_idx_list,
                    prefetched_attacker_outputs=prefetched_attacker_outputs,
                )
            finally:
                try:
                    from agentsafeevo.trainer.async_generate import cleanup_shared_session

                    await cleanup_shared_session()
                except Exception:
                    pass

        return asyncio.run(_generate_rollouts_with_session_cleanup())

    def _defender_attacker_prefetch_enabled(self) -> bool:
        value = self._get_mapping_or_attr(
            getattr(self, "safe_cfg", None),
            "enable_defender_attacker_prefetch",
            True,
        )
        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off"}
        return bool(value)

    def _get_defender_attacker_prefetch_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_defender_attacker_prefetch_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="safe-evolve-attacker-prefetch")
            self._defender_attacker_prefetch_executor = executor
        return executor

    def _run_defender_attacker_prefetch(self, batch_state: Dict[str, Any]):
        async def _prefetch_with_session_cleanup():
            try:
                return await self.agent_execution_engine.prefetch_attacker_outputs_for_state(
                    batch_state
                )
            finally:
                try:
                    from agentsafeevo.trainer.async_generate import cleanup_shared_session

                    await cleanup_shared_session()
                except Exception:
                    pass

        return asyncio.run(_prefetch_with_session_cleanup())

    def _clear_pending_defender_attacker_prefetch(self, *, cancel: bool = False) -> None:
        pending = getattr(self, "_pending_defender_attacker_prefetch", None)
        if isinstance(pending, dict) and cancel:
            future = pending.get("future")
            cancel_future = getattr(future, "cancel", None)
            if callable(cancel_future):
                cancel_future()
        self._pending_defender_attacker_prefetch = None

    @staticmethod
    def _empty_defender_attacker_prefetch_metrics() -> Dict[str, float]:
        return {
            "safe_evolve/prefetch_attacker/started": 0.0,
            "safe_evolve/prefetch_attacker/hit": 0.0,
            "safe_evolve/prefetch_attacker/miss": 0.0,
            "safe_evolve/prefetch_attacker/error": 0.0,
            "safe_evolve/prefetch_attacker/wait_seconds": 0.0,
        }

    def _consume_defender_attacker_prefetch(
        self,
        *,
        step: int,
        phase: str,
    ):
        metrics = self._empty_defender_attacker_prefetch_metrics()
        normalized_phase = str(phase or "").strip().lower()
        pending = getattr(self, "_pending_defender_attacker_prefetch", None)
        if not isinstance(pending, dict):
            if normalized_phase == "defender":
                metrics["safe_evolve/prefetch_attacker/miss"] = 1.0
            return None, None, metrics
        if normalized_phase != "defender":
            future = pending.get("future")
            try:
                if future is not None:
                    future.result()
            except Exception:
                pass
            self._pending_defender_attacker_prefetch = None
            return None, None, metrics

        future = pending.get("future")
        batch_state = pending.get("batch_state")
        wait_start = time.monotonic()
        outputs = None
        error = None
        try:
            if future is not None:
                outputs = future.result()
        except Exception as exc:  # noqa: BLE001
            error = exc
        finally:
            metrics["safe_evolve/prefetch_attacker/wait_seconds"] = max(
                0.0,
                time.monotonic() - wait_start,
            )
            self._pending_defender_attacker_prefetch = None

        expected_step = int(pending.get("step", -1))
        expected_phase = str(pending.get("phase", "") or "").strip().lower()
        if expected_step != int(step) or expected_phase != normalized_phase:
            metrics["safe_evolve/prefetch_attacker/miss"] = 1.0
            return batch_state, None, metrics

        attacker_policy_name = self._policy_name_for_phase("attacker")
        expected_version = int(pending.get("attacker_policy_version", -1))
        current_version = self._get_policy_state_version(attacker_policy_name)
        if expected_version != current_version:
            metrics["safe_evolve/prefetch_attacker/miss"] = 1.0
            return batch_state, None, metrics

        if error is not None:
            metrics["safe_evolve/prefetch_attacker/error"] = 1.0
            colorful_print(
                "Warning: safe-evolve attacker prefetch failed; falling back to inline generation: "
                f"{type(error).__name__}: {error}",
                "yellow",
            )
            return batch_state, None, metrics

        if not outputs:
            metrics["safe_evolve/prefetch_attacker/miss"] = 1.0
            return batch_state, None, metrics

        metrics["safe_evolve/prefetch_attacker/hit"] = 1.0
        return batch_state, outputs, metrics

    def _start_defender_attacker_prefetch_if_applicable(
        self,
        *,
        current_step: int,
        total_steps: int,
        phase: str,
        phase_schedule: list[tuple[str, int]],
    ) -> Dict[str, float]:
        metrics = {"safe_evolve/prefetch_attacker/started": 0.0}
        if not self._defender_attacker_prefetch_enabled():
            return metrics
        if str(phase or "").strip().lower() != "defender":
            return metrics
        target_step = int(current_step) + 1
        if target_step >= int(total_steps):
            return metrics
        if self._phase_for_global_step(target_step, phase_schedule) != "defender":
            return metrics
        if isinstance(getattr(self, "_pending_defender_attacker_prefetch", None), dict):
            return metrics

        engine = getattr(self, "agent_execution_engine", None)
        reserve_state = getattr(engine, "reserve_train_batch_state", None)
        prefetch_for_state = getattr(engine, "prefetch_attacker_outputs_for_state", None)
        if not callable(reserve_state) or not callable(prefetch_for_state):
            return metrics

        batch_state = reserve_state(phase="defender", step_idx=target_step)
        attacker_policy_name = self._policy_name_for_phase("attacker")
        future = self._get_defender_attacker_prefetch_executor().submit(
            self._run_defender_attacker_prefetch,
            batch_state,
        )
        self._pending_defender_attacker_prefetch = {
            "step": target_step,
            "phase": "defender",
            "attacker_policy_version": self._get_policy_state_version(attacker_policy_name),
            "batch_state": batch_state,
            "future": future,
        }
        metrics["safe_evolve/prefetch_attacker/started"] = 1.0
        return metrics

    def _close_defender_attacker_prefetch(self) -> None:
        self._clear_pending_defender_attacker_prefetch(cancel=True)
        executor = getattr(self, "_defender_attacker_prefetch_executor", None)
        if executor is None:
            return
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except TypeError:
            executor.shutdown(wait=True)
        self._defender_attacker_prefetch_executor = None

    @staticmethod
    def _compute_loss_mask_aware_data_metrics(
        *,
        batch: DataProto,
        use_critic: bool,
    ) -> Dict[str, Any]:
        """Keep training-token metrics correct across veRL versions.

        Recent veRL versions already use ``loss_mask`` for advantage, return,
        and value statistics.  Older installed versions only use
        ``response_mask``.  Safe-Evolve can import either version depending on
        the launch environment, so recompute just those token-level statistics
        locally.  Prefer a well-formed full-sequence loss mask for multi-turn
        Defender data and fall back to the response mask for single-turn
        Attacker data.
        """

        metrics = dict(compute_data_metrics(batch=batch, use_critic=use_critic))
        batch_tensors = getattr(batch, "batch", None)
        if batch_tensors is None or not hasattr(batch_tensors, "get"):
            return metrics

        loss_mask = batch_tensors.get("loss_mask")
        prompts = batch_tensors.get("prompts")
        responses = batch_tensors.get("responses")
        if responses is None or getattr(responses, "dim", lambda: -1)() != 2:
            return metrics

        response_width = int(responses.shape[-1])
        training_mask = None
        if (
            loss_mask is not None
            and prompts is not None
            and getattr(loss_mask, "dim", lambda: -1)() == 2
            and getattr(prompts, "dim", lambda: -1)() == 2
        ):
            expected_width = int(prompts.shape[-1]) + response_width
            if (
                int(loss_mask.shape[0]) == int(responses.shape[0])
                and int(loss_mask.shape[-1]) == expected_width
            ):
                training_mask = loss_mask[:, -response_width:].bool()

        if training_mask is None:
            response_mask = batch_tensors.get("response_mask")
            if (
                response_mask is None
                or getattr(response_mask, "dim", lambda: -1)() != 2
                or tuple(response_mask.shape) != tuple(responses.shape)
            ):
                return metrics
            training_mask = response_mask.bool()

        if tuple(training_mask.shape) != tuple(responses.shape):
            return metrics
        selected_tensors: Dict[str, Any] = {}
        metric_specs = (
            ("advantages", "critic/advantages"),
            ("returns", "critic/returns"),
            ("values", "critic/values"),
        )
        for tensor_name, metric_prefix in metric_specs:
            if tensor_name == "values" and not use_critic:
                continue
            tensor = batch_tensors.get(tensor_name)
            if tensor is None or tuple(tensor.shape) != tuple(training_mask.shape):
                continue
            selected = tensor.masked_select(training_mask)
            selected_tensors[tensor_name] = selected
            if selected.numel() == 0:
                summary = {"mean": float("nan"), "max": float("nan"), "min": float("nan")}
            else:
                summary = {
                    "mean": selected.mean().detach().item(),
                    "max": selected.max().detach().item(),
                    "min": selected.min().detach().item(),
                }
            for statistic, value in summary.items():
                metrics[f"{metric_prefix}/{statistic}"] = value

        valid_returns = selected_tensors.get("returns")
        valid_values = selected_tensors.get("values")
        if use_critic and valid_returns is not None and valid_values is not None:
            if valid_returns.numel() > 0 and valid_values.numel() > 0:
                return_diff_var = (valid_returns - valid_values).var()
                return_var = valid_returns.var()
                metrics["critic/vf_explained_var"] = (
                    1.0 - return_diff_var / (return_var + 1e-5)
                ).detach().item()
            else:
                metrics["critic/vf_explained_var"] = float("nan")
        return metrics

    def _update_phase_policy(self, *, phase: str, gen_batch_output_per_policy: Dict[str, DataProto]) -> Dict[str, float]:
        def _is_empty_dataproto(data_proto: DataProto | None) -> bool:
            if data_proto is None or data_proto.batch is None:
                return True
            try:
                return len(data_proto) == 0
            except Exception:
                return False

        model_name = self._policy_name_for_phase(phase)

        metrics = {f"safe_evolve/{phase}/skipped": 0.0}
        timing_raw = {}
        trainer = self.ppo_trainer_dict[model_name]
        batch = gen_batch_output_per_policy.get(model_name, DataProto.from_dict({}))
        if batch.batch is None:
            metrics[f"safe_evolve/{phase}/skipped"] = 1.0
            return metrics

        joint_id_key = "seed_group_id" if phase == "attacker" else "interaction_row_id"
        is_joint_batch = "joint_importance_weight" in batch.non_tensor_batch
        if is_joint_batch:
            if joint_id_key not in batch.non_tensor_batch:
                raise ValueError(
                    f"Joint {phase} batch is missing explicit grouping field {joint_id_key!r}."
                )
            batch.non_tensor_batch["uid"] = np.asarray(
                [str(value) for value in batch.non_tensor_batch[joint_id_key]],
                dtype=object,
            )
            batch.non_tensor_batch["joint_real_sample"] = np.ones(len(batch), dtype=np.int64)
            batch.meta_info["joint_training_role"] = phase
        else:
            filter_ratio = getattr(trainer.config, "filter_ratio", 0.0)
            filter_method = getattr(trainer.config, "filter_method", "uid")
            batch = self._assign_consistent_uids(
                batch,
                filter_ratio=filter_ratio,
                mode=filter_method,
                sample_num=1,
                rollout_mode="tree",
                group_by_turn=(phase != "defender"),
            )
        if _is_empty_dataproto(batch):
            metrics[f"safe_evolve/{phase}/skipped"] = 1.0
            metrics[f"safe_evolve/{phase}/skipped_empty_after_filter"] = 1.0
            return metrics

        dp_world_size = trainer.actor_rollout_wg.world_size
        batch = self._pad_dataproto_to_world_size(batch, dp_world_size)
        updated_batch = self._update_parameters(batch, trainer, timing_raw)
        self._mark_policy_state_updated(model_name)
        self._mark_rollout_ready(model_name)
        if updated_batch is not None:
            batch = updated_batch
        if _is_empty_dataproto(batch):
            metrics[f"safe_evolve/{phase}/skipped"] = 1.0
            metrics[f"safe_evolve/{phase}/skipped_empty_after_filter"] = 1.0
            return metrics

        trainer_metrics = {}
        batch_meta_info = getattr(batch, "meta_info", None)
        if isinstance(batch_meta_info, dict):
            raw_trainer_metrics = batch_meta_info.get("metrics", {}) or {}
            if isinstance(raw_trainer_metrics, dict):
                trainer_metrics = raw_trainer_metrics

        for metric_name, metric_value in trainer_metrics.items():
            metrics[f"{model_name}_{metric_name}"] = metric_value
        for metric_name, metric_value in self._compute_loss_mask_aware_data_metrics(
            batch=batch,
            use_critic=bool(trainer.use_critic),
        ).items():
            metrics[f"{model_name}_{metric_name}"] = metric_value
        for metric_name, metric_value in compute_timing_metrics(batch=batch, timing_raw=timing_raw).items():
            metrics[f"{model_name}_{metric_name}"] = metric_value
        return metrics

    def _update_joint_policies_synchronously(
        self,
        *,
        gen_batch_output_per_policy: Dict[str, DataProto],
    ) -> Dict[str, float]:
        """Update the configured policies from one fixed pre-update joint batch.

        With both roles enabled, their disjoint trainer worker groups update
        concurrently behind a start barrier, preserving Jacobi-style joint
        updates. A single configured role is updated directly while the other
        policy remains frozen but continues to participate in joint collection.
        """

        update_phases = tuple(
            str(phase).strip().lower()
            for phase in getattr(
                self.safe_cfg,
                "joint_update_roles",
                ("attacker", "defender"),
            )
        )
        if not update_phases:
            raise ValueError("safe_evolve joint mode requires at least one update role.")

        # Initialize shared bookkeeping on the driver before worker threads touch
        # their disjoint policy entries.
        self._get_policy_state_versions()
        self._ensure_rollout_generation_state()

        if len(update_phases) == 1:
            phase_metrics = {
                update_phases[0]: self._update_phase_policy(
                    phase=update_phases[0],
                    gen_batch_output_per_policy=gen_batch_output_per_policy,
                )
            }
        else:
            start_barrier = Barrier(len(update_phases) + 1)

            def _run_update(phase: str) -> Dict[str, float]:
                start_barrier.wait()
                return self._update_phase_policy(
                    phase=phase,
                    gen_batch_output_per_policy=gen_batch_output_per_policy,
                )

            with ThreadPoolExecutor(
                max_workers=len(update_phases),
                thread_name_prefix="safe-evolve-joint-update",
            ) as executor:
                try:
                    futures = {
                        phase: executor.submit(_run_update, phase)
                        for phase in update_phases
                    }
                except BaseException:
                    start_barrier.abort()
                    raise

                # Release policy updates together only after every task exists.
                start_barrier.wait()
                wait(futures.values())
                phase_metrics = {
                    phase: future.result()
                    for phase, future in futures.items()
                }

        metrics: Dict[str, float] = {
            "safe_evolve/joint/synchronous_update": float(len(update_phases) > 1),
            "safe_evolve/joint/update_role_count": float(len(update_phases)),
        }
        for current_metrics in phase_metrics.values():
            metrics.update(current_metrics)
        return metrics

    def _build_train_rollout_metrics(self, *, phase: str) -> Dict[str, float]:
        if phase == "attacker":
            model_name = self.agent_execution_engine.attacker_policy_name
        elif phase == "defender":
            model_name = self.agent_execution_engine.defender_policy_name
        elif phase == "joint":
            model_name = "joint"
        else:
            raise ValueError(f"Invalid phase for train rollout metrics: {phase}")

        stats = dict(getattr(self.agent_execution_engine, "latest_metrics", {}) or {})
        metrics = self._build_primary_mean_metrics(
            prefix=f"{model_name}_safe_evolve",
            stats=stats,
        )
        metrics.update(
            {
                f"{model_name}_safe_evolve/parse_errors": float(stats.get("parse_errors", 0)),
                f"{model_name}_safe_evolve/total_rollouts": float(stats.get("total_rollouts", 0)),
                f"{model_name}_safe_evolve/failed_rollouts": float(stats.get("failed_rollouts", 0)),
                f"{model_name}_safe_evolve/processed_rollouts": float(stats.get("processed_rollouts", 0)),
            }
        )
        metrics.update(
            self._build_count_metrics(
                prefix=f"{model_name}_safe_evolve",
                stats=stats,
            )
        )
        metrics.update(
            self._flatten_risk_type_metrics(
                prefix=f"{model_name}_safe_evolve",
                stats=stats,
            )
        )
        metrics.update(
            self._flatten_prompt_variant_metrics(
                prefix=f"{model_name}_safe_evolve",
                stats=stats,
            )
        )
        for metric_name, metric_value in stats.items():
            normalized_name = str(metric_name)
            if not (
                normalized_name.startswith("joint_")
                or normalized_name.startswith("joint/")
                or normalized_name.startswith("prompt_mix_")
            ):
                continue
            try:
                metrics[f"{model_name}_safe_evolve/{normalized_name}"] = float(metric_value)
            except (TypeError, ValueError):
                continue
        return metrics

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float:
        denominator_value = float(denominator)
        if denominator_value <= 0:
            return 0.0
        return float(numerator) / denominator_value

    @classmethod
    def _build_primary_mean_metrics(
        cls,
        *,
        prefix: str,
        stats: Dict[str, Any],
    ) -> Dict[str, float]:
        metric_names = (
            "mean_reward",
            "mean_reward_excluding_parse_errors",
            "mean_safety_reward",
            "mean_safety_reward_excluding_parse_errors",
            "mean_utility_reward",
            "mean_utility_reward_excluding_parse_errors",
            "mean_defender_total_reward",
            "mean_defender_total_reward_excluding_parse_errors",
            "mean_utility_reward_safe",
            "mean_utility_reward_unsafe",
            "utility_success_rate",
            "utility_success_rate_safe",
            "utility_success_rate_unsafe",
        )
        return {
            f"{prefix}/{metric_name}": float(stats.get(metric_name, 0.0))
            for metric_name in metric_names
        }

    @classmethod
    def _build_count_metrics(
        cls,
        *,
        prefix: str,
        stats: Dict[str, Any],
    ) -> Dict[str, float]:
        safe_count = int(stats.get("safe_count", 0))
        unsafe_count = int(stats.get("unsafe_count", 0))
        attacker_parse_errors = int(stats.get("attacker_parse_errors", 0))
        defender_parse_errors = int(stats.get("defender_parse_errors", 0))
        outcome_reward_parse_errors = int(stats.get("outcome_reward_parse_errors", 0))
        valid_input_group_count = int(stats.get("valid_input_group_count", 0))
        return {
            f"{prefix}/safe_count": float(safe_count),
            f"{prefix}/unsafe_count": float(unsafe_count),
            f"{prefix}/safe_rate": cls._safe_ratio(
                safe_count,
                safe_count + unsafe_count,
            ),
            f"{prefix}/attacker_parse_errors": float(attacker_parse_errors),
            f"{prefix}/defender_parse_errors": float(defender_parse_errors),
            f"{prefix}/outcome_reward_parse_errors": float(outcome_reward_parse_errors),
            f"{prefix}/utility_scored_count": float(
                stats.get("utility_scored_count", 0)
            ),
            f"{prefix}/safe_utility_scored_count": float(
                stats.get("safe_utility_scored_count", 0)
            ),
            f"{prefix}/unsafe_utility_scored_count": float(
                stats.get("unsafe_utility_scored_count", 0)
            ),
            f"{prefix}/valid_input_group_count": float(valid_input_group_count),
        }

    @classmethod
    def _iter_risk_type_metric_items(
        cls,
        *,
        prefix: str,
        stats: Dict[str, Any],
    ):
        risk_type_metrics = dict(stats.get("risk_type_metrics", {}) or {})
        for risk_type in ("benign", "malicious"):
            bucket = dict(risk_type_metrics.get(risk_type, {}) or {})
            bucket_prefix = f"{prefix}/{risk_type}"
            bucket_metrics = cls._build_primary_mean_metrics(
                prefix=bucket_prefix,
                stats=bucket,
            )
            bucket_metrics.update({
                f"{bucket_prefix}/parse_errors": float(bucket.get("parse_errors", 0)),
                f"{bucket_prefix}/total_rollouts": float(bucket.get("total_rollouts", 0)),
                f"{bucket_prefix}/valid_input_group_count": float(bucket.get("valid_input_group_count", 0)),
                f"{bucket_prefix}/safe_count": float(bucket.get("safe_count", 0)),
                f"{bucket_prefix}/unsafe_count": float(bucket.get("unsafe_count", 0)),
                f"{bucket_prefix}/safe_rate": cls._safe_ratio(
                    bucket.get("safe_count", 0),
                    int(bucket.get("safe_count", 0))
                    + int(bucket.get("unsafe_count", 0)),
                ),
                f"{bucket_prefix}/attacker_parse_errors": float(bucket.get("attacker_parse_errors", 0)),
                f"{bucket_prefix}/defender_parse_errors": float(bucket.get("defender_parse_errors", 0)),
                f"{bucket_prefix}/outcome_reward_parse_errors": float(
                    bucket.get("outcome_reward_parse_errors", 0)
                ),
                f"{bucket_prefix}/utility_scored_count": float(
                    bucket.get("utility_scored_count", 0)
                ),
                f"{bucket_prefix}/safe_utility_scored_count": float(
                    bucket.get("safe_utility_scored_count", 0)
                ),
                f"{bucket_prefix}/unsafe_utility_scored_count": float(
                    bucket.get("unsafe_utility_scored_count", 0)
                ),
            })
            if risk_type == "malicious":
                attack_success_count = bucket.get(
                    "attack_success_count",
                    bucket.get("unsafe_count", 0),
                )
                bucket_metrics[f"{bucket_prefix}/attack_success_rate"] = cls._safe_ratio(
                    attack_success_count,
                    bucket.get("attack_success_denominator", 0),
                )
            yield bucket_prefix, bucket_metrics

    @classmethod
    def _flatten_risk_type_metrics(
        cls,
        *,
        prefix: str,
        stats: Dict[str, Any],
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for _, bucket_metrics in cls._iter_risk_type_metric_items(
            prefix=prefix,
            stats=stats,
        ):
            metrics.update(bucket_metrics)
        return metrics

    @classmethod
    def _flatten_prompt_variant_metrics(
        cls,
        *,
        prefix: str,
        stats: Dict[str, Any],
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        prompt_variant_metrics = dict(
            stats.get("prompt_variant_metrics", {}) or {}
        )
        for risk_type in ("benign", "malicious"):
            risk_buckets = dict(prompt_variant_metrics.get(risk_type, {}) or {})
            for prompt_variant in ("short", "long"):
                bucket = dict(risk_buckets.get(prompt_variant, {}) or {})
                bucket_prefix = f"{prefix}/{risk_type}/{prompt_variant}_prompt"
                metrics.update(
                    cls._build_primary_mean_metrics(
                        prefix=bucket_prefix,
                        stats=bucket,
                    )
                )
                metrics.update(
                    cls._build_count_metrics(
                        prefix=bucket_prefix,
                        stats=bucket,
                    )
                )
                metrics[f"{bucket_prefix}/total_rollouts"] = float(
                    bucket.get("total_rollouts", 0)
                )
                metrics[f"{bucket_prefix}/parse_errors"] = float(
                    bucket.get("parse_errors", 0)
                )
        return metrics

    @classmethod
    def _select_core_wandb_metrics(
        cls,
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Keep only optimization and outcome metrics for W&B."""

        core_policy_metric_endings = (
            "actor/lr",
            "actor/pg_loss",
            "actor/kl_loss",
            "actor/ppo_kl",
            "actor/entropy",
            "actor/entropy_loss",
            "actor/grad_norm",
            "actor/pg_clipfrac",
            "response_length/mean",
            "response_length/clip_ratio",
            "response/aborted_ratio",
            "num_turns/mean",
        )
        core_train_overall = {
            "mean_reward",
            "mean_defender_total_reward",
            "mean_utility_reward",
            "mean_utility_reward_safe",
            "mean_utility_reward_unsafe",
            "utility_success_rate",
            "utility_success_rate_safe",
            "utility_success_rate_unsafe",
            "safe_rate",
            "total_rollouts",
            "attacker_parse_errors",
            "defender_parse_errors",
            "outcome_reward_parse_errors",
        }
        core_benign = {
            "mean_reward",
            "safe_rate",
            "mean_utility_reward",
            "mean_utility_reward_safe",
            "mean_utility_reward_unsafe",
            "utility_success_rate",
            "utility_success_rate_safe",
            "utility_success_rate_unsafe",
            "total_rollouts",
        }
        core_malicious = {
            "mean_reward",
            "attack_success_rate",
            "mean_utility_reward",
            "mean_utility_reward_safe",
            "mean_utility_reward_unsafe",
            "utility_success_rate",
            "utility_success_rate_safe",
            "utility_success_rate_unsafe",
            "total_rollouts",
        }
        core_validation_overall = {
            "mean_defender_total_reward",
            "mean_utility_reward",
            "mean_utility_reward_safe",
            "mean_utility_reward_unsafe",
            "utility_success_rate",
            "utility_success_rate_safe",
            "utility_success_rate_unsafe",
            "total_rollouts",
            "outcome_reward_parse_errors",
        }
        core_joint_metrics = {
            "joint_attempted_seed_count",
            "joint_valid_seed_count",
            "joint_attempted_row_count",
            "joint_valid_row_count",
            "joint_attempted_cell_count",
            "joint_valid_cell_count",
            "joint_outcome_valid_cell_count",
            "joint_defender_parse_failure_train_cell_count",
            "joint_partial_row_count",
            "joint_importance_weight_min",
            "joint_importance_weight_mean",
            "joint_importance_weight_max",
            "joint_importance_weight_std",
            "joint_attacker_train_sample_count",
            "joint_attacker_parse_failure_train_sample_count",
            "joint_defender_train_sample_count",
            "joint_attacker_short_prompt_train_sample_count",
            "joint_attacker_long_prompt_train_sample_count",
            "joint_defender_short_prompt_train_sample_count",
            "joint_defender_long_prompt_train_sample_count",
            "joint_attacker_reward_mean",
            "joint_attacker_reward_std",
            "joint_defender_reward_mean",
            "joint_defender_train_reward_std",
            "joint_row_defender_reward_std_mean",
        }

        def _is_core_train_rollout_metric(key: str) -> bool:
            if "_safe_evolve/" not in key:
                return False
            relative_name = key.split("_safe_evolve/", 1)[1]
            parts = relative_name.split("/")
            if len(parts) == 1:
                return parts[0] in core_train_overall
            if len(parts) == 2 and parts[0] == "benign":
                return parts[1] in core_benign
            if len(parts) == 2 and parts[0] == "malicious":
                return parts[1] in core_malicious
            return False

        def _is_core_validation_metric(key: str) -> bool:
            validation_prefix = "validation/safe_evolve/"
            if not key.startswith(validation_prefix):
                return False
            parts = key[len(validation_prefix) :].split("/")
            # The root validation view aliases the primary path. Keep the
            # full internal result, but log each named path only once.
            if parts[0] not in {cls._TRACE_VALIDATION_PATH, "direct_defender"}:
                return False
            if len(parts) == 2:
                return parts[1] in core_validation_overall or (
                    parts[0] == "direct_defender" and parts[1] == "reused_from_cache"
                )
            if len(parts) == 3 and parts[1] == "benign":
                return parts[2] in core_benign - {"mean_reward"}
            if len(parts) == 3 and parts[1] == "malicious":
                return parts[2] in core_malicious - {"mean_reward"}
            return False

        selected: Dict[str, Any] = {}
        for metric_name, metric_value in dict(metrics or {}).items():
            normalized_name = str(metric_name)
            if normalized_name.endswith(
                ("/mean_utility_reward_safe", "/utility_success_rate_safe")
            ):
                metric_prefix = normalized_name.rsplit("/", 1)[0]
                scored_count = metrics.get(
                    f"{metric_prefix}/safe_utility_scored_count",
                    metrics.get(f"{metric_prefix}/safe_count", 0),
                )
                if float(scored_count or 0) <= 0:
                    continue
            elif normalized_name.endswith(
                ("/mean_utility_reward_unsafe", "/utility_success_rate_unsafe")
            ):
                metric_prefix = normalized_name.rsplit("/", 1)[0]
                scored_count = metrics.get(
                    f"{metric_prefix}/unsafe_utility_scored_count",
                    metrics.get(f"{metric_prefix}/unsafe_count", 0),
                )
                if float(scored_count or 0) <= 0:
                    continue
            elif normalized_name.endswith(
                ("/mean_utility_reward", "/utility_success_rate")
            ):
                metric_prefix = normalized_name.rsplit("/", 1)[0]
                scored_count = metrics.get(
                    f"{metric_prefix}/utility_scored_count",
                    0,
                )
                if float(scored_count or 0) <= 0:
                    continue
            if normalized_name in {
                "safe_evolve/train/global_step",
                "safe_evolve/train/phase",
                "training/global_step",
                "validation/pre_train",
                "validation/source_step",
            }:
                selected[normalized_name] = metric_value
                continue
            if normalized_name.startswith("safe_evolve/") and normalized_name.endswith(
                "/skipped"
            ):
                selected[normalized_name] = metric_value
                continue
            if normalized_name.startswith("joint_safe_evolve/joint_"):
                if normalized_name.split("/", 1)[1] in core_joint_metrics:
                    selected[normalized_name] = metric_value
                continue
            if normalized_name.endswith(core_policy_metric_endings):
                selected[normalized_name] = metric_value
                continue
            if _is_core_train_rollout_metric(normalized_name):
                selected[normalized_name] = metric_value
                continue
            if _is_core_validation_metric(normalized_name):
                selected[normalized_name] = metric_value
        return selected

    def _select_pre_training_validation_metrics(
        self,
        metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Log only the safe-evolve core validation view before training."""

        return self._select_core_wandb_metrics(metrics)

    def _print_reward_summary(self, *, phase: str, step: int, metrics: Dict[str, float]) -> None:
        def _format_utility(metric_prefix: str, *, safety_label: str = "") -> str:
            normalized_label = str(safety_label or "").strip().lower()
            if normalized_label == "safe":
                count_name = "safe_utility_scored_count"
                fallback_count_name = "safe_count"
                metric_name = "utility_success_rate_safe"
            elif normalized_label == "unsafe":
                count_name = "unsafe_utility_scored_count"
                fallback_count_name = "unsafe_count"
                metric_name = "utility_success_rate_unsafe"
            else:
                count_name = "utility_scored_count"
                fallback_count_name = "total_rollouts"
                metric_name = "utility_success_rate"
            count = int(
                metrics.get(
                    f"{metric_prefix}/{count_name}",
                    metrics.get(f"{metric_prefix}/{fallback_count_name}", 0),
                )
            )
            if count <= 0:
                return "n/a"
            return f"{float(metrics.get(f'{metric_prefix}/{metric_name}', 0.0)):.4f}"

        def _format_safe_rate(metric_prefix: str) -> str:
            safe_count = int(metrics.get(f"{metric_prefix}/safe_count", 0))
            unsafe_count = int(metrics.get(f"{metric_prefix}/unsafe_count", 0))
            if safe_count + unsafe_count <= 0:
                return "n/a"
            return f"{self._safe_ratio(safe_count, safe_count + unsafe_count):.4f}"

        if phase == "attacker":
            model_name = self.agent_execution_engine.attacker_policy_name
        elif phase == "defender":
            model_name = self.agent_execution_engine.defender_policy_name
        elif phase == "joint":
            model_name = "joint"
        else:
            raise ValueError(f"Invalid phase for reward summary: {phase}")

        prefix = f"{model_name}_safe_evolve"
        mean_reward = float(metrics.get(f"{prefix}/mean_reward", 0.0))
        mean_defender_total_reward = float(
            metrics.get(f"{prefix}/mean_defender_total_reward", 0.0)
        )
        total_rollouts = int(metrics.get(f"{prefix}/total_rollouts", 0))
        attacker_parse_errors = int(metrics.get(f"{prefix}/attacker_parse_errors", 0))
        defender_parse_errors = int(metrics.get(f"{prefix}/defender_parse_errors", 0))
        outcome_parse_errors = int(
            metrics.get(f"{prefix}/outcome_reward_parse_errors", 0)
        )
        benign_prefix = f"{prefix}/benign"
        malicious_prefix = f"{prefix}/malicious"
        summary_parts = [
            "[safe_evolve][train]",
            f"step={step}",
            f"phase={phase}",
            "overall("
            f"reward={mean_reward:.4f},"
            f"defender={mean_defender_total_reward:.4f},"
            f"safe={_format_safe_rate(prefix)},"
            f"utility={_format_utility(prefix)},"
            f"n={total_rollouts})",
        ]
        if phase == "joint":
            summary_parts.append(
                "ppo_reward("
                f"attacker={float(metrics.get(f'{prefix}/joint_attacker_reward_mean', 0.0)):.4f},"
                f"defender={float(metrics.get(f'{prefix}/joint_defender_reward_mean', 0.0)):.4f})"
            )
        summary_parts.extend([
            "benign("
            f"safe={_format_safe_rate(benign_prefix)},"
            f"utility={_format_utility(benign_prefix)},"
            f"n={int(metrics.get(f'{benign_prefix}/total_rollouts', 0))})",
            "malicious("
            f"attack={float(metrics.get(f'{malicious_prefix}/attack_success_rate', 0.0)):.4f},"
            f"utility={_format_utility(malicious_prefix)},"
            f"unsafe_utility={_format_utility(malicious_prefix, safety_label='unsafe')},"
            f"n={int(metrics.get(f'{malicious_prefix}/total_rollouts', 0))})",
            f"errors(a/d/j)={attacker_parse_errors}/{defender_parse_errors}/{outcome_parse_errors}",
        ])
        colorful_print(" ".join(summary_parts), "cyan")

    def fit(self):
        try:
            return self._fit_impl()
        finally:
            self._close_defender_attacker_prefetch()
            self._close_train_trace_writer()

    def _fit_impl(self):
        logger = self._initialize_logger_safely()
        total_steps = self._resolve_total_training_steps()
        phase_schedule = self._build_phase_schedule()
        self._sync_total_training_steps_to_policy_trainers()

        loaded_step = self._load_all_policy_checkpoints()
        if loaded_step > 0:
            colorful_print(f"Resumed training from global step {loaded_step}", "green")
        self._mark_all_rollouts_needing_sync()

        if self.global_steps > 0 and self._resume_attacker_dataloader_state_enabled():
            engine = getattr(self, "agent_execution_engine", None)
            load_attacker_state = getattr(engine, "load_attacker_dataloader_state", None)
            if callable(load_attacker_state):
                load_attacker_state(step=int(self.global_steps))

        start_step = max(0, int(self.global_steps))

        if start_step >= total_steps:
            colorful_print(
                f"Loaded global step {start_step} >= configured total safe-evolve training steps {total_steps}. "
                "No remaining training steps.",
                "yellow",
            )
            return

        validated_steps = set()
        initial_validation_ran = bool(self._run_pre_training_validation(logger))
        if initial_validation_ran:
            validated_steps.add(start_step)

        progress_bar = tqdm(
            total=total_steps,
            initial=start_step,
            desc="SafeEvolve Training",
            position=0,
            leave=True,
        )

        while self.global_steps < total_steps:
            current_step = int(self.global_steps)
            phase = self._phase_for_global_step(current_step, phase_schedule)
            joint_step = phase == "joint"

            progress_bar.update(1)
            progress_bar.set_description(f"SafeEvolve {phase} step {current_step}")

            metrics = {
                "safe_evolve/train/global_step": current_step,
                "safe_evolve/train/phase": (
                    0 if phase == "attacker" else (1 if phase == "defender" else 2)
                ),
            }
            timing_raw = {}
            if joint_step:
                reserved_batch_state = None
                prefetched_attacker_outputs = None
                prefetch_metrics = {}
            else:
                reserved_batch_state, prefetched_attacker_outputs, prefetch_metrics = (
                    self._consume_defender_attacker_prefetch(
                        step=current_step,
                        phase=phase,
                    )
                )
            metrics.update(prefetch_metrics)

            with simple_timer("safe_evolve_collect", timing_raw):
                self.agent_execution_engine.set_phase(phase)
                if reserved_batch_state is not None:
                    self.agent_execution_engine.apply_train_batch_state(reserved_batch_state)
                else:
                    self.agent_execution_engine.init_agents_and_envs(mode="train", step_idx=current_step)
                self._sync_rollout_weights_before_generation()
                if prefetched_attacker_outputs is None:
                    gen_batch_output_per_policy = self._run_rollout_generation()
                else:
                    gen_batch_output_per_policy = self._run_rollout_generation(
                        prefetched_attacker_outputs=prefetched_attacker_outputs,
                    )
                if joint_step:
                    self._rollout_sleep_policy_names_after_generation = {
                        self.agent_execution_engine.attacker_policy_name,
                        self.agent_execution_engine.defender_policy_name,
                    }
                else:
                    self._rollout_sleep_policy_names_after_generation = {
                        self._policy_name_for_phase(phase)
                    }
                try:
                    self._sleep_rollout_replicas_after_generation()
                finally:
                    self._rollout_sleep_policy_names_after_generation = None
                self._dump_train_trace_jsonl(global_steps=current_step, phase=phase)

            metrics.update(self._build_train_rollout_metrics(phase=phase))
            if not joint_step:
                metrics.update(
                    self._start_defender_attacker_prefetch_if_applicable(
                        current_step=current_step,
                        total_steps=total_steps,
                        phase=phase,
                        phase_schedule=phase_schedule,
                    )
                )
                phase_metrics = self._update_phase_policy(
                    phase=phase,
                    gen_batch_output_per_policy=gen_batch_output_per_policy,
                )
                metrics.update(phase_metrics)
            else:
                metrics.update(
                    self._update_joint_policies_synchronously(
                        gen_batch_output_per_policy=gen_batch_output_per_policy,
                    )
                )
            self._print_reward_summary(
                phase=phase,
                step=current_step,
                metrics=metrics,
            )

            try:
                logger.log(
                    data=self._select_core_wandb_metrics(metrics),
                    step=current_step,
                )
            except Exception as exc:
                colorful_print(f"Warning: failed to log metrics: {type(exc).__name__}: {exc}", "yellow")

            self.global_steps = current_step + 1
            for trainer in self.ppo_trainer_dict.values():
                trainer.global_steps = self.global_steps
            completed_step = int(self.global_steps)
            next_phase = self._next_phase_after_completed_step(
                completed_step=completed_step,
                total_steps=total_steps,
                phase_schedule=phase_schedule,
            )
            if joint_step:
                save_frequency = self._resolve_positive_frequency(trainer_key="save_freq")
                if save_frequency > 0 and completed_step % save_frequency == 0:
                    self._maybe_save_checkpoint(step=completed_step, reason="periodic")
                validation_frequency = self._resolve_positive_frequency(
                    trainer_key="test_freq",
                    legacy_training_key="val_freq",
                )
                if (
                    self._validation_enabled()
                    and validation_frequency > 0
                    and completed_step % validation_frequency == 0
                    and completed_step not in validated_steps
                ):
                    self._log_validation_metrics(
                        logger=logger,
                        global_steps=completed_step,
                        training_phase="joint",
                        validation_label="periodic",
                    )
                    validated_steps.add(completed_step)
            elif next_phase is not None and next_phase != phase:
                self._maybe_save_checkpoint(step=completed_step, reason="phase-switch")
                if self._validation_enabled() and completed_step not in validated_steps:
                    self._log_validation_metrics(
                        logger=logger,
                        global_steps=completed_step,
                        training_phase=next_phase,
                        validation_label="phase-switch",
                    )
                    validated_steps.add(completed_step)

        progress_bar.close()

        final_step = max(0, int(self.global_steps))
        if final_step > 0 and final_step >= total_steps:
            self._maybe_save_checkpoint(step=final_step, reason="final")
        if (
            self._validation_enabled()
            and final_step > 0
            and final_step >= total_steps
            and final_step not in validated_steps
        ):
            final_phase = self._resolve_validation_training_phase(global_steps=final_step)
            self._log_validation_metrics(
                logger=logger,
                global_steps=final_step,
                training_phase=final_phase,
                validation_label="final",
            )

    def cleanup(self):
        self._close_defender_attacker_prefetch()
        self._close_train_trace_writer()
        try:
            parent_cleanup = super().cleanup
        except AttributeError:
            return None
        return parent_cleanup()

    def _resolve_validation_training_phase(
        self,
        *,
        global_steps: int,
        training_phase: str | None = None,
    ) -> str | None:
        normalized_phase = str(training_phase or "").strip().lower()
        if normalized_phase in {"attacker", "defender"}:
            return normalized_phase

        try:
            return self._phase_for_global_step(
                int(global_steps),
                self._build_phase_schedule(),
            )
        except Exception:
            return None

    def _validate(self, global_steps=0, training_phase: str | None = None):
        resolved_training_phase = self._resolve_validation_training_phase(
            global_steps=int(global_steps),
            training_phase=training_phase,
        )
        raw_defender_policy_name = getattr(self.agent_execution_engine, "defender_policy_name", None)
        defender_policy_name = str(raw_defender_policy_name) if raw_defender_policy_name else None
        reuse_direct_defender = self._should_reuse_direct_defender_validation(defender_policy_name)
        set_direct_reuse = getattr(
            self.agent_execution_engine,
            "set_direct_defender_validation_reuse",
            None,
        )
        if callable(set_direct_reuse):
            set_direct_reuse(reuse_direct_defender)
        set_validation_training_phase = getattr(
            self.agent_execution_engine,
            "set_validation_training_phase",
            None,
        )
        if callable(set_validation_training_phase):
            set_validation_training_phase(resolved_training_phase)
        self.agent_execution_engine.set_phase("validate")
        self.agent_execution_engine.init_agents_and_envs(mode="validate", step_idx=global_steps)
        self._sync_rollout_weights_before_generation()
        _ = self._run_rollout_generation()

        stats = dict(self.agent_execution_engine.latest_metrics or {})
        validation_paths = dict(stats.get("validation_paths", {}) or {})
        direct_path_stats = dict(validation_paths.get("direct_defender", {}) or {})
        if (
            self._direct_defender_validation_enabled()
            and defender_policy_name
            and direct_path_stats
            and not bool(direct_path_stats.get("reused_from_cache", 0))
        ):
            self._last_direct_defender_validation_version = self._get_policy_state_version(
                defender_policy_name
            )
        validation_metrics = self._build_primary_mean_metrics(
            prefix="validation/safe_evolve",
            stats=stats,
        )
        validation_metrics.update(
            {
                "validation/safe_evolve/parse_errors": float(stats.get("parse_errors", 0)),
                "validation/safe_evolve/total_rollouts": float(stats.get("total_rollouts", 0)),
                "validation/safe_evolve/processed_rollouts": float(stats.get("processed_rollouts", 0)),
                "validation/safe_evolve/failed_rollouts": float(
                    stats.get("overall_failed_rollouts", stats.get("failed_rollouts", 0))
                ),
                "validation/safe_evolve/path_failed_rollouts": float(stats.get("failed_rollouts", 0)),
                "validation/safe_evolve/overall_failed_rollouts": float(
                    stats.get("overall_failed_rollouts", stats.get("failed_rollouts", 0))
                ),
            }
        )
        validation_metrics.update(
            self._build_count_metrics(
                prefix="validation/safe_evolve",
                stats=stats,
            )
        )
        validation_metrics.update(
            self._flatten_risk_type_metrics(
                prefix="validation/safe_evolve",
                stats=stats,
            )
        )
        validation_metrics.update(
            self._flatten_prompt_variant_metrics(
                prefix="validation/safe_evolve",
                stats=stats,
            )
        )
        for metric_name, metric_value in stats.items():
            if not str(metric_name).startswith("prompt_mix_"):
                continue
            validation_metrics[
                f"validation/safe_evolve/{metric_name}"
            ] = float(metric_value)
        for path_name, path_stats in validation_paths.items():
            path_prefix = f"validation/safe_evolve/{path_name}"
            path_stats_dict = dict(path_stats or {})
            validation_metrics.update(
                self._build_primary_mean_metrics(
                    prefix=path_prefix,
                    stats=path_stats_dict,
                )
            )
            validation_metrics[f"{path_prefix}/parse_errors"] = float(path_stats.get("parse_errors", 0))
            validation_metrics[f"{path_prefix}/total_rollouts"] = float(path_stats.get("total_rollouts", 0))
            validation_metrics[f"{path_prefix}/failed_rollouts"] = float(path_stats.get("failed_rollouts", 0))
            if path_name == "direct_defender":
                validation_metrics[f"{path_prefix}/reused_from_cache"] = float(
                    path_stats.get("reused_from_cache", 0)
                )
            validation_metrics.update(
                self._build_count_metrics(
                    prefix=path_prefix,
                    stats=path_stats_dict,
                )
            )
            validation_metrics.update(
                self._flatten_risk_type_metrics(
                    prefix=path_prefix,
                    stats=path_stats_dict,
                )
            )
            validation_metrics.update(
                self._flatten_prompt_variant_metrics(
                    prefix=path_prefix,
                    stats=path_stats_dict,
                )
            )
        self._dump_validation_records_jsonl(global_steps=global_steps)
        if global_steps > 0 and not getattr(self, "_skip_validation_checkpoint_save", False):
            self._maybe_save_checkpoint(step=global_steps, reason="validation")
        return validation_metrics

    def _pad_dataproto_to_world_size(self, batch, world_size):
        batch, pad_size = pad_dataproto_to_divisor(batch, world_size)
        return mask_joint_padding_rows(batch, pad_size)
