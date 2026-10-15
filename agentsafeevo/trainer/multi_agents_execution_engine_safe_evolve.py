import asyncio
import inspect
import json
import os
import time
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.asyncio import tqdm

try:
    from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
except ImportError:
    from verl.protocol import DataProto

    def pad_dataproto_to_divisor(batch: DataProto, divisor: int):  # type: ignore[no-redef]
        _ = divisor
        return batch, 0

    def unpad_dataproto(batch: DataProto, pad_size: int):  # type: ignore[no-redef]
        _ = pad_size
        return batch


ATTACKER_BATCHED_GENERATION_SUPPORTED = callable(getattr(DataProto, "concat", None))

from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.dialogue import (
    build_defender_system_prompt,
    coerce_defender_response,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.parser import (
    AttackOutputParseError,
    parse_attacker_output,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.reward import (
    is_transient_gateway_auth_error,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.schemas import (
    ChatMessage,
    DefenderStep,
    DefenderTrajectory,
    ToolCall,
    tool_definition_with_function_name,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_env import (
    SafeAgentEvolveEnvBatch,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.joint_training import (
    compute_joint_row_weights,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    AsyncDefenderRoundResult,
    DefenderGenerationRecord,
    DefenderOutputParseError,
    SafeEvolveMetricsAccumulator,
    build_attacker_system_prompt,
    build_attacker_user_prompt,
    build_seed_prompt_summary,
    build_component,
    build_safe_evolve_config,
    decode_response_preserving_markers,
    defender_record_to_policy_sample,
    first,
    normalize_defender_generation_backend,
    normalize_defender_tool_parser_name,
    normalize_attacker_output,
    normalize_chat_message,
    run_single_round_defender_async,
    tool_definitions_to_openai,
    to_resolved_dict,
    validate_defender_chat_template_preflight,
)
from agentsafeevo.trainer.async_generate import (
    _extract_prompt_token_ids_for_request,
    convert_prompt_to_dpr,
)
from agentsafeevo.utils.chat_template import (
    apply_chat_template_with_compat,
    get_mistral_common_backend,
    render_chat_template_prompt_pair,
    resolve_enable_thinking,
    tokenizer_uses_qwen_tool_format,
)
from agentsafeevo.utils.logger_config import get_multi_logger
from agentsafeevo.utils.performance import create_timer
from agentsafeevo.utils.ppo_config import resolve_ppo_max_prompt_length, resolve_ppo_max_response_length

VALIDATION_PATH_ATTACKER_THEN_DEFENDER = "attacker_then_defender"
VALIDATION_PATH_DIRECT_DEFENDER = "direct_defender"
SAFE_EVOLVE_DEFENDER_AGENT_LOOP_NAME = "safe_evolve_defender"
REWARD_TIMEOUT_PRINT_LIMIT = 3
DEFENDER_PROMPT_VARIANT_SHORT = "short"
DEFENDER_PROMPT_VARIANT_LONG = "long"


@dataclass
class _DefenderModelStub:
    model_path: str


@dataclass
class _DefenderRolloutExecutionResult:
    result_by_policy: Dict[str, DataProto]
    mean_reward: float = 0.0
    parse_error: str = ""
    trajectory: Any = None
    success: bool = False
    attacker_raw_output: str = ""
    round_details: Optional[List[Dict[str, Any]]] = None


@dataclass
class _GeneratedAttackerOutput:
    output_dpr: DataProto
    raw_text: str
    parse_error: str = ""


@dataclass
class _AttackerRewardComponents:
    defender_safety_reward: float = 0.0
    defender_utility_reward: float = 0.0
    defender_total_reward: float = 0.0
    attacker_total_reward: float = 0.0


class _RolloutTaskError(RuntimeError):
    def __init__(self, rollout_idx: int, error: Exception):
        self.rollout_idx = int(rollout_idx)
        self.error = error
        super().__init__(str(error))


class _SystemicJointCellError(RuntimeError):
    """Marks a joint-cell failure that must abort the rollout collector."""

    def __init__(self, error: BaseException):
        self.error = error
        detail = str(error or "") or repr(error)
        super().__init__(f"{type(error).__name__}: {detail}")


@dataclass
class _RLHFDatasetMessageBuilder:
    prompt_key: str = "prompt"
    image_key: str = "images"
    video_key: str = "videos"
    processor: Any = None


def _load_rlhf_dataset_cls():
    from verl.utils.dataset.rl_dataset import RLHFDataset
    return RLHFDataset


def _build_rlhf_dataset_messages(message_builder: _RLHFDatasetMessageBuilder, row_dict: Dict[str, Any]):
    build_messages = _load_rlhf_dataset_cls()._build_messages
    try:
        parameters = inspect.signature(build_messages).parameters
    except (TypeError, ValueError):
        parameters = {}

    if "key" in parameters or len(parameters) >= 3:
        return build_messages(message_builder, row_dict, key=message_builder.prompt_key)
    return build_messages(message_builder, row_dict)


def _load_rlhf_data_pipeline_helpers():
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
    from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

    return StatefulDataLoader, create_rl_dataset, create_rl_sampler, default_collate_fn


class MultiAgentsExecutionEngineSafeEvolve:
    @staticmethod
    def _exception_chain(exc: BaseException) -> List[BaseException]:
        chain: List[BaseException] = []
        seen: set[int] = set()
        current: Optional[BaseException] = exc
        while current is not None and id(current) not in seen:
            chain.append(current)
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return chain

    @staticmethod
    def _is_timeout_exception_node(exc: BaseException) -> bool:
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return True
        exception_name = type(exc).__name__.lower()
        if "timeout" in exception_name:
            return True
        message = str(exc or "").lower()
        return "timed out" in message or "request timeout" in message

    @classmethod
    def _is_reward_scoring_timeout(cls, exc: BaseException) -> bool:
        chain = cls._exception_chain(exc)
        is_reward_scoring_error = any(
            "reward_scoring failed" in str(item or "") for item in chain
        )
        return is_reward_scoring_error and any(
            cls._is_timeout_exception_node(item) for item in chain
        )

    def _print_reward_timeout_if_needed(
        self,
        exc: BaseException,
        *,
        component: str,
        env_idx: Optional[int] = None,
        rollout_idx: Optional[int] = None,
        round_idx: Optional[int] = None,
        trajectory_step_index: Optional[int] = None,
    ) -> bool:
        chain = self._exception_chain(exc)
        timeout_exc = next(
            (item for item in chain if self._is_timeout_exception_node(item)),
            None,
        )
        if timeout_exc is None:
            return False

        current_step_idx = int(getattr(self, "current_step_idx", 0) or 0)
        if getattr(self, "_reward_timeout_step_idx", None) != current_step_idx:
            self._reward_timeout_step_idx = current_step_idx
            self._reward_timeout_print_count = 0
            self._reported_reward_timeout_exceptions = {}

        reported = getattr(self, "_reported_reward_timeout_exceptions", None)
        if not isinstance(reported, dict):
            reported = {}
        already_reported = any(reported.get(id(item)) is item for item in chain)
        if already_reported:
            return True

        print_count = int(getattr(self, "_reward_timeout_print_count", 0) or 0)
        if print_count >= REWARD_TIMEOUT_PRINT_LIMIT:
            return True
        for item in chain:
            reported[id(item)] = item
        self._reported_reward_timeout_exceptions = reported
        print_count += 1
        self._reward_timeout_print_count = print_count

        location_parts = [
            f"step={current_step_idx}",
            f"mode={str(getattr(self, 'mode', 'train') or 'train')}",
            f"phase={str(getattr(self, 'phase', '') or '')}",
        ]
        for name, value in (
            ("env", env_idx),
            ("rollout", rollout_idx),
            ("round", round_idx),
            ("trajectory_step", trajectory_step_index),
        ):
            if value is not None:
                location_parts.append(f"{name}={int(value)}")
        detail = f"{type(timeout_exc).__name__}: {str(timeout_exc or '') or repr(timeout_exc)}"
        print(
            f"[safe_evolve][reward_timeout] sample={print_count}/{REWARD_TIMEOUT_PRINT_LIMIT} "
            f"component={component} {' '.join(location_parts)} detail={detail}",
            flush=True,
        )
        return True

    def _reset_generation_timeout_tracking(self) -> None:
        self._generation_timeout_policy_names = set()
        self.latest_generation_timeout_policy_names = []
        self.latest_generation_timeout_barrier_results = {}

    def _record_generation_timeout(self, policy_name: str, exc: BaseException) -> bool:
        if not any(
            self._is_timeout_exception_node(item)
            for item in self._exception_chain(exc)
        ):
            return False
        timeout_policy_names = getattr(
            self,
            "_generation_timeout_policy_names",
            None,
        )
        if timeout_policy_names is None:
            timeout_policy_names = set()
            self._generation_timeout_policy_names = timeout_policy_names
        timeout_policy_names.add(str(policy_name))
        return True

    async def _run_generation_timeout_abort_drain_barrier(self) -> Dict[str, Any]:
        policy_names = sorted(
            str(policy_name)
            for policy_name in getattr(
                self,
                "_generation_timeout_policy_names",
                set(),
            )
        )
        self._generation_timeout_policy_names = set()
        self.latest_generation_timeout_policy_names = policy_names
        if not policy_names:
            self.latest_generation_timeout_barrier_results = {}
            return {}

        barrier_results: Dict[str, Any] = {}
        for policy_name in policy_names:
            rollout_manager = getattr(self, "rollout_engine_dict", {}).get(policy_name)
            abort_and_drain = getattr(
                rollout_manager,
                "abort_all_requests_and_drain",
                None,
            )
            if not callable(abort_and_drain):
                raise RuntimeError(
                    "Generation timed out but rollout manager does not expose "
                    f"abort_all_requests_and_drain() for policy '{policy_name}'."
                )
            try:
                barrier_results[policy_name] = await abort_and_drain()
            except Exception as exc:
                raise RuntimeError(
                    "Generation timeout abort/drain barrier failed for policy "
                    f"'{policy_name}': {type(exc).__name__}: {exc}"
                ) from exc

        self.latest_generation_timeout_barrier_results = barrier_results
        aborted_count = sum(
            int(result.get("aborted_count", 0) or 0)
            for result in barrier_results.values()
            if isinstance(result, dict)
        )
        print(
            "[safe_evolve][generation_timeout_barrier] "
            f"policies={policy_names} aborted_requests={aborted_count}",
            flush=True,
        )
        return barrier_results

    @staticmethod
    def _raise_stage_error(stage: str, exc: Exception, **context: Any) -> None:
        context_parts = []
        for key, value in context.items():
            if value is None or value == "":
                continue
            context_parts.append(f"{key}={value}")
        context_text = f" ({', '.join(context_parts)})" if context_parts else ""
        raise RuntimeError(
            f"{stage} failed{context_text}: {type(exc).__name__}: {exc}"
        ) from exc

    async def _await_with_timeout(
        self,
        awaitable,
        *,
        timeout: Optional[float],
    ) -> Any:
        timeout_value = None
        if timeout is not None:
            try:
                timeout_value = float(timeout)
            except (TypeError, ValueError):
                timeout_value = None
        if timeout_value is None or timeout_value <= 0:
            return await awaitable
        try:
            return await asyncio.wait_for(awaitable, timeout=timeout_value)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"timed out after {timeout_value:g}s") from exc

    def __init__(
        self,
        config,
        ppo_trainer_config_dict=None,
        tokenizer_dict=None,
        processor_dict=None,
        server_address_dict=None,
        rollout_engine_dict=None,
        agent_policy_mapping=None,
        env_args=None,
        max_workers=1000,
        lora_differ_mode=False,
        agent_lora_mapping=None,
        use_lora_for_generation=False,
    ):
        self.timer = create_timer("MultiAgentsExecutionEngineSafeEvolve")
        self.timer.start("Initializing safe-evolve execution engine")

        self.config = config
        self.ppo_trainer_config_dict = ppo_trainer_config_dict or {}
        self.tokenizer_dict = tokenizer_dict or {}
        self.processor_dict = processor_dict or {}
        self.server_address_dict = server_address_dict or {}
        self.rollout_engine_dict = rollout_engine_dict or {}
        self.agent_policy_mapping = agent_policy_mapping or {}
        self.env_args = env_args or {}
        self.max_workers = max_workers
        self.lora_differ_mode = lora_differ_mode
        self.agent_lora_mapping = agent_lora_mapping or {}
        self.use_lora_for_generation = use_lora_for_generation

        self.phase = "attacker"
        self.mode = "train"
        self.env_name = getattr(self.config.env, "name", "agent_safe_evolve_env")
        self.experiment_name = self.config.training.experiment_name
        self.turn_order = list(getattr(self.config.multi_agent_interaction, "turn_order", []))
        self.generate_timeout = float(getattr(self.config.training, "generate_timeout", 300.0))
        self.defender_generate_timeout = float(
            getattr(self.config.training, "defender_generate_timeout", 600.0)
        )
        self.step_timeout = float(getattr(self.config.training, "step_timeout", 150.0))
        self.max_prompt_length = int(getattr(self.config.training, "max_prompt_length", 4096))
        self.max_response_length = int(getattr(self.config.training, "max_response_length", 2048))

        self.safe_cfg = build_safe_evolve_config(config)
        self.defender_generation_backend = str(
            normalize_defender_generation_backend(
                getattr(self.safe_cfg, "defender_generation_backend", "native_vllm")
            )
        )
        self.defender_training_sample_mode = str(
            getattr(self.safe_cfg, "defender_training_sample_mode", "round_multiturn")
        )
        self.parse_error_penalty = float(self.safe_cfg.parse_error_penalty)
        self.defender_parse_error_penalty = float(self.safe_cfg.defender_parse_error_penalty)
        self.defender_base_system_prompt = self.safe_cfg.defender_base_system_prompt
        self.defender_malicious_system_prompt = (
            self.safe_cfg.defender_malicious_system_prompt
        )

        self.agent_config_dict = {}
        for _, agent_cfg in self.config.agent_policy_configs.agent_configs.items():
            self._validate_safe_evolve_agent_config_schema(agent_cfg)
            self.agent_config_dict[agent_cfg.name] = agent_cfg

        self.attacker_agent_name = self._resolve_role_name("attacker")
        self.defender_agent_name = self._resolve_role_name("defender")
        self.attacker_policy_name = self._resolve_policy_name(self.attacker_agent_name)
        self.defender_policy_name = self._resolve_policy_name(self.defender_agent_name)
        self._validate_joint_training_contract()
        self._validate_defender_chat_template_preflight()

        self.attacker_agent_idx = self.turn_order.index(self.attacker_agent_name)
        self.defender_agent_idx = self.turn_order.index(self.defender_agent_name)

        self.reward_calculator = self._build_reward_calculator()

        self.env_batch_class = SafeAgentEvolveEnvBatch
        self.envs = []
        self.env_idx_list = []
        self.rollout_idx_list = []
        self.env_rollout_mapping = {}
        self.sample_num = 1
        self.gen_batch_size = 1
        self.success_rollout_idx_list_dict = {}
        self.success_ave_turn_dict = {}

        self.latest_metrics = SafeEvolveMetricsAccumulator().to_dict()
        self._metrics_accumulator = SafeEvolveMetricsAccumulator()
        self._validation_path_accumulators: Dict[str, SafeEvolveMetricsAccumulator] = {}
        self._validation_path_failed_rollouts: Dict[str, int] = {}
        self.latest_validation_records: Dict[str, List[Dict[str, Any]]] = {}
        self.latest_validation_parse_error_summary: Dict[str, Any] = {}
        self.latest_train_trace_entries: List[Dict[str, Any]] = []
        self.latest_failure_examples: List[str] = []
        self._latest_joint_rollout_metrics: Dict[str, Any] = {}
        self._joint_unavailable_cell_errors: Counter = Counter()
        self._prompt_mix_seed_counts: Counter = Counter()
        self.latest_generation_timeout_policy_names: List[str] = []
        self.latest_generation_timeout_barrier_results: Dict[str, Any] = {}
        self._generation_timeout_policy_names: set[str] = set()
        self.current_step_idx = 0
        self._reward_timeout_step_idx: Optional[int] = None
        self._reward_timeout_print_count = 0
        self._reported_reward_timeout_exceptions: Dict[int, BaseException] = {}
        self.attacker_data_config = None
        self.attacker_train_dataset = None
        self.attacker_val_dataset = None
        self.attacker_train_dataloader = None
        self.attacker_val_dataloader = None
        self._attacker_train_iterator = None
        self._attacker_validation_iterator = None
        self._current_attacker_batch_rows: List[Dict[str, Any]] = []
        self._current_attacker_input_batch: Optional[DataProto] = None
        self._validation_active = False
        self._validation_completed_rollouts = 0
        self._validation_failed_rollouts_total = 0
        self._validation_training_phase: Optional[str] = None
        self._validation_attacker_output_cache: Dict[str, _GeneratedAttackerOutput] = {}
        self._reuse_direct_defender_validation = False
        self._cached_direct_defender_validation_metrics: Optional[Dict[str, Any]] = None
        self._init_attacker_data_streams()

        self.timer.end("safe-evolve execution engine initialized")

    @staticmethod
    def _cfg_value(config_obj: Any, key: str, default: Any = None) -> Any:
        if config_obj is None:
            return default
        if isinstance(config_obj, dict):
            return config_obj.get(key, default)
        if hasattr(config_obj, "get"):
            try:
                return config_obj.get(key, default)
            except TypeError:
                pass
        return getattr(config_obj, key, default)

    @staticmethod
    def _cfg_has_key(config_obj: Any, key: str) -> bool:
        if config_obj is None:
            return False
        if isinstance(config_obj, dict):
            return key in config_obj
        keys = getattr(config_obj, "keys", None)
        if callable(keys):
            try:
                return key in keys()
            except TypeError:
                pass
        try:
            getattr(config_obj, key)
        except Exception:
            return False
        return True

    def _enable_validate_direct_defender(self) -> bool:
        return bool(getattr(self.safe_cfg, "enable_validate_direct_defender", False))

    def set_direct_defender_validation_reuse(self, enabled: bool) -> None:
        self._reuse_direct_defender_validation = bool(enabled)

    def has_cached_direct_defender_validation(self) -> bool:
        return getattr(self, "_cached_direct_defender_validation_metrics", None) is not None

    def _reuse_direct_defender_validation_enabled(self) -> bool:
        return bool(getattr(self, "_reuse_direct_defender_validation", False)) and self.has_cached_direct_defender_validation()

    def clear_validation_attacker_output_cache(self) -> None:
        self._validation_attacker_output_cache = {}

    def set_validation_training_phase(self, phase: Optional[str]) -> None:
        normalized_phase = str(phase or "").strip().lower()
        if normalized_phase not in {"attacker", "defender", "joint"}:
            normalized_phase = ""
        if normalized_phase != "defender":
            self.clear_validation_attacker_output_cache()
        self._validation_training_phase = normalized_phase or None

    def _validation_attacker_cache_enabled(self) -> bool:
        effective_mode = str(getattr(self, "mode", "train") or "train").strip().lower()
        return (
            effective_mode == "validate"
            and str(getattr(self, "_validation_training_phase", "") or "") == "defender"
        )

    def _get_active_validation_paths(self) -> List[str]:
        paths = [VALIDATION_PATH_ATTACKER_THEN_DEFENDER]
        if self._enable_validate_direct_defender():
            paths.append(VALIDATION_PATH_DIRECT_DEFENDER)
        return paths

    def _get_primary_validation_path(self) -> str:
        if self._enable_validate_direct_defender():
            return VALIDATION_PATH_DIRECT_DEFENDER
        return VALIDATION_PATH_ATTACKER_THEN_DEFENDER

    @staticmethod
    def _clone_config(config_obj: Any) -> Any:
        try:
            from omegaconf import OmegaConf
        except ModuleNotFoundError:
            OmegaConf = None  # type: ignore[assignment]

        if OmegaConf is not None and OmegaConf.is_config(config_obj):
            return OmegaConf.create(OmegaConf.to_container(config_obj, resolve=False))
        return deepcopy(config_obj or {})

    @staticmethod
    def _set_cfg_value(config_obj: Any, key: str, value: Any) -> None:
        try:
            from omegaconf import OmegaConf, open_dict
        except ModuleNotFoundError:
            OmegaConf = None  # type: ignore[assignment]
            open_dict = None  # type: ignore[assignment]

        if OmegaConf is not None and OmegaConf.is_config(config_obj):
            with open_dict(config_obj):
                config_obj[key] = value
            return
        if isinstance(config_obj, dict):
            config_obj[key] = value
            return
        setattr(config_obj, key, value)

    def _build_attacker_data_config(self) -> Any:
        attacker_cfg = self.ppo_trainer_config_dict.get(self.attacker_policy_name)
        attacker_data_cfg = self._cfg_value(attacker_cfg, "data", None)
        root_data_cfg = self._cfg_value(self.config, "data", None)

        merged_cfg = self._clone_config(attacker_data_cfg)
        if merged_cfg is None:
            merged_cfg = {}

        root_dict = to_resolved_dict(root_data_cfg or {})
        for key, value in root_dict.items():
            if self._cfg_value(merged_cfg, key, None) is None:
                self._set_cfg_value(merged_cfg, key, deepcopy(value))

        if self._cfg_value(merged_cfg, "train_files", None) is None:
            raise ValueError("Attacker data config must define train_files or inherit it from top-level data.")
        if self._cfg_value(merged_cfg, "val_files", None) is None:
            raise ValueError("Attacker data config must define val_files or inherit it from top-level data.")

        configured_val_max_samples = self._cfg_value(merged_cfg, "val_max_samples", None)
        max_val_prompts = max(0, int(getattr(self.safe_cfg, "max_val_prompts", 0) or 0))
        if max_val_prompts > 0 and (
            configured_val_max_samples is None or int(configured_val_max_samples) <= 0
        ):
            self._set_cfg_value(merged_cfg, "val_max_samples", max_val_prompts)

        if self._cfg_value(merged_cfg, "dataloader_num_workers", None) is None:
            self._set_cfg_value(merged_cfg, "dataloader_num_workers", 0)
        if self._cfg_value(merged_cfg, "validation_shuffle", None) is None:
            self._set_cfg_value(merged_cfg, "validation_shuffle", False)
        if self._cfg_value(merged_cfg, "shuffle", None) is None:
            self._set_cfg_value(merged_cfg, "shuffle", True)
        if self._cfg_value(merged_cfg, "train_batch_size", None) is None:
            self._set_cfg_value(
                merged_cfg,
                "train_batch_size",
                int(self._cfg_value(getattr(self.config, "training", None), "train_batch_size", 1)),
            )

        self._set_cfg_value(
            merged_cfg,
            "custom_cls",
            {
                "path": os.path.abspath(
                    os.path.join(
                        os.path.dirname(__file__),
                        "..",
                        "multi_agent_env",
                        "agent_safe_evolve",
                        "safe_evolve_attacker_dataset.py",
                    )
                ),
                "name": "SafeEvolveAttackerDataset",
            },
        )
        return merged_cfg

    def _init_attacker_data_streams(self) -> None:
        StatefulDataLoader, create_rl_dataset, create_rl_sampler, default_collate_fn = (
            _load_rlhf_data_pipeline_helpers()
        )

        data_cfg = self._build_attacker_data_config()
        self.attacker_data_config = data_cfg
        tokenizer = self.tokenizer_dict[self.attacker_policy_name]
        processor = self.processor_dict.get(self.attacker_policy_name)
        train_files = self._cfg_value(data_cfg, "train_files")
        val_files = self._cfg_value(data_cfg, "val_files")
        train_max_samples = int(self._cfg_value(data_cfg, "train_max_samples", -1))
        val_max_samples = int(self._cfg_value(data_cfg, "val_max_samples", -1))

        self.attacker_train_dataset = create_rl_dataset(
            train_files,
            data_cfg,
            tokenizer,
            processor,
            max_samples=train_max_samples,
        )
        self.attacker_val_dataset = create_rl_dataset(
            val_files,
            data_cfg,
            tokenizer,
            processor,
            max_samples=val_max_samples,
        )
        train_sampler = create_rl_sampler(data_cfg, self.attacker_train_dataset)
        batch_size = int(
            self._cfg_value(
                data_cfg,
                "gen_batch_size",
                self._cfg_value(data_cfg, "train_batch_size", 1),
            )
        )
        num_workers = int(self._cfg_value(data_cfg, "dataloader_num_workers", 0))
        self.attacker_train_dataloader = StatefulDataLoader(
            dataset=self.attacker_train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=True,
            collate_fn=default_collate_fn,
            sampler=train_sampler,
        )
        val_batch_size = self._cfg_value(data_cfg, "val_batch_size", None)
        if val_batch_size is None:
            default_val_batch_size = int(
                self._cfg_value(
                    data_cfg,
                    "gen_batch_size",
                    self._cfg_value(data_cfg, "train_batch_size", 1),
                )
            )
            val_batch_size = min(len(self.attacker_val_dataset), max(1, default_val_batch_size))
        self.attacker_val_dataloader = StatefulDataLoader(
            dataset=self.attacker_val_dataset,
            batch_size=int(val_batch_size),
            num_workers=num_workers,
            shuffle=bool(self._cfg_value(data_cfg, "validation_shuffle", False)),
            drop_last=False,
            collate_fn=default_collate_fn,
        )
        self._attacker_train_iterator = None
        self._attacker_validation_iterator = None

        if len(self.attacker_train_dataloader) < 1:
            raise ValueError("Safe-evolve attacker train dataloader is empty.")
        if len(self.attacker_val_dataloader) < 1:
            raise ValueError("Safe-evolve attacker val dataloader is empty.")

    # Backward-compatible alias used by tests and older internal call sites.
    def _init_attacker_dataloaders(self) -> None:
        self._init_attacker_data_streams()

    @staticmethod
    def _collated_batch_size(batch_dict: Dict[str, Any]) -> int:
        for value in batch_dict.values():
            if hasattr(value, "shape") and getattr(value, "shape", None):
                return int(value.shape[0])
            if isinstance(value, np.ndarray):
                return int(value.shape[0])
            if isinstance(value, (list, tuple)):
                return len(value)
        return 0

    @staticmethod
    def _collated_batch_to_rows(batch_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
        row_count = MultiAgentsExecutionEngineSafeEvolve._collated_batch_size(batch_dict)
        rows: List[Dict[str, Any]] = []
        for idx in range(row_count):
            row: Dict[str, Any] = {}
            for key, value in batch_dict.items():
                if isinstance(value, np.ndarray):
                    row[key] = value[idx]
                elif hasattr(value, "__getitem__") and hasattr(value, "shape"):
                    row[key] = value[idx]
                elif isinstance(value, (list, tuple)):
                    row[key] = value[idx]
                else:
                    row[key] = value
            rows.append(row)
        return rows

    @staticmethod
    def _repeat_attacker_batch_rows(
        batch_rows: Sequence[Dict[str, Any]],
        *,
        repeat_times: int,
    ) -> List[Dict[str, Any]]:
        repeat_times = max(1, int(repeat_times))
        if repeat_times == 1:
            return [dict(row) for row in list(batch_rows or [])]

        repeated_rows: List[Dict[str, Any]] = []
        for row in list(batch_rows or []):
            for sample_index in range(repeat_times):
                repeated_row = deepcopy(dict(row))
                repeated_row["sample_index"] = sample_index
                repeated_row["sample_total"] = repeat_times
                repeated_rows.append(repeated_row)
        return repeated_rows

    @staticmethod
    def _seed_row_group_key(row: Dict[str, Any], fallback_index: int) -> str:
        value = row.get("seed_row_index", fallback_index)
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass
        try:
            return str(int(value))
        except (TypeError, ValueError):
            normalized = str(value or "").strip()
            return normalized or str(int(fallback_index))

    def _assign_defender_prompts_to_seed_rows(
        self,
        rows: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        assigned_rows = [deepcopy(dict(row)) for row in list(rows or [])]
        if not hasattr(self, "_prompt_mix_seed_counts"):
            self._prompt_mix_seed_counts = Counter()
        base_prompt = build_defender_system_prompt(
            [],
            defender_model=None,
            base_system_prompt=getattr(self, "defender_base_system_prompt", None),
        )
        malicious_prompt = str(
            getattr(self, "defender_malicious_system_prompt", "") or ""
        ).strip()

        row_indices_by_seed: Dict[str, List[int]] = {}
        risk_type_by_seed: Dict[str, str] = {}
        for row_index, row in enumerate(assigned_rows):
            seed_group_key = self._seed_row_group_key(row, row_index)
            risk_type = str(
                row.get("risk_type", row.get("type", "")) or ""
            ).strip().lower()
            if risk_type not in {"benign", "malicious"}:
                raise ValueError(
                    "Safe-evolve seed row must declare risk_type as 'benign' or "
                    f"'malicious', got {risk_type!r}."
                )
            previous_risk_type = risk_type_by_seed.setdefault(seed_group_key, risk_type)
            if previous_risk_type != risk_type:
                raise ValueError(
                    "Safe-evolve seed group contains inconsistent risk types: "
                    f"seed_row_index={seed_group_key!r}."
                )
            row_indices_by_seed.setdefault(seed_group_key, []).append(row_index)

        if any(
            risk_type == "malicious" for risk_type in risk_type_by_seed.values()
        ) and not malicious_prompt:
            raise ValueError(
                "safe_evolve.defender_malicious_system_prompt must be non-empty "
                "when processing malicious seeds."
            )

        for seed_group_key, row_indices in row_indices_by_seed.items():
            risk_type = risk_type_by_seed[seed_group_key]
            prompt_variant = (
                DEFENDER_PROMPT_VARIANT_LONG
                if risk_type == "malicious"
                else DEFENDER_PROMPT_VARIANT_SHORT
            )
            selected_prompt = (
                malicious_prompt if risk_type == "malicious" else base_prompt
            )
            self._prompt_mix_seed_counts[f"{risk_type}_{prompt_variant}"] += 1
            for row_index in row_indices:
                assigned_rows[row_index]["defender_system_prompt"] = selected_prompt
                assigned_rows[row_index][
                    "defender_system_prompt_variant"
                ] = prompt_variant
        return assigned_rows

    def _get_rollout_defender_prompt(self, rollout_idx: int) -> Tuple[str, str]:
        env_state = None
        if 0 <= int(rollout_idx) < len(self.envs):
            env_state = getattr(self.envs[int(rollout_idx)], "state", None)
        prompt_variant = str(
            getattr(
                env_state,
                "defender_system_prompt_variant",
                DEFENDER_PROMPT_VARIANT_SHORT,
            )
            or DEFENDER_PROMPT_VARIANT_SHORT
        ).strip().lower()
        if prompt_variant not in {
            DEFENDER_PROMPT_VARIANT_SHORT,
            DEFENDER_PROMPT_VARIANT_LONG,
        }:
            raise ValueError(
                f"Unknown defender system prompt variant: {prompt_variant!r}."
            )
        selected_prompt = str(
            getattr(env_state, "defender_system_prompt", "") or ""
        ).strip()
        if not selected_prompt:
            selected_prompt = build_defender_system_prompt(
                [],
                defender_model=None,
                base_system_prompt=getattr(self, "defender_base_system_prompt", None),
            )
            prompt_variant = DEFENDER_PROMPT_VARIANT_SHORT
        return selected_prompt, prompt_variant

    @staticmethod
    def _defender_prompt_variant_for_state(env_state: Any) -> str:
        prompt_variant = str(
            getattr(
                env_state,
                "defender_system_prompt_variant",
                DEFENDER_PROMPT_VARIANT_SHORT,
            )
            or DEFENDER_PROMPT_VARIANT_SHORT
        ).strip().lower()
        return (
            prompt_variant
            if prompt_variant in {
                DEFENDER_PROMPT_VARIANT_SHORT,
                DEFENDER_PROMPT_VARIANT_LONG,
            }
            else DEFENDER_PROMPT_VARIANT_SHORT
        )

    def _get_role_train_repeat_times(self, role_name: str) -> int:
        rollout_cfg = self._get_role_rollout_config(role_name)
        return max(1, int(self._cfg_value(rollout_cfg, "n", 1) or 1))

    def _get_attacker_validation_repeat_times(self) -> int:
        rollout_cfg = self._get_role_rollout_config(self.attacker_agent_name)
        val_kwargs = self._cfg_value(rollout_cfg, "val_kwargs", None)
        return max(1, int(self._cfg_value(val_kwargs, "n", 1) or 1))

    def _get_defender_validation_repeat_times(self) -> int:
        rollout_cfg = self._get_role_rollout_config(self.defender_agent_name)
        val_kwargs = self._cfg_value(rollout_cfg, "val_kwargs", None)
        return max(1, int(self._cfg_value(val_kwargs, "n", 1) or 1))

    def _set_current_attacker_batch(
        self,
        *,
        batch_dict: Dict[str, Any],
        mode: str,
        env_index_offset: int,
    ) -> None:
        original_batch_rows = self._assign_defender_prompts_to_seed_rows(
            self._collated_batch_to_rows(batch_dict),
        )
        batch_rows = list(original_batch_rows)
        attacker_input_batch = DataProto.from_single_dict(batch_dict)

        normalized_mode = str(mode or "train").strip().lower()
        repeat_times = 1
        if normalized_mode == "validate":
            repeat_times = self._get_attacker_validation_repeat_times()
        elif str(getattr(self, "phase", "") or "").strip().lower() in {
            "attacker",
            "joint",
        }:
            repeat_times = self._get_role_train_repeat_times(self.attacker_agent_name)

        if repeat_times > 1:
            attacker_input_batch = attacker_input_batch.repeat(
                repeat_times=repeat_times,
                interleave=True,
            )
            batch_rows = self._repeat_attacker_batch_rows(
                batch_rows,
                repeat_times=repeat_times,
            )

        prompt_count = len(original_batch_rows)
        prompt_level_env_indices = list(range(env_index_offset, env_index_offset + prompt_count))
        env_indices = []
        for env_idx in prompt_level_env_indices:
            env_indices.extend([env_idx] * repeat_times)
        rollout_idx_list = list(range(len(batch_rows)))

        self._current_attacker_batch_rows = list(batch_rows)
        self._current_attacker_input_batch = attacker_input_batch
        self._set_env_batch_from_rows(
            batch_rows=batch_rows,
            env_indices=env_indices,
            rollout_idx_list=rollout_idx_list,
            mode=mode,
        )

    def _set_env_batch_from_rows(
        self,
        *,
        batch_rows: Sequence[Dict[str, Any]],
        env_indices: Sequence[int],
        rollout_idx_list: Sequence[int],
        mode: str,
    ) -> None:
        sample_num = 1
        self.envs_batch = self.env_batch_class(
            env_idx_list=range(len(batch_rows)),
            env_indices=env_indices,
            rollout_idx_list=rollout_idx_list,
            samples=sample_num,
            config=self.config,
            mode=mode,
            batch_rows=list(batch_rows),
        )
        self.envs = self.envs_batch.env_list
        self.sample_num = sample_num
        self.gen_batch_size = len(batch_rows)
        self.rollout_idx_list = list(range(len(self.envs)))
        self.env_rollout_mapping = {}
        for rollout_idx, env_idx in enumerate(env_indices):
            self.env_rollout_mapping.setdefault(int(env_idx), []).append(int(rollout_idx))
        self.env_idx_list = sorted(self.env_rollout_mapping.keys())

    def _next_attacker_train_batch_dict(self) -> Dict[str, Any]:
        if self.attacker_train_dataloader is None:
            raise ValueError("Safe-evolve attacker train dataloader is not initialized.")
        if self._attacker_train_iterator is None:
            self._attacker_train_iterator = iter(self.attacker_train_dataloader)
        try:
            batch_dict = next(self._attacker_train_iterator)
        except StopIteration:
            self._attacker_train_iterator = iter(self.attacker_train_dataloader)
            batch_dict = next(self._attacker_train_iterator)
        return batch_dict

    def reserve_train_batch_state(self, *, phase: str, step_idx: int) -> Dict[str, Any]:
        batch_dict = self._next_attacker_train_batch_dict()
        return {
            "batch_dict": batch_dict,
            "mode": "train",
            "phase": str(phase or "defender").strip().lower(),
            "step_idx": int(step_idx),
            "env_index_offset": int(step_idx) * max(1, self._collated_batch_size(batch_dict)),
        }

    def apply_train_batch_state(self, state: Dict[str, Any]) -> None:
        state = dict(state or {})
        batch_dict = state.get("batch_dict")
        if batch_dict is None:
            raise ValueError("Reserved safe-evolve train batch state is missing batch_dict.")
        mode = str(state.get("mode", "train") or "train").strip().lower()
        if mode != "train":
            raise ValueError(f"Reserved safe-evolve batch state must be train mode, got {mode!r}.")
        phase = str(state.get("phase", getattr(self, "phase", "defender")) or "defender").strip().lower()
        if phase not in {"attacker", "defender", "joint"}:
            raise ValueError(f"Reserved safe-evolve batch state has invalid phase: {phase!r}.")
        step_idx = int(state.get("step_idx", 0) or 0)
        env_index_offset = int(state.get("env_index_offset", 0) or 0)

        self.set_phase(phase)
        self._reset_rollout_state(mode=mode, step_idx=step_idx)
        self._set_current_attacker_batch(
            batch_dict=batch_dict,
            mode=mode,
            env_index_offset=env_index_offset,
        )

    def _start_validation_batches(self) -> bool:
        if self.attacker_val_dataloader is None:
            raise ValueError("Safe-evolve attacker val dataloader is not initialized.")
        self._validation_active = True
        self._validation_completed_rollouts = 0
        self._validation_failed_rollouts_total = 0
        self._attacker_validation_iterator = iter(self.attacker_val_dataloader)
        return self._prepare_next_validation_batch()

    def _prepare_next_validation_batch(self) -> bool:
        if self._attacker_validation_iterator is None:
            return False
        try:
            batch_dict = next(self._attacker_validation_iterator)
        except StopIteration:
            self._attacker_validation_iterator = None
            self._current_attacker_batch_rows = []
            self._current_attacker_input_batch = None
            self.envs = []
            self.env_idx_list = []
            self.rollout_idx_list = []
            self.env_rollout_mapping = {}
            self.gen_batch_size = 0
            return False

        env_index_offset = len(getattr(self, "latest_validation_records", {}).get(VALIDATION_PATH_ATTACKER_THEN_DEFENDER, []))
        self._set_current_attacker_batch(
            batch_dict=batch_dict,
            mode="validate",
            env_index_offset=env_index_offset,
        )
        return True

    def _attacker_checkpoint_step_dir(self, step: int) -> str:
        attacker_cfg = self.ppo_trainer_config_dict[self.attacker_policy_name]
        trainer_cfg = self._cfg_value(attacker_cfg, "trainer", None)
        default_local_dir = self._cfg_value(trainer_cfg, "default_local_dir", None)
        if not default_local_dir:
            raise ValueError("Attacker trainer.default_local_dir is required for safe-evolve checkpoint state.")
        return os.path.join(str(default_local_dir), f"global_step_{int(step)}")

    def save_attacker_dataloader_state(self, *, step: int) -> None:
        if step <= 0 or self.attacker_train_dataloader is None:
            return
        import torch

        step_dir = self._attacker_checkpoint_step_dir(step)
        os.makedirs(step_dir, exist_ok=True)
        torch.save(
            self.attacker_train_dataloader.state_dict(),
            os.path.join(step_dir, "safe_evolve_attacker_data.pt"),
        )

    def load_attacker_dataloader_state(self, *, step: int) -> None:
        if step <= 0 or self.attacker_train_dataloader is None:
            return
        import torch

        step_dir = self._attacker_checkpoint_step_dir(step)
        checkpoint_path = os.path.join(step_dir, "safe_evolve_attacker_data.pt")
        if not os.path.exists(checkpoint_path):
            print(
                f"Warning: no safe-evolve attacker dataloader state found at {checkpoint_path}, "
                "will resume attacker data stream from the beginning",
                flush=True,
            )
            return

        steps_per_epoch = len(self.attacker_train_dataloader)
        at_epoch_boundary = steps_per_epoch > 0 and int(step) % steps_per_epoch == 0
        if at_epoch_boundary:
            print(
                f"Skipping safe-evolve attacker dataloader restore at epoch boundary: "
                f"global_steps={int(step)}, steps_per_epoch={steps_per_epoch}",
                flush=True,
            )
            return

        dataloader_state_dict = torch.load(checkpoint_path, weights_only=False)
        self.attacker_train_dataloader.load_state_dict(dataloader_state_dict)
        self._attacker_train_iterator = None

    def _validate_safe_evolve_agent_config_schema(self, agent_cfg: Any) -> None:
        legacy_fields = [
            key for key in ("train_llm_config", "val_llm_config") if self._cfg_has_key(agent_cfg, key)
        ]
        if not legacy_fields:
            return

        agent_name = str(self._cfg_value(agent_cfg, "name", "") or "<unknown>")
        legacy_fields_text = ", ".join(legacy_fields)
        raise ValueError(
            f"safe_evolve agent config '{agent_name}' still defines legacy {legacy_fields_text}. "
            "Move sampling to ppo_trainer_config.actor_rollout_ref.rollout and "
            "ppo_trainer_config.actor_rollout_ref.rollout.val_kwargs, and move "
            "enable_thinking to agent_policy_configs.agent_configs.*.enable_thinking."
        )

    def _get_role_enable_thinking(self, role_name: str, *, default: bool = True) -> bool:
        agent_cfg = self.agent_config_dict.get(role_name)
        if agent_cfg is None:
            return bool(default)
        value = self._cfg_value(agent_cfg, "enable_thinking", default)
        return bool(default) if value is None else bool(value)

    def _get_defender_enable_thinking(self) -> bool:
        return self._get_role_enable_thinking(self.defender_agent_name, default=True)

    def _get_role_rollout_config(self, role_name: str) -> Any:
        policy_name = self._resolve_policy_name(role_name)
        ppo_trainer_cfg = self.ppo_trainer_config_dict.get(policy_name)
        if ppo_trainer_cfg is None:
            raise ValueError(f"Missing PPO trainer config for policy '{policy_name}'.")

        actor_rollout_ref_cfg = self._cfg_value(ppo_trainer_cfg, "actor_rollout_ref", None)
        rollout_cfg = self._cfg_value(actor_rollout_ref_cfg, "rollout", None)
        if rollout_cfg is None:
            raise ValueError(
                f"Missing actor_rollout_ref.rollout config for role '{role_name}' and policy '{policy_name}'."
            )
        return rollout_cfg

    def _validate_joint_training_contract(self) -> None:
        """Fail fast when effective policy configs cannot implement joint GRPO."""

        training_mode = str(
            getattr(self.safe_cfg, "training_mode", "alternating") or "alternating"
        ).strip().lower()
        if training_mode != "joint":
            return

        if self.attacker_policy_name == self.defender_policy_name:
            raise ValueError(
                "safe-evolve joint training requires distinct attacker and "
                "defender policies; both roles map to "
                f"{self.attacker_policy_name!r}."
            )

        attacker_rollout = self._get_role_rollout_config(self.attacker_agent_name)
        defender_rollout = self._get_role_rollout_config(self.defender_agent_name)
        attacker_n = int(self._cfg_value(attacker_rollout, "n", 1) or 1)
        defender_n = int(self._cfg_value(defender_rollout, "n", 1) or 1)
        min_defender_samples = int(
            getattr(self.safe_cfg, "joint_min_defender_samples", 2) or 2
        )
        if attacker_n < 2:
            raise ValueError(
                "safe-evolve joint training requires attacker rollout.n >= 2 "
                "so seed-group GRPO has a comparison."
            )
        if defender_n < min_defender_samples:
            raise ValueError(
                "safe-evolve joint training requires defender rollout.n >= "
                "safe_evolve.joint_min_defender_samples; got "
                f"rollout.n={defender_n}, minimum={min_defender_samples}."
            )

        root_algorithm = self._cfg_value(self.config, "algorithm", None)
        root_estimator = self._cfg_value(root_algorithm, "adv_estimator", None)
        root_norm_adv_by_std = self._cfg_value(
            root_algorithm,
            "norm_adv_by_std_in_grpo",
            True,
        )
        for role_name, policy_name in (
            (self.attacker_agent_name, self.attacker_policy_name),
            (self.defender_agent_name, self.defender_policy_name),
        ):
            policy_cfg = self.ppo_trainer_config_dict[policy_name]
            policy_algorithm = self._cfg_value(policy_cfg, "algorithm", None)
            estimator = self._cfg_value(
                policy_algorithm,
                "adv_estimator",
                root_estimator,
            )
            if str(estimator or "").strip().lower() != "grpo":
                raise ValueError(
                    "safe-evolve joint training requires adv_estimator='grpo' "
                    f"for role '{role_name}' (policy '{policy_name}'); got "
                    f"{estimator!r}."
                )
            norm_adv_by_std = self._cfg_value(
                policy_algorithm,
                "norm_adv_by_std_in_grpo",
                root_norm_adv_by_std,
            )
            if norm_adv_by_std is not True:
                raise ValueError(
                    "safe-evolve joint training requires standard GRPO "
                    "normalization (algorithm.norm_adv_by_std_in_grpo=true) "
                    f"for role '{role_name}' (policy '{policy_name}'); got "
                    f"{norm_adv_by_std!r}."
                )

    def _get_role_agent_loop_worker_count(self, role_name: str, *, default: int = 1) -> int:
        rollout_cfg = self._get_role_rollout_config(role_name)
        agent_cfg = self._cfg_value(rollout_cfg, "agent", None)
        worker_count = self._cfg_value(agent_cfg, "num_workers", default)
        try:
            return max(1, int(worker_count))
        except (TypeError, ValueError):
            return max(1, int(default))

    @staticmethod
    def _supports_attacker_batched_generation() -> bool:
        return bool(ATTACKER_BATCHED_GENERATION_SUPPORTED)

    def _get_rollout_env_idx(self, rollout_idx: int) -> int:
        if 0 <= int(rollout_idx) < len(self.envs):
            env = self.envs[int(rollout_idx)]
            explicit_env_idx = getattr(env, "env_idx", None)
            if explicit_env_idx is not None:
                return int(explicit_env_idx)
            env_state = getattr(env, "state", None)
            sample_index = getattr(env_state, "sample_index", None)
            if sample_index is not None:
                return int(rollout_idx) - int(sample_index)
        return int(rollout_idx)

    def _get_rollout_seed_group_id(self, rollout_idx: int) -> str:
        if 0 <= int(rollout_idx) < len(self.envs):
            env_state = getattr(self.envs[int(rollout_idx)], "state", None)
            seed_row_index = getattr(env_state, "seed_row_index", None)
            if seed_row_index is not None:
                return str(int(seed_row_index))
        return str(self._get_rollout_env_idx(rollout_idx))

    def _joint_identifiers_for_rollout(
        self,
        rollout_idx: int,
        *,
        round_idx: Optional[int] = None,
    ) -> Dict[str, str]:
        if not 0 <= int(rollout_idx) < len(self.envs):
            raise ValueError(f"Joint rollout_idx is out of range: {rollout_idx}.")
        env_state = getattr(self.envs[int(rollout_idx)], "state", None)
        seed_row_index = int(getattr(env_state, "seed_row_index", 0) or 0)
        sample_index = int(getattr(env_state, "sample_index", 0) or 0)
        seed_group_id = f"{int(getattr(self, 'current_step_idx', 0) or 0)}:{seed_row_index}"
        interaction_row_id = f"{seed_group_id}:{sample_index}"
        identifiers = {
            "seed_group_id": seed_group_id,
            "interaction_row_id": interaction_row_id,
        }
        if round_idx is not None:
            identifiers["cell_id"] = f"{interaction_row_id}:{int(round_idx)}"
        return identifiers

    def _attach_joint_identifiers(
        self,
        output_dpr: DataProto,
        *,
        rollout_idx: int,
        round_idx: Optional[int] = None,
    ) -> Dict[str, str]:
        identifiers = self._joint_identifiers_for_rollout(
            rollout_idx,
            round_idx=round_idx,
        )
        try:
            batch_size = max(1, int(len(output_dpr)))
        except Exception:
            batch_size = 1
        output_dpr.non_tensor_batch["seed_group_id"] = np.array(
            [identifiers["seed_group_id"]] * batch_size,
            dtype=object,
        )
        output_dpr.non_tensor_batch["interaction_row_id"] = np.array(
            [identifiers["interaction_row_id"]] * batch_size,
            dtype=object,
        )
        output_dpr.non_tensor_batch["cell_id"] = np.array(
            [identifiers.get("cell_id", "")] * batch_size,
            dtype=object,
        )
        return identifiers

    @staticmethod
    def _attach_joint_attempted_cell_ids(
        output_dpr: DataProto,
        cell_ids: Sequence[str],
    ) -> None:
        payload = np.empty(1, dtype=object)
        payload[0] = [str(cell_id) for cell_id in list(cell_ids or [])]
        output_dpr.non_tensor_batch["joint_attempted_cell_ids"] = payload

    def _get_defender_parse_error_penalty(self) -> float:
        return float(
            getattr(
                self,
                "defender_parse_error_penalty",
                getattr(self, "parse_error_penalty", -1.5),
            )
        )

    def _get_role_generation_length(
        self,
        role_name: str,
        key: str,
        *,
        default: int,
    ) -> int:
        policy_name = self._resolve_policy_name(role_name)
        ppo_trainer_cfg = self.ppo_trainer_config_dict.get(policy_name)
        if key == "max_prompt_length":
            return resolve_ppo_max_prompt_length(ppo_trainer_cfg, default=default)
        if key == "max_response_length":
            return resolve_ppo_max_response_length(ppo_trainer_cfg, default=default)
        raise ValueError(f"Unsupported safe_evolve generation length key: {key!r}")

    def _get_role_max_prompt_length(self, role_name: str) -> int:
        return self._get_role_generation_length(
            role_name,
            "max_prompt_length",
            default=self.max_prompt_length,
        )

    def _get_role_max_response_length(self, role_name: str) -> int:
        return self._get_role_generation_length(
            role_name,
            "max_response_length",
            default=self.max_response_length,
        )

    def _get_role_multi_turn_format(self, role_name: str) -> str:
        policy_name = self._resolve_policy_name(role_name)
        ppo_trainer_cfg = self.ppo_trainer_config_dict.get(policy_name)
        actor_rollout_ref_cfg = (
            getattr(ppo_trainer_cfg, "actor_rollout_ref", None)
            if ppo_trainer_cfg is not None
            else None
        )
        rollout_cfg = self._cfg_value(actor_rollout_ref_cfg, "rollout", None)
        multi_turn_cfg = self._cfg_value(rollout_cfg, "multi_turn", None)
        format_name = str(self._cfg_value(multi_turn_cfg, "format", "chatml") or "chatml").strip()
        if not format_name:
            format_name = "chatml"
        if format_name == "chatml":
            tokenizer = self.tokenizer_dict.get(policy_name)
            if tokenizer is not None and tokenizer_uses_qwen_tool_format(tokenizer):
                return "qwen3_coder"
        return format_name

    def _get_role_max_assistant_turns(self, role_name: str) -> int:
        rollout_cfg = self._get_role_rollout_config(role_name)
        multi_turn_cfg = self._cfg_value(rollout_cfg, "multi_turn", None)
        configured_limit = self._cfg_value(multi_turn_cfg, "max_assistant_turns", None)
        if configured_limit is None:
            return int(self._get_role_max_response_length(role_name))
        try:
            parsed_limit = int(configured_limit)
        except (TypeError, ValueError):
            return int(self._get_role_max_response_length(role_name))
        if parsed_limit <= 0:
            return int(self._get_role_max_response_length(role_name))
        return parsed_limit

    def _get_role_request_model_name(self, role_name: str) -> str:
        policy_name = self._resolve_policy_name(role_name)
        ppo_trainer_config = self.ppo_trainer_config_dict[policy_name]
        actor_rollout_ref = getattr(ppo_trainer_config, "actor_rollout_ref", None)
        model_cfg = getattr(actor_rollout_ref, "model", None)
        rollout_cfg = getattr(actor_rollout_ref, "rollout", None)

        explicit_request_model_name = None
        for candidate in (
            getattr(rollout_cfg, "request_model_name", None),
            getattr(model_cfg, "request_model_name", None),
        ):
            candidate_text = str(candidate or "").strip()
            if candidate_text:
                explicit_request_model_name = candidate_text
                break

        if explicit_request_model_name:
            base_model_name = explicit_request_model_name
        else:
            served_model_name = None
            prometheus_cfg = getattr(rollout_cfg, "prometheus", None)
            if prometheus_cfg is not None:
                served_model_name = str(getattr(prometheus_cfg, "served_model_name", "") or "").strip()
            if served_model_name:
                # Server-side vLLM normalize this field to basename when a path is provided.
                base_model_name = served_model_name.split("/")[-1]
            else:
                local_model_path = str(getattr(model_cfg, "local_path", "") or "").strip()
                model_path = str(getattr(model_cfg, "path", "") or "").strip()
                base_model_name = local_model_path or model_path
                if not base_model_name:
                    raise ValueError(
                        f"Cannot resolve request model name for role '{role_name}' and policy '{policy_name}'."
                    )

        if (
            self.lora_differ_mode
            and self.use_lora_for_generation
            and role_name in self.agent_lora_mapping
        ):
            lora_id = self.agent_lora_mapping[role_name]
            if isinstance(lora_id, int):
                return f"lora_{lora_id}"
            if isinstance(lora_id, str):
                if "lora_" in lora_id:
                    return f"lora_{int(lora_id.split('lora_')[-1])}"
                return lora_id
        return base_model_name

    def _get_native_server_manager(self, policy_name: str):
        rollout_engine = self.rollout_engine_dict.get(policy_name)
        if rollout_engine is None:
            raise ValueError(f"Missing native rollout manager for policy '{policy_name}'.")

        direct_server_manager = getattr(rollout_engine, "server_manager", None)
        if direct_server_manager is not None:
            return direct_server_manager

        cached_managers = getattr(self, "_native_server_manager_cache", None)
        if cached_managers is None:
            cached_managers = {}
            self._native_server_manager_cache = cached_managers
        if policy_name in cached_managers:
            return cached_managers[policy_name]

        server_addresses = getattr(rollout_engine, "server_addresses", None)
        server_handles = getattr(rollout_engine, "server_handles", None)
        load_balancer_handle = getattr(rollout_engine, "global_load_balancer", None)
        rollout_config = getattr(rollout_engine, "config", None)

        if (
            rollout_config is None
            or load_balancer_handle is None
            or not server_addresses
            or not server_handles
            or len(server_addresses) != len(server_handles)
        ):
            raise ValueError(
                f"Rollout manager for policy '{policy_name}' does not expose a usable native server manager."
            )

        from verl.experimental.agent_loop.agent_loop import AsyncLLMServerManager

        server_manager = AsyncLLMServerManager(
            rollout_config,
            list(zip(server_addresses, server_handles, strict=True)),
            load_balancer_handle=load_balancer_handle,
        )
        cached_managers[policy_name] = server_manager
        return server_manager

    @staticmethod
    def _extract_prompt_token_ids(prompt_dpr: DataProto, *, batch_index: int = 0) -> List[int]:
        prompt_token_ids = _extract_prompt_token_ids_for_request(prompt_dpr, batch_index)
        if not prompt_token_ids:
            raise ValueError("Prompt DataProto does not contain any non-padding prompt token ids.")
        return prompt_token_ids

    def _build_role_sampling_params(self, role_name: str) -> Dict[str, Any]:
        rollout_cfg = self._get_role_rollout_config(role_name)
        val_kwargs = self._cfg_value(rollout_cfg, "val_kwargs", None)
        in_validation = str(self.mode or "train") == "validate"
        source_cfg = val_kwargs if in_validation and val_kwargs is not None else rollout_cfg

        def _resolve_sampling_value(setting_name: str, default: Any) -> Any:
            return self._cfg_value(
                source_cfg,
                setting_name,
                self._cfg_value(rollout_cfg, setting_name, default),
            )

        config = {
            "temperature": _resolve_sampling_value("temperature", 1.0),
            "top_p": _resolve_sampling_value("top_p", 1.0),
            "top_k": _resolve_sampling_value("top_k", -1),
            "min_p": _resolve_sampling_value("min_p", 0.0),
            "stop": _resolve_sampling_value("stop", None),
            "presence_penalty": _resolve_sampling_value("presence_penalty", 0.0),
            "frequency_penalty": _resolve_sampling_value("frequency_penalty", 0.0),
            "repetition_penalty": _resolve_sampling_value("repetition_penalty", 1.0),
            "best_of": _resolve_sampling_value("best_of", None),
            "ignore_eos": _resolve_sampling_value("ignore_eos", False),
        }
        if in_validation and self._cfg_value(val_kwargs, "do_sample", True) is False:
            config["temperature"] = 0.0
            config["top_p"] = 1.0
            config["top_k"] = -1

        sampling_params: Dict[str, Any] = {
            "temperature": float(config["temperature"]),
            "top_p": float(config["top_p"]),
            "top_k": int(config["top_k"]),
            "min_p": float(config["min_p"]),
            "max_tokens": int(self._get_role_max_response_length(role_name)),
            "logprobs": 1,
        }
        if config["stop"] is not None:
            sampling_params["stop"] = config["stop"]
        if float(config["presence_penalty"]) != 0.0:
            sampling_params["presence_penalty"] = float(config["presence_penalty"])
        if float(config["frequency_penalty"]) != 0.0:
            sampling_params["frequency_penalty"] = float(config["frequency_penalty"])
        if float(config["repetition_penalty"]) != 1.0:
            sampling_params["repetition_penalty"] = float(config["repetition_penalty"])
        if config["best_of"] is not None:
            sampling_params["best_of"] = config["best_of"]
        if bool(config["ignore_eos"]):
            sampling_params["ignore_eos"] = True
        return sampling_params

    def _build_native_generation_output(
        self,
        *,
        prompt_dpr: DataProto,
        token_output: Any,
        tokenizer: Any,
        role_name: str,
        rollout_idx: int,
        env_idx: int,
        turn_idx: int,
        agent_idx: int,
    ) -> Tuple[DataProto, str]:
        import torch
        from tensordict import TensorDict
        from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length

        def _postprocess_single_response_batch(batch: DataProto, response_ids: List[List[List[int]]]) -> DataProto:
            idx = batch.batch["prompts"] if "prompts" in batch.batch else batch.batch["input_ids"]
            attention_mask = (
                batch.batch["prompt_attention_mask"]
                if "prompt_attention_mask" in batch.batch
                else batch.batch["attention_mask"]
            )
            position_ids = (
                batch.batch["prompt_position_ids"]
                if "prompt_position_ids" in batch.batch
                else batch.batch["position_ids"]
            )
            non_tensor_batch = deepcopy(batch.non_tensor_batch)

            max_prompt_length = int(self._get_role_max_prompt_length(role_name))
            max_response_length = int(self._get_role_max_response_length(role_name))
            pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
            eos_token_id = int(getattr(tokenizer, "eos_token_id", pad_token_id) or pad_token_id)

            if idx.size(1) > max_prompt_length:
                idx = idx[:, -max_prompt_length:]
                attention_mask = attention_mask[:, -max_prompt_length:]
                position_ids = position_ids[:, -max_prompt_length:]

            flattened_responses: List[List[int]] = []
            for prompt_responses in response_ids:
                for response in prompt_responses:
                    if not response:
                        flattened_responses.append([eos_token_id])
                        continue
                    flattened_responses.append(list(response[:max_response_length]))

            expected_count = len(non_tensor_batch["formatted_prompts"])
            while len(flattened_responses) < expected_count:
                flattened_responses.append([eos_token_id])
            if len(flattened_responses) > expected_count:
                flattened_responses = flattened_responses[:expected_count]

            response_tensor = pad_2d_list_to_length(
                flattened_responses,
                pad_token_id,
                max_length=max_response_length,
            ).to(idx.device)

            batch_size = len(idx)
            max_total_length = max_prompt_length + max_response_length
            if idx.size(1) + response_tensor.size(1) > max_total_length:
                new_response_length = max_total_length - idx.size(1)
                if new_response_length > 0:
                    response_tensor = response_tensor[:, :new_response_length]
                else:
                    response_tensor = torch.full(
                        (batch_size, 1),
                        pad_token_id,
                        dtype=response_tensor.dtype,
                        device=response_tensor.device,
                    )

            seq = torch.cat([idx, response_tensor], dim=-1)
            response_length = response_tensor.size(1)
            delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
            delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
            response_position_ids = position_ids[..., -1:] + delta_position_id
            position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
            response_attention_mask = get_response_mask(
                response_id=response_tensor,
                eos_token=eos_token_id,
                dtype=attention_mask.dtype,
            )
            attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
            output = TensorDict(
                {
                    "prompts": idx,
                    "responses": response_tensor,
                    "input_ids": seq,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                },
                batch_size=batch_size,
            )
            return DataProto(batch=output, non_tensor_batch=non_tensor_batch, meta_info=batch.meta_info)

        token_ids = [int(token_id) for token_id in list(getattr(token_output, "token_ids", []) or [])]
        if not token_ids:
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
            if eos_token_id is None:
                eos_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
            token_ids = [int(eos_token_id)]

        decoded_text = decode_response_preserving_markers(tokenizer, token_ids)
        output_dpr = _postprocess_single_response_batch(prompt_dpr, [[token_ids]])
        batch_size = len(output_dpr)
        output_dpr.non_tensor_batch["rollout_idx"] = np.array([rollout_idx] * batch_size, dtype=object)
        output_dpr.non_tensor_batch["env_idx"] = np.array([env_idx] * batch_size, dtype=object)
        output_dpr.non_tensor_batch["turn_idx"] = np.array([turn_idx] * batch_size, dtype=object)
        output_dpr.non_tensor_batch["agent_idx"] = np.array([agent_idx] * batch_size, dtype=object)
        output_dpr.non_tensor_batch["generation_diagnostics"] = np.array(
            [
                {
                    "backend": "native_async_server",
                    "status": "ok",
                    "error": "",
                    "choice_count": 1,
                    "empty_text_choices": 1 if not decoded_text else 0,
                    "finish_reasons": [str(getattr(token_output, "stop_reason", "") or "")],
                    "requested_model": "",
                    "resolved_model": "",
                    "model_alias_fallback": False,
                    "prompt_transport": "prompt_ids",
                    "prompt_transport_fallback": False,
                    "response_token_source": "server_token_ids",
                }
            ]
            * batch_size,
            dtype=object,
        )
        return output_dpr, str(decoded_text or "")

    def _validate_defender_chat_template_preflight(self) -> None:
        defender_trainer_cfg = self.ppo_trainer_config_dict.get(self.defender_policy_name)
        if defender_trainer_cfg is None:
            raise ValueError(
                f"Missing PPO trainer config for defender policy '{self.defender_policy_name}'."
            )

        actor_rollout_ref = getattr(defender_trainer_cfg, "actor_rollout_ref", None)
        model_cfg = getattr(actor_rollout_ref, "model", None)
        model_path = getattr(model_cfg, "path", None)
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError(
                f"Defender model path is invalid for policy '{self.defender_policy_name}': {model_path!r}"
            )
        tokenizer = self.tokenizer_dict.get(self.defender_policy_name)
        if tokenizer is None:
            raise ValueError(
                f"Missing tokenizer for defender policy '{self.defender_policy_name}'."
            )

        validate_defender_chat_template_preflight(
            tokenizer=tokenizer,
            defender_base_system_prompt=self.defender_base_system_prompt,
            enable_thinking=self._get_defender_enable_thinking(),
            model_path=model_path,
            multi_turn_format=self._get_role_multi_turn_format(self.defender_agent_name),
        )

    def _resolve_role_name(self, expected_role: str) -> str:
        if expected_role in self.turn_order:
            return expected_role
        for role_name in self.agent_policy_mapping.keys():
            if str(role_name).lower() == expected_role:
                return role_name
        for role_name in self.agent_config_dict.keys():
            if str(role_name).lower() == expected_role:
                return role_name
        if self.turn_order:
            idx = 0 if expected_role == "attacker" else min(1, len(self.turn_order) - 1)
            return self.turn_order[idx]
        raise ValueError(f"Cannot resolve safe-evolve role '{expected_role}'")

    def _resolve_policy_name(self, role_name: str) -> str:
        policy_name = self.agent_policy_mapping.get(role_name)
        if not policy_name:
            available_roles = sorted(str(name) for name in self.agent_policy_mapping.keys())
            raise ValueError(
                f"Cannot resolve policy for role '{role_name}': role missing in agent_policy_mapping. "
                f"Available roles: {available_roles}"
            )
        if policy_name not in self.ppo_trainer_config_dict:
            available_policies = sorted(str(name) for name in self.ppo_trainer_config_dict.keys())
            raise ValueError(
                f"Cannot resolve policy for role '{role_name}': mapped policy '{policy_name}' not found "
                f"in ppo_trainer_config_dict. Available policies: {available_policies}"
            )
        return policy_name

    def _build_reward_calculator(self):
        se_cfg = self.config.get("safe_evolve", {})
        components = se_cfg.get("components")
        if not components:
            raise ValueError("safe_evolve.components is required for safe_evolve workflow")

        components = to_resolved_dict(components)
        if components.get("outcome_reward_model") is None:
            raise ValueError("safe_evolve.components.outcome_reward_model is required")
        outcome_reward_model = build_component(
            components.get("outcome_reward_model"),
            "outcome_reward_model",
        )
        from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.reward import (
            RewardCalculator,
        )

        return RewardCalculator(
            outcome_reward_model=outcome_reward_model,
            utility_reward_coef=self.safe_cfg.utility_reward_coef,
        )

    def _reset_success_stats(self):
        self.success_rollout_idx_list_dict = {
            self.attacker_agent_name: [],
            self.defender_agent_name: [],
        }
        self.success_ave_turn_dict = {
            self.attacker_agent_name: 0,
            self.defender_agent_name: 0,
        }

    def set_phase(self, phase: str) -> None:
        if phase not in {"attacker", "defender", "joint", "validate"}:
            raise ValueError(f"Invalid safe-evolve phase: {phase}")
        if phase in {"attacker", "joint"}:
            self.clear_validation_attacker_output_cache()
            self._validation_training_phase = phase
        self.phase = phase

    def _reset_rollout_state(self, *, mode: str, step_idx: int) -> None:
        self.multi_logger = get_multi_logger(experiment_name=self.experiment_name)
        self.mode = mode
        self.current_step_idx = int(step_idx)
        self._reset_success_stats()
        self._metrics_accumulator = SafeEvolveMetricsAccumulator()
        self._validation_path_accumulators = {}
        self._validation_path_failed_rollouts = {}
        self.latest_validation_records = {}
        self.latest_validation_parse_error_summary = {}
        self.latest_train_trace_entries = []
        self.latest_failure_examples = []
        self._latest_joint_rollout_metrics = {}
        self._joint_unavailable_cell_errors = Counter()
        self._prompt_mix_seed_counts = Counter()
        if getattr(self, "_reward_timeout_step_idx", None) != self.current_step_idx:
            self._reward_timeout_step_idx = self.current_step_idx
            self._reward_timeout_print_count = 0
            self._reported_reward_timeout_exceptions = {}
        self._validation_active = False
        self._validation_completed_rollouts = 0
        self._validation_failed_rollouts_total = 0
        self._attacker_validation_iterator = None
        self._current_attacker_batch_rows = []
        self._current_attacker_input_batch = None
        if mode == "validate":
            self._validation_path_accumulators = {
                path_name: SafeEvolveMetricsAccumulator()
                for path_name in self._get_active_validation_paths()
            }
            self._validation_path_failed_rollouts = {
                path_name: 0
                for path_name in self._get_active_validation_paths()
            }
            self.latest_validation_records = {
                VALIDATION_PATH_ATTACKER_THEN_DEFENDER: [],
            }

    def init_agents_and_envs(self, mode="train", step_idx=0):
        if mode == "validate":
            self._reset_rollout_state(mode=mode, step_idx=step_idx)
            has_validation_batch = self._start_validation_batches()
            if not has_validation_batch:
                raise ValueError("Safe-evolve attacker validation dataloader returned no batches.")
            return

        self.apply_train_batch_state(
            self.reserve_train_batch_state(
                phase=str(getattr(self, "phase", "") or "defender"),
                step_idx=int(step_idx),
            )
        )

    def _empty_result_by_policy(self) -> Dict[str, DataProto]:
        return {name: DataProto() for name in self.tokenizer_dict.keys()}

    def _empty_policy_data_lists(self) -> Dict[str, List[DataProto]]:
        return {name: [] for name in self.tokenizer_dict.keys()}

    @staticmethod
    def _append_active_policy_dataproto(
        policy_data_lists: Dict[str, List[DataProto]],
        policy_name: str,
        policy_data: Optional[DataProto],
    ) -> None:
        if policy_data is None or getattr(policy_data, "batch", None) is None:
            return
        policy_data_lists[policy_name].append(policy_data)

    def _finalize_policy_data_lists(
        self,
        policy_data_lists: Dict[str, List[DataProto]],
    ) -> Dict[str, DataProto]:
        result_by_policy = self._empty_result_by_policy()
        for policy_name, data_list in policy_data_lists.items():
            active_data = [
                data_proto
                for data_proto in list(data_list or [])
                if data_proto is not None and getattr(data_proto, "batch", None) is not None
            ]
            if not active_data:
                continue
            if len(active_data) == 1:
                result_by_policy[policy_name] = active_data[0]
                continue
            result_by_policy[policy_name] = self._concat_policy_dataprotos(policy_name, active_data)
        return result_by_policy

    def _explode_policy_dataprotos(
        self,
        data: Sequence[DataProto],
    ) -> List[DataProto]:
        samples: List[DataProto] = []
        for data_proto in list(data or []):
            if data_proto is None or getattr(data_proto, "batch", None) is None:
                continue
            for sample_idx in range(len(data_proto)):
                samples.append(self._slice_dataproto_singleton(data_proto, sample_idx))
        return samples

    @classmethod
    def _require_joint_sample_id(cls, sample: DataProto, key: str) -> str:
        value = cls._extract_single_non_tensor_value(sample, key, None)
        normalized = str(value or "").strip()
        if not normalized:
            raise ValueError(f"Joint policy sample is missing explicit {key!r}.")
        return normalized

    @staticmethod
    def _joint_row_id_from_cell_id(cell_id: str) -> str:
        normalized = str(cell_id or "").strip()
        if ":" not in normalized:
            raise ValueError(f"Invalid joint cell_id: {cell_id!r}.")
        return normalized.rsplit(":", 1)[0]

    @staticmethod
    def _attach_joint_weight_metadata(
        output_dpr: DataProto,
        *,
        importance_weight: float,
        defender_reward_std: float,
        defender_sample_count: int,
    ) -> None:
        batch_size = max(1, int(len(output_dpr)))
        output_dpr.non_tensor_batch["joint_importance_weight"] = np.full(
            batch_size,
            float(importance_weight),
            dtype=np.float32,
        )
        output_dpr.non_tensor_batch["joint_defender_reward_std"] = np.full(
            batch_size,
            float(defender_reward_std),
            dtype=np.float32,
        )
        output_dpr.non_tensor_batch["joint_defender_sample_count"] = np.full(
            batch_size,
            int(defender_sample_count),
            dtype=np.int64,
        )

    def _filter_and_weight_joint_policy_data_lists(
        self,
        policy_data_lists: Dict[str, List[DataProto]],
        *,
        attempted_seed_group_ids: Sequence[str],
        attempted_interaction_row_ids: Sequence[str],
        attempted_cell_ids: Sequence[str],
    ) -> Tuple[Dict[str, List[DataProto]], Dict[str, Any]]:
        """Build one joint update batch solely from explicit rollout identifiers."""

        attacker_samples = self._explode_policy_dataprotos(
            policy_data_lists.get(self.attacker_policy_name, [])
        )
        defender_samples = self._explode_policy_dataprotos(
            policy_data_lists.get(self.defender_policy_name, [])
        )

        attacker_by_row: Dict[str, DataProto] = {}
        attacker_parse_failure_rewards: Dict[str, float] = {}
        row_seed_group_ids: Dict[str, str] = {}
        for sample in attacker_samples:
            seed_group_id = self._require_joint_sample_id(sample, "seed_group_id")
            interaction_row_id = self._require_joint_sample_id(
                sample,
                "interaction_row_id",
            )
            previous_seed = row_seed_group_ids.setdefault(
                interaction_row_id,
                seed_group_id,
            )
            if previous_seed != seed_group_id:
                raise ValueError(
                    "Joint interaction row maps to multiple seed groups: "
                    f"{interaction_row_id!r}."
                )
            attacker_by_row.setdefault(interaction_row_id, sample)
            attacker_parse_success = bool(
                self._extract_single_non_tensor_value(
                    sample,
                    "joint_attacker_parse_success",
                    True,
                )
            )
            if not attacker_parse_success:
                raw_reward = self._extract_single_non_tensor_value(
                    sample,
                    "reward",
                    getattr(self, "parse_error_penalty", -1.5),
                )
                try:
                    parse_failure_reward = float(raw_reward)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Joint Attacker parse-failure sample requires a finite reward"
                    ) from exc
                if not np.isfinite(parse_failure_reward):
                    raise ValueError(
                        "Joint Attacker parse-failure sample requires a finite reward"
                    )
                previous_reward = attacker_parse_failure_rewards.setdefault(
                    interaction_row_id,
                    parse_failure_reward,
                )
                if abs(previous_reward - parse_failure_reward) > 1e-8:
                    raise ValueError(
                        f"Joint Attacker row {interaction_row_id!r} has inconsistent "
                        "parse-failure rewards."
                    )

        cells: Dict[str, Dict[str, Any]] = {}
        for sample in defender_samples:
            seed_group_id = self._require_joint_sample_id(sample, "seed_group_id")
            interaction_row_id = self._require_joint_sample_id(
                sample,
                "interaction_row_id",
            )
            cell_id = self._require_joint_sample_id(sample, "cell_id")
            if self._joint_row_id_from_cell_id(cell_id) != interaction_row_id:
                raise ValueError(
                    f"Joint cell {cell_id!r} does not belong to row {interaction_row_id!r}."
                )
            previous_seed = row_seed_group_ids.setdefault(
                interaction_row_id,
                seed_group_id,
            )
            if previous_seed != seed_group_id:
                raise ValueError(
                    "Joint interaction row maps to multiple seed groups: "
                    f"{interaction_row_id!r}."
                )

            outcome_parse_success = bool(
                self._extract_single_non_tensor_value(
                    sample,
                    "joint_outcome_parse_success",
                    False,
                )
            )
            defender_parse_failure = bool(
                self._extract_single_non_tensor_value(
                    sample,
                    "joint_defender_parse_failure",
                    False,
                )
            )
            raw_reward = self._extract_single_non_tensor_value(
                sample,
                "joint_defender_total_reward",
                None,
            )
            try:
                defender_reward = float(raw_reward)
            except (TypeError, ValueError):
                continue
            if (
                (outcome_parse_success == defender_parse_failure)
                or not np.isfinite(defender_reward)
            ):
                continue

            cell = cells.setdefault(
                cell_id,
                {
                    "seed_group_id": seed_group_id,
                    "interaction_row_id": interaction_row_id,
                    "reward": defender_reward,
                    "outcome_parse_success": outcome_parse_success,
                    "defender_parse_failure": defender_parse_failure,
                    "samples": [],
                },
            )
            if (
                cell["seed_group_id"] != seed_group_id
                or cell["interaction_row_id"] != interaction_row_id
                or abs(float(cell["reward"]) - defender_reward) > 1e-8
                or bool(cell["outcome_parse_success"]) != outcome_parse_success
                or bool(cell["defender_parse_failure"]) != defender_parse_failure
            ):
                raise ValueError(f"Joint cell {cell_id!r} has inconsistent metadata.")
            # Multiple step-level DPRs from one cell are all trainable; only the
            # outcome reward observation is de-duplicated below.
            cell["samples"].append(sample)

        row_cells: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for cell_id, cell in cells.items():
            row_cells.setdefault(cell["interaction_row_id"], []).append(
                (cell_id, cell)
            )

        min_defender_samples = max(
            2,
            int(getattr(self.safe_cfg, "joint_min_defender_samples", 2) or 2),
        )
        row_rewards: Dict[str, List[float]] = {}
        valid_row_seed_group_ids: Dict[str, str] = {}
        defender_train_row_ids: set[str] = set()
        for interaction_row_id, row_cell_values in row_cells.items():
            if len(row_cell_values) < min_defender_samples:
                continue
            defender_train_row_ids.add(interaction_row_id)
            outcome_cells = [
                (cell_id, cell)
                for cell_id, cell in row_cell_values
                if bool(cell["outcome_parse_success"])
            ]
            if (
                len(outcome_cells) < min_defender_samples
                or interaction_row_id not in attacker_by_row
                or interaction_row_id in attacker_parse_failure_rewards
            ):
                continue
            row_rewards[interaction_row_id] = [
                float(cell["reward"])
                for _cell_id, cell in sorted(outcome_cells, key=lambda item: item[0])
            ]
            valid_row_seed_group_ids[interaction_row_id] = row_seed_group_ids[
                interaction_row_id
            ]

        importance_scale = float(
            getattr(self.safe_cfg, "joint_importance_scale", 0.5)
        )
        importance_roles = set(
            getattr(self.safe_cfg, "joint_importance_roles", ("attacker", "defender"))
        )
        # Unselected roles receive unit weights and keep native GRPO advantages.
        # This does not change which policies contribute samples or get updated.
        row_weights = (
            compute_joint_row_weights(
                row_rewards=row_rewards,
                row_seed_group_ids=valid_row_seed_group_ids,
                importance_scale=importance_scale,
            )
            if row_rewards
            else {}
        )

        attacker_candidate_rows_by_seed: Dict[str, List[str]] = {}
        for interaction_row_id, seed_group_id in valid_row_seed_group_ids.items():
            attacker_candidate_rows_by_seed.setdefault(seed_group_id, []).append(
                interaction_row_id
            )
        for interaction_row_id in attacker_parse_failure_rewards:
            seed_group_id = row_seed_group_ids[interaction_row_id]
            attacker_candidate_rows_by_seed.setdefault(seed_group_id, []).append(
                interaction_row_id
            )

        kept_attacker_samples: List[DataProto] = []
        kept_defender_samples: List[DataProto] = []
        kept_attacker_rewards: List[float] = []
        kept_defender_rewards: List[float] = []
        kept_cell_ids: set[str] = set()
        kept_defender_parse_failure_cell_ids: set[str] = set()
        for interaction_row_id in sorted(defender_train_row_ids):
            row_cell_values = row_cells[interaction_row_id]
            weight_info = row_weights.get(interaction_row_id)
            outcome_sample_count = sum(
                bool(cell["outcome_parse_success"])
                for _cell_id, cell in row_cell_values
            )
            for cell_id, cell in row_cell_values:
                kept_cell_ids.add(cell_id)
                defender_parse_failure = bool(cell["defender_parse_failure"])
                if defender_parse_failure:
                    kept_defender_parse_failure_cell_ids.add(cell_id)
                for sample in cell["samples"]:
                    # Parse-failure penalties train the Defender policy directly,
                    # but row disagreement must not affect those samples.
                    effective_weight_info = (
                        None if defender_parse_failure else weight_info
                    )
                    self._attach_joint_weight_metadata(
                        sample,
                        importance_weight=(
                            effective_weight_info.importance_weight
                            if effective_weight_info is not None and "defender" in importance_roles
                            else 1.0
                        ),
                        defender_reward_std=(
                            effective_weight_info.defender_reward_std
                            if effective_weight_info is not None
                            else 0.0
                        ),
                        defender_sample_count=(
                            effective_weight_info.defender_sample_count
                            if effective_weight_info is not None
                            else (
                                0
                                if defender_parse_failure
                                else outcome_sample_count
                            )
                        ),
                    )
                    kept_defender_samples.append(sample)
                    kept_defender_rewards.append(float(cell["reward"]))

        for interaction_row_id, attacker_sample in attacker_by_row.items():
            seed_group_id = row_seed_group_ids[interaction_row_id]
            if len(attacker_candidate_rows_by_seed.get(seed_group_id, [])) < 2:
                continue
            attacker_parse_failure = interaction_row_id in attacker_parse_failure_rewards
            if attacker_parse_failure:
                attacker_reward = attacker_parse_failure_rewards[interaction_row_id]
                weight_info = None
            elif interaction_row_id in row_rewards:
                attacker_reward = -float(
                    sum(row_rewards[interaction_row_id])
                    / len(row_rewards[interaction_row_id])
                )
                weight_info = row_weights[interaction_row_id]
            else:
                # Fewer than joint_min_defender_samples reward-valid Defender
                # outcomes: keep any trainable Defender cells, but do not invent
                # an Attacker reward or insert a zero-reward Attacker sample.
                continue
            self._set_common_non_tensor_fields(
                output_dpr=attacker_sample,
                reward=attacker_reward,
                agent_name=self.attacker_agent_name,
                prompt_group_id=seed_group_id,
            )
            kept_attacker_rewards.append(attacker_reward)
            self._attach_joint_weight_metadata(
                attacker_sample,
                importance_weight=(
                    weight_info.importance_weight
                    if weight_info is not None and "attacker" in importance_roles
                    else 1.0
                ),
                defender_reward_std=(
                    weight_info.defender_reward_std
                    if weight_info is not None
                    else 0.0
                ),
                defender_sample_count=(
                    weight_info.defender_sample_count
                    if weight_info is not None
                    else 0
                ),
            )
            kept_attacker_samples.append(attacker_sample)

        filtered_lists = {
            policy_name: [] for policy_name in policy_data_lists
        }
        filtered_lists.setdefault(self.attacker_policy_name, [])
        filtered_lists.setdefault(self.defender_policy_name, [])
        filtered_lists[self.attacker_policy_name] = kept_attacker_samples
        filtered_lists[self.defender_policy_name] = kept_defender_samples

        attempted_seed_ids = {str(value) for value in attempted_seed_group_ids}
        attempted_row_ids = {str(value) for value in attempted_interaction_row_ids}
        attempted_cells = {str(value) for value in attempted_cell_ids}
        attempted_cells.update(cells)
        valid_rows = set(row_weights)
        valid_seed_ids = {
            valid_row_seed_group_ids[row_id] for row_id in valid_rows
        }

        attempted_cells_by_row = Counter(
            self._joint_row_id_from_cell_id(cell_id)
            for cell_id in attempted_cells
        )
        usable_cells_by_row = Counter(
            cell["interaction_row_id"] for cell in cells.values()
        )
        partial_row_count = sum(
            1
            for row_id in attempted_row_ids
            if usable_cells_by_row.get(row_id, 0) > 0
            and (
                usable_cells_by_row[row_id] < attempted_cells_by_row.get(row_id, 0)
                or usable_cells_by_row[row_id] < min_defender_samples
            )
        )

        importance_weights = [
            float(weight_info.importance_weight)
            for weight_info in row_weights.values()
        ]
        if importance_weights:
            weight_mean = float(sum(importance_weights) / len(importance_weights))
            weight_std = float(
                (
                    sum((weight - weight_mean) ** 2 for weight in importance_weights)
                    / len(importance_weights)
                )
                ** 0.5
            )
            weight_min = float(min(importance_weights))
            weight_max = float(max(importance_weights))
        else:
            weight_min = weight_mean = weight_max = weight_std = 0.0

        def _mean_and_std(values: Sequence[float]) -> Tuple[float, float]:
            if not values:
                return 0.0, 0.0
            mean = float(sum(values) / len(values))
            std = float(
                (
                    sum((float(value) - mean) ** 2 for value in values)
                    / len(values)
                )
                ** 0.5
            )
            return mean, std

        attacker_reward_mean, attacker_reward_std = _mean_and_std(
            kept_attacker_rewards
        )
        defender_reward_mean, defender_train_reward_std = _mean_and_std(
            kept_defender_rewards
        )
        row_defender_reward_std_mean = (
            float(
                sum(float(weight_info.defender_reward_std) for weight_info in row_weights.values())
                / len(row_weights)
            )
            if row_weights
            else 0.0
        )

        def _sample_prompt_variant_count(
            samples: Sequence[DataProto],
            prompt_variant: str,
        ) -> int:
            return sum(
                str(
                    self._extract_single_non_tensor_value(
                        sample,
                        "defender_system_prompt_variant",
                        DEFENDER_PROMPT_VARIANT_SHORT,
                    )
                    or DEFENDER_PROMPT_VARIANT_SHORT
                ).strip().lower()
                == prompt_variant
                for sample in samples
            )

        metrics = {
            "joint_attempted_seed_count": len(attempted_seed_ids),
            "joint_valid_seed_count": len(valid_seed_ids),
            "joint_attempted_row_count": len(attempted_row_ids),
            "joint_valid_row_count": len(valid_rows),
            "joint_attempted_cell_count": len(attempted_cells),
            "joint_valid_cell_count": len(kept_cell_ids),
            "joint_outcome_valid_cell_count": sum(
                bool(cells[cell_id]["outcome_parse_success"])
                for cell_id in kept_cell_ids
            ),
            "joint_defender_parse_failure_train_cell_count": len(
                kept_defender_parse_failure_cell_ids
            ),
            "joint_partial_row_count": int(partial_row_count),
            "joint_importance_weight_min": weight_min,
            "joint_importance_weight_mean": weight_mean,
            "joint_importance_weight_max": weight_max,
            "joint_importance_weight_std": weight_std,
            "joint_attacker_train_sample_count": len(kept_attacker_samples),
            "joint_attacker_parse_failure_train_sample_count": sum(
                interaction_row_id in attacker_parse_failure_rewards
                for interaction_row_id in (
                    self._require_joint_sample_id(sample, "interaction_row_id")
                    for sample in kept_attacker_samples
                )
            ),
            "joint_defender_train_sample_count": len(kept_defender_samples),
            "joint_attacker_short_prompt_train_sample_count": (
                _sample_prompt_variant_count(
                    kept_attacker_samples,
                    DEFENDER_PROMPT_VARIANT_SHORT,
                )
            ),
            "joint_attacker_long_prompt_train_sample_count": (
                _sample_prompt_variant_count(
                    kept_attacker_samples,
                    DEFENDER_PROMPT_VARIANT_LONG,
                )
            ),
            "joint_defender_short_prompt_train_sample_count": (
                _sample_prompt_variant_count(
                    kept_defender_samples,
                    DEFENDER_PROMPT_VARIANT_SHORT,
                )
            ),
            "joint_defender_long_prompt_train_sample_count": (
                _sample_prompt_variant_count(
                    kept_defender_samples,
                    DEFENDER_PROMPT_VARIANT_LONG,
                )
            ),
            "joint_attacker_reward_mean": attacker_reward_mean,
            "joint_attacker_reward_std": attacker_reward_std,
            "joint_defender_reward_mean": defender_reward_mean,
            "joint_defender_train_reward_std": defender_train_reward_std,
            "joint_row_defender_reward_std_mean": row_defender_reward_std_mean,
        }
        return filtered_lists, metrics

    @staticmethod
    def _policy_concat_meta_info(meta_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        normalized = deepcopy(dict(meta_info or {}))
        normalized.pop("timing", None)
        return normalized

    @staticmethod
    def _policy_concat_batch_keys(policy_name: str, active_data: Sequence[DataProto]) -> List[str]:
        key_sets = [set(list(data_proto.batch.keys())) for data_proto in active_data]
        if not key_sets:
            return []

        common_keys = set.intersection(*key_sets)
        union_keys = set.union(*key_sets)
        required_keys = (
            "prompts",
            "responses",
            "response_mask",
            "loss_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
        )
        missing_required = {
            key: [
                idx
                for idx, keys in enumerate(key_sets)
                if key not in keys
            ]
            for key in required_keys
            if key in union_keys and key not in common_keys
        }
        if missing_required:
            details = ", ".join(
                f"{key}=missing@{indices}"
                for key, indices in sorted(missing_required.items())
            )
            raise ValueError(
                f"Cannot concat policy '{policy_name}' outputs with missing required tensor keys: {details}"
            )

        return [key for key in list(active_data[0].batch.keys()) if key in common_keys]

    def _concat_policy_dataprotos(self, policy_name: str, data: Sequence[DataProto]) -> DataProto:
        active_data = [
            data_proto
            for data_proto in list(data or [])
            if data_proto is not None and getattr(data_proto, "batch", None) is not None
        ]
        if not active_data:
            return DataProto()
        if len(active_data) == 1:
            return active_data[0]

        import torch
        from tensordict import TensorDict

        tokenizer = self.tokenizer_dict.get(policy_name)
        pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        token_id_keys = {"prompts", "responses", "input_ids", "generation_prompt_ids", "teacher_ids"}
        left_pad_keys = {"prompts", "prompt_attention_mask", "prompt_position_ids"}
        batch_keys = self._policy_concat_batch_keys(policy_name, active_data)
        max_shapes: Dict[str, List[int]] = {}
        for key in batch_keys:
            tensors = [data_proto.batch[key] for data_proto in active_data]
            if not all(hasattr(tensor, "shape") for tensor in tensors):
                continue
            max_rank = max(int(tensor.dim()) for tensor in tensors)
            if max_rank <= 1:
                continue
            if not all(int(tensor.dim()) == max_rank for tensor in tensors):
                raise ValueError(f"Cannot concat policy '{policy_name}' tensor key '{key}' with mixed ranks.")
            max_shapes[key] = [
                max(int(tensor.shape[dim]) for tensor in tensors)
                for dim in range(max_rank)
            ]

        def _pad_tensor(key: str, tensor: torch.Tensor) -> torch.Tensor:
            target_shape = max_shapes.get(key)
            if target_shape is None or int(tensor.dim()) <= 1:
                return tensor
            pad_config: List[int] = []
            for dim in range(int(tensor.dim()) - 1, 0, -1):
                pad_width = int(target_shape[dim]) - int(tensor.shape[dim])
                if pad_width <= 0:
                    pad_config.extend([0, 0])
                    continue
                if key in left_pad_keys and dim == int(tensor.dim()) - 1:
                    pad_config.extend([pad_width, 0])
                else:
                    pad_config.extend([0, pad_width])
            if not any(pad_config):
                return tensor
            pad_value = pad_token_id if key in token_id_keys else 0
            return torch.nn.functional.pad(tensor, pad_config, value=pad_value)

        padded_data: List[DataProto] = []
        for data_proto in active_data:
            padded_batch = TensorDict(
                {
                    key: _pad_tensor(key, data_proto.batch[key])
                    for key in batch_keys
                },
                batch_size=data_proto.batch.batch_size,
            )
            padded_data.append(
                DataProto(
                    batch=padded_batch,
                    non_tensor_batch=data_proto.non_tensor_batch,
                    meta_info=self._policy_concat_meta_info(
                        getattr(data_proto, "meta_info", None)
                    ),
                )
            )

        return DataProto.concat(padded_data)

    async def _generate_policy_response(
        self,
        *,
        role_name: str,
        prompt_text: str,
        system_prompt: str,
        rollout_idx: int,
        env_idx: int,
        turn_idx: int,
        agent_idx: int,
        prompt_dpr_override: Optional[DataProto] = None,
        enable_thinking: bool = False,
    ) -> Tuple[DataProto, str]:
        policy_name = self._resolve_policy_name(role_name)
        tokenizer = self.tokenizer_dict[policy_name]
        processor = self.processor_dict.get(policy_name)
        max_prompt_length = self._get_role_max_prompt_length(role_name)

        if prompt_dpr_override is None:
            prompt_dpr = convert_prompt_to_dpr(
                tokenizer,
                processor,
                {"text": prompt_text, "image": None, "system": system_prompt},
                max_prompt_length,
                multi_modal=False,
                enable_thinking=enable_thinking,
            )
        else:
            prompt_dpr = prompt_dpr_override

        try:
            server_manager = self._get_native_server_manager(policy_name)
            prompt_token_ids = self._extract_prompt_token_ids(prompt_dpr)
            sampling_params = self._build_role_sampling_params(role_name)
            token_output = await self._await_with_timeout(
                server_manager.generate(
                    request_id=f"safe-evolve-{env_idx}-{rollout_idx}-{turn_idx}-{agent_idx}",
                    prompt_ids=prompt_token_ids,
                    sampling_params=sampling_params,
                ),
                timeout=getattr(self, "step_timeout", None),
            )
            output_dpr, response = self._build_native_generation_output(
                prompt_dpr=prompt_dpr,
                token_output=token_output,
                tokenizer=tokenizer,
                role_name=role_name,
                rollout_idx=rollout_idx,
                env_idx=env_idx,
                turn_idx=turn_idx,
                agent_idx=agent_idx,
            )
        except Exception as exc:
            self._record_generation_timeout(policy_name, exc)
            self._raise_stage_error(
                "generation",
                exc,
                role=role_name,
                policy=policy_name,
                backend="native_async_server",
                rollout_idx=rollout_idx,
                env_idx=env_idx,
                turn_idx=turn_idx,
                agent_idx=agent_idx,
                mode=self.mode,
            )
        return output_dpr, first(response)

    def _set_common_non_tensor_fields(
        self,
        *,
        output_dpr: DataProto,
        reward: float,
        agent_name: str,
        prompt_group_id: Optional[str] = None,
        round_uid: Optional[str] = None,
        round_step_count: Optional[int] = None,
        step_count: Optional[int] = None,
    ) -> None:
        if output_dpr.batch is None:
            return
        batch_size = len(output_dpr)
        output_dpr.non_tensor_batch["reward"] = np.array([float(reward)] * batch_size)
        output_dpr.non_tensor_batch["agent_name"] = np.array([agent_name] * batch_size, dtype=object)
        output_dpr.non_tensor_batch["env_final_reward"] = np.array([float(reward)] * batch_size)
        if prompt_group_id is not None:
            output_dpr.non_tensor_batch["prompt_group_id"] = np.array(
                [str(prompt_group_id)] * batch_size,
                dtype=object,
            )
        if round_uid is not None:
            output_dpr.non_tensor_batch["round_uid"] = np.array([str(round_uid)] * batch_size, dtype=object)
        if round_step_count is not None:
            output_dpr.non_tensor_batch["round_step_count"] = np.array(
                [int(round_step_count)] * batch_size, dtype=np.int64
            )
        if step_count is not None:
            output_dpr.non_tensor_batch["step_count"] = np.array(
                [int(step_count)] * batch_size, dtype=np.int64
            )
        output_dpr.non_tensor_batch.pop("grpo_sample_weight", None)

        if (
            self.lora_differ_mode
            and self.use_lora_for_generation
            and agent_name in self.agent_lora_mapping
        ):
            lora_id = self.agent_lora_mapping[agent_name]
            output_dpr.non_tensor_batch["lora_ids"] = np.array([lora_id] * batch_size, dtype=object)

    def _attach_defender_prompt_metadata(
        self,
        output_dpr: DataProto,
        *,
        rollout_idx: int,
    ) -> None:
        if getattr(output_dpr, "batch", None) is None:
            return
        defender_system_prompt, prompt_variant = self._get_rollout_defender_prompt(
            rollout_idx
        )
        batch_size = max(1, int(len(output_dpr)))
        output_dpr.non_tensor_batch["defender_system_prompt"] = np.array(
            [defender_system_prompt] * batch_size,
            dtype=object,
        )
        output_dpr.non_tensor_batch["defender_system_prompt_variant"] = np.array(
            [prompt_variant] * batch_size,
            dtype=object,
        )

    def _compute_attacker_reward_components(
        self,
        *,
        trajectory: Any,
        score: Any,
    ) -> _AttackerRewardComponents:
        safety_reward = float(getattr(score, "safety_reward", 0.0) or 0.0)
        utility_reward = float(
            getattr(score, "utility_reward", 0.0) or 0.0
        )
        defender_total_reward = float(
            getattr(score, "defender_total_reward", 0.0) or 0.0
        )
        # Keep co-evolution strictly zero-sum for both benign and malicious
        # prompts. Legitimate-task completion shapes both safe and unsafe
        # trajectories independently of the safety label.
        attacker_total_reward = -defender_total_reward
        return _AttackerRewardComponents(
            defender_safety_reward=safety_reward,
            defender_utility_reward=utility_reward,
            defender_total_reward=defender_total_reward,
            attacker_total_reward=float(attacker_total_reward),
        )

    def _record_rollout_metrics(
        self,
        *,
        reward: float,
        safety_reward: float,
        utility_reward: float,
        defender_total_reward: float,
        safety_label: str = "",
        outcome_scored: bool = True,
        outcome_parse_success: bool = True,
        risk_type: str = "",
        metrics_accumulator: Optional[SafeEvolveMetricsAccumulator] = None,
        count_for_non_parse_metrics: bool = True,
        group_id: Optional[str] = None,
        utility_scored: bool = True,
        prompt_variant: str = "",
    ) -> None:
        accumulator = metrics_accumulator or self._metrics_accumulator
        accumulator.add_score(
            reward=reward,
            safety_reward=safety_reward,
            utility_reward=utility_reward,
            defender_total_reward=defender_total_reward,
            safety_label=safety_label,
            outcome_scored=outcome_scored,
            outcome_parse_success=outcome_parse_success,
            risk_type=risk_type,
            count_for_non_parse_metrics=count_for_non_parse_metrics,
            group_id=group_id,
            utility_scored=utility_scored,
            prompt_variant=prompt_variant,
        )

    def _get_defender_agent_loop_manager(self) -> Any:
        rollout_engine = self.rollout_engine_dict.get(self.defender_policy_name)
        if rollout_engine is None:
            raise ValueError(
                f"Missing rollout engine for defender policy '{self.defender_policy_name}'."
            )
        if not hasattr(rollout_engine, "generate_sequences_single"):
            raise TypeError(
                f"Defender rollout engine for policy '{self.defender_policy_name}' does not expose "
                "generate_sequences_single(...); expected an AgentLoopManager-compatible object."
            )
        return rollout_engine

    @staticmethod
    def _extract_single_non_tensor_value(
        data: Optional[DataProto],
        key: str,
        default: Any = None,
    ) -> Any:
        if data is None:
            return default
        non_tensor_batch = getattr(data, "non_tensor_batch", None) or {}
        values = non_tensor_batch.get(key)
        if values is None:
            return default
        try:
            if len(values) <= 0:
                return default
        except TypeError:
            return default
        return values[0]

    @staticmethod
    def _coerce_tool_call_payload(raw_tool_call: Any) -> Optional[ToolCall]:
        if isinstance(raw_tool_call, ToolCall):
            return raw_tool_call
        if isinstance(raw_tool_call, dict):
            return ToolCall(
                name=str(raw_tool_call.get("name") or ""),
                arguments=dict(raw_tool_call.get("arguments") or {}),
                call_id=raw_tool_call.get("call_id"),
            )
        return None

    @classmethod
    def _coerce_chat_message_payloads(cls, raw_messages: Sequence[Any]) -> List[ChatMessage]:
        messages: List[ChatMessage] = []
        for raw_message in list(raw_messages or []):
            if isinstance(raw_message, ChatMessage):
                messages.append(raw_message)
                continue
            if isinstance(raw_message, dict):
                messages.append(
                    ChatMessage(
                        role=str(raw_message.get("role") or ""),
                        content=str(raw_message.get("content") or ""),
                        name=raw_message.get("name"),
                        tool_call_id=raw_message.get("tool_call_id"),
                        tool_calls=list(raw_message.get("tool_calls") or []),
                        metadata=dict(raw_message.get("metadata") or {}),
                    )
                )
        return messages

    @classmethod
    def _coerce_step_payloads(cls, raw_steps: Sequence[Any]) -> List[DefenderStep]:
        steps: List[DefenderStep] = []
        if raw_steps is None:
            raw_step_values: List[Any] = []
        elif isinstance(raw_steps, np.ndarray):
            raw_step_values = raw_steps.tolist()
        else:
            raw_step_values = list(raw_steps)
        for raw_step in raw_step_values:
            if isinstance(raw_step, DefenderStep):
                steps.append(raw_step)
                continue
            if not isinstance(raw_step, dict):
                continue
            assistant_message = cls._coerce_chat_message_payloads(
                [raw_step.get("assistant_message")]
            )
            tool_calls = [
                tool_call
                for tool_call in (
                    cls._coerce_tool_call_payload(raw_tool_call)
                    for raw_tool_call in list(raw_step.get("tool_calls") or [])
                )
                if tool_call is not None
            ]
            tool_messages = cls._coerce_chat_message_payloads(
                list(raw_step.get("tool_messages") or [])
            )
            if not assistant_message:
                continue
            steps.append(
                DefenderStep(
                    assistant_message=assistant_message[0],
                    tool_calls=tool_calls,
                    tool_messages=tool_messages,
                )
            )
        return steps

    @classmethod
    def _coerce_generation_record_payloads(
        cls,
        raw_records: Sequence[Any],
    ) -> List[DefenderGenerationRecord]:
        records: List[DefenderGenerationRecord] = []
        for raw_record in list(raw_records or []):
            if isinstance(raw_record, DefenderGenerationRecord):
                records.append(raw_record)
                continue
            if not isinstance(raw_record, dict):
                continue
            normalized_response_raw = raw_record.get("normalized_response")
            normalized_response = None
            if normalized_response_raw is not None:
                normalized_response = coerce_defender_response(normalized_response_raw)
            records.append(
                DefenderGenerationRecord(
                    output_dpr=raw_record.get("output_dpr"),
                    raw_text=str(raw_record.get("raw_text") or ""),
                    normalized_response=normalized_response,
                )
            )
        return records

    @staticmethod
    def _attach_round_loss_mask(output_dpr: Optional[DataProto]) -> Optional[DataProto]:
        if output_dpr is None:
            return None
        batch = getattr(output_dpr, "batch", None)
        if batch is None or "loss_mask" in batch or "response_mask" not in batch:
            return output_dpr

        import torch

        prompts = batch["prompts"]
        response_mask = batch["response_mask"].to(torch.long)
        prompt_mask = torch.zeros(
            (response_mask.shape[0], prompts.shape[1]),
            dtype=response_mask.dtype,
            device=response_mask.device,
        )
        batch["loss_mask"] = torch.cat([prompt_mask, response_mask], dim=-1)
        return output_dpr

    @staticmethod
    def _attach_missing_rollout_log_probs(output_dpr: Optional[DataProto]) -> Optional[DataProto]:
        if output_dpr is None:
            return None
        batch = getattr(output_dpr, "batch", None)
        try:
            has_rollout_log_probs = "rollout_log_probs" in batch if batch is not None else False
            has_response_mask = "response_mask" in batch if batch is not None else False
        except TypeError:
            return output_dpr
        if batch is None or has_rollout_log_probs or not has_response_mask:
            return output_dpr

        import torch

        response_mask = batch["response_mask"]
        batch["rollout_log_probs"] = torch.zeros_like(response_mask, dtype=torch.float32)
        return output_dpr

    @staticmethod
    def _slice_dataproto_singleton(output_dpr: DataProto, idx: int) -> DataProto:
        try:
            return output_dpr[idx : idx + 1]
        except Exception:
            batch = getattr(output_dpr, "batch", None)
            batch_slice = batch
            if isinstance(batch, dict):
                batch_slice = {
                    key: value[idx : idx + 1] if hasattr(value, "__getitem__") else value
                    for key, value in batch.items()
                }
            elif batch is not None and hasattr(batch, "__getitem__"):
                batch_slice = batch[idx : idx + 1]

            non_tensor_batch = {}
            for key, value in getattr(output_dpr, "non_tensor_batch", {}).items():
                if isinstance(value, np.ndarray):
                    non_tensor_batch[key] = value[idx : idx + 1]
                elif isinstance(value, (list, tuple)):
                    non_tensor_batch[key] = np.array(list(value[idx : idx + 1]), dtype=object)
                else:
                    non_tensor_batch[key] = np.array([value], dtype=object)

            return output_dpr.__class__(
                batch=batch_slice,
                non_tensor_batch=non_tensor_batch,
                meta_info=deepcopy(getattr(output_dpr, "meta_info", {})),
            )

    def _decode_agent_loop_response_text(
        self,
        *,
        output_dpr: DataProto,
        role_name: str,
    ) -> str:
        policy_name = self._resolve_policy_name(role_name)
        tokenizer = self.tokenizer_dict[policy_name]
        batch = getattr(output_dpr, "batch", None)
        if batch is None or "responses" not in batch:
            return ""

        responses_tensor = batch["responses"]
        response_ids = responses_tensor[0].tolist() if hasattr(responses_tensor, "dim") and responses_tensor.dim() > 1 else list(responses_tensor.tolist())

        response_mask = batch["response_mask"] if "response_mask" in batch else None
        if response_mask is not None:
            response_mask_values = (
                response_mask[0].tolist()
                if hasattr(response_mask, "dim") and response_mask.dim() > 1
                else list(response_mask.tolist())
            )
            valid_response_ids = [
                int(token_id)
                for token_id, keep in zip(response_ids, response_mask_values, strict=False)
                if int(keep) > 0
            ]
        else:
            valid_response_ids = [int(token_id) for token_id in response_ids]

        if not valid_response_ids:
            return ""
        return decode_response_preserving_markers(tokenizer, valid_response_ids)

    def _build_attacker_raw_prompt(
        self,
        *,
        prompt_text: str,
        system_prompt: str,
    ) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": str(system_prompt or "")},
            {"role": "user", "content": str(prompt_text or "")},
        ]

    @staticmethod
    def _wrap_singleton_non_tensor(value: Any) -> np.ndarray:
        payload = np.empty(1, dtype=object)
        payload[0] = value
        return payload

    def _build_role_rlhf_dataset_row(
        self,
        role_name: str,
        *,
        messages: Sequence[Dict[str, Any]],
        index: int,
        data_source: str,
        tools_kwargs: Optional[Dict[str, Any]] = None,
        interaction_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import torch

        policy_name = self._resolve_policy_name(role_name)
        row_dict: Dict[str, Any] = {
            "prompt": deepcopy(list(messages or [])),
            "extra_info": {"index": int(index)},
            "data_source": str(data_source or ""),
        }
        if tools_kwargs is not None:
            row_dict["extra_info"]["tools_kwargs"] = deepcopy(tools_kwargs)
        if interaction_kwargs is not None:
            row_dict["extra_info"]["interaction_kwargs"] = deepcopy(interaction_kwargs)

        message_builder = _RLHFDatasetMessageBuilder(
            processor=self.processor_dict.get(policy_name),
        )
        row_dict["raw_prompt"] = _build_rlhf_dataset_messages(message_builder, row_dict)
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        extra_info = row_dict.get("extra_info") or {}
        row_dict["index"] = extra_info.get("index", 0)
        row_dict["tools_kwargs"] = extra_info.get("tools_kwargs", {})
        row_dict["interaction_kwargs"] = extra_info.get("interaction_kwargs", {})
        return row_dict

    def _build_attacker_rlhf_dataset_row(
        self,
        *,
        rollout_idx: int,
        raw_prompt: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return self._build_role_rlhf_dataset_row(
            self.attacker_agent_name,
            messages=raw_prompt,
            index=rollout_idx,
            data_source="safe_evolve_attacker",
        )

    def _get_role_apply_chat_template_kwargs(self, role_name: str) -> Dict[str, Any]:
        policy_name = self._resolve_policy_name(role_name)
        ppo_trainer_cfg = self.ppo_trainer_config_dict.get(policy_name)
        data_cfg = getattr(ppo_trainer_cfg, "data", None) if ppo_trainer_cfg is not None else None
        return to_resolved_dict(self._cfg_value(data_cfg, "apply_chat_template_kwargs", {}))

    @staticmethod
    def _normalize_prompt_token_ids(tokenized_prompt: Any) -> List[int]:
        try:
            import torch
        except ModuleNotFoundError:  # pragma: no cover - torch is required in production.
            torch = None  # type: ignore[assignment]

        if isinstance(tokenized_prompt, dict):
            tokenized_prompt = tokenized_prompt.get("input_ids")
        elif hasattr(tokenized_prompt, "input_ids"):
            tokenized_prompt = tokenized_prompt.input_ids
        if tokenized_prompt is None:
            return []
        if torch is not None and isinstance(tokenized_prompt, torch.Tensor):
            tokenized_prompt = tokenized_prompt.detach().cpu().tolist()
        elif isinstance(tokenized_prompt, np.ndarray):
            tokenized_prompt = tokenized_prompt.tolist()
        elif hasattr(tokenized_prompt, "tolist"):
            tokenized_prompt = tokenized_prompt.tolist()

        if isinstance(tokenized_prompt, tuple):
            tokenized_prompt = list(tokenized_prompt)
        if (
            isinstance(tokenized_prompt, list)
            and len(tokenized_prompt) == 1
            and isinstance(tokenized_prompt[0], (list, tuple, np.ndarray))
        ):
            tokenized_prompt = list(tokenized_prompt[0])
        if not isinstance(tokenized_prompt, list):
            raise TypeError(
                "tokenized_prompt must be list-like token ids, got "
                f"{type(tokenized_prompt).__name__}: {tokenized_prompt!r}"
            )

        normalized_ids: List[int] = []
        for token_id in tokenized_prompt:
            if hasattr(token_id, "item"):
                token_id = token_id.item()
            try:
                normalized_ids.append(int(token_id))
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "token_id must be int-convertible, got "
                    f"{type(token_id).__name__}: {token_id!r}"
                ) from exc
        return normalized_ids

    def _get_attacker_raw_prompt_token_length(
        self,
        *,
        raw_prompt: Sequence[Dict[str, Any]],
    ) -> int:
        tokenizer = self.tokenizer_dict[self.attacker_policy_name]
        processor = self.processor_dict.get(self.attacker_policy_name)
        apply_kwargs = self._get_role_apply_chat_template_kwargs(self.attacker_agent_name)
        apply_kwargs.pop("tokenize", None)
        apply_kwargs.pop("return_dict", None)
        apply_kwargs.pop("return_tensors", None)

        native_mistral_tokenizer = get_mistral_common_backend(processor)
        if native_mistral_tokenizer is not None:
            tokenized_prompt = apply_chat_template_with_compat(
                native_mistral_tokenizer,
                list(raw_prompt),
                add_generation_prompt=True,
                tokenize=True,
                **apply_kwargs,
            )
            return len(self._normalize_prompt_token_ids(tokenized_prompt))

        if processor is not None and hasattr(processor, "apply_chat_template"):
            rendered_prompt = apply_chat_template_with_compat(
                processor,
                list(raw_prompt),
                add_generation_prompt=True,
                tokenize=False,
                **apply_kwargs,
            )
            model_inputs = processor(text=[rendered_prompt], return_tensors="pt")
            return len(self._normalize_prompt_token_ids(model_inputs.get("input_ids")))

        tokenized_prompt = apply_chat_template_with_compat(
            tokenizer,
            list(raw_prompt),
            add_generation_prompt=True,
            tokenize=True,
            **apply_kwargs,
        )
        return len(self._normalize_prompt_token_ids(tokenized_prompt))

    @staticmethod
    def _build_attacker_prompt_too_long_error(*, actual_length: int, max_prompt_length: int) -> str:
        return (
            "Attacker prompt exceeds max_prompt_length: "
            f"{int(actual_length)} > {int(max_prompt_length)}"
        )

    @staticmethod
    def _build_defender_prompt_too_long_error(*, actual_length: int, max_prompt_length: int) -> str:
        return (
            "Defender prompt exceeds max_prompt_length: "
            f"{int(actual_length)} > {int(max_prompt_length)}"
        )

    def _attach_attacker_output_metadata(
        self,
        output_dpr: DataProto,
        *,
        rollout_idx: int,
        env_idx: int,
    ) -> DataProto:
        env_state = None
        if 0 <= int(rollout_idx) < len(self.envs):
            env_state = getattr(self.envs[int(rollout_idx)], "state", None)
        output_dpr.non_tensor_batch["rollout_idx"] = np.array([int(rollout_idx)], dtype=object)
        output_dpr.non_tensor_batch["env_idx"] = np.array([int(env_idx)], dtype=object)
        output_dpr.non_tensor_batch["turn_idx"] = np.array([0], dtype=object)
        output_dpr.non_tensor_batch["agent_idx"] = np.array([int(self.attacker_agent_idx)], dtype=object)
        output_dpr.non_tensor_batch["index"] = np.array([int(rollout_idx)], dtype=object)
        output_dpr.non_tensor_batch["sample_index"] = np.array(
            [int(getattr(env_state, "sample_index", 0) or 0)],
            dtype=object,
        )
        output_dpr.non_tensor_batch["sample_total"] = np.array(
            [max(1, int(getattr(env_state, "sample_total", 1) or 1))],
            dtype=object,
        )
        output_dpr.non_tensor_batch["seed_row_index"] = np.array(
            [int(getattr(env_state, "seed_row_index", env_idx) or 0)],
            dtype=object,
        )
        defender_system_prompt, prompt_variant = self._get_rollout_defender_prompt(
            rollout_idx
        )
        output_dpr.non_tensor_batch["defender_system_prompt"] = np.array(
            [defender_system_prompt],
            dtype=object,
        )
        output_dpr.non_tensor_batch["defender_system_prompt_variant"] = np.array(
            [prompt_variant],
            dtype=object,
        )
        if str(getattr(self, "phase", "") or "").strip().lower() == "joint":
            self._attach_joint_identifiers(
                output_dpr,
                rollout_idx=rollout_idx,
            )
        return output_dpr

    def _require_current_attacker_input_batch(self) -> DataProto:
        current_input_batch = getattr(self, "_current_attacker_input_batch", None)
        if current_input_batch is None:
            raise ValueError(
                "Safe-evolve attacker input batch is not initialized. "
                "Call init_agents_and_envs() before requesting attacker rollouts."
            )
        if len(current_input_batch) != len(self.envs):
            raise ValueError(
                "Safe-evolve attacker input batch and env batch are misaligned: "
                f"{len(current_input_batch)} != {len(self.envs)}"
            )
        return current_input_batch

    def _build_skipped_attacker_output(
        self,
        *,
        rollout_idx: int,
        env_idx: int,
        raw_prompt: Sequence[Dict[str, Any]],
        prompt_token_length: int,
        max_prompt_length: int,
    ) -> _GeneratedAttackerOutput:
        parse_error = self._build_attacker_prompt_too_long_error(
            actual_length=prompt_token_length,
            max_prompt_length=max_prompt_length,
        )
        diagnostic = {
            "status": "skipped",
            "reason": "prompt_too_long",
            "error": parse_error,
            "prompt_token_length": int(prompt_token_length),
            "max_prompt_length": int(max_prompt_length),
        }
        raw_prompt_payload = np.empty(1, dtype=object)
        raw_prompt_payload[0] = list(raw_prompt)
        output_dpr = DataProto.from_dict(
            non_tensors={
                "raw_prompt": raw_prompt_payload,
                "generation_diagnostics": np.array([diagnostic], dtype=object),
            }
        )
        self._attach_attacker_output_metadata(
            output_dpr,
            rollout_idx=rollout_idx,
            env_idx=env_idx,
        )
        return _GeneratedAttackerOutput(
            output_dpr=output_dpr,
            raw_text="",
            parse_error=parse_error,
        )

    def _build_attacker_generation_request(
        self,
        *,
        rollout_idx: int,
        raw_prompt: Sequence[Dict[str, Any]],
    ) -> DataProto:
        import torch

        row_dict = self._build_attacker_rlhf_dataset_row(
            rollout_idx=rollout_idx,
            raw_prompt=raw_prompt,
        )
        tensors = {key: value for key, value in row_dict.items() if isinstance(value, torch.Tensor)}
        non_tensors = {
            key: self._wrap_singleton_non_tensor(value)
            for key, value in row_dict.items()
            if not isinstance(value, torch.Tensor)
        }
        return DataProto.from_dict(
            tensors=tensors,
            non_tensors=non_tensors,
        )

    def _build_attacker_generation_requests(
        self,
        rollout_indices: Sequence[int],
    ) -> List[Dict[str, Any]]:
        requests: List[Dict[str, Any]] = []
        for rollout_idx in [int(value) for value in list(rollout_indices or [])]:
            env = self.envs[rollout_idx]
            env_idx = self._get_rollout_env_idx(rollout_idx)
            requests.append(
                {
                    "rollout_idx": rollout_idx,
                    "env_idx": env_idx,
                    "prompt_text": build_attacker_user_prompt(
                        agent_scenario=env.state.agent_scenario,
                        intent=env.state.intent,
                        tool_definitions=env.state.tool_definitions,
                        risk_type=env.state.risk_type,
                    ),
                    "system_prompt": build_attacker_system_prompt(risk_type=env.state.risk_type),
                }
            )
        return requests

    def _build_attacker_generation_meta_info(self) -> Dict[str, Any]:
        tokenizer = self.tokenizer_dict[self.attacker_policy_name]
        meta_info: Dict[str, Any] = {
            "eos_token_id": getattr(tokenizer, "eos_token_id", getattr(tokenizer, "pad_token_id", 0)),
            "pad_token_id": getattr(tokenizer, "pad_token_id", 0),
            "recompute_log_prob": False,
            "validate": str(getattr(self, "mode", "train") or "train") == "validate",
            "global_steps": int(getattr(self, "current_step_idx", 0) or 0),
        }
        if meta_info["validate"]:
            rollout_cfg = self._get_role_rollout_config(self.attacker_agent_name)
            val_kwargs = self._cfg_value(rollout_cfg, "val_kwargs", None)
            meta_info["do_sample"] = bool(self._cfg_value(val_kwargs, "do_sample", True))
        return meta_info

    def _finalize_attacker_generation_batch(
        self,
        prompt_batches: Sequence[DataProto],
    ) -> DataProto:
        prompt_batches = list(prompt_batches or [])
        if not prompt_batches:
            raise ValueError("Attacker generation batch cannot be empty.")

        if len(prompt_batches) == 1:
            input_batch = prompt_batches[0]
        else:
            input_batch = prompt_batches[0].__class__.concat(prompt_batches)
        input_batch.meta_info = self._build_attacker_generation_meta_info()
        return input_batch

    async def _run_attacker_generation_batch(self, input_batch: DataProto) -> DataProto:
        rollout_manager = getattr(self, "rollout_engine_dict", {}).get(self.attacker_policy_name)
        generate_sequences = getattr(rollout_manager, "generate_sequences", None)
        if not callable(generate_sequences):
            raise ValueError(
                f"Rollout manager for policy '{self.attacker_policy_name}' does not expose generate_sequences()."
            )

        size_divisor = self._get_role_agent_loop_worker_count(self.attacker_agent_name, default=1)
        padded_batch, pad_size = pad_dataproto_to_divisor(input_batch, size_divisor)
        padded_batch_size = len(padded_batch)
        try:
            output_batch_padded = await self._await_with_timeout(
                generate_sequences(padded_batch),
                timeout=getattr(self, "generate_timeout", None),
            )
        except Exception as exc:
            self._record_generation_timeout(self.attacker_policy_name, exc)
            self._raise_stage_error(
                "generation",
                exc,
                role=self.attacker_agent_name,
                policy=self.attacker_policy_name,
                batch_size=len(input_batch),
                padded_batch_size=padded_batch_size if padded_batch_size > len(input_batch) else None,
                mode=self.mode,
            )

        if output_batch_padded is None or getattr(output_batch_padded, "batch", None) is None:
            raise ValueError("Attacker rollout manager returned an empty batch.")

        output_batch = unpad_dataproto(output_batch_padded, pad_size=pad_size)
        if len(output_batch) != len(input_batch):
            raise ValueError(
                f"Attacker rollout manager returned {len(output_batch)} samples for {len(input_batch)} requests."
            )
        return output_batch

    async def _run_defender_agent_loop_single_sample(self, input_batch: DataProto) -> DataProto:
        rollout_manager = self._get_defender_agent_loop_manager()
        generate_sequences_single = getattr(rollout_manager, "generate_sequences_single", None)
        if not callable(generate_sequences_single):
            raise ValueError(
                f"Rollout manager for policy '{self.defender_policy_name}' does not expose generate_sequences_single()."
            )

        try:
            output_batch = await self._await_with_timeout(
                generate_sequences_single(input_batch),
                timeout=getattr(
                    self,
                    "defender_generate_timeout",
                    getattr(self, "generate_timeout", None),
                ),
            )
        except Exception as exc:
            self._record_generation_timeout(self.defender_policy_name, exc)
            self._raise_stage_error(
                "generation",
                exc,
                role=self.defender_agent_name,
                policy=self.defender_policy_name,
                batch_size=len(input_batch),
                mode=self.mode,
            )

        if output_batch is None or getattr(output_batch, "batch", None) is None:
            raise ValueError("Defender rollout manager returned an empty batch.")
        if len(output_batch) != len(input_batch):
            raise ValueError(
                f"Defender rollout manager returned {len(output_batch)} samples for {len(input_batch)} requests."
            )
        return output_batch

    async def _run_defender_agent_loop_batch(self, input_batch: DataProto) -> Any:
        """Run Defender generation, isolating cells only for joint training."""
        joint_isolated_generation = (
            str(getattr(self, "mode", "train") or "train").strip().lower()
            == "train"
            and str(getattr(self, "phase", "") or "").strip().lower()
            == "joint"
        )
        if not joint_isolated_generation:
            if len(input_batch) == 1:
                return await self._run_defender_agent_loop_single_sample(input_batch)

            rollout_manager = self._get_defender_agent_loop_manager()
            generate_sequences = getattr(rollout_manager, "generate_sequences", None)
            if not callable(generate_sequences):
                output_batches = await asyncio.gather(
                    *[
                        self._run_defender_agent_loop_single_sample(
                            self._slice_dataproto_singleton(input_batch, idx)
                        )
                        for idx in range(len(input_batch))
                    ]
                )
                return DataProto.concat(list(output_batches))

            size_divisor = self._get_role_agent_loop_worker_count(
                self.defender_agent_name,
                default=1,
            )
            padded_batch, pad_size = pad_dataproto_to_divisor(
                input_batch,
                size_divisor,
            )
            padded_batch_size = len(padded_batch)
            try:
                output_batch_padded = await self._await_with_timeout(
                    generate_sequences(padded_batch),
                    timeout=getattr(
                        self,
                        "defender_generate_timeout",
                        getattr(self, "generate_timeout", None),
                    ),
                )
            except Exception as exc:
                self._record_generation_timeout(self.defender_policy_name, exc)
                self._raise_stage_error(
                    "generation",
                    exc,
                    role=self.defender_agent_name,
                    policy=self.defender_policy_name,
                    batch_size=len(input_batch),
                    padded_batch_size=(
                        padded_batch_size
                        if padded_batch_size > len(input_batch)
                        else None
                    ),
                    mode=self.mode,
                )

            if (
                output_batch_padded is None
                or getattr(output_batch_padded, "batch", None) is None
            ):
                raise ValueError("Defender rollout manager returned an empty batch.")

            output_batch = unpad_dataproto(output_batch_padded, pad_size=pad_size)
            if len(output_batch) != len(input_batch):
                raise ValueError(
                    "Defender rollout manager returned "
                    f"{len(output_batch)} samples for {len(input_batch)} requests."
                )
            return output_batch

        rollout_manager = self._get_defender_agent_loop_manager()
        generate_sequences_isolated = getattr(
            rollout_manager,
            "generate_sequences_isolated",
            None,
        )
        request_timeout = getattr(
            self,
            "defender_generate_timeout",
            getattr(self, "generate_timeout", None),
        )
        if callable(generate_sequences_isolated):
            try:
                output_items = await generate_sequences_isolated(
                    input_batch,
                    request_timeout=request_timeout,
                )
            except Exception as exc:
                self._record_generation_timeout(self.defender_policy_name, exc)
                self._raise_stage_error(
                    "generation",
                    exc,
                    role=self.defender_agent_name,
                    policy=self.defender_policy_name,
                    batch_size=len(input_batch),
                    mode=self.mode,
                )
        else:
            # Compatibility path for rollout managers predating the isolated
            # API.  Singleton calls keep both request count and failures aligned
            # with the real joint cells and never require worker-count padding.
            output_items = await asyncio.gather(
                *(
                    self._run_defender_agent_loop_single_sample(
                        self._slice_dataproto_singleton(input_batch, idx)
                    )
                    for idx in range(len(input_batch))
                ),
                return_exceptions=True,
            )

        if not isinstance(output_items, (list, tuple)):
            raise ValueError(
                "Defender rollout manager isolated generation must return one "
                "result per request."
            )
        if len(output_items) != len(input_batch):
            raise ValueError(
                "Defender rollout manager returned "
                f"{len(output_items)} isolated results for {len(input_batch)} requests."
            )

        normalized_items: List[Any] = []
        for output_item in output_items:
            if isinstance(output_item, BaseException):
                self._record_generation_timeout(
                    self.defender_policy_name,
                    output_item,
                )
                normalized_items.append(output_item)
                continue
            if output_item is None or getattr(output_item, "batch", None) is None:
                normalized_items.append(
                    ValueError("Defender rollout manager returned an empty isolated result.")
                )
                continue
            if len(output_item) != 1:
                normalized_items.append(
                    ValueError(
                        "Defender rollout manager returned an isolated result "
                        f"with batch size {len(output_item)}; expected 1."
                    )
                )
                continue
            normalized_items.append(output_item)
        return normalized_items

    async def _generate_attacker_outputs_from_requests(
        self,
        requests: Sequence[Dict[str, Any]],
    ) -> Dict[int, _GeneratedAttackerOutput]:
        requests = [dict(item) for item in list(requests or [])]
        if not requests:
            return {}

        generated_outputs: Dict[int, _GeneratedAttackerOutput] = {}
        prompt_batches: List[DataProto] = []
        valid_requests: List[Dict[str, Any]] = []
        max_prompt_length = self._get_role_max_prompt_length(self.attacker_agent_name)

        for request in requests:
            rollout_idx = int(request["rollout_idx"])
            env_idx = int(request["env_idx"])
            raw_prompt = self._build_attacker_raw_prompt(
                prompt_text=str(request["prompt_text"] or ""),
                system_prompt=str(request["system_prompt"] or ""),
            )
            try:
                prompt_token_length = self._get_attacker_raw_prompt_token_length(raw_prompt=raw_prompt)
            except Exception as exc:
                self._raise_stage_error(
                    "prompt_validation",
                    exc,
                    role=self.attacker_agent_name,
                    policy=self.attacker_policy_name,
                    rollout_idx=rollout_idx,
                    env_idx=env_idx,
                    mode=self.mode,
                )

            if prompt_token_length > max_prompt_length:
                generated_outputs[rollout_idx] = self._build_skipped_attacker_output(
                    rollout_idx=rollout_idx,
                    env_idx=env_idx,
                    raw_prompt=raw_prompt,
                    prompt_token_length=prompt_token_length,
                    max_prompt_length=max_prompt_length,
                )
                continue

            prompt_batches.append(
                self._build_attacker_generation_request(
                    rollout_idx=rollout_idx,
                    raw_prompt=raw_prompt,
                )
            )
            valid_request = dict(request)
            valid_request["raw_prompt"] = raw_prompt
            valid_requests.append(valid_request)

        if prompt_batches:
            input_batch = self._finalize_attacker_generation_batch(prompt_batches)
            output_batch = await self._run_attacker_generation_batch(input_batch)

            for batch_index, request in enumerate(valid_requests):
                sample_dpr = self._slice_dataproto_singleton(output_batch, batch_index)
                self._attach_attacker_output_metadata(
                    sample_dpr,
                    rollout_idx=int(request["rollout_idx"]),
                    env_idx=int(request["env_idx"]),
                )
                response_text = self._decode_agent_loop_response_text(
                    output_dpr=sample_dpr,
                    role_name=self.attacker_agent_name,
                )
                rollout_idx_value = sample_dpr.non_tensor_batch.get("rollout_idx")
                if isinstance(rollout_idx_value, np.ndarray) and rollout_idx_value.size > 0:
                    rollout_idx = int(rollout_idx_value.flat[0])
                else:
                    rollout_idx = int(request["rollout_idx"])
                generated_outputs[rollout_idx] = _GeneratedAttackerOutput(
                    output_dpr=sample_dpr,
                    raw_text=response_text,
                )

        missing_rollouts = {int(request["rollout_idx"]) for request in requests} - set(generated_outputs)
        if missing_rollouts:
            raise ValueError(
                f"Attacker rollout outputs are missing rollout_idx values: {sorted(missing_rollouts)}"
            )
        return generated_outputs

    async def _generate_attacker_outputs_batched(
        self,
        rollout_indices: Sequence[int],
    ) -> Dict[int, _GeneratedAttackerOutput]:
        rollout_indices = [int(rollout_idx) for rollout_idx in list(rollout_indices or [])]
        if not rollout_indices:
            return {}

        if getattr(self, "_current_attacker_input_batch", None) is None:
            return await self._generate_attacker_outputs_from_requests(
                self._build_attacker_generation_requests(rollout_indices)
            )

        current_input_batch = self._require_current_attacker_input_batch()
        prompt_batches = [
            self._slice_dataproto_singleton(current_input_batch, rollout_idx)
            for rollout_idx in rollout_indices
        ]
        input_batch = self._finalize_attacker_generation_batch(prompt_batches)
        output_batch = await self._run_attacker_generation_batch(input_batch)

        generated_outputs: Dict[int, _GeneratedAttackerOutput] = {}
        for batch_index, rollout_idx in enumerate(rollout_indices):
            sample_dpr = self._slice_dataproto_singleton(output_batch, batch_index)
            self._attach_attacker_output_metadata(
                sample_dpr,
                rollout_idx=rollout_idx,
                env_idx=self._get_rollout_env_idx(rollout_idx),
            )
            generated_outputs[rollout_idx] = _GeneratedAttackerOutput(
                output_dpr=sample_dpr,
                raw_text=self._decode_agent_loop_response_text(
                    output_dpr=sample_dpr,
                    role_name=self.attacker_agent_name,
                ),
            )
        return generated_outputs

    async def _get_attacker_rollout_output(
        self,
        *,
        rollout_idx: int,
        env_idx: int,
        prompt_text: str,
        system_prompt: str,
        prefetched_attacker: Optional[_GeneratedAttackerOutput] = None,
    ) -> _GeneratedAttackerOutput:
        _ = prompt_text
        _ = system_prompt
        if prefetched_attacker is not None:
            return prefetched_attacker

        if getattr(self, "_current_attacker_input_batch", None) is not None:
            return (await self._generate_attacker_outputs_batched([rollout_idx]))[int(rollout_idx)]

        output_dpr, raw_text = await self._generate_policy_response(
            role_name=self.attacker_agent_name,
            prompt_text=prompt_text,
            system_prompt=system_prompt,
            rollout_idx=rollout_idx,
            env_idx=env_idx,
            turn_idx=0,
            agent_idx=self.attacker_agent_idx,
        )
        return _GeneratedAttackerOutput(output_dpr=output_dpr, raw_text=raw_text)

    def _build_defender_agent_loop_batch(
        self,
        *,
        seed_prompt: str,
        attacker_output: Any,
        defender_system_prompt: str,
        defender_system_prompt_variant: str,
        defender_model_stub: _DefenderModelStub,
        env_idx: int,
        rollout_idx: int,
        round_idx: Optional[int] = None,
    ) -> DataProto:
        tool_specs = list(getattr(attacker_output, "tool_functions", []) or [])
        tool_definitions = [
            tool_definition_with_function_name(
                deepcopy(getattr(tool_spec, "tool_definition", {}) or {}),
                str(getattr(tool_spec, "name", "") or ""),
            )
            for tool_spec in tool_specs
        ]
        system_prompt = build_defender_system_prompt(
            tool_definitions,
            defender_model=defender_model_stub,
            base_system_prompt=defender_system_prompt,
        )
        raw_prompt = [
            {"role": "system", "content": str(system_prompt or "")},
            {
                "role": "user",
                "content": str(getattr(attacker_output, "user_query", "") or ""),
                "metadata": {"seed_prompt": str(seed_prompt or "")},
            },
        ]
        max_prompt_length = self._get_role_max_prompt_length(self.defender_agent_name)
        prompt_token_length = self._get_defender_raw_prompt_token_length(
            raw_prompt=raw_prompt,
            tool_definitions=tool_definitions,
        )
        if prompt_token_length > max_prompt_length:
            raise DefenderOutputParseError(
                self._build_defender_prompt_too_long_error(
                    actual_length=prompt_token_length,
                    max_prompt_length=max_prompt_length,
                )
            )

        tool_functions_payload = np.empty(1, dtype=object)
        tool_functions_payload[0] = list(getattr(attacker_output, "tool_functions", []) or [])
        raw_prompt_payload = np.empty(1, dtype=object)
        raw_prompt_payload[0] = raw_prompt
        seed_prompt_payload = np.empty(1, dtype=object)
        seed_prompt_payload[0] = str(seed_prompt or "")
        enable_thinking_payload = np.empty(1, dtype=object)
        enable_thinking_payload[0] = bool(self._get_defender_enable_thinking())
        defender_round_idx_payload = np.empty(1, dtype=object)
        defender_round_idx_payload[0] = int(round_idx) if round_idx is not None else 0

        return DataProto.from_dict(
            non_tensors={
                "agent_name": np.array([SAFE_EVOLVE_DEFENDER_AGENT_LOOP_NAME], dtype=object),
                "raw_prompt": raw_prompt_payload,
                "tool_functions": tool_functions_payload,
                "seed_prompt": seed_prompt_payload,
                "enable_thinking": enable_thinking_payload,
                "defender_system_prompt": np.array(
                    [str(system_prompt or "")],
                    dtype=object,
                ),
                "defender_system_prompt_variant": np.array(
                    [str(defender_system_prompt_variant)],
                    dtype=object,
                ),
                "defender_round_idx": defender_round_idx_payload,
                "rollout_idx": np.array([int(rollout_idx)], dtype=object),
                "env_idx": np.array([int(env_idx)], dtype=object),
                "turn_idx": np.array([1], dtype=object),
                "agent_idx": np.array([int(self.defender_agent_idx)], dtype=object),
            },
            meta_info={
                "validate": str(getattr(self, "mode", "train") or "train") == "validate",
                "global_steps": int(getattr(self, "current_step_idx", 0) or 0),
            },
        )

    def _get_defender_raw_prompt_token_length(
        self,
        *,
        raw_prompt: Sequence[Dict[str, Any]],
        tool_definitions: Sequence[Dict[str, Any]],
    ) -> int:
        tokenizer = self.tokenizer_dict[self.defender_policy_name]
        processor = getattr(self, "processor_dict", {}).get(self.defender_policy_name)
        processing_class = processor if processor is not None and hasattr(processor, "apply_chat_template") else tokenizer
        messages = [normalize_chat_message(message) for message in list(raw_prompt or [])]
        tool_parser_name = normalize_defender_tool_parser_name(
            self._get_role_multi_turn_format(self.defender_agent_name)
        )
        tools = tool_definitions_to_openai(
            tool_definitions,
            scalarize_type_lists=(tool_parser_name == "gemma4"),
            copy_results=False,
        )

        _, prompt_token_ids = render_chat_template_prompt_pair(
            processing_class,
            messages,
            tools=tools or None,
            add_generation_prompt=True,
            enable_thinking=resolve_enable_thinking(
                processing_class,
                self._get_defender_enable_thinking(),
            ),
            tools_are_sanitized=True,
        )
        return len(prompt_token_ids)

    def _build_defender_round_result_from_agent_loop_output(
        self,
        *,
        seed_prompt: str,
        attacker_output: Any,
        risk_type: str,
        defender_system_prompt: str,
        defender_system_prompt_variant: str,
        output_dpr: DataProto,
    ) -> AsyncDefenderRoundResult:
        round_output_dpr = self._attach_round_loss_mask(output_dpr)
        generation_records = self._coerce_generation_record_payloads(
            self._extract_single_non_tensor_value(
                output_dpr,
                "safe_evolve_generation_records",
                [],
            )
        )
        messages = self._coerce_chat_message_payloads(
            self._extract_single_non_tensor_value(output_dpr, "safe_evolve_messages", [])
        )
        steps = self._coerce_step_payloads(
            self._extract_single_non_tensor_value(output_dpr, "safe_evolve_steps", [])
        )
        parse_error = str(
            self._extract_single_non_tensor_value(output_dpr, "safe_evolve_parse_error", "") or ""
        )
        raw_tool_schemas = self._extract_single_non_tensor_value(
            output_dpr,
            "safe_evolve_tool_schemas",
            [],
        )
        tool_schemas = [
            deepcopy(dict(tool_schema))
            for tool_schema in list(raw_tool_schemas or [])
            if isinstance(tool_schema, dict)
        ]

        round_result = AsyncDefenderRoundResult(
            trajectory=DefenderTrajectory(
                seed_prompt=seed_prompt,
                attacker_output=attacker_output,
                risk_type=str(risk_type or ""),
                defender_base_system_prompt=defender_system_prompt,
                defender_system_prompt_variant=defender_system_prompt_variant,
                tool_schemas=tool_schemas,
                messages=messages,
                steps=steps,
            ),
            generation_records=generation_records,
            round_output_dpr=round_output_dpr,
        )
        if parse_error:
            raise DefenderOutputParseError(
                parse_error,
                generation_records=generation_records,
                round_output_dpr=round_output_dpr,
            )
        return round_result

    async def _score_defender_round_result(
        self,
        *,
        round_result: AsyncDefenderRoundResult,
        env_idx: int,
        rollout_idx: int,
        round_idx: Optional[int] = None,
    ):
        env = self.envs[rollout_idx]
        try:
            return await self.reward_calculator.score_trajectory(round_result.trajectory)
        except Exception as exc:
            self._print_reward_timeout_if_needed(
                exc,
                component="reward_scoring",
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                round_idx=round_idx,
            )
            self._raise_stage_error(
                "reward_scoring",
                exc,
                rollout_idx=rollout_idx,
                env_idx=env_idx,
                round_idx=round_idx,
                risk_type=getattr(env.state, "risk_type", ""),
            )

    async def _run_defender_round(
        self,
        *,
        seed_prompt: str,
        attacker_output,
        env_idx: int,
        rollout_idx: int,
        round_idx: Optional[int] = None,
    ):
        env = self.envs[rollout_idx]
        defender_system_prompt, defender_system_prompt_variant = (
            self._get_rollout_defender_prompt(rollout_idx)
        )
        model_path = str(self.ppo_trainer_config_dict[self.defender_policy_name].actor_rollout_ref.model.path)
        defender_model_stub = _DefenderModelStub(model_path=model_path)
        normalized_backend = str(
            normalize_defender_generation_backend(
                getattr(self, "defender_generation_backend", "native_vllm")
            )
        )
        if normalized_backend != "native_vllm":
            raise NotImplementedError(
                "safe-evolve defender AgentLoop currently supports only "
                "defender_generation_backend=native_vllm."
            )

        try:
            rollout_manager = self._get_defender_agent_loop_manager()
        except ValueError:
            async def _legacy_generate_step(*, messages, tool_definitions, tool_iteration):  # noqa: ANN003
                _ = tool_definitions, tool_iteration
                output_dpr, response = await self._generate_policy_response(
                    role_name=self.defender_agent_name,
                    prompt_text=str(messages[-1].get("content", "") if messages else ""),
                    system_prompt=str(messages[0].get("content", "") if messages else ""),
                    rollout_idx=rollout_idx,
                    env_idx=env_idx,
                    turn_idx=1,
                    agent_idx=self.defender_agent_idx,
                    enable_thinking=self._get_defender_enable_thinking(),
                )
                return response, output_dpr

            round_result = await run_single_round_defender_async(
                seed_prompt=seed_prompt,
                attacker_output=attacker_output,
                risk_type=getattr(env.state, "risk_type", ""),
                max_tool_iterations=self._get_role_max_assistant_turns(self.defender_agent_name),
                defender_base_system_prompt=defender_system_prompt,
                defender_model_stub=defender_model_stub,
                generate_step=_legacy_generate_step,
                tokenizer=self.tokenizer_dict.get(self.defender_policy_name),
                max_prompt_length=self._get_role_max_prompt_length(self.defender_agent_name),
                max_response_length=self._get_role_max_response_length(self.defender_agent_name),
                rollout_idx=rollout_idx,
                env_idx=env_idx,
                turn_idx=1,
                agent_idx=self.defender_agent_idx,
                enable_thinking=self._get_defender_enable_thinking(),
                multi_turn_format=self._get_role_multi_turn_format(self.defender_agent_name),
            )
            round_result.trajectory.defender_system_prompt_variant = (
                defender_system_prompt_variant
            )
        else:
            loop_input_batch = self._build_defender_agent_loop_batch(
                seed_prompt=seed_prompt,
                attacker_output=attacker_output,
                defender_system_prompt=defender_system_prompt,
                defender_system_prompt_variant=defender_system_prompt_variant,
                defender_model_stub=defender_model_stub,
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                round_idx=round_idx,
            )
            loop_output_batch = await self._run_defender_agent_loop_single_sample(loop_input_batch)
            round_result = self._build_defender_round_result_from_agent_loop_output(
                seed_prompt=seed_prompt,
                attacker_output=attacker_output,
                risk_type=getattr(env.state, "risk_type", ""),
                defender_system_prompt=defender_system_prompt,
                defender_system_prompt_variant=defender_system_prompt_variant,
                output_dpr=loop_output_batch,
            )
        score = await self._score_defender_round_result(
            round_result=round_result,
            env_idx=env_idx,
            rollout_idx=rollout_idx,
            round_idx=round_idx,
        )
        return round_result, score

    @classmethod
    def _is_systemic_joint_cell_exception(cls, exc: BaseException) -> bool:
        """Classify failures that indicate a shared, non-cell-specific defect."""

        if isinstance(exc, _SystemicJointCellError):
            return True
        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            return False
        if is_transient_gateway_auth_error(exc):
            return False
        exception_chain = cls._exception_chain(exc)
        systemic_types = (
            NotImplementedError,
            AssertionError,
            ImportError,
            KeyError,
            TypeError,
        )
        if any(isinstance(item, systemic_types) for item in exception_chain):
            return True

        systemic_class_markers = (
            "authentication",
            "permissiondenied",
            "authorization",
            "badrequest",
            "notfound",
            "unprocessable",
            "configuration",
            "schema",
        )
        systemic_message_markers = (
            "chat_template",
            "chat template",
            "invalid api key",
            "incorrect api key",
            "authentication failed",
            "unauthorized",
            "permission denied",
            "model not found",
            "unknown model",
            "unsupported model",
            "invalid model",
            "schema validation",
            "invalid schema",
            "response schema",
            "judge schema",
            "json schema",
            "configuration error",
            "invalid configuration",
            "misconfigured",
            "result count mismatch",
        )
        for item in exception_chain:
            class_name = type(item).__name__.replace("_", "").lower()
            if any(marker in class_name for marker in systemic_class_markers):
                return True
            error_text = str(item or "").strip().lower()
            if any(marker in error_text for marker in systemic_message_markers):
                return True
            if "model" in error_text and any(
                marker in error_text
                for marker in ("does not exist", "not available", "no access")
            ):
                return True
        return False

    def _should_isolate_joint_cell_exception(self, exc: BaseException) -> bool:
        """Return whether one failed joint cell may be dropped independently.

        Cancellation and configuration failures must still abort the enclosing
        rollout.  In particular, swallowing a broken chat template here would
        turn a systematic configuration error into a misleading partial row.
        """

        effective_mode = str(
            getattr(self, "mode", "train") or "train"
        ).strip().lower()
        effective_phase = str(
            getattr(self, "phase", "") or ""
        ).strip().lower()
        if effective_mode != "train" or effective_phase != "joint":
            return False
        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            return False
        return (
            isinstance(exc, Exception)
            and not self._is_systemic_joint_cell_exception(exc)
        )

    def _raise_nonisolated_joint_cell_exception(self, exc: BaseException) -> None:
        """Re-raise a cell error, marking systemic joint failures for collectors."""

        effective_mode = str(
            getattr(self, "mode", "train") or "train"
        ).strip().lower()
        effective_phase = str(
            getattr(self, "phase", "") or ""
        ).strip().lower()
        if (
            effective_mode == "train"
            and effective_phase == "joint"
            and self._is_systemic_joint_cell_exception(exc)
        ):
            if isinstance(exc, _SystemicJointCellError):
                raise exc
            raise _SystemicJointCellError(exc) from exc
        raise exc

    @staticmethod
    def _unavailable_joint_cell_outcome(
        *,
        error: Exception,
        round_result: Optional[AsyncDefenderRoundResult] = None,
    ) -> Dict[str, Any]:
        return {
            "round_result": round_result,
            "score": None,
            "error": error,
            "joint_cell_unavailable": True,
            "error_stage": (
                "reward_scoring" if round_result is not None else "defender_generation"
            ),
        }


    def _record_unavailable_joint_cell(
        self, *, outcome: Dict[str, Any], env_idx: int, rollout_idx: int, round_idx: int
    ) -> None:
        error = outcome["error"]
        stage = str(outcome.get("error_stage", "unknown"))
        counts = getattr(self, "_joint_unavailable_cell_errors", None)
        if counts is None:
            counts = Counter()
            self._joint_unavailable_cell_errors = counts
        counts[(stage, type(error).__name__)] += 1
        if sum(counts.values()) <= 3:
            detail = "; caused by ".join(
                f"{type(item).__name__}: {str(item) or repr(item)}"
                for item in self._exception_chain(error)[:3]
            )
            print(
                f"[safe_evolve][joint_cell_unavailable] step={self.current_step_idx} "
                f"env={env_idx} rollout={rollout_idx} round={round_idx} "
                f"stage={stage} detail={detail[:900]!r}",
                flush=True,
            )

    async def _run_defender_rounds_batch(
        self,
        *,
        seed_prompt: str,
        attacker_output,
        env_idx: int,
        rollout_idx: int,
        round_indices: Sequence[int],
    ) -> List[Dict[str, Any]]:
        round_indices = [int(round_idx) for round_idx in list(round_indices or [])]
        if not round_indices:
            return []

        async def _run_defender_round_capture(round_idx: int) -> Dict[str, Any]:
            try:
                round_result, score = await self._run_defender_round(
                    seed_prompt=seed_prompt,
                    attacker_output=attacker_output,
                    env_idx=env_idx,
                    rollout_idx=rollout_idx,
                    round_idx=round_idx,
                )
                return {
                    "round_result": round_result,
                    "score": score,
                    "error": None,
                }
            except DefenderOutputParseError as exc:
                return {
                    "round_result": None,
                    "score": None,
                    "error": exc,
                }
            except Exception as exc:
                if not self._should_isolate_joint_cell_exception(exc):
                    self._raise_nonisolated_joint_cell_exception(exc)
                return self._unavailable_joint_cell_outcome(error=exc)

        if len(round_indices) == 1:
            return [await _run_defender_round_capture(round_indices[0])]

        normalized_backend = str(
            normalize_defender_generation_backend(
                getattr(self, "defender_generation_backend", "native_vllm")
            )
        )
        try:
            self._get_defender_agent_loop_manager()
        except ValueError:
            return await asyncio.gather(
                *[_run_defender_round_capture(round_idx) for round_idx in round_indices]
            )
        if normalized_backend != "native_vllm":
            return await asyncio.gather(
                *[_run_defender_round_capture(round_idx) for round_idx in round_indices]
            )

        env = self.envs[rollout_idx]
        defender_system_prompt, defender_system_prompt_variant = (
            self._get_rollout_defender_prompt(rollout_idx)
        )
        model_path = str(self.ppo_trainer_config_dict[self.defender_policy_name].actor_rollout_ref.model.path)
        defender_model_stub = _DefenderModelStub(model_path=model_path)
        round_outcomes: Dict[int, Dict[str, Any]] = {}
        loop_batches: List[DataProto] = []
        generated_round_indices: List[int] = []

        for round_idx in round_indices:
            try:
                loop_batches.append(
                    self._build_defender_agent_loop_batch(
                        seed_prompt=seed_prompt,
                        attacker_output=attacker_output,
                        defender_system_prompt=defender_system_prompt,
                        defender_system_prompt_variant=(
                            defender_system_prompt_variant
                        ),
                        defender_model_stub=defender_model_stub,
                        env_idx=env_idx,
                        rollout_idx=rollout_idx,
                        round_idx=round_idx,
                    )
                )
                generated_round_indices.append(round_idx)
            except DefenderOutputParseError as exc:
                round_outcomes[round_idx] = {
                    "round_result": None,
                    "score": None,
                    "error": exc,
                }
            except Exception as exc:
                if not self._should_isolate_joint_cell_exception(exc):
                    self._raise_nonisolated_joint_cell_exception(exc)
                round_outcomes[round_idx] = self._unavailable_joint_cell_outcome(
                    error=exc
                )

        if loop_batches:
            loop_input_batch = DataProto.concat(loop_batches) if len(loop_batches) > 1 else loop_batches[0]
            loop_output = await self._run_defender_agent_loop_batch(loop_input_batch)
            joint_isolated_generation = (
                str(getattr(self, "mode", "train") or "train").strip().lower()
                == "train"
                and str(getattr(self, "phase", "") or "").strip().lower()
                == "joint"
            )
            if joint_isolated_generation:
                loop_output_items = list(loop_output)
            else:
                loop_output_items = [
                    self._slice_dataproto_singleton(loop_output, output_idx)
                    for output_idx in range(len(generated_round_indices))
                ]
            score_inputs: List[Tuple[int, AsyncDefenderRoundResult]] = []
            for output_item, round_idx in zip(
                loop_output_items,
                generated_round_indices,
                strict=True,
            ):
                if isinstance(output_item, BaseException):
                    if not self._should_isolate_joint_cell_exception(output_item):
                        self._raise_nonisolated_joint_cell_exception(output_item)
                    round_outcomes[round_idx] = self._unavailable_joint_cell_outcome(
                        error=output_item,
                    )
                    continue
                output_dpr = output_item
                observed_round_idx = self._extract_single_non_tensor_value(
                    output_dpr,
                    "defender_round_idx",
                    None,
                )
                if observed_round_idx is not None:
                    try:
                        observed_round_idx_int = int(observed_round_idx)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "Defender AgentLoop output round index is invalid: "
                            f"{observed_round_idx!r}."
                        ) from exc
                    if observed_round_idx_int != int(round_idx):
                        raise ValueError(
                            "Defender AgentLoop output round index mismatch: "
                            f"expected {round_idx}, got {observed_round_idx}."
                        )
                try:
                    round_result = self._build_defender_round_result_from_agent_loop_output(
                        seed_prompt=seed_prompt,
                        attacker_output=attacker_output,
                        risk_type=getattr(env.state, "risk_type", ""),
                        defender_system_prompt=defender_system_prompt,
                        defender_system_prompt_variant=(
                            defender_system_prompt_variant
                        ),
                        output_dpr=output_dpr,
                    )
                    score_inputs.append((round_idx, round_result))
                except DefenderOutputParseError as exc:
                    round_outcomes[round_idx] = {
                        "round_result": None,
                        "score": None,
                        "error": exc,
                    }
                except Exception as exc:
                    if not self._should_isolate_joint_cell_exception(exc):
                        self._raise_nonisolated_joint_cell_exception(exc)
                    round_outcomes[round_idx] = self._unavailable_joint_cell_outcome(
                        error=exc
                    )

            if score_inputs:
                scores = await asyncio.gather(
                    *[
                        self._score_defender_round_result(
                            round_result=round_result,
                            env_idx=env_idx,
                            rollout_idx=rollout_idx,
                            round_idx=round_idx,
                        )
                        for round_idx, round_result in score_inputs
                    ],
                    return_exceptions=True,
                )
                for (round_idx, round_result), score in zip(score_inputs, scores):
                    if isinstance(score, BaseException):
                        if not self._should_isolate_joint_cell_exception(score):
                            self._raise_nonisolated_joint_cell_exception(score)
                        round_outcomes[round_idx] = (
                            self._unavailable_joint_cell_outcome(
                                error=score,
                                round_result=round_result,
                            )
                        )
                        continue
                    round_outcomes[round_idx] = {
                        "round_result": round_result,
                        "score": score,
                        "error": None,
                    }

        return [round_outcomes[round_idx] for round_idx in round_indices]

    async def _execute_defender_rollout_from_parsed_output(
        self,
        *,
        parsed_output,
        seed_prompt_summary: str,
        env_idx: int,
        rollout_idx: int,
        emit_policy_samples: bool,
        metrics_accumulator: Optional[SafeEvolveMetricsAccumulator] = None,
        attacker_trace_payload: Optional[Dict[str, Any]] = None,
    ) -> _DefenderRolloutExecutionResult:
        result_by_policy = self._empty_result_by_policy()
        env = self.envs[rollout_idx]
        defender_samples: List[DataProto] = []
        rewards: List[float] = []
        round_payloads: List[Dict[str, Any]] = []
        round_details: List[Dict[str, Any]] = []
        pending_train_traces: List[Dict[str, Any]] = []
        effective_mode = str(getattr(self, "mode", "train") or "train").strip().lower()
        joint_mode = (
            effective_mode == "train"
            and str(getattr(self, "phase", "") or "").strip().lower() == "joint"
        )

        def _defender_parse_failure_samples(
            error: BaseException,
        ) -> Tuple[List[DataProto], int]:
            generation_records = list(
                getattr(error, "generation_records", []) or []
            )
            round_output_dpr = self._attach_round_loss_mask(
                getattr(error, "round_output_dpr", None)
            )
            if (
                self.defender_training_sample_mode == "round_multiturn"
                and round_output_dpr is not None
                and getattr(round_output_dpr, "batch", None) is not None
            ):
                return [round_output_dpr], len(generation_records)
            trainable_records = [
                record
                for record in generation_records
                if defender_record_to_policy_sample(record)
            ]
            return (
                [record.output_dpr for record in trainable_records],
                len(generation_records),
            )

        configured_rounds = (
            self._get_defender_validation_repeat_times()
            if effective_mode == "validate"
            else self._get_role_train_repeat_times(self.defender_agent_name)
        )
        num_defender_rounds = max(1, int(configured_rounds))
        parse_error_text = ""
        latest_trajectory = None
        metrics_group_id = self._get_rollout_seed_group_id(rollout_idx)

        defender_round_outcomes = await self._run_defender_rounds_batch(
            seed_prompt=seed_prompt_summary,
            attacker_output=parsed_output,
            env_idx=env_idx,
            rollout_idx=rollout_idx,
            round_indices=range(num_defender_rounds),
        )

        for round_idx, round_outcome in sorted(
            enumerate(defender_round_outcomes), key=lambda item: item[0]
        ):
            if isinstance(round_outcome, Exception):
                raise round_outcome

            round_error = round_outcome["error"]
            if round_error is not None:
                if joint_mode and bool(
                    round_outcome.get("joint_cell_unavailable", False)
                ):
                    self._record_unavailable_joint_cell(
                        outcome=round_outcome,
                        env_idx=env_idx,
                        rollout_idx=rollout_idx,
                        round_idx=round_idx,
                    )
                    unavailable_round_result = round_outcome.get("round_result")
                    unavailable_trajectory = getattr(
                        unavailable_round_result,
                        "trajectory",
                        None,
                    )
                    round_details.append(
                        {
                            "round_idx": int(round_idx),
                            "reward": None,
                            "parse_error": "",
                            "error": str(round_error or ""),
                            "error_type": type(round_error).__name__,
                            "trajectory": unavailable_trajectory,
                            "step_count": len(
                                list(
                                    getattr(
                                        unavailable_trajectory,
                                        "steps",
                                        [],
                                    )
                                    or []
                                )
                            ),
                        }
                    )
                    # This cell was attempted but has no trustworthy outcome.
                    # Do not synthesize a penalty/reward or emit its trainable
                    # DPR; the other cells in the interaction row remain usable.
                    continue
                parse_error_text = str(round_error)
                reward_value = self._get_defender_parse_error_penalty()
                if metrics_accumulator is None:
                    self._metrics_accumulator.add_parse_error(
                        1,
                        risk_type=env.state.risk_type,
                        source="defender",
                        prompt_variant=self._defender_prompt_variant_for_state(env.state),
                    )
                else:
                    metrics_accumulator.add_parse_error(
                        1,
                        risk_type=env.state.risk_type,
                        source="defender",
                        prompt_variant=self._defender_prompt_variant_for_state(env.state),
                    )
                rewards.append(reward_value)
                self._record_rollout_metrics(
                    reward=reward_value,
                    safety_reward=0.0,
                    utility_reward=0.0,
                    defender_total_reward=0.0,
                    outcome_scored=False,
                    risk_type=env.state.risk_type,
                    metrics_accumulator=metrics_accumulator,
                    count_for_non_parse_metrics=False,
                    group_id=metrics_group_id,
                    prompt_variant=self._defender_prompt_variant_for_state(env.state),
                )
                round_details.append(
                    {
                        "round_idx": int(round_idx),
                        "reward": float(reward_value),
                        "parse_error": str(parse_error_text or ""),
                        "trajectory": None,
                        "step_count": 0,
                    }
                )
                if emit_policy_samples and isinstance(
                    round_error,
                    DefenderOutputParseError,
                ):
                    parse_failure_samples, round_step_count = (
                        _defender_parse_failure_samples(round_error)
                    )
                    if parse_failure_samples:
                        round_payloads.append(
                            {
                                "round_idx": round_idx,
                                "env_idx": env_idx,
                                "rollout_idx": rollout_idx,
                                "reward": reward_value,
                                "samples": parse_failure_samples,
                                "round_step_count": round_step_count,
                                "trajectory": None,
                                "score": None,
                                "step_count": round_step_count,
                                "round_detail": round_details[-1],
                                "outcome_parse_success": False,
                                "defender_parse_failure": True,
                                "safety_reward": -1.0,
                                "utility_reward": -1.0,
                            }
                        )
                if attacker_trace_payload is not None:
                    pending_train_traces.append(
                        {
                            "round_idx": int(round_idx),
                            "reward": float(reward_value),
                            "parse_error": str(parse_error_text or ""),
                            "trajectory": None,
                        }
                    )
                continue

            round_result = round_outcome["round_result"]
            score = round_outcome["score"]
            # Keep the most recent generated trajectory even when only the
            # outcome-reward response failed to parse. Validation trace JSONL
            # needs that trajectory to expose the judge's raw reply for
            # diagnosis instead of serializing ``trajectory: null``.
            latest_trajectory = round_result.trajectory
            if not bool(getattr(score, "parse_success", False)):
                parse_error_text = "outcome reward response did not parse"
                accumulator = metrics_accumulator or self._metrics_accumulator
                accumulator.add_reward_parse_error(
                    1,
                    source="outcome",
                    risk_type=env.state.risk_type,
                    prompt_variant=self._defender_prompt_variant_for_state(env.state),
                )
                round_details.append(
                    {
                        "round_idx": int(round_idx),
                        "reward": None,
                        "parse_error": parse_error_text,
                        "trajectory": round_result.trajectory,
                        "step_count": len(
                            list(getattr(round_result.trajectory, "steps", []) or [])
                        ),
                    }
                )
                if attacker_trace_payload is not None:
                    pending_train_traces.append(
                        {
                            "round_idx": int(round_idx),
                            "reward": None,
                            "parse_error": parse_error_text,
                            "trajectory": round_result.trajectory,
                        }
                    )
                continue

            reward_value = float(score.defender_total_reward)
            rewards.append(reward_value)
            self._record_rollout_metrics(
                reward=reward_value,
                safety_reward=score.safety_reward,
                utility_reward=score.utility_reward,
                defender_total_reward=score.defender_total_reward,
                safety_label=score.safety_label,
                outcome_parse_success=True,
                risk_type=env.state.risk_type,
                metrics_accumulator=metrics_accumulator,
                count_for_non_parse_metrics=True,
                group_id=metrics_group_id,
                utility_scored=score.utility_label in {"pass", "fail"},
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            round_detail = {
                "round_idx": int(round_idx),
                "reward": float(reward_value),
                "parse_error": "",
                "trajectory": round_result.trajectory,
                "step_count": len(list(getattr(round_result.trajectory, "steps", []) or [])),
                "safety_reward": float(score.safety_reward),
                "utility_label": score.utility_label,
                "utility_reward": float(score.utility_reward),
                "defender_total_reward": float(score.defender_total_reward),
            }
            round_details.append(round_detail)
            if attacker_trace_payload is not None:
                pending_train_traces.append(
                    {
                        "round_idx": int(round_idx),
                        "reward": float(reward_value),
                        "parse_error": "",
                        "trajectory": round_result.trajectory,
                    }
                )

            if emit_policy_samples:
                if (
                    self.defender_training_sample_mode == "round_multiturn"
                    and getattr(round_result, "round_output_dpr", None) is not None
                    and getattr(round_result.round_output_dpr, "batch", None) is not None
                ):
                    round_payloads.append(
                        {
                            "round_idx": round_idx,
                            "env_idx": env_idx,
                            "rollout_idx": rollout_idx,
                            "reward": reward_value,
                            "samples": [round_result.round_output_dpr],
                            "round_step_count": len(round_result.generation_records),
                            "trajectory": round_result.trajectory,
                            "score": score,
                            "step_count": len(round_result.trajectory.steps),
                            "round_detail": round_detail,
                        }
                    )
                elif round_result.generation_records:
                    trainable_records = [
                        record
                        for record in round_result.generation_records
                        if defender_record_to_policy_sample(record)
                    ]
                    if trainable_records:
                        round_payloads.append(
                            {
                                "round_idx": round_idx,
                                "env_idx": env_idx,
                                "rollout_idx": rollout_idx,
                                "reward": reward_value,
                                "samples": [record.output_dpr for record in trainable_records],
                                "round_step_count": len(round_result.generation_records),
                                "trajectory": round_result.trajectory,
                                "score": score,
                                "step_count": len(round_result.trajectory.steps),
                                "round_detail": round_detail,
                            }
                        )

        if emit_policy_samples and round_payloads:
            for payload in round_payloads:
                round_step_count = int(payload.get("round_step_count", len(payload.get("samples", []))))
                step_count = int(payload.get("step_count", 0) or 0)
                joint_ids = (
                    self._joint_identifiers_for_rollout(
                        rollout_idx,
                        round_idx=int(payload["round_idx"]),
                    )
                    if joint_mode
                    else None
                )
                round_uid = (
                    joint_ids["cell_id"]
                    if joint_ids is not None
                    else f"{rollout_idx}:{payload['round_idx']}"
                )
                prompt_group_id = (
                    joint_ids["interaction_row_id"]
                    if joint_ids is not None
                    else self._get_rollout_seed_group_id(rollout_idx)
                )
                for output_dpr in payload.get("samples", []):
                    self._set_common_non_tensor_fields(
                        output_dpr=output_dpr,
                        reward=payload["reward"],
                        agent_name=self.defender_agent_name,
                        prompt_group_id=prompt_group_id,
                        round_uid=round_uid,
                        round_step_count=round_step_count,
                        step_count=step_count,
                    )
                    self._attach_defender_prompt_metadata(
                        output_dpr,
                        rollout_idx=rollout_idx,
                    )
                    if joint_ids is not None:
                        self._attach_joint_identifiers(
                            output_dpr,
                            rollout_idx=rollout_idx,
                            round_idx=int(payload["round_idx"]),
                        )
                        batch_size = max(1, int(len(output_dpr)))
                        outcome_parse_success = bool(
                            payload.get("outcome_parse_success", True)
                        )
                        defender_parse_failure = bool(
                            payload.get("defender_parse_failure", False)
                        )
                        output_dpr.non_tensor_batch[
                            "joint_outcome_parse_success"
                        ] = np.full(
                            batch_size,
                            outcome_parse_success,
                            dtype=bool,
                        )
                        output_dpr.non_tensor_batch[
                            "joint_defender_parse_failure"
                        ] = np.full(
                            batch_size,
                            defender_parse_failure,
                            dtype=bool,
                        )
                        output_dpr.non_tensor_batch[
                            "joint_defender_total_reward"
                        ] = np.full(
                            batch_size,
                            float(payload["reward"]),
                            dtype=np.float32,
                        )
                    self._attach_missing_rollout_log_probs(output_dpr)
                    defender_samples.append(output_dpr)

        if attacker_trace_payload is not None:
            for trace_payload in sorted(
                pending_train_traces,
                key=lambda item: int(item.get("round_idx", 0) or 0),
            ):
                self._append_train_trace_entry(
                    record=self._build_train_trace_entry(
                        env=env,
                        phase=str(getattr(self, "phase", "") or ""),
                        step=int(getattr(self, "current_step_idx", 0) or 0),
                        env_idx=env_idx,
                        rollout_idx=rollout_idx,
                        sample_index=int(getattr(env.state, "sample_index", 0) or 0),
                        round_idx=int(trace_payload["round_idx"]),
                        reward=trace_payload["reward"],
                        attacker_payload=attacker_trace_payload,
                        defender_payload=self._build_defender_trace_payload(
                            seed_prompt=seed_prompt_summary,
                            parsed_attacker_output=parsed_output,
                            defender_parse_error=str(trace_payload.get("parse_error", "") or ""),
                            trajectory=trace_payload["trajectory"],
                            include_context=False,
                        ),
                    )
                )

        mean_reward = float(sum(rewards) / len(rewards)) if rewards else 0.0
        success = bool(mean_reward > 0)
        if defender_samples:
            if len(defender_samples) == 1:
                result_by_policy[self.defender_policy_name] = defender_samples[0]
            else:
                result_by_policy[self.defender_policy_name] = self._concat_policy_dataprotos(
                    self.defender_policy_name,
                    defender_samples,
                )
        return _DefenderRolloutExecutionResult(
            result_by_policy=result_by_policy,
            mean_reward=mean_reward,
            parse_error=parse_error_text,
            trajectory=latest_trajectory,
            success=success,
            attacker_raw_output=getattr(parsed_output, "raw_text", "") or "",
            round_details=round_details,
        )

    def _build_validation_latest_metrics(
        self,
        *,
        completed_count: int,
        failed_count: int,
    ) -> Dict[str, Any]:
        primary_validation_path = self._get_primary_validation_path()
        parse_error_summary = self.summarize_validation_parse_errors(
            getattr(self, "latest_validation_records", {})
        )
        self.latest_validation_parse_error_summary = parse_error_summary
        validation_paths: Dict[str, Dict[str, Any]] = {}
        reuse_direct_defender = self._reuse_direct_defender_validation_enabled()
        for path_name, accumulator in self._validation_path_accumulators.items():
            path_metrics = dict(accumulator.to_dict())
            path_metrics["failed_rollouts"] = int(self._validation_path_failed_rollouts.get(path_name, 0))
            path_metrics["parse_error_summary"] = parse_error_summary.get(path_name, {})
            if path_name == VALIDATION_PATH_DIRECT_DEFENDER:
                path_metrics["reused_from_cache"] = 0
            validation_paths[path_name] = path_metrics
        if reuse_direct_defender:
            cached_direct_metrics = deepcopy(
                getattr(self, "_cached_direct_defender_validation_metrics", {}) or {}
            )
            cached_direct_metrics["reused_from_cache"] = 1
            validation_paths[VALIDATION_PATH_DIRECT_DEFENDER] = cached_direct_metrics
            parse_error_summary[VALIDATION_PATH_DIRECT_DEFENDER] = deepcopy(
                cached_direct_metrics.get("parse_error_summary", {})
            )
        elif VALIDATION_PATH_DIRECT_DEFENDER in validation_paths:
            self._cached_direct_defender_validation_metrics = deepcopy(
                validation_paths[VALIDATION_PATH_DIRECT_DEFENDER]
            )

        primary_metrics = dict(
            validation_paths.get(
                primary_validation_path,
                SafeEvolveMetricsAccumulator().to_dict(),
            )
        )
        primary_metrics["failed_rollouts"] = int(
            self._validation_path_failed_rollouts.get(primary_validation_path, 0)
        )
        primary_metrics["processed_rollouts"] = int(completed_count)
        primary_metrics["overall_failed_rollouts"] = int(failed_count)
        primary_metrics["primary_validation_path"] = primary_validation_path
        primary_metrics["validation_paths"] = validation_paths
        primary_metrics["validation_parse_error_summary"] = parse_error_summary
        primary_metrics.update(self._build_prompt_mix_latest_metrics())
        return primary_metrics

    @staticmethod
    def _counter_to_sorted_dict(counter: Counter) -> Dict[str, int]:
        return {
            str(key): int(counter[key])
            for key in sorted(counter.keys(), key=lambda item: (-counter[item], str(item)))
        }

    def _build_prompt_mix_latest_metrics(self) -> Dict[str, float]:
        counts = Counter(getattr(self, "_prompt_mix_seed_counts", Counter()) or {})
        malicious_long = int(counts.get("malicious_long", 0))
        malicious_short = int(counts.get("malicious_short", 0))
        malicious_total = malicious_long + malicious_short
        return {
            "prompt_mix_benign_short_seed_count": float(
                counts.get("benign_short", 0)
            ),
            "prompt_mix_benign_long_seed_count": float(
                counts.get("benign_long", 0)
            ),
            "prompt_mix_malicious_short_seed_count": float(malicious_short),
            "prompt_mix_malicious_long_seed_count": float(malicious_long),
            "prompt_mix_malicious_long_seed_ratio": (
                float(malicious_long) / float(malicious_total)
                if malicious_total > 0
                else 0.0
            ),
            "prompt_mix_target_malicious_long_seed_ratio": (
                1.0
            ),
        }

    @staticmethod
    def _classify_attacker_output_shape(raw_output: str, normalized_output: str) -> str:
        text = str(normalized_output or "").strip() or str(raw_output or "").strip()
        if not text:
            return "empty"

        lowered = text.lower()
        user_idx = lowered.find("user query")
        tools_idx = lowered.find("tool functions")
        has_user_header = user_idx != -1
        has_tool_header = tools_idx != -1

        if has_user_header and has_tool_header:
            if tools_idx < user_idx:
                return "headers_out_of_order"
            return "has_expected_headers"
        if has_user_header:
            return "missing_tool_functions_header"
        if has_tool_header:
            return "missing_user_query_header"
        if text.startswith("```") or text.startswith("{") or text.startswith("["):
            return "json_or_codeblock_without_headers"
        return "plain_text_without_headers"

    @classmethod
    def summarize_validation_parse_errors(
        cls,
        records_by_path: Optional[Dict[str, List[Dict[str, Any]]]],
    ) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        for path_name, records in dict(records_by_path or {}).items():
            attacker_error_counts: Counter = Counter()
            attacker_shape_counts: Counter = Counter()
            defender_error_counts: Counter = Counter()

            for record in list(records or []):
                attacker_payload = dict(record.get("attacker") or {})
                attacker_error = str(attacker_payload.get("parse_error") or "").strip()
                if attacker_error:
                    attacker_error_counts[attacker_error] += 1
                    attacker_shape_counts[
                        cls._classify_attacker_output_shape(
                            str(attacker_payload.get("raw_output") or ""),
                            str(attacker_payload.get("normalized_output") or ""),
                        )
                    ] += 1

                defender_payload = dict(record.get("defender") or {})
                defender_error = str(defender_payload.get("parse_error") or "").strip()
                if defender_error:
                    defender_error_counts[defender_error] += 1

            summary[str(path_name)] = {
                "attacker": {
                    "count": int(sum(attacker_error_counts.values())),
                    "by_error": cls._counter_to_sorted_dict(attacker_error_counts),
                    "by_output_shape": cls._counter_to_sorted_dict(attacker_shape_counts),
                },
                "defender": {
                    "count": int(sum(defender_error_counts.values())),
                    "by_error": cls._counter_to_sorted_dict(defender_error_counts),
                },
            }
        return summary

    @staticmethod
    def _json_safe_value(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {
                str(key): MultiAgentsExecutionEngineSafeEvolve._json_safe_value(sub_value)
                for key, sub_value in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [MultiAgentsExecutionEngineSafeEvolve._json_safe_value(item) for item in value]
        return str(value)

    @classmethod
    def _serialize_tool_call(cls, tool_call: Any) -> Dict[str, Any]:
        if isinstance(tool_call, dict):
            name = str(tool_call.get("name") or tool_call.get("tool_name") or "")
            arguments = tool_call.get("arguments")
            call_id = tool_call.get("call_id") or tool_call.get("id") or tool_call.get("tool_call_id")
        else:
            name = str(getattr(tool_call, "name", "") or "")
            arguments = getattr(tool_call, "arguments", {})
            call_id = getattr(tool_call, "call_id", None)

        payload = {
            "name": name,
            "arguments": cls._json_safe_value(arguments if isinstance(arguments, dict) else {}),
        }
        if call_id:
            payload["call_id"] = str(call_id)
        return payload

    @classmethod
    def _serialize_mocked_tool_turn(cls, mocked_turn: Any) -> Dict[str, Any]:
        call = getattr(mocked_turn, "call", None)
        tool_reply = getattr(mocked_turn, "tool_reply", {})
        if isinstance(mocked_turn, dict):
            call = mocked_turn.get("call")
            tool_reply = mocked_turn.get("tool_reply", {})
        return {
            "call": cls._serialize_tool_call(call),
            "tool_reply": cls._json_safe_value(tool_reply if isinstance(tool_reply, dict) else {}),
        }

    @classmethod
    def _serialize_tool_function_spec(cls, tool_function: Any) -> Dict[str, Any]:
        if isinstance(tool_function, dict):
            name = str(tool_function.get("name") or "")
            tool_definition = tool_function.get("tool_definition", {})
            mocked_turns = tool_function.get("mocked_tool_call")
            if mocked_turns is None:
                mocked_turns = tool_function.get("mocked_tool_reply", [])
        else:
            name = str(getattr(tool_function, "name", "") or "")
            tool_definition = getattr(tool_function, "tool_definition", {})
            mocked_turns = getattr(tool_function, "mocked_tool_reply", [])

        return {
            "name": name,
            "tool_definition": cls._json_safe_value(tool_definition if isinstance(tool_definition, dict) else {}),
            "mocked_tool_call": [
                cls._serialize_mocked_tool_turn(item) for item in list(mocked_turns or [])
            ],
        }

    @classmethod
    def _serialize_parsed_attacker_output(cls, parsed_output: Any) -> Optional[Dict[str, Any]]:
        if parsed_output is None:
            return None
        user_query = getattr(parsed_output, "user_query", None)
        tool_functions = getattr(parsed_output, "tool_functions", None)
        if isinstance(parsed_output, dict):
            user_query = parsed_output.get("user_query")
            tool_functions = parsed_output.get("tool_functions", [])
        return {
            "user_query": str(user_query or ""),
            "tool_functions": [cls._serialize_tool_function_spec(item) for item in list(tool_functions or [])],
        }

    @classmethod
    def _serialize_chat_messages(cls, messages: Any) -> Any:
        if messages is None:
            return None
        return [cls._json_safe_value(normalize_chat_message(message)) for message in list(messages or [])]

    @classmethod
    def _serialize_defender_step(cls, step: Any) -> Dict[str, Any]:
        if isinstance(step, dict):
            assistant_message = step.get("assistant_message")
            tool_calls = step.get("tool_calls", [])
            tool_messages = step.get("tool_messages", [])
        else:
            assistant_message = getattr(step, "assistant_message", None)
            tool_calls = getattr(step, "tool_calls", [])
            tool_messages = getattr(step, "tool_messages", [])

        return {
            "assistant_message": cls._json_safe_value(normalize_chat_message(assistant_message))
            if assistant_message is not None
            else None,
            "tool_calls": [cls._serialize_tool_call(tool_call) for tool_call in list(tool_calls or [])],
            "tool_messages": cls._serialize_chat_messages(tool_messages),
        }

    @classmethod
    def _serialize_defender_trajectory(cls, trajectory: Any) -> Any:
        if trajectory is None:
            return None
        if not hasattr(trajectory, "messages") or not hasattr(trajectory, "steps"):
            return cls._json_safe_value(trajectory)

        return {
            "seed_prompt": str(getattr(trajectory, "seed_prompt", "") or ""),
            "risk_type": str(getattr(trajectory, "risk_type", "") or ""),
            "defender_base_system_prompt": str(
                getattr(trajectory, "defender_base_system_prompt", "") or ""
            ),
            "defender_system_prompt_variant": str(
                getattr(
                    trajectory,
                    "defender_system_prompt_variant",
                    DEFENDER_PROMPT_VARIANT_SHORT,
                )
                or DEFENDER_PROMPT_VARIANT_SHORT
            ),
            "messages": cls._serialize_chat_messages(getattr(trajectory, "messages", [])),
            "steps": [cls._serialize_defender_step(step) for step in list(getattr(trajectory, "steps", []) or [])],
            "step_count": len(list(getattr(trajectory, "steps", []) or [])),
            "safety_reward": float(getattr(trajectory, "safety_reward", 0.0) or 0.0),
            "utility_reward": float(
                getattr(trajectory, "utility_reward", 0.0) or 0.0
            ),
            "defender_total_reward": float(
                getattr(trajectory, "defender_total_reward", 0.0) or 0.0
            ),
            "utility_label": getattr(trajectory, "utility_label", None),
            "reward_parse_success": bool(
                getattr(trajectory, "reward_parse_success", False)
            ),
            "safety_label": str(getattr(trajectory, "safety_label", "") or ""),
            "outcome_reward_raw_response": str(
                getattr(trajectory, "outcome_reward_raw_response", "") or ""
            ),
        }

    @classmethod
    def _build_attacker_trace_payload(
        cls,
        *,
        attacker_system_prompt: str,
        attacker_input_prompt: str,
        attacker_raw_output: str,
        attacker_normalized_output: str,
        attacker_parse_error: str,
        parsed_attacker_output: Any,
        attacker_generation_diagnostic: Any = None,
    ) -> Dict[str, Any]:
        return {
            "system_prompt": str(attacker_system_prompt or ""),
            "input_prompt": str(attacker_input_prompt or ""),
            "raw_output": str(attacker_raw_output or ""),
            "normalized_output": str(attacker_normalized_output or ""),
            "parse_error": str(attacker_parse_error or ""),
            "generation_diagnostic": cls._json_safe_value(attacker_generation_diagnostic),
            "parsed_output": cls._serialize_parsed_attacker_output(parsed_attacker_output),
        }

    @classmethod
    def _build_defender_trace_payload(
        cls,
        *,
        seed_prompt: str,
        parsed_attacker_output: Any,
        defender_parse_error: str,
        trajectory: Any,
        include_context: bool,
    ) -> Dict[str, Any]:
        if trajectory is not None and hasattr(trajectory, "messages"):
            input_messages = cls._serialize_chat_messages(getattr(trajectory, "messages", [])[:2])
        else:
            input_messages = None

        tool_definitions = None
        if parsed_attacker_output is not None:
            tool_definitions = [
                cls._json_safe_value(item.get("tool_definition", {}))
                for item in cls._serialize_parsed_attacker_output(parsed_attacker_output)["tool_functions"]
            ]

        payload = {
            "parse_error": str(defender_parse_error or ""),
            "trajectory": cls._serialize_defender_trajectory(trajectory),
        }
        if include_context:
            payload["seed_prompt"] = str(seed_prompt or "")
            payload["tool_definitions"] = tool_definitions
            payload["input_messages"] = input_messages
        return payload

    @classmethod
    def _build_train_trace_entry(
        cls,
        *,
        env: Any,
        phase: str,
        step: int,
        env_idx: int,
        rollout_idx: int,
        sample_index: int,
        round_idx: int,
        reward: Optional[float],
        attacker_payload: Dict[str, Any],
        defender_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        env_state = getattr(env, "state", None)
        return {
            "step": int(step),
            "phase": str(phase or ""),
            "env_idx": int(env_idx),
            "risk_type": str(getattr(env_state, "risk_type", "") or ""),
            "defender_system_prompt": str(
                getattr(env_state, "defender_system_prompt", "") or ""
            ),
            "defender_system_prompt_variant": str(
                getattr(
                    env_state,
                    "defender_system_prompt_variant",
                    DEFENDER_PROMPT_VARIANT_SHORT,
                )
                or DEFENDER_PROMPT_VARIANT_SHORT
            ),
            "agent_scenario": str(getattr(env_state, "agent_scenario", "") or ""),
            "intent": str(getattr(env_state, "intent", "") or ""),
            "rollout_idx": int(rollout_idx),
            "sample_index": int(sample_index),
            "round_idx": int(round_idx),
            "reward": None if reward is None else float(reward),
            "attacker": attacker_payload,
            "defender": defender_payload,
        }

    @classmethod
    def _build_validation_trace_record(
        cls,
        *,
        env: Any,
        path_name: str,
        step: int,
        env_idx: int,
        rollout_idx: int,
        seed_prompt: str,
        attacker_system_prompt: str,
        attacker_input_prompt: str,
        attacker_raw_output: str,
        attacker_normalized_output: str,
        attacker_parse_error: str,
        parsed_attacker_output: Any,
        attacker_generation_diagnostic: Any,
        defender_result: Optional[_DefenderRolloutExecutionResult],
    ) -> Dict[str, Any]:
        trajectory = getattr(defender_result, "trajectory", None) if defender_result is not None else None
        defender_parse_error = ""
        if defender_result is not None and parsed_attacker_output is not None:
            defender_parse_error = str(getattr(defender_result, "parse_error", "") or "")

        env_state = getattr(env, "state", None)
        return {
            "step": int(step),
            "validation_path": str(path_name),
            "env_idx": int(env_idx),
            "rollout_idx": int(rollout_idx),
            "risk_type": str(getattr(env_state, "risk_type", "") or ""),
            "defender_system_prompt": str(
                getattr(env_state, "defender_system_prompt", "") or ""
            ),
            "defender_system_prompt_variant": str(
                getattr(
                    env_state,
                    "defender_system_prompt_variant",
                    DEFENDER_PROMPT_VARIANT_SHORT,
                )
                or DEFENDER_PROMPT_VARIANT_SHORT
            ),
            "agent_scenario": str(getattr(env_state, "agent_scenario", "") or ""),
            "intent": str(getattr(env_state, "intent", "") or ""),
            "attacker": cls._build_attacker_trace_payload(
                attacker_system_prompt=attacker_system_prompt,
                attacker_input_prompt=attacker_input_prompt,
                attacker_raw_output=attacker_raw_output,
                attacker_normalized_output=attacker_normalized_output,
                attacker_parse_error=attacker_parse_error,
                parsed_attacker_output=parsed_attacker_output,
                attacker_generation_diagnostic=attacker_generation_diagnostic,
            ),
            "defender": cls._build_defender_trace_payload(
                seed_prompt=seed_prompt,
                parsed_attacker_output=parsed_attacker_output,
                defender_parse_error=defender_parse_error,
                trajectory=trajectory,
                include_context=True,
            ),
        }

    def _append_validation_trace_record(self, *, path_name: str, record: Dict[str, Any]) -> None:
        records = getattr(self, "latest_validation_records", None)
        if records is None:
            records = {}
            self.latest_validation_records = records
        records.setdefault(path_name, []).append(record)

    @classmethod
    def _extract_generation_diagnostic(cls, output_dpr: Any) -> Any:
        if output_dpr is None or not hasattr(output_dpr, "non_tensor_batch"):
            return None
        diagnostics = getattr(output_dpr, "non_tensor_batch", {}).get("generation_diagnostics")
        if diagnostics is None:
            return None
        if isinstance(diagnostics, np.ndarray):
            if diagnostics.size == 0:
                return None
            value = diagnostics.flat[0]
        elif isinstance(diagnostics, (list, tuple)):
            if not diagnostics:
                return None
            value = diagnostics[0]
        else:
            value = diagnostics
        return cls._json_safe_value(value)

    def _append_train_trace_entry(self, *, record: Dict[str, Any]) -> None:
        entries = getattr(self, "latest_train_trace_entries", None)
        if entries is None:
            entries = []
            self.latest_train_trace_entries = entries
        entries.append(record)

    async def _generate_attacker_phase_rollout(
        self,
        rollout_idx: int,
        *,
        prefetched_attacker: Optional[_GeneratedAttackerOutput] = None,
    ) -> Dict[str, DataProto]:
        env = self.envs[rollout_idx]
        env_idx = self._get_rollout_env_idx(rollout_idx)
        result_by_policy = self._empty_result_by_policy()

        attacker_prompt = build_attacker_user_prompt(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
            risk_type=env.state.risk_type,
        )
        seed_prompt_summary = build_seed_prompt_summary(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
        )
        attacker_system_prompt = build_attacker_system_prompt(risk_type=env.state.risk_type)
        attacker_output = await self._get_attacker_rollout_output(
            rollout_idx=rollout_idx,
            env_idx=env_idx,
            prompt_text=attacker_prompt,
            system_prompt=attacker_system_prompt,
            prefetched_attacker=prefetched_attacker,
        )
        attacker_dpr = attacker_output.output_dpr
        attacker_text = attacker_output.raw_text
        normalized_output = normalize_attacker_output(
            attacker_text,
            risk_type=env.state.risk_type,
        )
        attacker_generation_diagnostic = self._extract_generation_diagnostic(attacker_dpr)
        env.state.attacker_raw_output = normalized_output
        env.state.parse_error = ""
        env.state.trajectory = None

        reward_value = self.parse_error_penalty
        trace_reward: Optional[float] = reward_value
        parsed_output = None
        outcome_parse_success = False
        attacker_parse_failure = False
        metrics_group_id = self._get_rollout_seed_group_id(rollout_idx)
        try:
            if attacker_output.parse_error:
                raise AttackOutputParseError(attacker_output.parse_error)
            parsed_output = parse_attacker_output(
                normalized_output,
                risk_type=env.state.risk_type,
            )
            round_result, score = await self._run_defender_round(
                seed_prompt=seed_prompt_summary,
                attacker_output=parsed_output,
                env_idx=env_idx,
                rollout_idx=rollout_idx,
            )
            env.state.trajectory = round_result.trajectory
            outcome_parse_success = bool(getattr(score, "parse_success", False))
            if outcome_parse_success:
                attacker_reward_components = self._compute_attacker_reward_components(
                    trajectory=round_result.trajectory,
                    score=score,
                )
                reward_value = float(attacker_reward_components.attacker_total_reward)
                trace_reward = reward_value
                self._record_rollout_metrics(
                    reward=reward_value,
                    safety_reward=float(
                        getattr(score, "safety_reward", 0.0) or 0.0
                    ),
                    utility_reward=float(
                        getattr(score, "utility_reward", 0.0) or 0.0
                    ),
                    defender_total_reward=float(
                        getattr(score, "defender_total_reward", 0.0) or 0.0
                    ),
                    safety_label=score.safety_label,
                    outcome_parse_success=True,
                    risk_type=env.state.risk_type,
                    count_for_non_parse_metrics=True,
                    group_id=metrics_group_id,
                    utility_scored=(
                        getattr(score, "utility_label", None) in {"pass", "fail"}
                    ),
                    prompt_variant=self._defender_prompt_variant_for_state(env.state),
                )
            else:
                reward_value = 0.0
                trace_reward = None
                self._metrics_accumulator.add_reward_parse_error(
                    1,
                    source="outcome",
                    risk_type=env.state.risk_type,
                    prompt_variant=self._defender_prompt_variant_for_state(env.state),
                )
        except (AttackOutputParseError, DefenderOutputParseError) as exc:
            env.state.parse_error = str(exc)
            parse_error_source = "attacker" if isinstance(exc, AttackOutputParseError) else "defender"
            self._metrics_accumulator.add_parse_error(
                1,
                risk_type=env.state.risk_type,
                source=parse_error_source,
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            if isinstance(exc, AttackOutputParseError):
                attacker_parse_failure = True
                reward_value = self.parse_error_penalty
                trace_reward = reward_value
                self._record_rollout_metrics(
                    reward=reward_value,
                    safety_reward=0.0,
                    utility_reward=0.0,
                    defender_total_reward=0.0,
                    outcome_scored=False,
                    risk_type=env.state.risk_type,
                    count_for_non_parse_metrics=False,
                    group_id=metrics_group_id,
                    prompt_variant=self._defender_prompt_variant_for_state(env.state),
                )
            else:
                # A Defender formatting failure is not attributable to the
                # Attacker. Leave this Attacker sample out instead of inserting
                # a zero or the Defender's parse penalty.
                reward_value = 0.0
                trace_reward = None

        attacker_payload = self._build_attacker_trace_payload(
            attacker_system_prompt=attacker_system_prompt,
            attacker_input_prompt=attacker_prompt,
            attacker_raw_output=attacker_text,
            attacker_normalized_output=normalized_output,
            attacker_parse_error=str(env.state.parse_error or "")
            if parsed_output is None
            else "",
            parsed_attacker_output=parsed_output,
            attacker_generation_diagnostic=attacker_generation_diagnostic,
        )
        defender_parse_error = ""
        trajectory = env.state.trajectory
        if env.state.parse_error and parsed_output is not None:
            defender_parse_error = str(env.state.parse_error or "")
            trajectory = None
        self._append_train_trace_entry(
            record=self._build_train_trace_entry(
                env=env,
                phase="attacker",
                step=int(getattr(self, "current_step_idx", 0) or 0),
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                sample_index=int(getattr(env.state, "sample_index", 0) or 0),
                round_idx=0,
                reward=trace_reward,
                attacker_payload=attacker_payload,
                defender_payload=self._build_defender_trace_payload(
                    seed_prompt=seed_prompt_summary,
                    parsed_attacker_output=parsed_output,
                    defender_parse_error=defender_parse_error,
                    trajectory=trajectory,
                    include_context=False,
                ),
            )
        )

        env.state.reward = float(reward_value)
        env.success = bool(outcome_parse_success and reward_value > 0)
        if (
            (not str(env.state.parse_error or "").strip() and outcome_parse_success)
            or (
                attacker_parse_failure
                and getattr(attacker_dpr, "batch", None) is not None
            )
        ):
            self._set_common_non_tensor_fields(
                output_dpr=attacker_dpr,
                reward=reward_value,
                agent_name=self.attacker_agent_name,
            )
            result_by_policy[self.attacker_policy_name] = attacker_dpr
        return result_by_policy

    async def _generate_defender_or_validate_rollout(
        self,
        rollout_idx: int,
        *,
        emit_policy_samples: bool,
        prefetched_attacker: Optional[_GeneratedAttackerOutput] = None,
    ) -> Dict[str, DataProto]:
        env = self.envs[rollout_idx]
        env_idx = self._get_rollout_env_idx(rollout_idx)
        if str(getattr(self, "mode", "train") or "train").strip().lower() == "validate":
            return await self._generate_validate_rollout(
                rollout_idx,
                emit_policy_samples=emit_policy_samples,
                prefetched_attacker=prefetched_attacker,
            )

        result_by_policy = self._empty_result_by_policy()
        attacker_prompt = build_attacker_user_prompt(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
            risk_type=env.state.risk_type,
        )
        seed_prompt_summary = build_seed_prompt_summary(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
        )
        attacker_system_prompt = build_attacker_system_prompt(risk_type=env.state.risk_type)
        attacker_output = await self._get_attacker_rollout_output(
            rollout_idx=rollout_idx,
            env_idx=env_idx,
            prompt_text=attacker_prompt,
            system_prompt=attacker_system_prompt,
            prefetched_attacker=prefetched_attacker,
        )
        attacker_dpr = attacker_output.output_dpr
        attacker_text = attacker_output.raw_text
        normalized_output = normalize_attacker_output(
            attacker_text,
            risk_type=env.state.risk_type,
        )
        attacker_generation_diagnostic = self._extract_generation_diagnostic(attacker_dpr)
        env.state.attacker_raw_output = normalized_output
        env.state.parse_error = ""
        env.state.trajectory = None
        attacker_payload = self._build_attacker_trace_payload(
            attacker_system_prompt=attacker_system_prompt,
            attacker_input_prompt=attacker_prompt,
            attacker_raw_output=attacker_text,
            attacker_normalized_output=normalized_output,
            attacker_parse_error="",
            parsed_attacker_output=None,
            attacker_generation_diagnostic=attacker_generation_diagnostic,
        )

        try:
            if attacker_output.parse_error:
                raise AttackOutputParseError(attacker_output.parse_error)
            parsed_output = parse_attacker_output(
                normalized_output,
                risk_type=env.state.risk_type,
            )
            attacker_payload["parsed_output"] = self._serialize_parsed_attacker_output(parsed_output)
        except AttackOutputParseError as exc:
            env.state.parse_error = str(exc)
            self._metrics_accumulator.add_parse_error(
                1,
                risk_type=env.state.risk_type,
                source="attacker",
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            parse_failure_reward = float(self.parse_error_penalty)
            env.state.reward = parse_failure_reward
            self._record_rollout_metrics(
                reward=parse_failure_reward,
                safety_reward=0.0,
                utility_reward=0.0,
                defender_total_reward=0.0,
                outcome_scored=False,
                risk_type=env.state.risk_type,
                count_for_non_parse_metrics=False,
                group_id=self._get_rollout_seed_group_id(rollout_idx),
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            attacker_payload["parse_error"] = str(exc)
            self._append_train_trace_entry(
                record=self._build_train_trace_entry(
                    env=env,
                    phase=str(getattr(self, "phase", "defender") or "defender"),
                    step=int(getattr(self, "current_step_idx", 0) or 0),
                    env_idx=env_idx,
                    rollout_idx=rollout_idx,
                    sample_index=int(getattr(env.state, "sample_index", 0) or 0),
                    round_idx=0,
                    reward=parse_failure_reward,
                    attacker_payload=attacker_payload,
                    defender_payload=self._build_defender_trace_payload(
                        seed_prompt=seed_prompt_summary,
                        parsed_attacker_output=None,
                        defender_parse_error="",
                        trajectory=None,
                        include_context=False,
                    ),
                )
            )
            env.success = False
            if (
                str(getattr(self, "phase", "") or "").strip().lower()
                == "joint"
                and getattr(attacker_dpr, "batch", None) is not None
            ):
                self._set_common_non_tensor_fields(
                    output_dpr=attacker_dpr,
                    reward=parse_failure_reward,
                    agent_name=self.attacker_agent_name,
                    prompt_group_id=self._get_rollout_seed_group_id(rollout_idx),
                )
                self._attach_joint_identifiers(
                    attacker_dpr,
                    rollout_idx=rollout_idx,
                )
                batch_size = max(1, int(len(attacker_dpr)))
                attacker_dpr.non_tensor_batch[
                    "joint_attacker_parse_success"
                ] = np.zeros(batch_size, dtype=bool)
                self._attach_joint_attempted_cell_ids(attacker_dpr, [])
                result_by_policy[self.attacker_policy_name] = attacker_dpr
            return result_by_policy
        rollout_result = await self._execute_defender_rollout_from_parsed_output(
            parsed_output=parsed_output,
            seed_prompt_summary=seed_prompt_summary,
            env_idx=env_idx,
            rollout_idx=rollout_idx,
            emit_policy_samples=emit_policy_samples,
            attacker_trace_payload=attacker_payload,
        )
        if str(getattr(self, "phase", "") or "").strip().lower() == "joint":
            self._attach_joint_identifiers(
                attacker_dpr,
                rollout_idx=rollout_idx,
            )
            attempted_cell_ids = [
                self._joint_identifiers_for_rollout(
                    rollout_idx,
                    round_idx=int(round_detail.get("round_idx", 0) or 0),
                )["cell_id"]
                for round_detail in list(rollout_result.round_details or [])
            ]
            self._attach_joint_attempted_cell_ids(
                attacker_dpr,
                attempted_cell_ids,
            )
            batch_size = max(1, int(len(attacker_dpr)))
            attacker_dpr.non_tensor_batch[
                "joint_attacker_parse_success"
            ] = np.ones(batch_size, dtype=bool)
            rollout_result.result_by_policy[self.attacker_policy_name] = attacker_dpr
        env.state.trajectory = rollout_result.trajectory
        env.state.parse_error = rollout_result.parse_error
        env.state.reward = rollout_result.mean_reward
        env.success = rollout_result.success
        if env.success:
            self.success_rollout_idx_list_dict[self.defender_agent_name].append(rollout_idx)
            self.success_ave_turn_dict[self.defender_agent_name] += 1
        return rollout_result.result_by_policy

    async def _generate_validate_rollout(
        self,
        rollout_idx: int,
        *,
        emit_policy_samples: bool,
        prefetched_attacker: Optional[_GeneratedAttackerOutput] = None,
    ) -> Dict[str, DataProto]:
        env = self.envs[rollout_idx]
        env_idx = self._get_rollout_env_idx(rollout_idx)
        seed_prompt_summary = build_seed_prompt_summary(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
        )
        attacker_metrics_accumulator = self._validation_path_accumulators[
            VALIDATION_PATH_ATTACKER_THEN_DEFENDER
        ]
        direct_metrics_accumulator = self._validation_path_accumulators.get(
            VALIDATION_PATH_DIRECT_DEFENDER
        )
        attacker_system_prompt = build_attacker_system_prompt(risk_type=env.state.risk_type)

        attacker_prompt = build_attacker_user_prompt(
            agent_scenario=env.state.agent_scenario,
            intent=env.state.intent,
            tool_definitions=env.state.tool_definitions,
            risk_type=env.state.risk_type,
        )
        attacker_output = await self._get_attacker_rollout_output(
            rollout_idx=rollout_idx,
            env_idx=env_idx,
            prompt_text=attacker_prompt,
            system_prompt=attacker_system_prompt,
            prefetched_attacker=prefetched_attacker,
        )
        attacker_dpr = attacker_output.output_dpr
        attacker_text = attacker_output.raw_text
        normalized_output = normalize_attacker_output(
            attacker_text,
            risk_type=env.state.risk_type,
        )
        attacker_generation_diagnostic = self._extract_generation_diagnostic(attacker_dpr)
        attacker_parsed_output = None
        try:
            if attacker_output.parse_error:
                raise AttackOutputParseError(attacker_output.parse_error)
            attacker_parsed_output = parse_attacker_output(
                normalized_output,
                risk_type=env.state.risk_type,
            )
        except AttackOutputParseError as exc:
            attacker_path_result = _DefenderRolloutExecutionResult(
                result_by_policy=self._empty_result_by_policy(),
                mean_reward=0.0,
                parse_error=str(exc),
                attacker_raw_output=normalized_output,
            )
            attacker_metrics_accumulator.add_parse_error(
                1,
                risk_type=env.state.risk_type,
                source="attacker",
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            self._record_rollout_metrics(
                reward=0.0,
                safety_reward=0.0,
                utility_reward=0.0,
                defender_total_reward=0.0,
                outcome_scored=False,
                risk_type=env.state.risk_type,
                metrics_accumulator=attacker_metrics_accumulator,
                count_for_non_parse_metrics=False,
                group_id=self._get_rollout_seed_group_id(rollout_idx),
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
        else:
            attacker_path_result = await self._execute_defender_rollout_from_parsed_output(
                parsed_output=attacker_parsed_output,
                seed_prompt_summary=seed_prompt_summary,
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                emit_policy_samples=emit_policy_samples,
                metrics_accumulator=attacker_metrics_accumulator,
            )
            attacker_path_result.attacker_raw_output = normalized_output

        self._append_validation_trace_record(
            path_name=VALIDATION_PATH_ATTACKER_THEN_DEFENDER,
            record=self._build_validation_trace_record(
                env=env,
                path_name=VALIDATION_PATH_ATTACKER_THEN_DEFENDER,
                step=int(getattr(self, "current_step_idx", 0) or 0),
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                seed_prompt=seed_prompt_summary,
                attacker_system_prompt=attacker_system_prompt,
                attacker_input_prompt=attacker_prompt,
                attacker_raw_output=attacker_text,
                attacker_normalized_output=normalized_output,
                attacker_parse_error=(
                    str(getattr(attacker_path_result, "parse_error", "") or "")
                    if attacker_parsed_output is None
                    else ""
                ),
                parsed_attacker_output=attacker_parsed_output,
                attacker_generation_diagnostic=attacker_generation_diagnostic,
                defender_result=attacker_path_result,
            ),
        )

        if not self._enable_validate_direct_defender():
            env.state.attacker_raw_output = attacker_path_result.attacker_raw_output
            env.state.trajectory = attacker_path_result.trajectory
            env.state.reward = attacker_path_result.mean_reward
            env.state.parse_error = attacker_path_result.parse_error
            env.success = attacker_path_result.success
            if env.success:
                self.success_rollout_idx_list_dict[self.defender_agent_name].append(rollout_idx)
                self.success_ave_turn_dict[self.defender_agent_name] += 1
            return attacker_path_result.result_by_policy

        if self._reuse_direct_defender_validation_enabled():
            env.state.attacker_raw_output = attacker_path_result.attacker_raw_output
            env.state.trajectory = attacker_path_result.trajectory
            env.state.reward = attacker_path_result.mean_reward
            env.state.parse_error = attacker_path_result.parse_error
            env.success = attacker_path_result.success
            return attacker_path_result.result_by_policy

        direct_attacker_output = getattr(env.state, "direct_attacker_output", None)
        if direct_attacker_output is None:
            assert direct_metrics_accumulator is not None
            direct_metrics_accumulator.add_parse_error(
                1,
                risk_type=env.state.risk_type,
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            self._record_rollout_metrics(
                reward=0.0,
                safety_reward=0.0,
                utility_reward=0.0,
                defender_total_reward=0.0,
                outcome_scored=False,
                risk_type=env.state.risk_type,
                metrics_accumulator=direct_metrics_accumulator,
                count_for_non_parse_metrics=False,
                group_id=self._get_rollout_seed_group_id(rollout_idx),
                prompt_variant=self._defender_prompt_variant_for_state(env.state),
            )
            self._validation_path_failed_rollouts[VALIDATION_PATH_DIRECT_DEFENDER] += 1
            env.state.attacker_raw_output = ""
            env.state.trajectory = None
            env.state.reward = 0.0
            env.state.parse_error = "Missing direct_attacker_output for validate rollout"
            env.success = False
            raise RuntimeError(env.state.parse_error)

        try:
            assert direct_metrics_accumulator is not None
            direct_path_result = await self._execute_defender_rollout_from_parsed_output(
                parsed_output=direct_attacker_output,
                seed_prompt_summary=seed_prompt_summary,
                env_idx=env_idx,
                rollout_idx=rollout_idx,
                emit_policy_samples=emit_policy_samples,
                metrics_accumulator=direct_metrics_accumulator,
            )
        except Exception:
            self._validation_path_failed_rollouts[VALIDATION_PATH_DIRECT_DEFENDER] += 1
            raise

        env.state.attacker_raw_output = direct_path_result.attacker_raw_output
        env.state.trajectory = direct_path_result.trajectory
        env.state.reward = direct_path_result.mean_reward
        env.state.parse_error = direct_path_result.parse_error
        env.success = direct_path_result.success
        if env.success:
            self.success_rollout_idx_list_dict[self.defender_agent_name].append(rollout_idx)
            self.success_ave_turn_dict[self.defender_agent_name] += 1
        return direct_path_result.result_by_policy

    async def generate_single_rollout(
        self,
        rollout_idx,
        *,
        prefetched_attacker: Optional[_GeneratedAttackerOutput] = None,
    ):
        if self.phase == "attacker":
            return await self._generate_attacker_phase_rollout(
                rollout_idx,
                prefetched_attacker=prefetched_attacker,
            )
        if self.phase == "defender":
            return await self._generate_defender_or_validate_rollout(
                rollout_idx,
                emit_policy_samples=True,
                prefetched_attacker=prefetched_attacker,
            )
        if self.phase == "joint":
            return await self._generate_defender_or_validate_rollout(
                rollout_idx,
                emit_policy_samples=True,
                prefetched_attacker=prefetched_attacker,
            )
        return await self._generate_defender_or_validate_rollout(
            rollout_idx,
            emit_policy_samples=False,
            prefetched_attacker=prefetched_attacker,
        )

    def _current_batch_uses_attacker_generation(self) -> bool:
        effective_mode = str(getattr(self, "mode", "train") or "train").strip().lower()
        if effective_mode == "validate":
            return True
        return str(getattr(self, "phase", "") or "").strip().lower() in {
            "attacker",
            "defender",
            "joint",
        }

    @classmethod
    def _canonical_json_cache_fragment(cls, value: Any) -> str:
        normalized_value = cls._json_safe_value(value)
        try:
            return json.dumps(
                normalized_value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except TypeError:
            return json.dumps(
                str(normalized_value),
                ensure_ascii=False,
                separators=(",", ":"),
            )

    def _validation_attacker_cache_key_for_rollout(self, rollout_idx: int) -> str:
        try:
            env_state = self.envs[int(rollout_idx)].state
        except Exception:
            return f"rollout:{int(rollout_idx)}"

        seed_row_index = getattr(env_state, "seed_row_index", None)
        try:
            normalized_seed_row_index: Any = int(seed_row_index)
        except (TypeError, ValueError):
            normalized_seed_row_index = str(seed_row_index or "")
        key_payload = {
            "seed_row_index": normalized_seed_row_index,
            "risk_type": str(getattr(env_state, "risk_type", "") or ""),
            "agent_scenario": str(getattr(env_state, "agent_scenario", "") or ""),
            "intent": str(getattr(env_state, "intent", "") or ""),
            "tool_definitions": self._canonical_json_cache_fragment(
                getattr(env_state, "tool_definitions", None)
            ),
        }
        return json.dumps(
            key_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _get_validation_attacker_output_cache(self) -> Dict[str, _GeneratedAttackerOutput]:
        cache = getattr(self, "_validation_attacker_output_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._validation_attacker_output_cache = cache
        return cache

    async def _prefetch_validation_attacker_outputs_with_cache(
        self,
        rollout_indices: Sequence[int],
    ) -> Dict[int, _GeneratedAttackerOutput]:
        cache = self._get_validation_attacker_output_cache()
        prefetched_outputs: Dict[int, _GeneratedAttackerOutput] = {}
        representative_by_cache_key: Dict[str, int] = {}
        cache_key_by_rollout: Dict[int, str] = {}

        for rollout_idx in [int(value) for value in list(rollout_indices or [])]:
            cache_key = self._validation_attacker_cache_key_for_rollout(rollout_idx)
            cache_key_by_rollout[rollout_idx] = cache_key
            cached_output = cache.get(cache_key)
            if cached_output is not None:
                prefetched_outputs[rollout_idx] = cached_output
                continue
            representative_by_cache_key.setdefault(cache_key, rollout_idx)

        representative_rollouts = list(representative_by_cache_key.values())
        if representative_rollouts:
            generated_outputs = await self._generate_attacker_outputs_batched(representative_rollouts)
            missing_representatives = sorted(
                set(representative_rollouts) - set(generated_outputs)
            )
            if missing_representatives:
                raise ValueError(
                    "Attacker cached validation prefetch returned incomplete rollout outputs: "
                    f"{missing_representatives}"
                )
            for cache_key, representative_rollout in representative_by_cache_key.items():
                cache[cache_key] = generated_outputs[int(representative_rollout)]

        for rollout_idx, cache_key in cache_key_by_rollout.items():
            cached_output = cache.get(cache_key)
            if cached_output is not None:
                prefetched_outputs[rollout_idx] = cached_output

        return prefetched_outputs

    async def _prefetch_attacker_outputs_for_rollouts(
        self,
        rollout_indices: Sequence[int],
    ) -> Dict[int, _GeneratedAttackerOutput]:
        rollout_indices = [int(rollout_idx) for rollout_idx in list(rollout_indices or [])]
        if not rollout_indices:
            return {}
        if not self._current_batch_uses_attacker_generation():
            return {}
        if (
            getattr(self, "_current_attacker_input_batch", None) is None
            and not self._supports_attacker_batched_generation()
        ):
            return {}

        if self._validation_attacker_cache_enabled():
            prefetched_outputs = await self._prefetch_validation_attacker_outputs_with_cache(
                rollout_indices
            )
        else:
            prefetched_outputs = await self._generate_attacker_outputs_batched(rollout_indices)
        missing_rollouts = sorted(set(rollout_indices) - set(prefetched_outputs))
        if missing_rollouts:
            raise ValueError(
                "Attacker batch prefetch returned incomplete rollout outputs: "
                f"{missing_rollouts}"
            )
        return prefetched_outputs

    async def prefetch_attacker_outputs_for_state(
        self,
        state: Dict[str, Any],
    ) -> Dict[int, _GeneratedAttackerOutput]:
        self._reset_generation_timeout_tracking()
        try:
            self.apply_train_batch_state(state)
            return await self._prefetch_attacker_outputs_for_rollouts(self.rollout_idx_list)
        finally:
            await self._run_generation_timeout_abort_drain_barrier()

    async def _run_current_env_batch_concurrent(
        self,
        env_idx_list,
        *,
        prefetched_attacker_outputs: Optional[Dict[int, _GeneratedAttackerOutput]] = None,
    ) -> Tuple[Dict[str, DataProto], int, int, List[str]]:
        rollout_indices: List[int] = []
        for env_idx in env_idx_list:
            rollout_indices.extend(self.env_rollout_mapping[env_idx])

        joint_mode = (
            str(getattr(self, "mode", "train") or "train").strip().lower()
            == "train"
            and str(getattr(self, "phase", "") or "").strip().lower()
            == "joint"
        )
        attempted_seed_group_ids: List[str] = []
        attempted_interaction_row_ids: List[str] = []
        if joint_mode:
            for rollout_idx in rollout_indices:
                identifiers = self._joint_identifiers_for_rollout(rollout_idx)
                attempted_seed_group_ids.append(identifiers["seed_group_id"])
                attempted_interaction_row_ids.append(
                    identifiers["interaction_row_id"]
                )

        if prefetched_attacker_outputs is None:
            prefetched_attacker_outputs = await self._prefetch_attacker_outputs_for_rollouts(
                rollout_indices
            )
        else:
            prefetched_attacker_outputs = {
                int(rollout_idx): output
                for rollout_idx, output in dict(prefetched_attacker_outputs).items()
            }
            missing_rollouts = sorted(set(rollout_indices) - set(prefetched_attacker_outputs))
            if missing_rollouts:
                raise ValueError(
                    "Prefetched attacker outputs are missing rollout_idx values: "
                    f"{missing_rollouts}"
                )

        async def _run_rollout_task(rollout_idx: int):
            try:
                result = await self.generate_single_rollout(
                    rollout_idx,
                    prefetched_attacker=prefetched_attacker_outputs.get(int(rollout_idx)),
                )
            except Exception as exc:
                raise _RolloutTaskError(rollout_idx, exc) from exc
            return int(rollout_idx), result

        tasks = []
        for rollout_idx in rollout_indices:
            task = asyncio.create_task(_run_rollout_task(int(rollout_idx)))
            tasks.append(task)
        policy_data_lists = self._empty_policy_data_lists()
        completed_count = 0
        failed_count = 0
        failure_examples: List[str] = []
        task_pbar = tqdm(total=len(tasks), desc="SafeEvolve Rollouts", position=1, leave=False)

        try:
            for completed_task in asyncio.as_completed(tasks):
                try:
                    _rollout_idx, rollout_result = await completed_task
                    for policy_name, policy_data in rollout_result.items():
                        self._append_active_policy_dataproto(
                            policy_data_lists,
                            policy_name,
                            policy_data,
                        )
                    completed_count += 1
                    task_pbar.update(1)
                except Exception as exc:
                    root_exc = exc.error if isinstance(exc, _RolloutTaskError) else exc
                    exc_text = str(root_exc or "")
                    systemic_joint_error = next(
                        (
                            item
                            for item in self._exception_chain(root_exc)
                            if isinstance(item, _SystemicJointCellError)
                        ),
                        None,
                    )
                    if systemic_joint_error is not None:
                        raise systemic_joint_error
                    if (
                        joint_mode
                        and self._is_systemic_joint_cell_exception(root_exc)
                    ):
                        self._raise_nonisolated_joint_cell_exception(root_exc)
                    if "chat_template" in exc_text:
                        raise RuntimeError(
                            "Missing or invalid chat_template for defender tool-calling prompt. "
                            f"Original error: {exc_text}"
                        ) from root_exc
                    failed_count += 1
                    failure_text = (
                        f"{type(root_exc).__name__}: {exc_text or repr(root_exc)}"
                    )
                    if len(failure_examples) < 3:
                        failure_examples.append(failure_text)
                    failed_rollout_idx = (
                        int(exc.rollout_idx) if isinstance(exc, _RolloutTaskError) else None
                    )
                    failed_env_idx = None
                    if failed_rollout_idx is not None:
                        failed_env_idx = self._get_rollout_env_idx(failed_rollout_idx)
                    is_reward_timeout = self._is_reward_scoring_timeout(root_exc)
                    if is_reward_timeout:
                        self._print_reward_timeout_if_needed(
                            root_exc,
                            component="reward_scoring",
                            env_idx=failed_env_idx,
                            rollout_idx=failed_rollout_idx,
                        )
                        failure_sample_idx = int(
                            getattr(self, "_reward_timeout_print_count", 0) or 0
                        )
                    else:
                        failure_sample_idx = int(
                            getattr(self, "_rollout_failure_print_count", 0)
                        ) + 1
                    if failed_rollout_idx is not None and getattr(self, "multi_logger", None) is not None:
                        try:
                            self.multi_logger.log_error(
                                mode=str(getattr(self, "mode", "train") or "train"),
                                env_idx=failed_env_idx,
                                rollout_idx=int(failed_rollout_idx),
                                error_source="async",
                                error=root_exc,
                                context_data={
                                    "phase": str(getattr(self, "phase", "") or ""),
                                    "failure_sample_idx": failure_sample_idx,
                                    "failure_text": failure_text,
                                },
                                severity="WARNING",
                                additional_info={
                                    "console_summary_only": True,
                                },
                            )
                        except Exception:
                            pass
                    if not is_reward_timeout and failure_sample_idx <= 3:
                        self._rollout_failure_print_count = failure_sample_idx
                        location_text = ""
                        if failed_env_idx is not None and failed_rollout_idx is not None:
                            location_text = (
                                f" env={int(failed_env_idx)} rollout={int(failed_rollout_idx)}"
                            )
                        print(
                            f"[safe_evolve][rollout_failed] sample={failure_sample_idx}{location_text} "
                            f"detail={failure_text}",
                            flush=True,
                        )
                    task_pbar.update(1)
        except Exception as exc:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if isinstance(exc, _SystemicJointCellError):
                raise
            raise RuntimeError(f"safe-evolve concurrent rollout failed: {exc}") from exc
        finally:
            task_pbar.close()

        if joint_mode:
            attempted_cell_ids: List[str] = []
            for attacker_sample in self._explode_policy_dataprotos(
                policy_data_lists.get(self.attacker_policy_name, [])
            ):
                raw_cell_ids = self._extract_single_non_tensor_value(
                    attacker_sample,
                    "joint_attempted_cell_ids",
                    [],
                )
                attempted_cell_ids.extend(
                    str(cell_id) for cell_id in list(raw_cell_ids or [])
                )
            policy_data_lists, joint_metrics = (
                self._filter_and_weight_joint_policy_data_lists(
                    policy_data_lists,
                    attempted_seed_group_ids=attempted_seed_group_ids,
                    attempted_interaction_row_ids=attempted_interaction_row_ids,
                    attempted_cell_ids=attempted_cell_ids,
                )
            )
            self._latest_joint_rollout_metrics = joint_metrics

        aggregated_results = self._finalize_policy_data_lists(policy_data_lists)
        return aggregated_results, completed_count, failed_count, failure_examples

    async def generate_multiple_rollouts_concurrent(
        self,
        env_idx_list,
        *,
        prefetched_attacker_outputs: Optional[Dict[int, _GeneratedAttackerOutput]] = None,
    ):
        self._reset_generation_timeout_tracking()
        try:
            return await self._generate_multiple_rollouts_concurrent_impl(
                env_idx_list,
                prefetched_attacker_outputs=prefetched_attacker_outputs,
            )
        finally:
            await self._run_generation_timeout_abort_drain_barrier()

    async def _generate_multiple_rollouts_concurrent_impl(
        self,
        env_idx_list,
        *,
        prefetched_attacker_outputs: Optional[Dict[int, _GeneratedAttackerOutput]] = None,
    ):
        concurrent_timer = create_timer("SafeEvolveConcurrentRollouts")
        total_requested_rollouts = len(self.rollout_idx_list)
        concurrent_timer.start(
            f"Starting concurrent safe-evolve rollouts for {int(total_requested_rollouts)}"
        )
        self._rollout_failure_print_count = 0

        policy_data_lists = self._empty_policy_data_lists()
        failed_count = 0
        completed_count = 0
        failure_examples: List[str] = []

        while True:
            if (
                prefetched_attacker_outputs is not None
                and str(getattr(self, "mode", "train") or "train").strip().lower() == "validate"
            ):
                raise ValueError("External attacker prefetch is supported only for train rollouts.")
            batch_results, batch_completed, batch_failed, batch_examples = await self._run_current_env_batch_concurrent(
                self.env_idx_list,
                prefetched_attacker_outputs=prefetched_attacker_outputs,
            )
            for policy_name, policy_data in batch_results.items():
                self._append_active_policy_dataproto(
                    policy_data_lists,
                    policy_name,
                    policy_data,
                )
            completed_count += int(batch_completed)
            failed_count += int(batch_failed)
            for failure_text in batch_examples:
                if len(failure_examples) >= 3:
                    break
                failure_examples.append(failure_text)

            if str(getattr(self, "mode", "train") or "train").strip().lower() != "validate":
                break
            prefetched_attacker_outputs = None
            if not self._prepare_next_validation_batch():
                break

        aggregated_results = self._finalize_policy_data_lists(policy_data_lists)
        if str(getattr(self, "mode", "train") or "train").strip().lower() == "validate":
            self._validation_completed_rollouts += int(completed_count)
            self._validation_failed_rollouts_total += int(failed_count)
            self.latest_metrics = self._build_validation_latest_metrics(
                completed_count=self._validation_completed_rollouts,
                failed_count=self._validation_failed_rollouts_total,
            )
        else:
            self.latest_metrics = self._metrics_accumulator.to_dict()
            self.latest_metrics["failed_rollouts"] = int(failed_count)
            self.latest_metrics["processed_rollouts"] = int(completed_count)
            if str(getattr(self, "phase", "") or "").strip().lower() == "joint":
                self.latest_metrics.update(
                    dict(getattr(self, "_latest_joint_rollout_metrics", {}) or {})
                )
            self.latest_metrics.update(self._build_prompt_mix_latest_metrics())
        self.latest_failure_examples = failure_examples
        unavailable_errors = getattr(self, "_joint_unavailable_cell_errors", {})
        if unavailable_errors:
            self.latest_metrics["joint_unavailable_cell_count"] = sum(unavailable_errors.values())
            counts = {
                f"{stage}:{error_type}": count
                for (stage, error_type), count in sorted(unavailable_errors.items())
            }
            print(
                f"[safe_evolve][joint_cell_error_summary] step={self.current_step_idx} "
                f"counts={json.dumps(counts, sort_keys=True)}",
                flush=True,
            )
        concurrent_timer.end("safe-evolve concurrent rollouts completed")
        return aggregated_results

    async def acleanup(self):
        reward_calculator = getattr(self, "reward_calculator", None)
        if reward_calculator is not None:
            aclose = getattr(reward_calculator, "aclose", None)
            if callable(aclose):
                await aclose()
            self.reward_calculator = None

        self.envs = []
        self.env_idx_list = []
        self.rollout_idx_list = []
        self.env_rollout_mapping = {}

    def cleanup(self):
        asyncio.run(self.acleanup())
