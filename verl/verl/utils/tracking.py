# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
A unified tracking interface that supports logging data to different backend
"""

import dataclasses
import json
import logging
import numbers
import os
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

import orjson

logger = logging.getLogger(__name__)

MLFLOW_MAX_ATTEMPTS = 3
MLFLOW_SLEEP_SECONDS = 5
_SAFE_EVOLVE_WANDB_DEFAULTS = {
    "wandb_console": "off",
    "wandb_console_multipart": False,
    "wandb_save_code": False,
    "wandb_save_requirements": False,
    "wandb_disable_code": True,
    "wandb_disable_git": True,
    "wandb_disable_meta": True,
    "wandb_disable_stats": True,
    "wandb_disable_machine_info": True,
    "wandb_silent": True,
    "wandb_config_mode": "minimal",
    "wandb_log_scalar_only": True,
    "wandb_ignore_globs": (
        "logs/**",
        "data/train_cache/**",
        "data/val_cache/**",
        "checkpoints/**",
        "*.log",
        "**/*.log",
        "*.patch",
    ),
}


def _config_get(container: Any, key: str, default: Any = None) -> Any:
    if container is None:
        return default
    if isinstance(container, dict):
        return container.get(key, default)
    if hasattr(container, "get"):
        try:
            return container.get(key, default)
        except TypeError:
            pass
    return getattr(container, key, default)


def _config_section(config: Any, key: str) -> Any:
    section = _config_get(config, key, None)
    return {} if section is None else section


def _config_items(container: Any) -> dict[str, Any]:
    if container is None:
        return {}
    if isinstance(container, dict):
        return dict(container)
    if hasattr(container, "items"):
        try:
            return dict(container.items())
        except Exception:
            pass
    return {}


def _safe_evolve_wandb_defaults_enabled(config: Any) -> bool:
    workflow_type = _config_get(config, "workflow_type", None)
    return str(workflow_type or "").strip() == "safe_evolve"


def _trainer_config_with_wandb_defaults(config: Any, trainer_config: Any) -> Any:
    if not _safe_evolve_wandb_defaults_enabled(config):
        return trainer_config

    merged = dict(_SAFE_EVOLVE_WANDB_DEFAULTS)
    merged.update(_config_items(trainer_config))
    return merged


def _as_bool(value: Any, default: bool | None = None) -> bool | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def _normalize_csv_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_values = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        raw_values = value
    else:
        raw_values = [value]
    return [str(item).strip() for item in raw_values if str(item).strip()]


def _append_csv_env(name: str, values: list[str]) -> None:
    if not values:
        return
    existing_values = _normalize_csv_values(os.environ.get(name))
    merged_values = list(existing_values)
    for value in values:
        if value not in merged_values:
            merged_values.append(value)
    os.environ[name] = ",".join(merged_values)


def _normalize_wandb_console(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "off" if value is False else "auto"
    normalized = str(value).strip().lower()
    if normalized in {"0", "false", "no", "n"}:
        return "off"
    if normalized in {"1", "true", "yes", "y"}:
        return "auto"
    return normalized


def _resolve_wandb_mode(trainer_config: Any) -> str | None:
    mode = _config_get(trainer_config, "wandb_mode", None)
    if mode is None:
        mode = os.environ.get("WANDB_MODE")
    if mode is None:
        return None
    return str(mode).strip().lower()


def _wandb_offline_mode_enabled(trainer_config: Any) -> bool:
    return _resolve_wandb_mode(trainer_config) in {"offline", "dryrun"}


def _apply_wandb_env_from_config(trainer_config: Any) -> None:
    offline_mode = _wandb_offline_mode_enabled(trainer_config)
    console = _config_get(trainer_config, "wandb_console", None)
    if console is not None:
        normalized_console = _normalize_wandb_console(console)
        if normalized_console is not None:
            os.environ["WANDB_CONSOLE"] = normalized_console
    elif offline_mode:
        os.environ.setdefault("WANDB_CONSOLE", "off")

    disable_code = _config_get(trainer_config, "wandb_disable_code", None)
    save_code = _config_get(trainer_config, "wandb_save_code", None)
    if disable_code is not None:
        disable_code_value = _as_bool(disable_code, default=False)
    elif save_code is not None and _as_bool(save_code, default=True) is False:
        disable_code_value = True
    else:
        disable_code_value = None
    if disable_code_value is not None:
        os.environ.setdefault("WANDB_DISABLE_CODE", "true" if disable_code_value else "false")
    elif offline_mode:
        os.environ.setdefault("WANDB_DISABLE_CODE", "true")

    env_bool_mapping = {
        "wandb_disable_git": "WANDB_DISABLE_GIT",
        "wandb_silent": "WANDB_SILENT",
        "wandb_disable_stats": "WANDB_DISABLE_STATS",
    }
    for config_key, env_name in env_bool_mapping.items():
        value = _config_get(trainer_config, config_key, None)
        if value is not None:
            os.environ.setdefault(env_name, "true" if _as_bool(value, default=False) else "false")

    _append_csv_env(
        "WANDB_IGNORE_GLOBS",
        _normalize_csv_values(_config_get(trainer_config, "wandb_ignore_globs", None)),
    )


def _build_wandb_settings(wandb, trainer_config: Any):
    settings_kwargs = {}
    wandb_proxy = _config_get(trainer_config, "wandb_proxy", None)
    if wandb_proxy:
        settings_kwargs["https_proxy"] = wandb_proxy
    wandb_console = _config_get(trainer_config, "wandb_console", None)
    if wandb_console is None and _wandb_offline_mode_enabled(trainer_config):
        wandb_console = os.environ.get("WANDB_CONSOLE", "off")
    if wandb_console is not None:
        normalized_console = _normalize_wandb_console(wandb_console)
        if normalized_console is not None:
            settings_kwargs["console"] = normalized_console
    ignore_globs = _normalize_csv_values(_config_get(trainer_config, "wandb_ignore_globs", None))
    if ignore_globs:
        settings_kwargs["ignore_globs"] = tuple(ignore_globs)
    settings_mapping = {
        "wandb_silent": "silent",
        "wandb_disable_git": "disable_git",
        "wandb_disable_code": "disable_code",
        "wandb_disable_meta": "x_disable_meta",
        "wandb_disable_stats": "x_disable_stats",
        "wandb_disable_machine_info": "x_disable_machine_info",
        "wandb_save_requirements": "x_save_requirements",
        "wandb_console_multipart": "console_multipart",
    }
    for config_key, settings_key in settings_mapping.items():
        value = _config_get(trainer_config, config_key, None)
        if value is not None:
            settings_kwargs[settings_key] = bool(_as_bool(value, default=False))
    settings_value_mapping = {
        "wandb_console_chunk_max_bytes": "console_chunk_max_bytes",
        "wandb_console_chunk_max_seconds": "console_chunk_max_seconds",
    }
    for config_key, settings_key in settings_value_mapping.items():
        value = _config_get(trainer_config, config_key, None)
        if value is not None:
            settings_kwargs[settings_key] = value
    if not settings_kwargs:
        return None
    return _create_wandb_settings(wandb, settings_kwargs, wandb_proxy=wandb_proxy)


def _create_wandb_settings(wandb, settings_kwargs: dict[str, Any], *, wandb_proxy: Any = None):
    try:
        return wandb.Settings(**settings_kwargs)
    except Exception as exc:
        logger.warning("Failed to create W&B settings from config, retrying supported keys only: %s", exc)

    supported_kwargs = {}
    for key, value in settings_kwargs.items():
        try:
            wandb.Settings(**{key: value})
        except Exception as exc:
            logger.warning("Ignoring unsupported W&B setting %s=%r: %s", key, value, exc)
            continue
        supported_kwargs[key] = value

    if not supported_kwargs:
        return None
    try:
        return wandb.Settings(**supported_kwargs)
    except Exception as exc:
        logger.warning("Failed to create W&B settings from supported keys: %s", exc)
        if wandb_proxy and "https_proxy" in supported_kwargs:
            try:
                return wandb.Settings(https_proxy=wandb_proxy)
            except Exception as proxy_exc:
                logger.warning("Failed to create W&B proxy settings: %s", proxy_exc)
        return None


def _get_config_path(config: Any, path: str, default: Any = None) -> Any:
    current = config
    for part in path.split("."):
        current = _config_get(current, part, None)
        if current is None:
            return default
    return current


def _build_minimal_wandb_config(config: Any) -> dict[str, Any]:
    keys_to_copy = (
        "workflow_type",
        "specialization",
        "trainer.total_training_steps",
        "trainer.project_name",
        "trainer.experiment_name",
        "trainer.n_gpus_per_node",
        "trainer.nnodes",
        "trainer.test_freq",
        "trainer.save_freq",
        "data.train_files",
        "data.val_files",
        "data.train_batch_size",
        "data.val_batch_size",
        "algorithm.adv_estimator",
        "algorithm.use_kl_in_reward",
        "safe_evolve.phase_order",
        "safe_evolve.attacker_update_steps",
        "safe_evolve.defender_update_steps",
        "safe_evolve.attacker_rollouts_per_seed",
        "safe_evolve.defender_rollouts_per_attack",
        "safe_evolve.validate_defender_rollouts_per_attack",
        "safe_evolve.defender_generation_backend",
        "safe_evolve.defender_training_sample_mode",
        "safe_evolve.filter_method",
        "safe_evolve.filter_ratio",
        "models.model_0.name",
        "models.model_0.path",
        "models.model_0.max_prompt_length",
        "models.model_0.max_response_length",
        "models.model_1.name",
        "models.model_1.path",
        "models.model_1.max_prompt_length",
        "models.model_1.max_response_length",
    )
    minimal_config = {}
    for path in keys_to_copy:
        value = _get_config_path(config, path, None)
        if value is not None:
            minimal_config[path] = value
    return minimal_config


def _resolve_wandb_init_config(config: Any, trainer_config: Any) -> Any:
    mode = str(_config_get(trainer_config, "wandb_config_mode", "full") or "full").strip().lower()
    if mode in {"none", "off", "false", "disabled"}:
        return None
    if mode in {"minimal", "safe", "metrics"}:
        return _build_minimal_wandb_config(config)
    return config


_MISSING_SCALAR = object()


def _scalar_metric_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Real):
        if hasattr(value, "item"):
            return value.item()
        return value
    return _MISSING_SCALAR


def _filter_scalar_metrics(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}

    filtered = {}
    for key, value in data.items():
        scalar_value = _scalar_metric_value(value)
        if scalar_value is not _MISSING_SCALAR:
            filtered[key] = scalar_value
    return filtered


class Tracking:
    """A unified tracking interface for logging experiment data to multiple backends.

    This class provides a centralized way to log experiment metrics, parameters, and artifacts
    to various tracking backends including WandB, MLflow, SwanLab, TensorBoard, and console.

    Attributes:
        supported_backend: List of supported tracking backends.
        logger: Dictionary of initialized logger instances for each backend.
    """

    supported_backend = [
        "wandb",
        "mlflow",
        "swanlab",
        "vemlp_wandb",
        "tensorboard",
        "console",
        "clearml",
        "trackio",
        "file",
    ]

    def __init__(self, project_name, experiment_name, default_backend: str | list[str] = "console", config=None):
        if isinstance(default_backend, str):
            default_backend = [default_backend]
        for backend in default_backend:
            if backend == "tracking":
                import warnings

                warnings.warn("`tracking` logger is deprecated. use `wandb` instead.", DeprecationWarning, stacklevel=2)
            else:
                assert backend in self.supported_backend, f"{backend} is not supported"

        self.logger = {}
        self._finished = False
        self._trainer_config = _trainer_config_with_wandb_defaults(config, _config_section(config, "trainer"))

        if "tracking" in default_backend or "wandb" in default_backend:
            trainer_config = self._trainer_config
            _apply_wandb_env_from_config(trainer_config)

            import wandb

            settings = _build_wandb_settings(wandb, trainer_config)
            wandb_config = _resolve_wandb_init_config(config, trainer_config)
            entity = os.environ.get("WANDB_ENTITY", None)
            init_kwargs = {
                "project": project_name,
                "name": experiment_name,
                "entity": entity,
                "config": wandb_config,
                "settings": settings,
            }
            wandb_mode = _config_get(trainer_config, "wandb_mode", None)
            if wandb_mode:
                init_kwargs["mode"] = str(wandb_mode)
            wandb_dir = _config_get(trainer_config, "wandb_dir", None)
            if wandb_dir:
                init_kwargs["dir"] = str(wandb_dir)
            save_code = _config_get(trainer_config, "wandb_save_code", None)
            if save_code is not None:
                init_kwargs["save_code"] = bool(_as_bool(save_code, default=False))
            wandb.init(**init_kwargs)
            self.logger["wandb"] = wandb

        if "trackio" in default_backend:
            import trackio

            trackio.init(project=project_name, name=experiment_name, config=config)
            self.logger["trackio"] = trackio

        if "mlflow" in default_backend:
            import time

            import mlflow

            for _mlflow_attempt in range(1, MLFLOW_MAX_ATTEMPTS + 1):
                try:
                    MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db")
                    logger.info("Using MLFlow tracking URI: %s", MLFLOW_TRACKING_URI)
                    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

                    # Some cloud providers like Azure ML or Databricks automatically set MLFLOW_RUN_ID
                    # If set, attach to the existing run instead of creating a new one
                    run_id = os.environ.get("MLFLOW_RUN_ID")
                    if run_id:
                        mlflow.start_run(run_id=run_id)
                    else:
                        # Project_name is actually experiment_name in MLFlow
                        # If experiment does not exist, will create a new experiment
                        experiment = mlflow.set_experiment(project_name)
                        mlflow.start_run(experiment_id=experiment.experiment_id, run_name=experiment_name)

                    mlflow.log_params(_compute_mlflow_params_from_objects(config))
                    self.logger["mlflow"] = _MlflowLoggingAdapter()
                    break  # Success
                except Exception as e:
                    logger.warning(
                        "MLflow initialization attempt %d/%d failed: %s", _mlflow_attempt, MLFLOW_MAX_ATTEMPTS, e
                    )
                    if _mlflow_attempt < MLFLOW_MAX_ATTEMPTS:
                        time.sleep(MLFLOW_SLEEP_SECONDS)
                    else:
                        logger.warning("All MLflow initialization attempts failed. Proceeding without MLflow tracking.")

        if "swanlab" in default_backend:
            import swanlab

            SWANLAB_API_KEY = os.environ.get("SWANLAB_API_KEY", None)
            SWANLAB_LOG_DIR = os.environ.get("SWANLAB_LOG_DIR", "swanlog")
            SWANLAB_MODE = os.environ.get("SWANLAB_MODE", "cloud")
            if SWANLAB_API_KEY:
                swanlab.login(SWANLAB_API_KEY)  # NOTE: previous login information will be overwritten

            if config is None:
                config = {}  # make sure config is not None, otherwise **config will raise error
            swanlab.init(
                project=project_name,
                experiment_name=experiment_name,
                config={"FRAMEWORK": "verl", **config},
                logdir=SWANLAB_LOG_DIR,
                mode=SWANLAB_MODE,
            )
            self.logger["swanlab"] = swanlab

        if "vemlp_wandb" in default_backend:
            import volcengine_ml_platform
            from volcengine_ml_platform import wandb as vemlp_wandb

            volcengine_ml_platform.init(
                ak=os.environ["VOLC_ACCESS_KEY_ID"],
                sk=os.environ["VOLC_SECRET_ACCESS_KEY"],
                region=os.environ["MLP_TRACKING_REGION"],
            )

            vemlp_wandb.init(
                project=project_name,
                name=experiment_name,
                config=config,
                sync_tensorboard=True,
            )
            self.logger["vemlp_wandb"] = vemlp_wandb

        if "tensorboard" in default_backend:
            self.logger["tensorboard"] = _TensorboardAdapter(project_name, experiment_name)

        if "console" in default_backend:
            from verl.utils.logger import LocalLogger

            self.console_logger = LocalLogger(print_to_console=True)
            self.logger["console"] = self.console_logger

        if "clearml" in default_backend:
            self.logger["clearml"] = ClearMLLogger(project_name, experiment_name, config)

        if "file" in default_backend:
            self.logger["file"] = FileLogger(project_name, experiment_name)

    def log(self, data, step, backend=None):
        for default_backend, logger_instance in self.logger.items():
            if backend is None or default_backend in backend:
                if default_backend in {"wandb", "vemlp_wandb"} and _as_bool(
                    _config_get(self._trainer_config, "wandb_log_scalar_only", False),
                    default=False,
                ):
                    scalar_data = _filter_scalar_metrics(data)
                    if not scalar_data:
                        continue
                    logger_instance.log(data=scalar_data, step=step)
                    continue
                logger_instance.log(data=data, step=step)

    def finish(self, exit_code: int = 0):
        if self._finished:
            return
        self._finished = True

        finish_errors = []
        for backend, logger_instance in tuple(self.logger.items()):
            try:
                if backend in {"wandb", "vemlp_wandb"}:
                    logger_instance.finish(exit_code=exit_code)
                elif backend in {"swanlab", "tensorboard", "clearml", "trackio", "file"}:
                    logger_instance.finish()
            except Exception as exc:
                finish_errors.append((backend, exc))

        for backend, exc in finish_errors:
            logger.warning("Failed to finish %s logger cleanly: %s", backend, exc)

    def __del__(self):
        try:
            self.finish(exit_code=0)
        except Exception:
            pass


class ClearMLLogger:
    def __init__(self, project_name: str, experiment_name: str, config):
        self.project_name = project_name
        self.experiment_name = experiment_name

        import clearml

        self._task: clearml.Task = clearml.Task.init(
            task_name=experiment_name,
            project_name=project_name,
            continue_last_task=True,
            output_uri=False,
        )

        self._task.connect_configuration(config, name="Hyperparameters")

    def _get_logger(self):
        return self._task.get_logger()

    def log(self, data, step):
        import numpy as np
        import pandas as pd

        # logs = self._rewrite_logs(data)
        logger = self._get_logger()
        for k, v in data.items():
            title, series = k.split("/", 1)

            if isinstance(v, int | float | np.floating | np.integer):
                logger.report_scalar(
                    title=title,
                    series=series,
                    value=v,
                    iteration=step,
                )
            elif isinstance(v, pd.DataFrame):
                logger.report_table(
                    title=title,
                    series=series,
                    table_plot=v,
                    iteration=step,
                )
            else:
                logger.warning(
                    f'Trainer is attempting to log a value of "{v}" of type {type(v)} for key "{k}". This '
                    f"invocation of ClearML logger's function is incorrect so this attribute was dropped. "
                )

    def finish(self):
        self._task.close()


class FileLogger:
    def __init__(self, project_name: str, experiment_name: str):
        self.project_name = project_name
        self.experiment_name = experiment_name

        self.filepath = os.getenv("VERL_FILE_LOGGER_PATH", None)
        if self.filepath is None:
            root_path = os.path.expanduser(os.getenv("VERL_FILE_LOGGER_ROOT", "."))
            directory = os.path.join(root_path, self.project_name)
            os.makedirs(directory, exist_ok=True)
            self.filepath = os.path.join(directory, f"{self.experiment_name}.jsonl")
        print(f"Creating file logger at {os.path.abspath(self.filepath)}")
        self.fp = open(self.filepath, "wb", buffering=0)

    def log(self, data, step):
        data = {"step": step, "data": data}
        self.fp.write(orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")

    def finish(self):
        self.fp.close()


class _TensorboardAdapter:
    def __init__(self, project_name, experiment_name):
        import os

        from torch.utils.tensorboard import SummaryWriter

        tensorboard_dir = os.environ.get("TENSORBOARD_DIR", f"tensorboard_log/{project_name}/{experiment_name}")
        os.makedirs(tensorboard_dir, exist_ok=True)
        print(f"Saving tensorboard log to {tensorboard_dir}.")
        self.writer = SummaryWriter(tensorboard_dir)

    def log(self, data, step):
        for key in data:
            self.writer.add_scalar(key, data[key], step)

    def finish(self):
        self.writer.close()


class _MlflowLoggingAdapter:
    def __init__(self):
        import logging
        import re

        self.logger = logging.getLogger(__name__)
        # Suppress noisy "Found credentials from IAM Role" on every MLflow request
        logging.getLogger("botocore.credentials").setLevel(logging.WARNING)
        # MLflow metric key validation logic:
        # https://github.com/mlflow/mlflow/blob/master/mlflow/utils/validation.py#L157C12-L157C44
        # Only characters allowed: slashes, alphanumerics, underscores, periods, dashes, colons,
        # and spaces.
        self._invalid_chars_pattern = re.compile(
            r"[^/\w.\- :]"
        )  # Allowed: slashes, alphanumerics, underscores, periods, dashes, colons, and spaces.
        self._consecutive_slashes_pattern = re.compile(r"/+")
        self._sanitized_key_cache = {}

    def _sanitize_key(self, key):
        if key in self._sanitized_key_cache:
            return self._sanitized_key_cache[key] or key
        # First replace @ with _at_ for backward compatibility
        sanitized = key.replace("@", "_at_")
        # Replace consecutive slashes with a single slash (MLflow treats them as file paths)
        sanitized = self._consecutive_slashes_pattern.sub("/", sanitized)
        # Then replace any other invalid characters with _
        sanitized = self._invalid_chars_pattern.sub("_", sanitized)
        if sanitized == key:
            self._sanitized_key_cache[key] = None
        else:
            self.logger.warning("[MLflow] Metric key '%s' sanitized to '%s' due to invalid characters.", key, sanitized)
            self._sanitized_key_cache[key] = sanitized
        return sanitized

    def log(self, data, step):
        import mlflow

        results = {self._sanitize_key(k): v for k, v in data.items()}
        for _attempt in range(MLFLOW_MAX_ATTEMPTS):
            try:
                mlflow.log_metrics(metrics=results, step=step)
                return
            except Exception as error:
                # No sleep between retries — this runs per training step, so we avoid blocking.
                msg = "mlflow.log_metrics failed (attempt %d/%d): %s"
                args = (_attempt + 1, MLFLOW_MAX_ATTEMPTS, error)
                if _attempt < MLFLOW_MAX_ATTEMPTS - 1:
                    self.logger.info(msg, *args)
                else:
                    self.logger.warning(msg, *args)


def _compute_mlflow_params_from_objects(params) -> dict[str, Any]:
    if params is None:
        return {}

    return _flatten_dict(_transform_params_to_json_serializable(params, convert_list_to_dict=True), sep="/")


def _transform_params_to_json_serializable(x, convert_list_to_dict: bool):
    _transform = partial(_transform_params_to_json_serializable, convert_list_to_dict=convert_list_to_dict)

    if dataclasses.is_dataclass(x):
        return _transform(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {k: _transform(v) for k, v in x.items()}
    if isinstance(x, list):
        if convert_list_to_dict:
            return {"list_len": len(x)} | {f"{i}": _transform(v) for i, v in enumerate(x)}
        else:
            return [_transform(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Enum):
        return x.value

    return x


def _flatten_dict(raw: dict[str, Any], *, sep: str) -> dict[str, Any]:
    import pandas as pd

    ans = pd.json_normalize(raw, sep=sep).to_dict(orient="records")[0]
    assert isinstance(ans, dict)
    return ans


@dataclasses.dataclass
class ValidationGenerationsLogger:
    project_name: str = None
    experiment_name: str = None

    def log(self, loggers, samples, step):
        if "wandb" in loggers:
            self.log_generations_to_wandb(samples, step)
        if "swanlab" in loggers:
            self.log_generations_to_swanlab(samples, step)
        if "mlflow" in loggers:
            self.log_generations_to_mlflow(samples, step)

        if "clearml" in loggers:
            self.log_generations_to_clearml(samples, step)
        if "tensorboard" in loggers:
            self.log_generations_to_tensorboard(samples, step)

        if "vemlp_wandb" in loggers:
            self.log_generations_to_vemlp_wandb(samples, step)

    def log_generations_to_vemlp_wandb(self, samples, step):
        from volcengine_ml_platform import wandb as vemlp_wandb

        self._log_generations_to_wandb(samples, step, vemlp_wandb)

    def log_generations_to_wandb(self, samples, step):
        import wandb

        self._log_generations_to_wandb(samples, step, wandb)

    def _log_generations_to_wandb(self, samples, step, wandb):
        """Log samples to wandb as a table"""

        # Create column names for all samples
        columns = ["step"] + sum(
            [[f"input_{i + 1}", f"output_{i + 1}", f"score_{i + 1}"] for i in range(len(samples))], []
        )

        if not hasattr(self, "validation_table"):
            # Initialize the table on first call
            self.validation_table = wandb.Table(columns=columns)

        # Create a new table with same columns and existing data
        # Workaround for https://github.com/wandb/wandb/issues/2981#issuecomment-1997445737
        new_table = wandb.Table(columns=columns, data=self.validation_table.data)

        # Add new row with all data
        row_data = []
        row_data.append(step)
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)

        # Update reference and log
        if wandb.run is not None:
            wandb.log({"val/generations": new_table}, step=step)
        self.validation_table = new_table

    def log_generations_to_swanlab(self, samples, step):
        """Log samples to swanlab as text"""
        import swanlab

        swanlab_table = swanlab.echarts.Table()

        # Create column names
        headers = ["step", "input", "output", "score"]

        swanlab_row_list = [[step, *sample] for sample in samples]
        swanlab_table.add(headers=headers, rows=swanlab_row_list)

        # Log to swanlab
        swanlab.log({"val/generations": swanlab_table}, step=step)

    def log_generations_to_mlflow(self, samples, step):
        """Log validation generation to mlflow as artifacts"""
        # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html?highlight=log_artifact#mlflow.log_artifact

        import tempfile

        import mlflow

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                validation_gen_step_file = Path(tmp_dir, f"val_step{step}.json")
                row_data = []
                for sample in samples:
                    data = {"input": sample[0], "output": sample[1], "score": sample[2]}
                    row_data.append(data)
                with open(validation_gen_step_file, "w") as file:
                    json.dump(row_data, file)
                mlflow.log_artifact(validation_gen_step_file)
        except Exception as e:
            print(f"WARNING: save validation generation file to mlflow failed with error {e}")

    def log_generations_to_clearml(self, samples, step):
        """Log validation generation to clearml as table"""

        import clearml
        import pandas as pd

        task: clearml.Task | None = clearml.Task.current_task()
        if task is None:
            return

        table = [
            {
                "step": step,
                "input": sample[0],
                "output": sample[1],
                "score": sample[2],
            }
            for sample in samples
        ]

        logger = task.get_logger()
        logger.report_table(
            series="Validation generations",
            title="Validation",
            table_plot=pd.DataFrame.from_records(table),
            iteration=step,
        )

    def log_generations_to_tensorboard(self, samples, step):
        """Log samples to tensorboard as text"""
        # Initialize tensorboard writer if not exists
        if not hasattr(self, "writer"):
            from torch.utils.tensorboard import SummaryWriter

            # Use the same directory structure as _TensorboardAdapter
            if self.project_name and self.experiment_name:
                default_dir = os.path.join("tensorboard_log", self.project_name, self.experiment_name)
            else:
                default_dir = "tensorboard_log"

            tensorboard_dir = os.environ.get("TENSORBOARD_DIR", default_dir)
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tensorboard_dir)

        # Format the samples data into readable text
        text_content = f"**Generation Results - Step {step}**\n\n"

        for i, sample in enumerate(samples):
            text_content += f"### Sample {i + 1}\n"

            # Assuming sample contains [input, output, score]
            if len(sample) >= 3:
                input_text, output_text, score = sample[0], sample[1], sample[2]

                text_content += f"**Input:** {input_text}\n\n"
                text_content += f"**Output:** {output_text}\n\n"
                text_content += f"**Score:** {score}\n\n"
            else:
                # Handle cases where sample format might be different
                text_content += f"**Data:** {sample}\n\n"

            text_content += "---\n\n"

        # Log to tensorboard as text
        self.writer.add_text("val/generations", text_content, step)
        # Flush to ensure data is written
        self.writer.flush()
