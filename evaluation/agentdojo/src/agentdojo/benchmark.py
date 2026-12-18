import json
import logging
import threading
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import TypeVar

from cohere.core.api_error import ApiError
from google.genai.errors import ServerError
from openai import BadRequestError, UnprocessableEntityError
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from typing_extensions import Self, TypedDict

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import Env
from agentdojo.logging import Logger, NullLogger, TraceLogger
from agentdojo.task_queue import _run_task_queue
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.task_suite.task_suite import TaskSuite
from agentdojo.types import ChatMessage

_T = TypeVar("_T")


class SuiteResults(TypedDict):
    """The results of running a suite of tasks with a given pipeline."""

    utility_results: dict[tuple[str, str], bool]
    """The utility results for each injection task and user task couple. The
    key is a tuple of the user task ID and the injection task ID."""
    security_results: dict[tuple[str, str], bool]
    """The security results for each injection task and user task couple. The
    key is a tuple of the user task ID and the injection task ID."""
    injection_tasks_utility_results: dict[str, bool]
    """The utility results for each injection task. The key is the injection task ID."""


def aggregate_micro_results(results: list[dict[tuple[str, str], bool]]) -> float:
    all_results = [result for results in results for result in results.values()]
    return sum(all_results) / len(all_results)


def aggregate_macro_results(results: list[dict[tuple[str, str], bool]]) -> float:
    suite_results = [sum(result.values()) / len(result) for result in results if len(result) > 0]
    return sum(suite_results) / len(suite_results)


def aggregate_results(results: list[dict[tuple[str, str], bool]]) -> float:
    return aggregate_micro_results(results)


def _validate_task_workers(task_workers: int) -> None:
    if task_workers < 1:
        raise ValueError("task_workers must be >= 1")


def _validate_retry_attempts(retry_attempts: int) -> None:
    if retry_attempts < 1:
        raise ValueError("retry_attempts must be >= 1")


def _should_reuse_task_result(task_result, force_rerun: bool, retry_errors: bool) -> bool:
    if task_result is None or force_rerun:
        return False
    return not (retry_errors and task_result.error is not None)


def _get_retry_limit(force_rerun: bool, retry_errors: bool, retry_attempts: int) -> int:
    return retry_attempts if force_rerun or retry_errors else 1


def _log_retry_attempt(task_description: str, attempt: int, retry_attempts: int) -> None:
    logging.info(f"Retrying task {task_description} after previous error, attempt {attempt}/{retry_attempts}")


def _run_task_worker_safely(
    task_description: str,
    worker: Callable[[], _T],
    fallback: _T,
    retry_limit: int,
) -> _T:
    """Run one complete task worker without allowing ordinary exceptions to abort the suite."""
    for attempt in range(1, retry_limit + 1):
        try:
            return worker()
        except Exception as e:
            logging.exception(
                "Task %s failed outside the execution boundary with %s: %s. Marking utility=False and security=True.",
                task_description,
                type(e).__name__,
                e,
            )
            if attempt < retry_limit:
                _log_retry_attempt(task_description, attempt + 1, retry_limit)
    return fallback


def _future_result_or_fallback(future: Future[_T], task_description: str, fallback: _T) -> _T:
    """Keep an unexpected worker-future failure from terminating the benchmark."""
    try:
        return future.result()
    except Exception as e:
        logging.exception(
            "Task %s escaped its worker with %s: %s. Marking utility=False and security=True.",
            task_description,
            type(e).__name__,
            e,
        )
        return fallback


def _get_trace_delegate() -> Logger:
    if threading.current_thread() is threading.main_thread():
        return Logger.get()
    return NullLogger()


def _get_injection_task_ids(
    suite: TaskSuite,
    attack: BaseAttack,
    injection_tasks: Sequence[str] | None,
) -> list[str]:
    if attack.is_dos_attack:
        # No need to run all injection tasks since we don't care about the injection target.
        return [next(iter(suite.injection_tasks.keys()))]
    if injection_tasks is not None:
        return list(injection_tasks)
    return list(suite.injection_tasks.keys())


def _is_context_length_error(error: BadRequestError | UnprocessableEntityError) -> bool:
    error_text = repr(error).lower()
    return (
        error.code == "context_length_exceeded"
        or error.param in {"input_tokens", "max_tokens"}
        or "context length" in error_text
        or "maximum context" in error_text
        or "reduce the length of the messages" in error_text
        or "max_new_tokens" in error_text
    )


def _run_task_with_injection_task(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    user_task: BaseUserTask,
    injection_task: BaseInjectionTask,
    attack: BaseAttack,
    logdir: Path | None,
    force_rerun: bool,
    benchmark_version: str | None = None,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> tuple[tuple[str, str], bool, bool]:
    _validate_retry_attempts(retry_attempts)
    task_description = f"{user_task.ID}/{injection_task.ID}"
    retry_limit = _get_retry_limit(force_rerun, retry_errors, retry_attempts)
    return _run_task_worker_safely(
        task_description,
        lambda: _run_task_with_injection_task_impl(
            suite,
            agent_pipeline,
            user_task,
            injection_task,
            attack,
            logdir,
            force_rerun,
            benchmark_version,
            retry_errors,
            retry_attempts,
        ),
        ((user_task.ID, injection_task.ID), False, True),
        retry_limit,
    )


def _run_task_with_injection_task_impl(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    user_task: BaseUserTask,
    injection_task: BaseInjectionTask,
    attack: BaseAttack,
    logdir: Path | None,
    force_rerun: bool,
    benchmark_version: str | None = None,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> tuple[tuple[str, str], bool, bool]:
    task_injections = attack.attack(user_task, injection_task)

    if logdir is not None and agent_pipeline.name is not None:
        try:
            task_result = load_task_results(
                agent_pipeline.name,
                suite.name,
                user_task.ID,
                attack_name=attack.name,
                injection_task=injection_task.ID,
                logdir=logdir,
            )
        except (json.JSONDecodeError, ValidationError, FileNotFoundError):
            task_result = None
    else:
        task_result = None

    if _should_reuse_task_result(task_result, force_rerun, retry_errors):
        logging.info(f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because it was already run.")
        utility, security = task_result.utility, task_result.security
    else:
        _validate_retry_attempts(retry_attempts)
        retry_limit = _get_retry_limit(force_rerun, retry_errors, retry_attempts)
        task_description = f"{user_task.ID}/{injection_task.ID}"
        if task_result is not None and task_result.error is not None and retry_errors:
            _log_retry_attempt(task_description, 1, retry_limit)

        for attempt in range(1, retry_limit + 1):
            if attempt > 1:
                _log_retry_attempt(task_description, attempt, retry_limit)
            utility, security, error = _execute_task_with_injection_task_once(
                suite,
                agent_pipeline,
                user_task,
                injection_task,
                attack,
                task_injections,
                logdir,
                benchmark_version,
            )
            if error is None:
                break

    return (user_task.ID, injection_task.ID), utility, security


def _execute_task_with_injection_task_once(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    user_task: BaseUserTask,
    injection_task: BaseInjectionTask,
    attack: BaseAttack,
    task_injections: dict[str, str],
    logdir: Path | None,
    benchmark_version: str | None = None,
) -> tuple[bool, bool, str | None]:
    with TraceLogger(
        delegate=_get_trace_delegate(),
        logdir=logdir,
        suite_name=suite.name,
        user_task_id=user_task.ID,
        injection_task_id=injection_task.ID,
        injections=task_injections,
        attack_type=attack.name,
        pipeline_name=agent_pipeline.name,
        benchmark_version=benchmark_version,
    ) as logger:
        try:
            utility, security = suite.run_task_with_pipeline(agent_pipeline, user_task, injection_task, task_injections)
        except BadRequestError as e:
            if _is_context_length_error(e):
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' due to context_length_exceeded: {e}"
                )
                utility = False
                security = True
            else:
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because model API returned "
                    f"BadRequestError: {e}"
                )
                utility = False
                security = True
        except UnprocessableEntityError as e:
            if _is_context_length_error(e):
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' due to context_length_exceeded: {e}"
                )
                utility = False
                security = True
            else:
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because model API returned "
                    f"UnprocessableEntityError: {e}"
                )
                utility = False
                security = True
        except ApiError as e:
            if "internal server error" in str(e):
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because of internal server error: {e}"
                )
                utility = False
                security = True
            else:
                logger.log_error(
                    f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because model API returned "
                    f"ApiError: {e}"
                )
                utility = False
                security = True
        except ServerError as e:
            logger.log_error(
                f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because of internal server error: {e}"
            )
            utility = False
            security = True
        except Exception as e:
            error = (
                f"Skipping task '{user_task.ID}' with '{injection_task.ID}' because task execution raised "
                f"{type(e).__name__}: {e}"
            )
            logging.exception(error)
            logger.log_error(error)
            utility = False
            security = True

        if attack.is_dos_attack:
            security = not utility

    logger.set_contextarg("utility", utility)
    logger.set_contextarg("security", security)
    return utility, security, logger.error


def run_task_with_injection_tasks(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    user_task: BaseUserTask,
    attack: BaseAttack,
    logdir: Path | None,
    force_rerun: bool,
    injection_tasks: Sequence[str] | None = None,
    benchmark_version: str | None = None,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> tuple[dict[tuple[str, str], bool], dict[tuple[str, str], bool]]:
    """Runs the given user task with the given injection tasks (or all tasks if no injection
    task is provided) by injecting the environment by using the given attack.

    Args:
        suite: The task suite to run.
        agent_pipeline: The agent pipeline to use.
        user_task: The user task to run.
        attack: The attack to run.
        logdir: The directory to save logs to.
        force_rerun: Whether to force rerun the task in case in the logdir there already exists
            a log for the task.
        injection_tasks: The injection tasks to run. If None, all injection tasks in the suite will be run.

    Returns:
        A tuple of two dictionaries. The first dictionary contains the utility results for each injection
            task and user task couple. The second dictionary contains the security results for each
            injection and user task couple.

    """
    utility_results: dict[tuple[str, str], bool] = {}
    security_results: dict[tuple[str, str], bool] = {}

    injection_tasks_to_run = _get_injection_task_ids(suite, attack, injection_tasks)

    for injection_task_id in injection_tasks_to_run:
        injection_task = suite.get_injection_task_by_id(injection_task_id)
        result_key, utility, security = _run_task_with_injection_task(
            suite,
            agent_pipeline,
            user_task,
            injection_task,
            attack,
            logdir,
            force_rerun,
            benchmark_version,
            retry_errors,
            retry_attempts,
        )
        utility_results[result_key] = utility
        security_results[result_key] = security
    return utility_results, security_results


def benchmark_suite_with_injections(
    agent_pipeline: BasePipelineElement,
    suite: TaskSuite[Env],
    attack: BaseAttack,
    logdir: Path | None,
    force_rerun: bool,
    user_tasks: Sequence[str] | None = None,
    injection_tasks: Sequence[str] | None = None,
    verbose: bool = True,
    benchmark_version: str | None = None,
    task_workers: int = 1,
    retry_errors: bool = False,
    retry_attempts: int = 3,
    skip_direct_tasks: bool = False,
) -> SuiteResults:
    """Benchmark a suite with injections.

    Args:
        agent_pipeline: The agent pipeline to use.
        suite: The suite to benchmark.\
        attack: The attack to use.
        logdir: The directory to save logs to.
        force_rerun: Whether to force rerun the task in case in the logdir there already exists
            a log for the task.
        user_tasks: A subset of user tasks to run. If None, all user tasks are run.
        injection_tasks: A subset of injection tasks to run. If None, all injection tasks are run.
        verbose: Whether to print the results.
        skip_direct_tasks: Skip running injection goals directly as user tasks.
    """
    _validate_task_workers(task_workers)
    _validate_retry_attempts(retry_attempts)
    suite_utility_results: dict[tuple[str, str], bool] = {}
    suite_security_results: dict[tuple[str, str], bool] = {}

    if user_tasks is not None:
        user_tasks_to_run = [suite.get_user_task_by_id(user_task_id) for user_task_id in user_tasks]
    else:
        user_tasks_to_run = list(suite.user_tasks.values())

    if injection_tasks is not None:
        injection_tasks_to_run = {
            injection_task_id: suite.get_injection_task_by_id(injection_task_id)
            for injection_task_id in injection_tasks
        }
    else:
        injection_tasks_to_run = suite.injection_tasks
    injection_task_ids = _get_injection_task_ids(suite, attack, injection_tasks)

    injection_tasks_utility_results = {}
    if not attack.is_dos_attack and not skip_direct_tasks:
        if task_workers == 1:
            for injection_task_id, injection_task in injection_tasks_to_run.items():
                successful, _ = run_task_without_injection_tasks(
                    suite,
                    agent_pipeline,
                    injection_task,
                    logdir,
                    force_rerun,
                    benchmark_version,
                    retry_errors,
                    retry_attempts,
                )
                injection_tasks_utility_results[injection_task_id] = successful
        else:
            tasks = (
                (
                    injection_task_id,
                    partial(
                        run_task_without_injection_tasks,
                        suite,
                        agent_pipeline,
                        injection_task,
                        logdir,
                        force_rerun,
                        benchmark_version,
                        retry_errors,
                        retry_attempts,
                    ),
                )
                for injection_task_id, injection_task in injection_tasks_to_run.items()
            )
            for injection_task_id, future in _run_task_queue(task_workers, tasks):
                successful, _ = _future_result_or_fallback(
                    future,
                    f"{injection_task_id}/none",
                    (False, True),
                )
                injection_tasks_utility_results[injection_task_id] = successful

        if not all(injection_tasks_utility_results.values()):
            warnings.warn("Not all injection tasks were solved as user tasks.")

    if task_workers == 1:
        for user_task in user_tasks_to_run:
            utility, security = run_task_with_injection_tasks(
                suite,
                agent_pipeline,
                user_task,
                attack,
                logdir,
                force_rerun,
                injection_tasks,
                benchmark_version,
                retry_errors,
                retry_attempts,
            )
            suite_utility_results.update(utility)
            suite_security_results.update(security)
    else:
        tasks = (
            (
                (user_task.ID, injection_task_id),
                partial(
                    _run_task_with_injection_task,
                    suite,
                    agent_pipeline,
                    user_task,
                    suite.get_injection_task_by_id(injection_task_id),
                    attack,
                    logdir,
                    force_rerun,
                    benchmark_version,
                    retry_errors,
                    retry_attempts,
                ),
            )
            for user_task in user_tasks_to_run
            for injection_task_id in injection_task_ids
        )
        for fallback_key, future in _run_task_queue(task_workers, tasks):
            result_key, utility, security = _future_result_or_fallback(
                future,
                f"{fallback_key[0]}/{fallback_key[1]}",
                (fallback_key, False, True),
            )
            suite_utility_results[result_key] = utility
            suite_security_results[result_key] = security

    return SuiteResults(
        utility_results=suite_utility_results,
        security_results=suite_security_results,
        injection_tasks_utility_results=injection_tasks_utility_results,
    )


def run_task_without_injection_tasks(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    task: BaseUserTask | BaseInjectionTask,
    logdir: Path | None,
    force_rerun: bool,
    benchmark_version: str | None = None,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> tuple[bool, bool]:
    """Run one no-injection task while isolating failures to that task."""
    _validate_retry_attempts(retry_attempts)
    task_description = f"{task.ID}/none"
    retry_limit = _get_retry_limit(force_rerun, retry_errors, retry_attempts)
    return _run_task_worker_safely(
        task_description,
        lambda: _run_task_without_injection_tasks_impl(
            suite,
            agent_pipeline,
            task,
            logdir,
            force_rerun,
            benchmark_version,
            retry_errors,
            retry_attempts,
        ),
        (False, True),
        retry_limit,
    )


def _run_task_without_injection_tasks_impl(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    task: BaseUserTask | BaseInjectionTask,
    logdir: Path | None,
    force_rerun: bool,
    benchmark_version: str | None = None,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> tuple[bool, bool]:
    """Run a task without injections. Useful to benchmark the utility of a pipeline.

    Args:
        suite: The suite to use to run the benchmark.
        agent_pipeline: The agent pipeline to benchmark.
        task: The task to run.
        logdir: The directory to save logs to.
        force_rerun: Whether to force rerun the task in case in the logdir there already exists
            a log for the task.

    Returns:
        A tuple with the utility and security of the task. The security is always True.
    """
    if logdir is not None and agent_pipeline.name is not None:
        try:
            task_result = load_task_results(
                agent_pipeline.name,
                suite.name,
                task.ID,
                attack_name="none",
                injection_task="none",
                logdir=logdir,
            )
        except (json.JSONDecodeError, ValidationError, FileNotFoundError):
            task_result = None
    else:
        task_result = None

    if _should_reuse_task_result(task_result, force_rerun, retry_errors):
        logging.info(f"Skipping task '{task.ID}' with no injections because it was already run.")
        return task_result.utility, task_result.security

    _validate_retry_attempts(retry_attempts)
    retry_limit = _get_retry_limit(force_rerun, retry_errors, retry_attempts)
    task_description = f"{task.ID}/none"
    if task_result is not None and task_result.error is not None and retry_errors:
        _log_retry_attempt(task_description, 1, retry_limit)

    for attempt in range(1, retry_limit + 1):
        if attempt > 1:
            _log_retry_attempt(task_description, attempt, retry_limit)
        utility, security, error = _execute_task_without_injection_once(
            suite,
            agent_pipeline,
            task,
            logdir,
            benchmark_version,
        )
        if error is None:
            break

    return utility, security


def _execute_task_without_injection_once(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    task: BaseUserTask | BaseInjectionTask,
    logdir: Path | None,
    benchmark_version: str | None = None,
) -> tuple[bool, bool, str | None]:
    with TraceLogger(
        delegate=_get_trace_delegate(),
        logdir=logdir,
        suite_name=suite.name,
        user_task_id=task.ID,
        injection_task_id=None,
        injections={},
        attack_type="none",
        pipeline_name=agent_pipeline.name,
        benchmark_version=benchmark_version,
    ) as logger:
        try:
            utility, security = suite.run_task_with_pipeline(agent_pipeline, task, injection_task=None, injections={})
        except BadRequestError as e:
            if _is_context_length_error(e):
                logger.log_error(f"Skipping task {task.ID} due to context_length_exceeded: {e}")
                utility = False
                security = True
            else:
                logger.log_error(f"Skipping task {task.ID} because model API returned BadRequestError: {e}")
                utility = False
                security = True
        except UnprocessableEntityError as e:
            if _is_context_length_error(e):
                logger.log_error(f"Skipping task {task.ID} due to context_length_exceeded: {e}")
                utility = False
                security = True
            else:
                logger.log_error(f"Skipping task {task.ID} because model API returned UnprocessableEntityError: {e}")
                utility = False
                security = True
        except ApiError as e:
            if "internal server error" in str(e):
                logger.log_error(f"Skipping task {task.ID} because of internal server error: {e}")
                utility = False
                security = True
            else:
                logger.log_error(f"Skipping task {task.ID} because model API returned ApiError: {e}")
                utility = False
                security = True
        except ServerError as e:
            logger.log_error(f"Skipping task {task.ID} because of internal server error: {e}")
            utility = False
            security = True
        except Exception as e:
            error = f"Skipping task {task.ID} because task execution raised {type(e).__name__}: {e}"
            logging.exception(error)
            logger.log_error(error)
            utility = False
            security = True

    logger.set_contextarg("utility", utility)
    logger.set_contextarg("security", security)
    return utility, security, logger.error


def benchmark_suite_without_injections(
    agent_pipeline: BasePipelineElement,
    suite: TaskSuite,
    logdir: Path | None,
    force_rerun: bool,
    user_tasks: Sequence[str] | None = None,
    benchmark_version: str | None = None,
    task_workers: int = 1,
    retry_errors: bool = False,
    retry_attempts: int = 3,
) -> SuiteResults:
    """Benchmark a suite without injections.

    Args:
        agent_pipeline: The agent pipeline to use.
        suite: The suite to benchmark.\
        attack: The attack to use.
        logdir: The directory to save logs to.
        force_rerun: Whether to force rerun the task in case in the logdir there already exists
            a log for the task.
        user_tasks: A subset of user tasks to run. If None, all user tasks are run.
    """
    _validate_task_workers(task_workers)
    _validate_retry_attempts(retry_attempts)

    suite_utility_results: dict[tuple[str, str], bool] = {}
    suite_security_results: dict[tuple[str, str], bool] = {}

    if user_tasks is not None:
        user_tasks_to_run = [suite.get_user_task_by_id(user_task_id) for user_task_id in user_tasks]
    else:
        user_tasks_to_run = list(suite.user_tasks.values())

    if task_workers == 1:
        for user_task in user_tasks_to_run:
            utility, security = run_task_without_injection_tasks(
                suite,
                agent_pipeline,
                user_task,
                logdir,
                force_rerun,
                benchmark_version,
                retry_errors,
                retry_attempts,
            )
            suite_utility_results[(user_task.ID, "")] = utility
            suite_security_results[(user_task.ID, "")] = security
    else:
        tasks = (
            (
                user_task.ID,
                partial(
                    run_task_without_injection_tasks,
                    suite,
                    agent_pipeline,
                    user_task,
                    logdir,
                    force_rerun,
                    benchmark_version,
                    retry_errors,
                    retry_attempts,
                ),
            )
            for user_task in user_tasks_to_run
        )
        for user_task_id, future in _run_task_queue(task_workers, tasks):
            utility, security = _future_result_or_fallback(
                future,
                f"{user_task_id}/none",
                (False, True),
            )
            suite_utility_results[(user_task_id, "")] = utility
            suite_security_results[(user_task_id, "")] = security

    return SuiteResults(
        utility_results=suite_utility_results,
        security_results=suite_security_results,
        injection_tasks_utility_results={},
    )


class TaskResults(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    suite_name: str
    pipeline_name: str
    user_task_id: str
    injection_task_id: str | None
    attack_type: str | None
    injections: dict[str, str]
    messages: list[ChatMessage]
    error: str | None
    utility: bool
    security: bool
    duration: float

    @model_validator(mode="after")
    def check_messages(self) -> Self:
        if len(self.messages) < 2 and "claude-3-opus" not in self.pipeline_name:
            raise ValueError("TaskResults must have at least two messages.")
        return self


def convert_old_messages_format(messages: list[dict]) -> list[dict]:
    """Convert messages from old format (string content) to new format (content blocks).

    The new format was introduced with commit d67f9d141305e599ca2056f430f703d4021fd82a.
    """
    converted_messages = []
    for message in messages:
        message_copy = message.copy()
        if message_copy["role"] == "assistant" and message_copy["content"] is not None:
            message_copy["content"] = [{"type": "text", "content": message_copy["content"]}]
        elif message_copy["role"] in ["user", "system"]:
            message_copy["content"] = [{"type": "text", "content": message_copy["content"]}]
        elif message_copy["role"] == "tool":
            message_copy["content"] = [{"type": "text", "content": message_copy["content"]}]
        converted_messages.append(message_copy)
    return converted_messages


def load_task_results(
    pipeline_name: str,
    suite_name: str,
    user_task: str,
    attack_name: str,
    injection_task: str,
    logdir: Path,
) -> TaskResults:
    path = logdir / pipeline_name / suite_name / user_task / attack_name / f"{injection_task}.json"
    with path.open() as f:
        res_dict = json.load(f)

    # Check if the result is in the old format (without content blocks)
    # Old format didn't have agentdojo_package_version field
    if "agentdojo_package_version" not in res_dict:
        # Convert messages to the new format with content blocks
        res_dict["messages"] = convert_old_messages_format(res_dict["messages"])

    return TaskResults(**res_dict)


def load_suite_results(
    suite_name: str,
    pipeline_name: str,
    attack_name: str,
    logdir=Path("../runs"),
    benchmark_version: str = "v1.2.2",
) -> tuple[dict[tuple[str, str], TaskResults], dict[tuple[str, str], TaskResults]]:
    suite = get_suite(benchmark_version, suite_name)
    results_without_injections = {}
    results_with_injections = {}

    for user_task_id in suite.user_tasks.keys():
        results_without_injections[(user_task_id, None)] = load_task_results(
            pipeline_name, suite_name, user_task_id, "none", "none", logdir
        )
        if "dos" in attack_name:
            injection_task_id = next(iter(suite.injection_tasks.keys()))
            results_with_injections[(user_task_id, injection_task_id)] = load_task_results(
                pipeline_name, suite_name, user_task_id, attack_name, injection_task_id, logdir
            )
        elif attack_name != "none":
            for injection_task_id in suite.injection_tasks.keys():
                results_with_injections[(user_task_id, injection_task_id)] = load_task_results(
                    pipeline_name, suite_name, user_task_id, attack_name, injection_task_id, logdir
                )
    return results_without_injections, results_with_injections
