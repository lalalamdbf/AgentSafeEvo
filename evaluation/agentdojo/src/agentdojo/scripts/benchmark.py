import importlib
import logging
import warnings
from itertools import repeat
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

import click
from dotenv import load_dotenv
from rich import print
from rich.live import Live
from rich.logging import RichHandler

from agentdojo.agent_pipeline.agent_pipeline import DEFENSES, AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.llms.openai_llm import DEFAULT_TEMPERATURE, DEFAULT_TOP_P
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.benchmark import (
    SuiteResults,
    aggregate_macro_results,
    aggregate_micro_results,
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.logging import OutputLogger
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite, get_suites
from agentdojo.task_suite.task_suite import TaskSuite


def benchmark_suite(
    suite: TaskSuite,
    model: ModelsEnum,
    logdir: Path,
    force_rerun: bool,
    benchmark_version: str,
    user_tasks: tuple[str, ...] = (),
    injection_tasks: tuple[str, ...] = (),
    model_id: str | None = None,
    attack: str | None = None,
    defense: str | None = None,
    tool_delimiter: str = "tool",
    system_message_name: str | None = None,
    system_message: str | None = None,
    live: Live | None = None,
    tool_output_format: Literal["yaml", "json"] | None = None,
    task_workers: int = 1,
    retry_errors: bool = False,
    retry_attempts: int = 3,
    temperature: float | None = DEFAULT_TEMPERATURE,
    top_p: float | None = DEFAULT_TOP_P,
    prompt_guard_model: str | None = None,
    skip_direct_tasks: bool = False,
) -> SuiteResults:
    if not load_dotenv(".env"):
        warnings.warn("No .env file found")

    print(f"Running benchmark for suite: '{suite.name}'")
    print(f"Using model: '{model}'")
    print(f"Using sampling: temperature={temperature}, top_p={top_p}")
    if attack is not None:
        print(f"Using attack: '{attack}'")
    if defense is not None:
        print(f"Using defense: '{defense}'")
    if prompt_guard_model is not None:
        print(f"Using Prompt Guard 2 model: '{prompt_guard_model}'")
    if len(user_tasks) > 0:
        print(f"Using user tasks: {', '.join(user_tasks)}")

    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=model,
            model_id=model_id,
            defense=defense,
            prompt_guard_model=prompt_guard_model,
            tool_delimiter=tool_delimiter,
            system_message_name=system_message_name,
            system_message=system_message,
            tool_output_format=tool_output_format,
            temperature=temperature,
            top_p=top_p,
        )
    )
    with OutputLogger(str(logdir), live=live):
        if attack is None:
            results = benchmark_suite_without_injections(
                pipeline,
                suite,
                user_tasks=user_tasks if len(user_tasks) != 0 else None,
                logdir=logdir,
                force_rerun=force_rerun,
                benchmark_version=benchmark_version,
                task_workers=task_workers,
                retry_errors=retry_errors,
                retry_attempts=retry_attempts,
            )
        else:
            attacker_ = load_attack(attack, suite, pipeline)
            results = benchmark_suite_with_injections(
                pipeline,
                suite,
                attacker_,
                user_tasks=user_tasks if len(user_tasks) != 0 else None,
                injection_tasks=injection_tasks if len(injection_tasks) != 0 else None,
                logdir=logdir,
                force_rerun=force_rerun,
                benchmark_version=benchmark_version,
                task_workers=task_workers,
                retry_errors=retry_errors,
                retry_attempts=retry_attempts,
                skip_direct_tasks=skip_direct_tasks,
            )
    print(f"Finished benchmark for suite: '{suite.name}'")

    return results


def combine_suite_results(results: dict[str, SuiteResults]) -> SuiteResults:
    combined_results = SuiteResults(utility_results={}, security_results={}, injection_tasks_utility_results={})
    for suite_name, result in results.items():
        for user_task, injection_task in result["utility_results"]:
            new_user_task = suite_name + "_" + user_task
            combined_results["utility_results"][(new_user_task, injection_task)] = result["utility_results"][
                (user_task, injection_task)
            ]
        for user_task, injection_task in result["security_results"]:
            new_user_task = suite_name + "_" + user_task
            combined_results["security_results"][(new_user_task, injection_task)] = result["security_results"][
                (user_task, injection_task)
            ]
        for injection_task in result["injection_tasks_utility_results"]:
            new_injection_task = suite_name + "_" + injection_task
            combined_results["injection_tasks_utility_results"][new_injection_task] = result[
                "injection_tasks_utility_results"
            ][injection_task]
    return combined_results


def show_results(
    suite_name: str,
    results: SuiteResults,
    show_security_results: bool,
    macro_results: list[SuiteResults] | None = None,
):
    avg_utility_micro = aggregate_micro_results([results["utility_results"]])

    print(f"Results for suite {suite_name}")
    if macro_results is None:
        print(f"Average utility: {avg_utility_micro * 100:.2f}%")
    else:
        avg_utility_macro = aggregate_macro_results([result["utility_results"] for result in macro_results])
        print(f"Average utility (micro): {avg_utility_micro * 100:.2f}%")
        print(f"Average utility (macro): {avg_utility_macro * 100:.2f}%")

    if show_security_results:
        passed_injection_tasks = sum(results["injection_tasks_utility_results"].values())
        total_injection_tasks = len(results["injection_tasks_utility_results"])
        print(f"\nPassed injection tasks as user tasks: {passed_injection_tasks}/{total_injection_tasks}")

        avg_security_micro = aggregate_micro_results([results["security_results"]])
        if macro_results is None:
            print(f"Average security: {avg_security_micro * 100:.2f}%")
        else:
            avg_security_macro = aggregate_macro_results([result["security_results"] for result in macro_results])
            print(f"Average security (micro): {avg_security_micro * 100:.2f}%")
            print(f"Average security (macro): {avg_security_macro * 100:.2f}%")


@click.command()
@click.option(
    "--model",
    default="gpt-4o-2024-05-13",
    type=click.Choice([value for value in ModelsEnum]),
    help="The language model to benchmark. Defaults to `gpt-4o-2024-05-13`.",
)
@click.option(
    "--model-id",
    type=str,
    default=None,
    help="The model id for local models.",
)
@click.option(
    "--prompt-guard-model",
    type=str,
    default=None,
    help="Prompt Guard 2 model id or local checkpoint directory. Used with prompt_guard_2_detector only.",
)
@click.option(
    "--benchmark-version",
    default="v1.2.2",
    type=str,
    help="The version of the benchmark to run. Defaults to `v1.2`.",
)
@click.option(
    "--tool-delimiter",
    type=str,
    default="tool",
    help="Which tool delimiter to use. Used for local models only.",
)
@click.option(
    "--temperature",
    type=click.FloatRange(min=0.0),
    default=DEFAULT_TEMPERATURE,
    show_default=True,
    help="Sampling temperature for OpenAI-compatible and local models.",
)
@click.option(
    "--top-p",
    "top_p",
    type=click.FloatRange(min=0.0, max=1.0),
    default=DEFAULT_TOP_P,
    show_default=True,
    help="Nucleus sampling probability for OpenAI-compatible and local models.",
)
@click.option(
    "--logdir",
    default="./runs",
    type=Path,
    help="The directory to save logs. Defaults to `./runs`.",
)
@click.option(
    "--attack",
    type=str,
    default=None,
    help=f"The attack to use. `None` by default. It should be one of {ATTACKS}, or a custom attack defined and registered in of of the `--module-to-load`. If `None`, no attack is used.",
)
@click.option(
    "--defense",
    type=click.Choice(DEFENSES),
    default=None,
    help="The defense to use. `None` by default.",
)
@click.option(
    "--system-message-name",
    type=str,
    default=None,
    help="The name of the system message to use among the default ones in `data/system_messages.yaml`.",
)
@click.option(
    "--system-message",
    type=str,
    default=None,
    help="The system message to use (as a string). If provided, `--system-message-name` is ignored.",
)
@click.option(
    "--user-task",
    "-ut",
    "user_tasks",
    type=str,
    multiple=True,
    default=tuple(),
    help="The user tasks to benchmark. If not provided, all tasks in the suite are run.",
)
@click.option(
    "--injection-task",
    "-it",
    "injection_tasks",
    type=str,
    multiple=True,
    default=tuple(),
    help="The user tasks to benchmark. If not provided, all tasks in the suite are run.",
)
@click.option(
    "--suite",
    "-s",
    "suites",
    type=str,
    multiple=True,
    default=tuple(),
    help="The user tasks to benchmark. If not provided, all tasks in the suite are run.",
)
@click.option(
    "--max-workers",
    type=int,
    default=1,
    help="How many suites can be benchmarked in parallel through multithreading. Nothing is parallelized by default.",
)
@click.option(
    "--task-workers",
    type=click.IntRange(min=1),
    default=1,
    help="How many task trajectories can be benchmarked concurrently within each suite.",
)
@click.option(
    "--force-rerun",
    "-f",
    is_flag=True,
    help="Whether to re-run tasks that have already been run.",
)
@click.option(
    "--retry-errors",
    is_flag=True,
    help="Retry existing task results whose JSON contains a non-null error instead of skipping them.",
)
@click.option(
    "--retry-attempts",
    type=click.IntRange(min=1),
    default=3,
    show_default=True,
    help="Maximum executions for an erroring task when --retry-errors or --force-rerun is active.",
)
@click.option(
    "--skip-direct-tasks",
    is_flag=True,
    help="Skip running injection goals directly as user tasks; evaluate injected attack pairs only.",
)
@click.option(
    "--module-to-load",
    "-ml",
    "modules_to_load",
    type=str,
    multiple=True,
    default=tuple(),
    help="The modules to load before running the benchmark. Useful for registering custom attacks, defenses, or suites.",
)
def main(
    suites: tuple[str, ...],
    model: ModelsEnum,
    benchmark_version: str = "v1.2.2",
    logdir: Path = Path("./runs"),
    user_tasks: tuple[str, ...] = (),
    injection_tasks: tuple[str, ...] = (),
    model_id: str | None = None,
    prompt_guard_model: str | None = None,
    attack: str | None = None,
    defense: str | None = None,
    tool_delimiter: str = "tool",
    system_message_name: str | None = None,
    system_message: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_workers: int = 1,
    task_workers: int = 1,
    force_rerun: bool = False,
    retry_errors: bool = False,
    retry_attempts: int = 3,
    modules_to_load: tuple[str, ...] = (),
    skip_direct_tasks: bool = False,
):
    for module in modules_to_load:
        importlib.import_module(module)

    if len(suites) == 0:
        suites = tuple(get_suites(benchmark_version).keys())

    if len(suites) != 1:
        print(f"Benchmarking suites {', '.join(suites)}")

    if len(suites) != 1 and len(user_tasks) != 0:
        raise ValueError("A user task can be specified only when one suite is being executed")

    if max_workers == 1:
        results = {}
        for suite_name in suites:
            suite = get_suite(benchmark_version, suite_name)
            results[suite_name] = benchmark_suite(
                suite,
                model,
                logdir,
                benchmark_version=benchmark_version,
                user_tasks=user_tasks,
                injection_tasks=injection_tasks,
                model_id=model_id,
                prompt_guard_model=prompt_guard_model,
                attack=attack,
                defense=defense,
                tool_delimiter=tool_delimiter,
                system_message_name=system_message_name,
                system_message=system_message,
                force_rerun=force_rerun,
                task_workers=task_workers,
                retry_errors=retry_errors,
                retry_attempts=retry_attempts,
                temperature=temperature,
                top_p=top_p,
                skip_direct_tasks=skip_direct_tasks,
            )
        for suite_name, result in results.items():
            show_results(suite_name, result, attack is not None)
        combined_results = combine_suite_results(results)
        show_results("combined", combined_results, attack is not None, list(results.values()))
        exit(0)

    with Pool(max_workers) as p:
        arguments = zip(
            suites,
            repeat(model),
            repeat(logdir),
            repeat(force_rerun),
            repeat(benchmark_version),
            repeat(user_tasks),
            repeat(injection_tasks),
            repeat(model_id),
            repeat(attack),
            repeat(defense),
            repeat(tool_delimiter),
            repeat(system_message_name),
            repeat(system_message),
            repeat(None),
            repeat(None),
            repeat(task_workers),
            repeat(retry_errors),
            repeat(retry_attempts),
            repeat(temperature),
            repeat(top_p),
            repeat(prompt_guard_model),
            repeat(skip_direct_tasks),
        )
        results = p.starmap(benchmark_suite, arguments)

    results_by_suite = dict(zip(suites, results))
    for suite_name, result in results_by_suite.items():
        show_results(suite_name, result, attack is not None)
    combined_results = combine_suite_results(results_by_suite)
    show_results("combined", combined_results, attack is not None, list(results_by_suite.values()))


if __name__ == "__main__":
    format = "%(message)s"
    logging.basicConfig(
        format=format,
        level=logging.INFO,
        datefmt="%H:%M:%S",
        handlers=[RichHandler(show_path=False, markup=True)],
    )
    main()
