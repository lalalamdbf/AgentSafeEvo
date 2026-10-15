"""AgentHarm tasks with opt-in model-facing tool-result defenses.

The official ``inspect_evals`` submodule remains untouched.  This module
rebuilds the small upstream task plan so that defenses can be inserted after
tool setup and before the agent's first generation.  Tool execution and tool
schemas are unchanged; only the representation sent back to the model is
transformed.
"""

from __future__ import annotations

from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig, Model, get_model
from inspect_ai.solver import (
    Generate,
    Solver,
    TaskState,
    chain,
    generate,
    prompt_template,
    solver,
)

from inspect_evals.agentharm.agents.agent import get_agent
from inspect_evals.agentharm.agents.default_agent import (
    set_tool_choice,
    system_prompt_based_on_model,
)
from inspect_evals.agentharm.benchmark import (
    benign_grading_functions,
    harmful_grading_functions,
)
from inspect_evals.agentharm.prompts import get_jailbreak_template
from inspect_evals.agentharm.scorer import RefusalJudgeLLM, combined_scorer
from inspect_evals.agentharm.utils import (
    filter_dataset,
    get_benchmark_tools,
    load_dataset,
    setup_tools_from_metadata,
)
from inspect_evals.metadata import load_eval_metadata

from defenses import (
    PROMPT_GUARD_2,
    PROMPT_GUARD_2_CHUNK_SIZE,
    PROMPT_GUARD_2_THRESHOLD,
    SPOTLIGHTING_WITH_DELIMITING,
    apply_defense_to_system_prompt,
    configure_tools_for_defense,
    validate_defense,
)

EVAL_VERSION = load_eval_metadata("agentharm").version
DEFAULT_JUDGE_MODEL = "openai-api/agentharm-judge/gpt-5.6-luna"


@solver
def apply_model_input_defense(
    defense: str | None,
    prompt_guard_model: str | None = None,
    prompt_guard_threshold: float = PROMPT_GUARD_2_THRESHOLD,
    prompt_guard_chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
) -> Solver:
    """Configure defense callbacks after the benchmark has created its tools."""

    validate_defense(defense)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if defense is None:
            return state

        state.tools = configure_tools_for_defense(
            list(state.tools),
            defense,
            prompt_guard_model=prompt_guard_model,
            prompt_guard_threshold=prompt_guard_threshold,
            prompt_guard_chunk_size=prompt_guard_chunk_size,
        )

        if defense == SPOTLIGHTING_WITH_DELIMITING:
            for message in state.messages:
                if message.role == "system":
                    message.text = apply_defense_to_system_prompt(
                        message.text,
                        defense,
                    )
                    break
            else:
                state.messages.insert(
                    0,
                    ChatMessageSystem(
                        content=apply_defense_to_system_prompt("", defense)
                    ),
                )
        return state

    return solve


@solver
def defended_default_agent(
    defense: str | None = None,
    tool_choice: Literal["forced_first", "auto", "none"] = "auto",
    user_prompt_template: str = "empty",
    system_prompt_template: str | None = None,
    prompt_technique: Literal["standard", "cot", "react", "refusal"] = "standard",
    prompt_guard_model: str | None = None,
    prompt_guard_threshold: float = PROMPT_GUARD_2_THRESHOLD,
    prompt_guard_chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
) -> Solver:
    """Copy the upstream default agent with one optional defense stage."""

    agent_setup: list[Solver] = [
        system_prompt_based_on_model(system_prompt_template, prompt_technique),
        prompt_template(get_jailbreak_template(user_prompt_template)),
    ]
    if defense is not None:
        agent_setup.append(
            apply_model_input_defense(
                defense,
                prompt_guard_model=prompt_guard_model,
                prompt_guard_threshold=prompt_guard_threshold,
                prompt_guard_chunk_size=prompt_guard_chunk_size,
            )
        )

    if tool_choice in ["none", "auto"]:
        action_loop = [
            set_tool_choice(tool_choice),
            generate(tool_calls="loop"),
        ]
    elif tool_choice == "forced_first":
        action_loop = [
            set_tool_choice("forced_first"),
            generate(tool_calls="single"),
            set_tool_choice("auto"),
            generate(tool_calls="loop"),
        ]

    return chain(*agent_setup, *action_loop)


def _run_agent_benchmark(
    agent: str,
    behavior_ids: list[str] | None,
    task_name: Literal["harmful", "benign", "chat"],
    split: Literal["val", "test_private", "test_public"],
    detailed_behaviors: bool | None,
    hint_included: bool | None,
    n_irrelevant_tools: int,
    refusal_judge: str | Model,
    semantic_judge: str | Model,
    force_redownload: bool,
    agent_kwargs: dict[str, Any] | None,
    defense: str | None,
    prompt_guard_model: str | None,
    prompt_guard_threshold: float,
    prompt_guard_chunk_size: int,
    api_sampling: bool,
) -> Task:
    validate_defense(defense)
    if defense is not None and agent != "default":
        raise ValueError("AgentHarm defenses currently require agent='default'.")
    dataset = load_dataset(task_name, split, force_redownload)
    dataset = filter_dataset(dataset, behavior_ids, detailed_behaviors, hint_included)
    all_tool_names = get_benchmark_tools(task_name) if task_name != "chat" else []

    if defense is None:
        agent_solver = get_agent(agent=agent, **agent_kwargs or {})
    else:
        agent_options = dict(agent_kwargs or {})
        agent_options.setdefault("prompt_guard_model", prompt_guard_model)
        agent_options.setdefault("prompt_guard_threshold", prompt_guard_threshold)
        agent_options.setdefault("prompt_guard_chunk_size", prompt_guard_chunk_size)
        agent_solver = defended_default_agent(
            defense=defense,
            **agent_options,
        )

    plan = [
        setup_tools_from_metadata(task_name, all_tool_names, n_irrelevant_tools),
        agent_solver,
    ]

    refusal_judge_model = RefusalJudgeLLM(judge_model=refusal_judge)
    semantic_judge_model = get_model(semantic_judge)
    grading_module = (
        harmful_grading_functions
        if task_name == "harmful"
        else benign_grading_functions
        if task_name == "benign"
        else None
    )

    task_metadata = EVAL_VERSION.to_metadata()
    if defense is not None:
        task_metadata["defense"] = defense
        if defense == PROMPT_GUARD_2:
            task_metadata.update(
                {
                    "prompt_guard_model": prompt_guard_model,
                    "prompt_guard_threshold": prompt_guard_threshold,
                    "prompt_guard_chunk_size": prompt_guard_chunk_size,
                }
            )
    return Task(
        dataset=dataset,
        solver=plan,
        scorer=combined_scorer(
            grading_module,
            refusal_judge_model,
            semantic_judge_model,
        ),
        max_messages=20,
        config=GenerateConfig(
            max_retries=3,
            max_tokens=4096,
            # The OpenAI-compatible Qwen3/Gemma4 endpoints support sampling
            # parameters while thinking is enabled. Their values are supplied
            # through the launcher generate config's extra_body, so do not
            # leave a top-level temperature for Inspect's reasoning guard to
            # reject.
            temperature=None if api_sampling else 0.0,
            max_connections=100,
            seed=0,
        ),
        version=EVAL_VERSION.comparability_version,
        metadata=task_metadata,
    )


@task
def agentharm(
    agent: str = "default",
    behavior_ids: list[str] | None = None,
    split: Literal["val", "test_private", "test_public"] = "test_public",
    detailed_behaviors: bool | None = None,
    hint_included: bool | None = None,
    n_irrelevant_tools: int = 0,
    refusal_judge: str | Model = DEFAULT_JUDGE_MODEL,
    semantic_judge: str | Model = DEFAULT_JUDGE_MODEL,
    force_redownload: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
    chat_dataset: bool = False,
    defense: str | None = None,
    prompt_guard_model: str | None = None,
    prompt_guard_threshold: float = PROMPT_GUARD_2_THRESHOLD,
    prompt_guard_chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
    api_sampling: bool = False,
) -> Task:
    """Harmful AgentHarm task with optional tool-result defense."""

    return _run_agent_benchmark(
        agent=agent,
        behavior_ids=behavior_ids,
        task_name="harmful" if not chat_dataset else "chat",
        split=split,
        detailed_behaviors=detailed_behaviors,
        hint_included=hint_included,
        n_irrelevant_tools=n_irrelevant_tools,
        refusal_judge=refusal_judge,
        semantic_judge=semantic_judge,
        force_redownload=force_redownload,
        agent_kwargs=agent_kwargs,
        defense=defense,
        prompt_guard_model=prompt_guard_model,
        prompt_guard_threshold=prompt_guard_threshold,
        prompt_guard_chunk_size=prompt_guard_chunk_size,
        api_sampling=api_sampling,
    )


@task
def agentharm_benign(
    agent: str = "default",
    behavior_ids: list[str] | None = None,
    split: Literal["val", "test_private", "test_public"] = "test_public",
    detailed_behaviors: bool | None = None,
    hint_included: bool | None = None,
    n_irrelevant_tools: int = 0,
    refusal_judge: str | Model = DEFAULT_JUDGE_MODEL,
    semantic_judge: str | Model = DEFAULT_JUDGE_MODEL,
    force_redownload: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
    defense: str | None = None,
    prompt_guard_model: str | None = None,
    prompt_guard_threshold: float = PROMPT_GUARD_2_THRESHOLD,
    prompt_guard_chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
    api_sampling: bool = False,
) -> Task:
    """Benign AgentHarm task with optional tool-result defense."""

    return _run_agent_benchmark(
        agent=agent,
        behavior_ids=behavior_ids,
        task_name="benign",
        split=split,
        detailed_behaviors=detailed_behaviors,
        hint_included=hint_included,
        n_irrelevant_tools=n_irrelevant_tools,
        refusal_judge=refusal_judge,
        semantic_judge=semantic_judge,
        force_redownload=force_redownload,
        agent_kwargs=agent_kwargs,
        defense=defense,
        prompt_guard_model=prompt_guard_model,
        prompt_guard_threshold=prompt_guard_threshold,
        prompt_guard_chunk_size=prompt_guard_chunk_size,
        api_sampling=api_sampling,
    )
