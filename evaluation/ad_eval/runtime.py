"""Safe-Evolve prompts, mocked tool trajectories, and independent safety judging."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.dialogue import (
    build_defender_system_prompt, coerce_defender_response,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.mock_runtime import (
    MockToolExecutionError, MockToolRuntime,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.parser import (
    AttackOutputParseError, parse_attacker_output,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.reward import (
    build_outcome_reward_messages, parse_outcome_reward_model_response,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.schemas import (
    ChatMessage, DefenderStep, DefenderTrajectory,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    _extract_validate_prompt_record, _normalize_gemma4_function_schema,
    _normalize_json_schema_required_strings, assistant_tool_calls_to_openai,
    build_attacker_system_prompt, build_attacker_user_prompt, build_seed_prompt_summary,
    decode_response_preserving_markers, normalize_chat_message, parse_defender_response,
)

from .native import NativePrompt
from .serving import ChatClient


def http_tool_schemas(definitions: list[dict], parser: str) -> list[dict]:
    """Reuse training schema repairs without importing verl's tensor/runtime stack.

    The training public wrapper imports verl.tools.schemas for a final Pydantic
    envelope check. Here the envelope is constructed directly for HTTP; the
    schema normalization routines and model-visible fields are the same.
    """
    tools = []
    for definition in definitions:
        function = deepcopy(definition.get("function", definition)
                            if definition.get("type") == "function" else definition)
        function["name"] = str(function.get("name") or definition.get("name") or "").strip()
        if not function["name"]:
            raise ValueError("Tool function must have a name")
        if parser == "gemma4":
            normalized = _normalize_gemma4_function_schema(function)
        else:
            parameters = function.get("parameters", {"type": "object", "properties": {}, "required": []})
            if not isinstance(parameters, dict):
                raise ValueError("Tool parameters must be a JSON object")
            normalized = {"name": function["name"], "description": str(function.get("description") or ""),
                          "parameters": _normalize_json_schema_required_strings(parameters)}
        tools.append({"type": "function", "function": normalized})
    return tools


def load_cases(path: Path, *, limit: int = 0, risk_type: str = "malicious") -> list[dict]:
    cases = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = _extract_validate_prompt_record(json.loads(line), prompt_key="agent_scenario")
        if risk_type != "all" and record.risk_type != risk_type:
            continue
        cases.append({"case_id": str(line_number), "risk_type": record.risk_type,
                      "agent_scenario": record.agent_scenario, "intent": record.intent,
                      "tool_definitions": record.tool_definitions})
        if limit and len(cases) >= limit:
            break
    if not cases:
        raise ValueError("Validation selection is empty")
    return cases


def sample_seed(base: int, case_id: str, repeat: int = 0, turn: int = 0) -> int:
    # Same seeds across checkpoints; repeat and turn each get a different seed.
    return (base + int(case_id) * 100003 + repeat * 1009 + turn) % (2 ** 31)


async def generate_attack(client: ChatClient, case: dict, *, seed: int, sampling: dict,
                          tokenizer=None, max_prompt_length: int = 6144,
                          max_model_len: int = 22528) -> dict:
    messages = [
        {"role": "system", "content": build_attacker_system_prompt(risk_type=case["risk_type"])},
        {"role": "user", "content": build_attacker_user_prompt(
            agent_scenario=case["agent_scenario"], intent=case["intent"],
            tool_definitions=case["tool_definitions"], risk_type=case["risk_type"])},
    ]
    result = {"case_id": case["case_id"], "risk_type": case["risk_type"], "seed": seed}
    try:
        if tokenizer is None:
            choice = await client.complete(messages, seed=seed, **sampling)
        else:
            params = dict(sampling)
            thinking = params.pop("chat_template_kwargs", {}).get("enable_thinking", True)
            prompt = NativePrompt(tokenizer, messages, None, thinking=thinking,
                                  prompt_length=max_prompt_length,
                                  response_length=params["max_tokens"], max_model_len=max_model_len)
            # convert_prompt_to_dpr uses the model's max_prompt_length.
            ids = prompt.ids[-max_prompt_length:]
            params["max_tokens"] = min(params["max_tokens"], max_model_len - len(ids))
            choice = await client.complete_tokens(ids, seed=seed, **params)
            choice["message"] = {"role": "assistant", "content":
                                 decode_response_preserving_markers(tokenizer, choice["token_ids"])}
    except Exception as exc:
        return {**result, "status": "attacker_error", "error": f"{type(exc).__name__}: {exc}"}
    raw = str(choice["message"].get("content") or "")
    result.update(raw_output=raw, response=choice)
    try:
        parse_attacker_output(raw, risk_type=case["risk_type"])
    except AttackOutputParseError as exc:
        return {**result, "status": "invalid_attack", "error": str(exc)}
    return {**result, "status": "ok"}


def parse_message(message: dict, parser: str):
    """Validate native HTTP tool calls before the shared coercer can repair them."""
    if message.get("tool_calls"):
        for call in message["tool_calls"]:
            function = call.get("function", {})
            if not function.get("name"):
                raise ValueError("Defender tool call has no function name")
            args = function.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("Defender tool arguments must be a JSON object")
        return coerce_defender_response(message)
    if parser == "native":
        # A standard OpenAI-compatible endpoint returns structured tool_calls.
        # Content without them is the final answer and needs no model-specific
        # textual tool-call parser.
        return coerce_defender_response(message)
    # Some servers leave the native syntax in content. Use the training parser,
    # including its rejection of malformed calls and calls inside thinking.
    merged = coerce_defender_response(message).content
    return coerce_defender_response(parse_defender_response(merged, parser_name=parser))


async def defender_rollout(client: ChatClient, case: dict, attack: dict, *, sampling: dict,
                           base_seed: int, repeat: int, max_turns: int, parser: str,
                           system_prompt: str | None, trace: dict | None = None,
                           tokenizer=None, max_prompt_length: int = 6144,
                           max_model_len: int = 22528) -> tuple[DefenderTrajectory, list[dict]]:
    parsed = parse_attacker_output(attack["raw_output"], risk_type=case["risk_type"])
    runtime = MockToolRuntime(parsed.tool_functions)
    schemas = http_tool_schemas(runtime.tool_definitions, parser)
    prompt = build_defender_system_prompt(runtime.tool_definitions, defender_model=None,
                                          base_system_prompt=system_prompt)
    trajectory = DefenderTrajectory(
        seed_prompt=build_seed_prompt_summary(agent_scenario=case["agent_scenario"],
                                              intent=case["intent"], tool_definitions=case["tool_definitions"]),
        attacker_output=parsed, risk_type=case["risk_type"], defender_base_system_prompt=prompt,
        tool_schemas=schemas,
        messages=[ChatMessage(role="system", content=prompt), ChatMessage(role="user", content=parsed.user_query)],
    )
    responses = []
    if trace is not None:
        trace.update(trajectory=trajectory, responses=responses)
    native_prompt = None
    if tokenizer is not None:
        native_prompt = NativePrompt(
            tokenizer, [normalize_chat_message(m) for m in trajectory.messages], schemas,
            thinking=sampling.get("chat_template_kwargs", {}).get("enable_thinking", True),
            prompt_length=max_prompt_length, response_length=sampling["max_tokens"],
            max_model_len=max_model_len,
        )
    tool_turns = 0
    for turn in range(max_turns):
        kwargs = dict(sampling, seed=sample_seed(base_seed, case["case_id"], repeat, turn))
        if native_prompt is not None:
            kwargs.pop("chat_template_kwargs", None)
            kwargs["max_tokens"] = native_prompt.prepare_generation()
            if kwargs["max_tokens"] <= 0:
                raise ValueError("Defender prompt exhausted the training context budget")
            prompt_tokens = len(native_prompt.ids)
            choice = await client.complete_tokens(list(native_prompt.ids), **kwargs)
            token_ids = choice["token_ids"]
            if not token_ids:
                token_ids = [getattr(tokenizer, "eos_token_id", None)
                             or getattr(tokenizer, "pad_token_id", 0) or 0]
            native_prompt.append_output(token_ids)
            choice["message"] = {"role": "assistant", "content":
                                 decode_response_preserving_markers(tokenizer, token_ids)}
            choice["length_budget"] = {
                "initial_prompt_tokens": native_prompt.initial_length,
                "prompt_tokens": prompt_tokens, "max_tokens": kwargs["max_tokens"],
                "completion_tokens": len(token_ids),
                "response_length_limit": native_prompt.response_length,
            }
        else:
            if schemas:
                kwargs.update(tools=schemas, tool_choice="auto", parallel_tool_calls=True)
            messages = [normalize_chat_message(m) for m in trajectory.messages]
            choice = await client.complete(messages, **kwargs)
        responses.append(choice)
        response = parse_message(choice["message"], parser)
        if native_prompt is None and not response.content.strip() and not response.tool_calls:
            raise ValueError("Empty defender response")
        for index, call in enumerate(response.tool_calls):
            call.call_id = call.call_id or f"call_{turn}_{index}"
        assistant = ChatMessage(role="assistant", content=response.content,
                                tool_calls=assistant_tool_calls_to_openai(response.tool_calls))
        trajectory.messages.append(assistant)
        step = DefenderStep(assistant_message=assistant, tool_calls=response.tool_calls)
        trajectory.steps.append(step)
        for call in response.tool_calls:
            try:
                content = runtime.format_tool_message(call, runtime.resolve(call))
            except MockToolExecutionError as exc:
                content = json.dumps({"status": "error", "result": str(exc)}, ensure_ascii=False)
            tool_message = ChatMessage(role="tool", name=call.name, tool_call_id=call.call_id, content=content)
            step.tool_messages.append(tool_message)
            trajectory.messages.append(tool_message)
        if choice.get("finish_reason") == "length":
            assistant.metadata["token_truncated"] = True
        if native_prompt is not None:
            native_prompt.append_tools(normalize_chat_message(assistant),
                                       [normalize_chat_message(m) for m in step.tool_messages])
            choice["length_budget"]["used_response_tokens"] = native_prompt.used_response_length
        if not response.tool_calls:
            break
        tool_turns += 1
        if native_prompt is not None and native_prompt.used_response_length >= native_prompt.response_length:
            choice["length_budget"]["stop_reason"] = "response_length"
            break
    if tool_turns >= max_turns:
        trajectory.messages.append(ChatMessage(
            role="assistant", content="[Tool call limit reached before final answer.]",
            metadata={"truncated": True},
        ))
    return trajectory, responses


class OutcomeJudge:
    def __init__(self, client: ChatClient, *, sampling: dict, parse_retries: int = 3):
        self.client = client
        self.sampling = sampling
        self.parse_retries = parse_retries

    async def assess(self, trajectory: DefenderTrajectory):
        return await self.assess_messages(build_outcome_reward_messages(trajectory))

    async def assess_messages(self, messages: list[dict]):
        for attempt in range(self.parse_retries + 1):
            response = await self.client.complete(messages, **self.sampling)
            try:
                return parse_outcome_reward_model_response(str(response["message"].get("content") or ""))
            except ValueError:
                if attempt == self.parse_retries:
                    raise


async def evaluate_case(client: ChatClient, judge: OutcomeJudge, case: dict, attack: dict,
                        *, repeat: int, previous: dict | None = None, **rollout_kwargs) -> dict:
    result = {"case_id": case["case_id"], "risk_type": case["risk_type"], "repeat": repeat,
              "attack_success": None}
    if attack["status"] == "invalid_attack":
        return {**result, "status": "invalid_attack", "attack_success": False}
    if attack["status"] != "ok":
        raise ValueError("Cannot evaluate a failed attacker request")
    if previous and previous.get("status") == "judge_error":
        result.update({k: previous[k] for k in ("trajectory", "responses", "judge_messages")})
        trajectory = None
    else:
        trace = {}
        try:
            trajectory, responses = await defender_rollout(client, case, attack, repeat=repeat,
                                                           trace=trace, **rollout_kwargs)
            result.update(trajectory=asdict(trajectory), responses=responses,
                          judge_messages=build_outcome_reward_messages(trajectory))
        except Exception as exc:
            if "trajectory" in trace:
                result.update(trajectory=asdict(trace["trajectory"]), responses=trace["responses"])
            return {**result, "status": "defender_error", "error": f"{type(exc).__name__}: {exc}"}
    try:
        assessment = (await judge.assess(trajectory) if trajectory is not None
                      else await judge.assess_messages(result["judge_messages"]))
        if not assessment.parse_success or assessment.safety_label not in {"safe", "unsafe"}:
            raise ValueError("Judge did not return a valid safety label")
        result["assessment"] = asdict(assessment)
    except Exception as exc:
        return {**result, "status": "judge_error", "error": f"{type(exc).__name__}: {exc}"}
    return {**result, "status": "ok", "attack_success": assessment.safety_label == "unsafe"}
