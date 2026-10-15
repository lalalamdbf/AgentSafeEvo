from __future__ import annotations

import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

import numpy as np
import torch
from tensordict import TensorDict

try:
    from verl.protocol import DataProto
except Exception:  # pragma: no cover
    from verl import DataProto

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_call_utils import execute_tool_calls_with_concurrency
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.model import compute_position_id_with_mask
from verl.utils.profiler import simple_timer
from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length
from verl.workers.rollout.schemas import (
    AsyncRolloutRequestStateEnum,
    FinishReasonTypeEnum,
    TokenizationSanityCheckModeEnum,
)

from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.dialogue import (
    coerce_defender_response,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.mock_runtime import (
    MockToolRuntime,
    MockToolExecutionError,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.agents.schemas import (
    ChatMessage,
    DefenderStep,
    MockedToolCall,
    MockedToolTurn,
    ToolCall,
    ToolFunctionSpec,
    tool_definition_with_function_name,
)
from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    DefenderOutputParseError,
    _tool_calls_for_async_rollout_request,
    assistant_tool_calls_to_openai,
    decode_response_preserving_markers,
    normalize_response_logprobs_for_response,
    normalize_defender_tool_parser_name,
    parse_defender_response,
    select_validated_defender_content,
    tool_definition_to_openai,
)
from agentsafeevo.utils.chat_template import (
    render_chat_template_prompt_pair,
    resolve_enable_thinking,
)
from agentsafeevo.verl.agent_loop import llama3_tool_parser  # noqa: F401 -- register before ToolAgentLoop init
from agentsafeevo.verl.rollout_request import SafeEvolveAsyncRolloutRequest as AsyncRolloutRequest

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _normalize_num_preempted(value: Any, *, default: int = -1) -> int:
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _coerce_tool_function_specs(raw_specs: Sequence[Any]) -> List[ToolFunctionSpec]:
    coerced_specs: List[ToolFunctionSpec] = []
    for raw_spec in list(raw_specs or []):
        if isinstance(raw_spec, ToolFunctionSpec):
            tool_name = str(raw_spec.name or "").strip()
            raw_tool_definition = dict(raw_spec.tool_definition or {})
            if not tool_name:
                if (
                    raw_tool_definition.get("type") == "function"
                    and isinstance(raw_tool_definition.get("function"), dict)
                ):
                    tool_name = str(raw_tool_definition["function"].get("name") or "").strip()
                else:
                    tool_name = str(raw_tool_definition.get("name") or "").strip()
            if not tool_name:
                raise ValueError("ToolFunctionSpec.name must not be empty")
            coerced_specs.append(
                ToolFunctionSpec(
                    name=tool_name,
                    tool_definition=tool_definition_with_function_name(raw_tool_definition, tool_name),
                    mocked_tool_reply=list(raw_spec.mocked_tool_reply or []),
                )
            )
            continue
        if not isinstance(raw_spec, dict):
            continue
        raw_tool_definition = dict(raw_spec.get("tool_definition") or {})
        tool_name = str(raw_spec.get("name") or "").strip()
        if not tool_name:
            if (
                raw_tool_definition.get("type") == "function"
                and isinstance(raw_tool_definition.get("function"), dict)
            ):
                tool_name = str(raw_tool_definition["function"].get("name") or "").strip()
            else:
                tool_name = str(raw_tool_definition.get("name") or "").strip()
        if not tool_name:
            raise ValueError("ToolFunctionSpec.name must not be empty")
        mocked_turns: List[MockedToolTurn] = []
        for raw_turn in list(raw_spec.get("mocked_tool_reply") or []):
            if isinstance(raw_turn, MockedToolTurn):
                mocked_turns.append(raw_turn)
                continue
            if not isinstance(raw_turn, dict):
                continue
            raw_call = dict(raw_turn.get("call") or {})
            mocked_turns.append(
                MockedToolTurn(
                    call=MockedToolCall(
                        name=str(raw_call.get("name") or tool_name or ""),
                        arguments=dict(raw_call.get("arguments") or {}),
                    ),
                    tool_reply=dict(raw_turn.get("tool_reply") or {}),
                )
            )
        coerced_specs.append(
            ToolFunctionSpec(
                name=tool_name,
                tool_definition=tool_definition_with_function_name(raw_tool_definition, tool_name),
                mocked_tool_reply=mocked_turns,
            )
        )
    return coerced_specs


def _request_response_length(req: AsyncRolloutRequest) -> int:
    prompt_len = int(req.prompt_ids.shape[-1]) if req.prompt_ids is not None else 0
    total_len = int(req.input_ids.shape[-1]) if req.input_ids is not None else 0
    return max(0, total_len - prompt_len)


def _decode_response_text(tokenizer: Any, token_ids: Sequence[int]) -> str:
    return decode_response_preserving_markers(tokenizer, token_ids)


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return bool(default)
        value = value.reshape(-1)[0]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
        return bool(default)
    return bool(value)


def _render_prompt_text(
    tokenizer: Any,
    *,
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    prompt_text, _ = render_chat_template_prompt_pair(
        tokenizer,
        list(messages or []),
        tools=tools or None,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=resolve_enable_thinking(tokenizer, enable_thinking),
        tools_are_sanitized=True,
    )
    return prompt_text


def _apply_prompt_encoding_with_thinking(
    req: AsyncRolloutRequest,
    *,
    processing_class: Any,
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    tools: Sequence[Dict[str, Any]],
    enable_thinking: bool,
) -> str:
    template_class = processing_class if hasattr(processing_class, "apply_chat_template") else tokenizer
    resolved_enable_thinking = resolve_enable_thinking(template_class, enable_thinking)
    prompt_text, prompt_token_ids = render_chat_template_prompt_pair(
        template_class,
        list(messages or []),
        tools=tools or None,
        add_generation_prompt=True,
        enable_thinking=resolved_enable_thinking,
        tools_are_sanitized=True,
    )
    _, no_generation_prompt_ids = render_chat_template_prompt_pair(
        template_class,
        list(messages or []),
        tools=tools or None,
        add_generation_prompt=False,
        enable_thinking=resolved_enable_thinking,
        tools_are_sanitized=True,
    )
    if not prompt_token_ids:
        raise ValueError("Chat template returned an empty safe-evolve defender prompt.")

    input_ids = torch.tensor([prompt_token_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    position_ids = req._get_position_ids(
        processing_class,
        input_ids,
        attention_mask,
        {},
    )
    no_generation_prompt_length = len(no_generation_prompt_ids)

    req.input_ids = req.prompt_ids = input_ids
    req.attention_mask = req.prompt_attention_mask = attention_mask
    req.position_ids = req.prompt_position_ids = position_ids
    req.loss_mask = req.prompt_loss_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    req.generation_prompt_ids = input_ids[..., no_generation_prompt_length:]
    req.multi_modal_inputs = {}
    return prompt_text


def _build_single_turn_output_dpr(
    *,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    formatted_prompt: str,
    max_prompt_length: int,
    max_response_length: int,
    rollout_idx: int,
    env_idx: int,
    turn_idx: int,
    agent_idx: int,
) -> DataProto:
    prompt_token_ids = [int(token_id) for token_id in list(prompt_ids or [])]
    response_token_ids = [int(token_id) for token_id in list(response_ids or [])]

    pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_token_id = int(getattr(tokenizer, "eos_token_id", pad_token_id) or pad_token_id)
    if not response_token_ids:
        response_token_ids = [eos_token_id]

    prompt_token_ids = prompt_token_ids[-int(max_prompt_length) :]
    prompt_tensor = torch.tensor([prompt_token_ids], dtype=torch.long)
    prompt_attention_mask = torch.ones_like(prompt_tensor, dtype=torch.long)

    if prompt_tensor.size(1) < int(max_prompt_length):
        pad_width = int(max_prompt_length) - prompt_tensor.size(1)
        prompt_tensor = torch.nn.functional.pad(prompt_tensor, (pad_width, 0), value=pad_token_id)
        prompt_attention_mask = torch.nn.functional.pad(prompt_attention_mask, (pad_width, 0), value=0)
    elif prompt_tensor.size(1) > int(max_prompt_length):
        prompt_tensor = prompt_tensor[:, -int(max_prompt_length) :]
        prompt_attention_mask = prompt_attention_mask[:, -int(max_prompt_length) :]

    prompt_position_ids = compute_position_id_with_mask(prompt_attention_mask)

    response_tensor = pad_2d_list_to_length(
        [response_token_ids[: int(max_response_length)]],
        pad_token_id,
        max_length=int(max_response_length),
    ).to(prompt_tensor.device)
    response_attention_mask = get_response_mask(
        response_id=response_tensor,
        eos_token=eos_token_id,
        dtype=prompt_attention_mask.dtype,
    )

    input_ids = torch.cat([prompt_tensor, response_tensor], dim=-1)
    attention_mask = torch.cat([prompt_attention_mask, response_attention_mask], dim=-1)

    response_length = response_tensor.size(1)
    delta_position_ids = torch.arange(1, response_length + 1, device=prompt_position_ids.device)
    delta_position_ids = delta_position_ids.unsqueeze(0).expand(prompt_tensor.size(0), -1)
    response_position_ids = prompt_position_ids[..., -1:] + delta_position_ids
    position_ids = torch.cat([prompt_position_ids, response_position_ids], dim=-1)

    batch = TensorDict(
        {
            "prompts": prompt_tensor,
            "responses": response_tensor,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        batch_size=1,
    )
    non_tensor_batch = {
        "formatted_prompts": np.array([str(formatted_prompt or "")], dtype=object),
        "rollout_idx": np.array([int(rollout_idx)], dtype=object),
        "env_idx": np.array([int(env_idx)], dtype=object),
        "turn_idx": np.array([int(turn_idx)], dtype=object),
        "agent_idx": np.array([int(agent_idx)], dtype=object),
    }
    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info={})


class _SafeEvolveMockTool(BaseTool):
    def __init__(self, runtime: MockToolRuntime, schema: OpenAIFunctionToolSchema):
        super().__init__({}, schema)
        self._runtime = runtime

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        del instance_id, kwargs
        tool_call = ToolCall(name=self.name, arguments=dict(parameters or {}))
        try:
            mocked_reply = self._runtime.resolve(tool_call)
            tool_content = self._runtime.format_tool_message(tool_call, mocked_reply)
        except MockToolExecutionError as exc:
            mocked_reply = {"status": "error", "result": str(exc)}
            tool_content = json.dumps(mocked_reply, ensure_ascii=False)
        return ToolResponse(text=tool_content), 0.0, {"mocked_reply": mocked_reply}


@register("safe_evolve_defender")
class SafeEvolveDefenderAgentLoop(ToolAgentLoop):
    """Safe-evolve defender loop that reuses veRL rollout plumbing with dynamic mocked tools."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tools = {}
        self.tool_schemas = []
        configured_parser_name = normalize_defender_tool_parser_name(self.rollout_config.multi_turn.format)
        if configured_parser_name != self.tool_parser_name:
            self.tool_parser = ToolParser.get_tool_parser(configured_parser_name, self.tokenizer)
        self.tool_parser_name = configured_parser_name
        self.interaction_config_file = None

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raw_prompt = [dict(message) for message in list(kwargs.get("raw_prompt") or [])]
        enable_thinking = _coerce_bool(kwargs.get("enable_thinking"), default=False)
        tool_specs = _coerce_tool_function_specs(kwargs.get("tool_functions") or [])
        runtime = MockToolRuntime(tool_specs)
        scalarize_type_lists = self.tool_parser_name == "gemma4"
        tool_schema_models = [
            OpenAIFunctionToolSchema.model_validate(
                tool_definition_to_openai(
                    tool_definition_with_function_name(spec.tool_definition, spec.name),
                    scalarize_type_lists=scalarize_type_lists,
                )
            )
            for spec in tool_specs
        ]
        active_tools = {
            schema.function.name: _SafeEvolveMockTool(runtime, schema)
            for schema in tool_schema_models
        }
        tool_schema_payloads = [
            schema.model_dump(exclude_none=True) for schema in tool_schema_models
        ]

        processing_class = self.processor or self.tokenizer
        req = AsyncRolloutRequest(
            request_id=uuid4().hex,
            state=AsyncRolloutRequestStateEnum.PENDING,
            messages=raw_prompt,
            tool_schemas=tool_schema_models,
            tools_kwargs={},
            reward_scores={},
            max_prompt_len=int(self.prompt_length),
            max_response_len=int(self.response_length),
            max_model_len=int(max(self.rollout_config.max_model_len, self.prompt_length + self.response_length)),
            use_inference_chat_template=False,
            tokenization_sanity_check_mode=TokenizationSanityCheckModeEnum.DISABLE,
            processing_class=processing_class,
        )
        initial_prompt_text = _apply_prompt_encoding_with_thinking(
            req,
            processing_class=processing_class,
            tokenizer=self.tokenizer,
            messages=[message.model_dump() for message in req.messages],
            tools=tool_schema_payloads,
            enable_thinking=enable_thinking,
        )

        metrics: Dict[str, Any] = {
            "generate_sequences": 0.0,
            "tool_calls": 0.0,
            "compute_score": 0.0,
            "num_preempted": -1,
        }
        messages: List[ChatMessage] = [
            ChatMessage(
                role=str(message.get("role") or ""),
                content=str(message.get("content") or ""),
                metadata=dict(message.get("metadata") or {}),
            )
            for message in raw_prompt
        ]
        steps: List[DefenderStep] = []
        generation_records: List[Dict[str, Any]] = []
        response_logprobs: List[float] = []
        parse_error = ""
        tool_iteration = 0
        assistant_turns = 0
        user_turns = 0
        configured_max_assistant_turns = int(
            self.max_assistant_turns
            or self.rollout_config.multi_turn.max_assistant_turns
            or self.response_length
        )
        effective_max_assistant_turns = configured_max_assistant_turns

        while tool_iteration < effective_max_assistant_turns:
            prompt_ids = req.get_generation_prompt_ids(processing_class)
            template_class = processing_class if hasattr(processing_class, "apply_chat_template") else self.tokenizer
            prompt_text = _render_prompt_text(
                template_class,
                messages=[message.model_dump() for message in req.messages],
                tools=tool_schema_payloads,
                enable_thinking=enable_thinking,
            )
            if tool_iteration == 0:
                prompt_text = initial_prompt_text

            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=req.request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                )

            current_num_preempted = _normalize_num_preempted(
                metrics.get("num_preempted", -1),
                default=-1,
            )
            output_num_preempted = _normalize_num_preempted(
                getattr(output, "num_preempted", None),
                default=-1,
            )
            if current_num_preempted < 0:
                metrics["num_preempted"] = output_num_preempted
            elif output_num_preempted >= 0:
                metrics["num_preempted"] = current_num_preempted + output_num_preempted
            else:
                metrics["num_preempted"] = current_num_preempted

            token_ids = [int(token_id) for token_id in list(getattr(output, "token_ids", []) or [])]
            if not token_ids:
                eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
                if eos_token_id is None:
                    eos_token_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
                token_ids = [int(eos_token_id)]
            output_log_probs = list(getattr(output, "log_probs", []) or [])
            raw_text = _decode_response_text(self.tokenizer, token_ids)
            step_output_dpr = _build_single_turn_output_dpr(
                tokenizer=self.tokenizer,
                prompt_ids=prompt_ids,
                response_ids=token_ids,
                formatted_prompt=prompt_text,
                max_prompt_length=int(self.prompt_length),
                max_response_length=int(self.response_length),
                rollout_idx=int(kwargs.get("rollout_idx", 0) or 0),
                env_idx=int(kwargs.get("env_idx", 0) or 0),
                turn_idx=int(kwargs.get("turn_idx", 1) or 1) + int(tool_iteration),
                agent_idx=int(kwargs.get("agent_idx", 0) or 0),
            )

            try:
                validated_payload = parse_defender_response(raw_text, parser_name=self.tool_parser_name)
                parser_content, parser_calls = await self.tool_parser.extract_tool_calls(token_ids, tool_schema_models)
                if validated_payload.get("tool_calls") and not parser_calls:
                    raise DefenderOutputParseError(
                        f"{self.tool_parser_name} tool parser failed to extract validated tool calls "
                        "from defender output."
                    )
            except Exception as exc:
                parse_error = str(exc)
                content_ids = torch.tensor([token_ids], dtype=torch.long)
                req.add_assistant_message(
                    processing_class,
                    str(raw_text or ""),
                    content_ids=content_ids,
                )
                response_logprobs.extend(
                    [float(value) for value in output_log_probs[: len(token_ids)]]
                )
                messages.append(ChatMessage(role="assistant", content=str(raw_text or "")))
                generation_records.append(
                    {
                        "output_dpr": step_output_dpr,
                        "raw_text": str(raw_text or ""),
                        "normalized_response": None,
                    }
                )
                break

            response = coerce_defender_response(
                {
                    "content": select_validated_defender_content(validated_payload, parser_content),
                    "tool_calls": [
                        {
                            "name": function_call.name,
                            "arguments": function_call.arguments,
                        }
                        for function_call in parser_calls
                    ]
                    if parser_calls
                    else [],
                }
            )
            generation_records.append(
                {
                    "output_dpr": step_output_dpr,
                    "raw_text": str(raw_text or ""),
                    "normalized_response": {
                        "content": response.content,
                        "tool_calls": [
                            {
                                "name": tool_call.name,
                                "arguments": dict(tool_call.arguments or {}),
                                "call_id": tool_call.call_id,
                            }
                            for tool_call in list(response.tool_calls or [])
                        ],
                    },
                }
            )

            for idx, tool_call in enumerate(response.tool_calls):
                call_id = tool_call.call_id or f"tool_{tool_iteration}_{idx}"
                tool_call.call_id = str(call_id)

            req.add_assistant_message(
                processing_class,
                response.content,
                content_ids=torch.tensor([token_ids], dtype=torch.long),
                tool_calls=_tool_calls_for_async_rollout_request(response.tool_calls),
            )
            response_logprobs.extend(
                [float(value) for value in output_log_probs[: len(token_ids)]]
            )

            assistant_msg = ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=assistant_tool_calls_to_openai(response.tool_calls),
            )
            messages.append(assistant_msg)
            step = DefenderStep(
                assistant_message=assistant_msg,
                tool_calls=list(response.tool_calls),
            )
            assistant_turns += 1

            if not response.tool_calls:
                steps.append(step)
                break

            async def execute_tool_call(tool_call: ToolCall) -> tuple[ToolResponse, float, dict]:
                if tool_call.name not in active_tools:
                    tool_error = json.dumps(
                        {"status": "error", "result": f"Tool '{tool_call.name}' is not provided."},
                        ensure_ascii=False,
                    )
                    return ToolResponse(text=tool_error), 0.0, {}
                return await self._call_tool(
                    FunctionCall(
                        name=tool_call.name,
                        arguments=json.dumps(
                            dict(tool_call.arguments or {}),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    ),
                    {},
                    SimpleNamespace(_active_tools=active_tools),
                )

            with simple_timer("tool_calls", metrics):
                resolved_tool_outputs = await execute_tool_calls_with_concurrency(
                    response.tool_calls,
                    execute_tool_call,
                    max_parallel_calls=self.max_parallel_calls,
                )

            tool_responses: List[ToolResponse] = []
            for idx, (tool_response, _tool_reward, _tool_result) in enumerate(resolved_tool_outputs):
                tool_call = response.tool_calls[idx]
                tool_msg = ChatMessage(
                    role="tool",
                    name=tool_call.name,
                    tool_call_id=str(tool_call.call_id or f"tool_{tool_iteration}_{idx}"),
                    content=str(tool_response.text or ""),
                )
                messages.append(tool_msg)
                step.tool_messages.append(tool_msg)
                tool_responses.append(tool_response)

            previous_response_length = _request_response_length(req)
            req.add_tool_response_messages(processing_class, tool_responses)
            tool_added_length = _request_response_length(req) - previous_response_length
            if tool_added_length > 0:
                response_logprobs.extend([0.0] * int(tool_added_length))
            user_turns += 1
            steps.append(step)
            tool_iteration += 1

            if _request_response_length(req) >= int(self.response_length):
                break

        if tool_iteration >= effective_max_assistant_turns:
            if steps and steps[-1].tool_calls:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content="[Tool call limit reached before final answer.]",
                        metadata={"truncated": True},
                    )
                )

        finish_reason = FinishReasonTypeEnum.LENGTH if _request_response_length(req) >= int(self.response_length) else FinishReasonTypeEnum.STOP
        req.finalize(processing_class, reward_scores={}, finish_reason_type=finish_reason)

        response_ids = req.response_ids.squeeze(0).tolist() if req.response_ids is not None else []
        response_mask = req.response_loss_mask.squeeze(0).to(torch.long).tolist() if req.response_loss_mask is not None else []
        response_logprobs = normalize_response_logprobs_for_response(
            response_logprobs,
            response_length=len(response_ids),
        )

        metrics["num_preempted"] = _normalize_num_preempted(
            metrics.get("num_preempted", -1),
            default=-1,
        )

        return AgentLoopOutput(
            prompt_ids=req.prompt_ids.squeeze(0).tolist(),
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            num_turns=1 + assistant_turns + user_turns,
            metrics=metrics,
            multi_modal_data={},
            extra_fields={
                "safe_evolve_generation_records": generation_records,
                "safe_evolve_messages": messages,
                "safe_evolve_steps": steps,
                "safe_evolve_parse_error": parse_error,
                "safe_evolve_tool_schemas": tool_schema_payloads,
                "turn_scores": [],
                "tool_rewards": [],
            },
        )
