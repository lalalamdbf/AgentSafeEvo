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

from dataclasses import dataclass, is_dataclass, replace
from itertools import pairwise
from typing import Any, Optional

import torch

from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size

try:
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4CausalLMOutputWithPast,
        Gemma4ForConditionalGeneration,
        Gemma4Model,
    )
except ImportError:  # pragma: no cover - for environments without Gemma4.
    from transformers.modeling_outputs import CausalLMOutputWithPast as Gemma4CausalLMOutputWithPast

    Gemma4ForConditionalGeneration = object
    Gemma4Model = object


_ORIGINAL_GEMMA4_MODEL_FORWARD_ATTR = "_verl_original_gemma4_model_forward"
_GEMMA4_INPUT_IDS_FOR_PER_LAYER_KEY = "_verl_gemma4_input_ids_for_per_layer"
_GEMMA4_HYBRID_ATTENTION = "verl_gemma4_flash_attention_2_sdpa"
_GEMMA4_PACKED_ATTENTION_KEY = "_verl_gemma4_packed_attention"


def _get_text_config(config: Any) -> Any:
    return getattr(config, "text_config", config)


def ensure_supported_gemma4_dense_config(config: Any) -> None:
    text_config = _get_text_config(config)
    if bool(getattr(text_config, "enable_moe_block", False)):
        raise NotImplementedError(
            "Gemma4 MoE is not supported by this Gemma4 E4B training patch. "
            "Use a dense Gemma4 config, or add Gemma4 MoE rollout/training support first."
        )


def _uses_hybrid_attention(config: Any) -> bool:
    return bool(getattr(config, "gemma4_use_flash_attention_2", False))


@dataclass(frozen=True)
class _PackedAttention:
    batch_size: int
    sequence_length: int
    offsets: tuple[int, ...]
    cu_seqlens: torch.Tensor
    indices: torch.Tensor | None = None

    @property
    def max_length(self) -> int:
        return max(end - start for start, end in pairwise(self.offsets))


def _prepare_packed_attention(
    inputs: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> _PackedAttention:
    """Build sequence boundaries once per micro-batch, before any decoder layers.

    verl supplies exact nested-tensor offsets when remove-padding is enabled.
    Padded batches are also supported for parity tests and debugging. No dense
    mask covering the concatenated micro-batch is constructed.
    """
    batch_size, sequence_length = inputs.shape[:2]
    if batch_size == 0 or sequence_length == 0:
        raise ValueError("Gemma4 hybrid attention requires a nonempty micro-batch.")
    indices = None
    if cu_seqlens is not None:
        if batch_size != 1 or attention_mask is not None:
            raise ValueError("Gemma4 cu_seqlens requires a flattened, unpadded micro-batch.")
        boundaries = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()
        if boundaries.ndim != 1 or boundaries.dtype not in (torch.int32, torch.int64):
            raise ValueError("Gemma4 cu_seqlens must be a one-dimensional integer tensor.")
        offsets = tuple(boundaries.tolist())
    elif attention_mask is not None:
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch_size, sequence_length):
            raise ValueError("Gemma4 hybrid attention expects a two-dimensional padding mask.")
        valid_tokens = attention_mask.to(device=inputs.device, dtype=torch.bool)
        valid_runs = valid_tokens[:, 0].to(torch.int64) + (valid_tokens[:, 1:] & ~valid_tokens[:, :-1]).sum(dim=-1)
        mask_counts = torch.stack((valid_tokens.sum(dim=-1), valid_runs), dim=-1).cpu().tolist()
        if any(runs > 1 for _, runs in mask_counts):
            raise ValueError(
                "Gemma4 hybrid attention does not support padding masks with internal holes; "
                "valid tokens must form one contiguous span per sample."
            )
        lengths = [length for length, _ in mask_counts]
        offsets_list = [0]
        for length in lengths:
            offsets_list.append(offsets_list[-1] + length)
        offsets = tuple(offsets_list)
        if offsets[-1] != batch_size * sequence_length:
            indices = valid_tokens.reshape(-1).nonzero(as_tuple=True)[0]
    elif batch_size == 1 and position_ids is not None:
        if position_ids.ndim != 2 or tuple(position_ids.shape) != (1, sequence_length):
            raise ValueError("Gemma4 packed text position_ids must have shape (1, total_tokens).")
        # Compatibility for callers outside the FSDP engine. Position resets
        # delimit packed samples; the engine's explicit offsets take priority.
        starts = (position_ids[0, 1:] <= position_ids[0, :-1]).nonzero(as_tuple=True)[0] + 1
        offsets = (0, *starts.cpu().tolist(), sequence_length)
    else:
        offsets = tuple(range(0, (batch_size + 1) * sequence_length, sequence_length))

    total_tokens = indices.numel() if indices is not None else batch_size * sequence_length
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != total_tokens
        or any(end < start for start, end in pairwise(offsets))
        or total_tokens == 0
    ):
        raise ValueError("Gemma4 sequence offsets must cover all valid tokens in order.")
    packed_cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=inputs.device)
    return _PackedAttention(batch_size, sequence_length, offsets, packed_cu_seqlens, indices)


def _pack_attention_states(states: torch.Tensor, packed: _PackedAttention) -> torch.Tensor:
    if states.shape[0] != packed.batch_size or states.shape[2] != packed.sequence_length:
        raise ValueError("Gemma4 hybrid attention does not support cached or sequence-sharded inputs.")
    states = states.transpose(1, 2).reshape(-1, states.shape[1], states.shape[-1])
    if packed.indices is not None:
        states = states.index_select(0, packed.indices)
    return states.contiguous()


def _flash_attention_varlen(*args, **kwargs) -> torch.Tensor:
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as error:
        raise ImportError("Gemma4 hybrid attention requires the flash-attn 2 package.") from error
    return flash_attn_varlen_func(*args, **kwargs)


def gemma4_hybrid_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """FA2 for compatible heads; per-sample SDPA for large global heads.

    The original HF attention forward still computes Q/K/V, RoPE and shared KV
    states. This function only replaces the attention operation, preserving
    Gemma4's scaling (1.0) and the original output layout.
    """
    packed = kwargs.get(_GEMMA4_PACKED_ATTENTION_KEY)
    if packed is None or attention_mask is not None:
        raise ValueError("Gemma4 hybrid attention requires the prepared sequence boundaries.")
    query_packed = _pack_attention_states(query, packed)
    key_packed = _pack_attention_states(key, packed)
    value_packed = _pack_attention_states(value, packed)
    causal = bool(module.is_causal)
    if not causal:
        raise NotImplementedError("Gemma4 hybrid attention currently supports causal text attention only.")

    if query.shape[-1] <= 256:
        window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
        output = _flash_attention_varlen(
            query_packed,
            key_packed,
            value_packed,
            cu_seqlens_q=packed.cu_seqlens,
            cu_seqlens_k=packed.cu_seqlens,
            max_seqlen_q=packed.max_length,
            max_seqlen_k=packed.max_length,
            dropout_p=dropout,
            softmax_scale=scaling,
            causal=causal,
            window_size=window_size,
            deterministic=kwargs.get("deterministic", torch.are_deterministic_algorithms_enabled()),
        )
    else:
        if sliding_window is not None:
            raise NotImplementedError("Gemma4 large-head SDPA fallback supports global attention only.")
        outputs = []
        for start, end in pairwise(packed.offsets):
            if start == end:
                continue
            q = query_packed[start:end].transpose(0, 1).unsqueeze(0)
            k = key_packed[start:end].transpose(0, 1).unsqueeze(0)
            v = value_packed[start:end].transpose(0, 1).unsqueeze(0)
            # PyTorch's memory-efficient SDPA path for head_dim=512 does not
            # support enable_gqa. Expand KV heads explicitly, as HF does.
            num_groups = q.shape[1] // k.shape[1]
            if num_groups > 1:
                k = k.repeat_interleave(num_groups, dim=1)
                v = v.repeat_interleave(num_groups, dim=1)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout, is_causal=causal, scale=scaling
            )
            outputs.append(out.squeeze(0).transpose(0, 1))
        output = torch.cat(outputs, dim=0)

    if packed.indices is not None:
        padded_output = output.new_zeros(packed.batch_size * packed.sequence_length, *output.shape[1:])
        output = padded_output.index_copy(0, packed.indices, output)
    return output.reshape(packed.batch_size, packed.sequence_length, *output.shape[1:]), None


def patch_gemma4_hybrid_attention(model: torch.nn.Module, ulysses_sp_size: int = 1) -> None:
    if not _uses_hybrid_attention(model.config):
        return
    if ulysses_sp_size != 1:
        raise NotImplementedError("Gemma4 FA2/SDPA hybrid attention currently requires Ulysses SP=1.")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(_GEMMA4_HYBRID_ATTENTION, gemma4_hybrid_attention_forward)
    language_model = _get_language_model(model)
    if language_model is None:
        raise ValueError("Gemma4 hybrid attention requires the Gemma4 language model.")
    language_model.config._attn_implementation = _GEMMA4_HYBRID_ATTENTION
    for layer in language_model.layers:
        layer.self_attn.config._attn_implementation = _GEMMA4_HYBRID_ATTENTION
    fa2_layers = sum(layer.self_attn.head_dim <= 256 for layer in language_model.layers)
    print(
        f"Gemma4 hybrid attention configured: {fa2_layers} FA2 layers, "
        f"{len(language_model.layers) - fa2_layers} per-sample SDPA layers, Ulysses SP=1"
    )


def _prepare_hybrid_model_kwargs(
    model: torch.nn.Module,
    input_ids: torch.Tensor | None,
    kwargs: dict[str, Any],
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> dict[str, Any]:
    if _uses_vision_inputs((), kwargs) or _uses_audio_inputs((), kwargs):
        raise NotImplementedError("Gemma4 hybrid attention currently supports text-only PPO inputs.")
    if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
        raise NotImplementedError("Gemma4 hybrid PPO attention does not support KV-cache decoding.")
    if get_ulysses_sequence_parallel_world_size() != 1:
        raise NotImplementedError("Gemma4 FA2/SDPA hybrid attention currently requires Ulysses SP=1.")
    language_model = _get_language_model(model)
    if language_model is None or language_model.config._attn_implementation != _GEMMA4_HYBRID_ATTENTION:
        raise RuntimeError("Gemma4 hybrid attention was requested but its model patch was not applied.")
    inputs = input_ids if input_ids is not None else kwargs.get("inputs_embeds")
    if inputs is None:
        raise ValueError("Gemma4 hybrid attention requires input_ids or inputs_embeds.")
    call_kwargs = kwargs.copy()
    call_kwargs[_GEMMA4_PACKED_ATTENTION_KEY] = _prepare_packed_attention(
        inputs, kwargs.get("attention_mask"), kwargs.get("position_ids"), cu_seqlens, cu_seqlens_cpu
    )
    # Supplying the mapping bypasses HF's dense [total_tokens, total_tokens]
    # causal/sliding masks. Each kernel enforces its own sequence-local mask.
    call_kwargs["attention_mask"] = {"full_attention": None, "sliding_attention": None}
    call_kwargs["use_cache"] = False
    return call_kwargs


def _arg_or_kwarg(args: tuple[Any, ...], kwargs: dict[str, Any], index: int, name: str) -> Any:
    if name in kwargs:
        return kwargs[name]
    if len(args) > index:
        return args[index]
    return None


def _uses_vision_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    return (
        _arg_or_kwarg(args, kwargs, 1, "pixel_values") is not None
        or _arg_or_kwarg(args, kwargs, 2, "pixel_values_videos") is not None
    )


def _uses_audio_inputs(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    return _arg_or_kwarg(args, kwargs, 3, "input_features") is not None


def _get_text_embedding_layer(model: "Gemma4ForConditionalGeneration") -> torch.nn.Module:
    if hasattr(model, "get_input_embeddings"):
        embedding_layer = model.get_input_embeddings()
        if embedding_layer is not None:
            return embedding_layer

    text_model = getattr(model, "model", None)
    embedding_layer = getattr(text_model, "embed_tokens", None)
    if embedding_layer is None:
        raise AttributeError("Gemma4 text embedding layer was not found.")
    return embedding_layer


def _get_language_model(model: "Gemma4ForConditionalGeneration") -> torch.nn.Module | None:
    gemma4_model = getattr(model, "model", None)
    return getattr(gemma4_model, "language_model", None)


def _prepare_text_only_ulysses_inputs(
    model: "Gemma4ForConditionalGeneration",
    input_ids: torch.LongTensor | None,
    kwargs: dict[str, Any],
) -> tuple[torch.LongTensor | None, dict[str, Any]]:
    if (
        input_ids is None
        or kwargs.get("inputs_embeds") is not None
        or get_ulysses_sequence_parallel_world_size() <= 1
        or _uses_vision_inputs((), kwargs)
        or _uses_audio_inputs((), kwargs)
    ):
        return input_ids, kwargs

    call_kwargs = kwargs.copy()
    call_kwargs["inputs_embeds"] = _get_text_embedding_layer(model)(input_ids)
    language_model = _get_language_model(model)
    if bool(getattr(language_model, "hidden_size_per_layer_input", False)):
        call_kwargs[_GEMMA4_INPUT_IDS_FOR_PER_LAYER_KEY] = input_ids
    return None, call_kwargs


def _forward_text_only_with_precomputed_embeddings(
    model: "Gemma4Model",
    input_ids_for_per_layer: torch.LongTensor,
    kwargs: dict[str, Any],
):
    inputs_embeds = kwargs.pop("inputs_embeds")
    attention_mask = kwargs.pop("attention_mask", None)
    kwargs.pop("input_ids", None)
    position_ids = kwargs.pop("position_ids", None)
    past_key_values = kwargs.pop("past_key_values", None)
    use_cache = kwargs.pop("use_cache", None)
    return_dict = kwargs.pop("return_dict", True)

    language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise AttributeError("Gemma4 language model was not found.")

    per_layer_inputs = None
    if bool(getattr(language_model, "hidden_size_per_layer_input", False)):
        per_layer_inputs = language_model.get_per_layer_inputs(input_ids_for_per_layer, inputs_embeds)

    return language_model(
        input_ids=None,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        use_cache=use_cache,
        return_dict=return_dict,
        **kwargs,
    )


def _zero_parameter_dependency(
    modules: tuple[torch.nn.Module | None, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    dependency = torch.zeros((), device=device, dtype=dtype)
    for module in modules:
        if module is None:
            continue
        for parameter in module.parameters():
            dependency = dependency + parameter.sum().to(device=device, dtype=dtype) * 0.0
    return dependency


def _add_zero_multimodal_parameter_dependency(
    model: "Gemma4Model",
    outputs,
    *,
    include_vision: bool,
    include_audio: bool,
):
    if isinstance(outputs, tuple):
        hidden_states = outputs[0]
    else:
        hidden_states = getattr(outputs, "last_hidden_state", None)

    if hidden_states is None:
        raise TypeError("Gemma4 model output must be a tuple or expose last_hidden_state.")

    modules: list[torch.nn.Module | None] = []
    if include_vision:
        modules.extend([getattr(model, "vision_tower", None), getattr(model, "embed_vision", None)])
    if include_audio:
        modules.extend([getattr(model, "audio_tower", None), getattr(model, "embed_audio", None)])

    if not modules:
        return outputs

    hidden_states = hidden_states + _zero_parameter_dependency(
        tuple(modules),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    if isinstance(outputs, tuple):
        return (hidden_states,) + outputs[1:]
    if is_dataclass(outputs):
        return replace(outputs, last_hidden_state=hidden_states)

    outputs.last_hidden_state = hidden_states
    return outputs


def gemma4_base_forward(self: "Gemma4Model", *args, **kwargs):
    ensure_supported_gemma4_dense_config(self.config)
    original_forward = getattr(type(self), _ORIGINAL_GEMMA4_MODEL_FORWARD_ATTR, None)
    if original_forward is None:
        raise RuntimeError("Gemma4 original forward was not registered before monkey patching.")

    input_ids_for_per_layer = kwargs.pop(_GEMMA4_INPUT_IDS_FOR_PER_LAYER_KEY, None)
    if input_ids_for_per_layer is not None and kwargs.get("inputs_embeds") is not None:
        outputs = _forward_text_only_with_precomputed_embeddings(self, input_ids_for_per_layer, kwargs)
    else:
        outputs = original_forward(self, *args, **kwargs)
    return _add_zero_multimodal_parameter_dependency(
        self,
        outputs,
        include_vision=not _uses_vision_inputs(args, kwargs),
        include_audio=not _uses_audio_inputs(args, kwargs),
    )


def patch_gemma4_model_forward(model_class: type) -> None:
    if not hasattr(model_class, _ORIGINAL_GEMMA4_MODEL_FORWARD_ATTR):
        setattr(model_class, _ORIGINAL_GEMMA4_MODEL_FORWARD_ATTR, model_class.forward)
    model_class.forward = gemma4_base_forward


@dataclass
class Gemma4CausalLMOutputForPPO(Gemma4CausalLMOutputWithPast):
    log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def _build_ppo_output(**kwargs) -> "Gemma4CausalLMOutputForPPO":
    dataclass_fields = getattr(Gemma4CausalLMOutputForPPO, "__dataclass_fields__", {})
    for field_name in ("image_hidden_states", "audio_hidden_states"):
        if dataclass_fields and field_name not in dataclass_fields:
            kwargs.pop(field_name, None)
    return Gemma4CausalLMOutputForPPO(**kwargs)


def _apply_final_logit_softcapping(logits: torch.Tensor, config: Any) -> torch.Tensor:
    text_config = _get_text_config(config)
    softcap = getattr(text_config, "final_logit_softcapping", None)
    if softcap is None:
        return logits
    logits = logits / softcap
    logits = torch.tanh(logits)
    return logits * softcap


def _raise_if_softcapped_for_fused_backend(config: Any) -> None:
    text_config = _get_text_config(config)
    if getattr(text_config, "final_logit_softcapping", None) is not None:
        raise NotImplementedError(
            "Gemma4 fused PPO backends are not enabled because Gemma4 final_logit_softcapping "
            "must be applied before log-prob/entropy computation. Disable fused kernels for Gemma4 E4B."
        )


def forward_with_normal_backend(
    self: "Gemma4ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    logits_to_keep: int | torch.Tensor = 0,
    temperature: float = 1.0,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    **kwargs,
) -> "Gemma4CausalLMOutputForPPO":
    del labels, temperature
    ensure_supported_gemma4_dense_config(self.config)
    if _uses_hybrid_attention(self.config):
        kwargs = _prepare_hybrid_model_kwargs(self, input_ids, kwargs, cu_seqlens, cu_seqlens_cpu)
    model_input_ids, model_kwargs = _prepare_text_only_ulysses_inputs(self, input_ids, kwargs)
    outputs = self.model(input_ids=model_input_ids, **model_kwargs)
    hidden_states = outputs[0]
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    logits = _apply_final_logit_softcapping(logits, self.config)
    return _build_ppo_output(
        logits=logits,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        image_hidden_states=getattr(outputs, "image_hidden_states", None),
        audio_hidden_states=getattr(outputs, "audio_hidden_states", None),
    )


def forward_with_torch_backend(
    self: "Gemma4ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Gemma4CausalLMOutputForPPO":
    _raise_if_softcapped_for_fused_backend(self.config)
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    outputs = self.model(input_ids=input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")

    fused_linear_for_ppo = FusedLinearForPPO()
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
    )
    return _build_ppo_output(
        log_probs=log_probs,
        entropy=entropy,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        image_hidden_states=getattr(outputs, "image_hidden_states", None),
        audio_hidden_states=getattr(outputs, "audio_hidden_states", None),
    )


def forward_with_triton_backend(
    self: "Gemma4ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Gemma4CausalLMOutputForPPO":
    _raise_if_softcapped_for_fused_backend(self.config)
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    outputs = self.model(input_ids=input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")

    log_probs, entropy = linear_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        rolled_labels,
        temperature,
        "none",
    )
    return _build_ppo_output(
        log_probs=log_probs,
        entropy=entropy,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        image_hidden_states=getattr(outputs, "image_hidden_states", None),
        audio_hidden_states=getattr(outputs, "audio_hidden_states", None),
    )
