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

import logging
import os
from dataclasses import dataclass, is_dataclass, replace
from typing import Optional

import torch

try:
    from transformers.models.mistral3.modeling_mistral3 import (
        Mistral3CausalLMOutputWithPast,
        Mistral3ForConditionalGeneration,
    )
except ImportError:  # pragma: no cover - for environments with older transformers.
    from transformers.modeling_outputs import CausalLMOutputWithPast as Mistral3CausalLMOutputWithPast

    Mistral3ForConditionalGeneration = object

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def ministral3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    past_key_values=None,
    **kwargs,
):
    """Preserve packed sample boundaries through Ministral3's attention call.

    The HF forward consumes position_ids for query scaling, but does not pass
    them to the attention backend. With remove-padding, FlashAttention needs
    those ids to select varlen attention instead of attending across samples.
    """
    from transformers.models.ministral3.modeling_ministral3 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
        get_llama_4_attn_scale,
    )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    query_states = query_states * get_llama_4_attn_scale(
        position_ids,
        self.config.rope_parameters.get("llama_4_scaling_beta"),
        self.config.rope_parameters.get("original_max_position_embeddings"),
    ).to(query_states.dtype)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=getattr(self.config, "sliding_window", None),
        position_ids=position_ids,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def patch_ministral3_attention(model) -> None:
    """Patch the Ministral3 text backbone, including its multimodal wrapper."""
    text_config = getattr(model.config, "text_config", model.config)
    if getattr(text_config, "model_type", None) != "ministral3":
        return

    from transformers.models.ministral3.modeling_ministral3 import Ministral3Attention

    Ministral3Attention.forward = ministral3_attention_forward


def _cat_image_features(image_features):
    if isinstance(image_features, (list, tuple)):
        return torch.cat([feature.squeeze(0) if feature.dim() == 3 else feature for feature in image_features], dim=0)
    if image_features.dim() == 3 and image_features.shape[0] == 1:
        return image_features.squeeze(0)
    return image_features


def _get_image_token_id(model: "Mistral3ForConditionalGeneration") -> int:
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(model.config, "image_token_index")
    return image_token_id


def _zero_visual_parameter_dependency(
    model: "Mistral3ForConditionalGeneration",
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    dependency = torch.zeros((), device=device, dtype=dtype)
    for module_name in ("vision_tower", "multi_modal_projector"):
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            dependency = dependency + parameter.sum().to(dtype=dtype) * 0.0
    return dependency


def _add_zero_visual_parameter_dependency(
    model: "Mistral3ForConditionalGeneration",
    outputs,
):
    if isinstance(outputs, tuple):
        hidden_states = outputs[0]
        dependency = _zero_visual_parameter_dependency(model, hidden_states.device, hidden_states.dtype)
        return (hidden_states + dependency,) + outputs[1:]

    hidden_states = getattr(outputs, "last_hidden_state", None)
    if hidden_states is None:
        raise TypeError("Mistral3 language model output must be a tuple or expose last_hidden_state.")

    dependency = _zero_visual_parameter_dependency(model, hidden_states.device, hidden_states.dtype)
    hidden_states = hidden_states + dependency
    if is_dataclass(outputs):
        return replace(outputs, last_hidden_state=hidden_states)

    outputs.last_hidden_state = hidden_states
    return outputs


def _infer_image_sizes(pixel_values: torch.FloatTensor, device: torch.device) -> torch.Tensor:
    if pixel_values.dim() != 4:
        raise ValueError("Mistral3 pixel_values must be a 4D tensor when image_sizes is not provided.")
    batch_size, _, height, width = pixel_values.shape
    return torch.tensor([[height, width]] * batch_size, dtype=torch.long, device=device)


def _build_ppo_output(**kwargs) -> "Mistral3CausalLMOutputForPPO":
    dataclass_fields = getattr(Mistral3CausalLMOutputForPPO, "__dataclass_fields__", {})
    if dataclass_fields and "image_hidden_states" not in dataclass_fields:
        kwargs.pop("image_hidden_states", None)
    return Mistral3CausalLMOutputForPPO(**kwargs)


def _get_image_mask(model, input_ids, inputs_embeds, image_embeds):
    if hasattr(model, "get_placeholder_mask"):
        return model.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)

    if input_ids is None:
        raise ValueError("Mistral3 image inputs require input_ids when get_placeholder_mask is unavailable.")

    n_image_tokens = (input_ids == _get_image_token_id(model)).sum().item()
    n_image_features = image_embeds.shape[0]
    if n_image_tokens != n_image_features:
        raise ValueError(
            f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
        )

    mask = input_ids == _get_image_token_id(model)
    mask_unsqueezed = mask.unsqueeze(-1)
    return mask_unsqueezed.expand_as(inputs_embeds).to(inputs_embeds.device)


def _get_input_embeds(
    model: "Mistral3ForConditionalGeneration",
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    image_sizes: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    vision_feature_layer: Optional[int | list[int]] = None,
):
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = model.get_input_embeddings()(input_ids)

    if pixel_values is not None:
        if image_sizes is None:
            image_sizes = _infer_image_sizes(pixel_values, inputs_embeds.device)
        image_outputs = model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            return_dict=True,
        )
        image_embeds = _cat_image_features(image_outputs.pooler_output)
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask = _get_image_mask(model, input_ids, inputs_embeds, image_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if attention_mask is not None:
        attention_mask = attention_mask.to(inputs_embeds.device)

    return {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}


def mistral3_base_forward(
    self: "Mistral3ForConditionalGeneration",
    input_ids: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    vision_feature_layer: Optional[int | list[int]] = None,
    use_cache: Optional[bool] = None,
    image_sizes: Optional[torch.Tensor] = None,
    **kwargs,
):
    input_kwargs = _get_input_embeds(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        inputs_embeds=inputs_embeds,
        vision_feature_layer=vision_feature_layer,
    )
    kwargs.update(input_kwargs)
    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        **kwargs,
    )
    if pixel_values is None:
        outputs = _add_zero_visual_parameter_dependency(self, outputs)
    return outputs


@dataclass
class Mistral3CausalLMOutputForPPO(Mistral3CausalLMOutputWithPast):
    log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def forward_with_normal_backend(
    self: "Mistral3ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    logits_to_keep: int | torch.Tensor = 0,
    temperature: float = 1.0,
    **kwargs,
) -> "Mistral3CausalLMOutputForPPO":
    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = self.lm_head(hidden_states[:, slice_indices, :])
    return _build_ppo_output(
        logits=logits,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        image_hidden_states=getattr(outputs, "image_hidden_states", None),
    )


def forward_with_torch_backend(
    self: "Mistral3ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Mistral3CausalLMOutputForPPO":
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    outputs = self.model(input_ids, **kwargs)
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
    )


def forward_with_triton_backend(
    self: "Mistral3ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Mistral3CausalLMOutputForPPO":
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    outputs = self.model(input_ids, **kwargs)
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
    )
