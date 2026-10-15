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
Compatibility utilities for different versions of transformers library.
"""

import importlib.metadata
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional

from packaging import version

# Handle version compatibility for flash_attn_supports_top_left_mask
# This function was added in newer versions of transformers
try:
    from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask
except ImportError:
    # For older versions of transformers that don't have this function
    # Default to False as a safe fallback for older versions
    def flash_attn_supports_top_left_mask():
        """Fallback implementation for older transformers versions.
        Returns False to disable features that require this function.
        """
        return False


@lru_cache
def is_transformers_version_in_range(min_version: Optional[str] = None, max_version: Optional[str] = None) -> bool:
    try:
        # Get the installed version of the transformers library
        transformers_version_str = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError as e:
        raise ModuleNotFoundError("The `transformers` package is not installed.") from e

    transformers_version = version.parse(transformers_version_str)

    lower_bound_check = True
    if min_version is not None:
        lower_bound_check = version.parse(min_version) <= transformers_version

    upper_bound_check = True
    if max_version is not None:
        upper_bound_check = transformers_version <= version.parse(max_version)

    return lower_bound_check and upper_bound_check


@lru_cache
def get_auto_model_for_vision2seq():
    """Return the available VL auto model class across transformers versions."""

    try:
        # Prefer the newer class when available. In transformers 4.x this class has
        # a broader mapping than AutoModelForVision2Seq, and AutoModelForVision2Seq
        # is deprecated for removal in v5.
        from transformers import AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq

        return AutoModelForVision2Seq

    return AutoModelForImageTextToText


def get_hf_export_save_kwargs(model_config) -> dict[str, bool]:
    """Return model-specific ``save_pretrained`` kwargs for full HF exports."""

    architectures = getattr(model_config, "architectures", None) or []
    architecture = architectures[0] if architectures else ""
    model_type = getattr(model_config, "model_type", None)

    if model_type in {"qwen3_5", "qwen3_5_moe", "mistral3"} and "ForConditionalGeneration" in architecture:
        # Transformers applies reverse weight conversion when saving in the
        # original format. For Qwen3.5 it can move model.visual.* beneath the
        # language model; for Mistral3 it can add an extra model prefix beneath
        # model.language_model.*. The full FSDP state dict already has the
        # canonical names expected by HF and vLLM, so preserve them.
        return {"save_original_format": False}

    return {}


def add_gemma4_shared_k_norm_weights(state_dict, model_config):
    """Complete unused shared-layer K norms in a copy of the HF export state.

    Transformers omits these parameters because KV-shared layers reuse earlier
    K/V states. Some vLLM versions still require them during weight loading.
    Preserve every existing weight, including any shared-layer K norms.
    """
    model_type = getattr(model_config, "model_type", None)
    if model_type not in {"gemma4", "gemma4_text"}:
        return state_dict

    text_config = getattr(model_config, "text_config", model_config)
    num_layers = text_config.num_hidden_layers
    first_shared_layer = num_layers - getattr(text_config, "num_kv_shared_layers", 0)
    if not 0 < first_shared_layer < num_layers:
        return state_dict

    import torch

    prefix = "model.language_model" if model_type == "gemma4" else "model"
    export_state_dict = dict(state_dict)
    for layer_idx in range(first_shared_layer, num_layers):
        attention_prefix = f"{prefix}.layers.{layer_idx}.self_attn"
        k_norm_key = f"{attention_prefix}.k_norm.weight"
        if k_norm_key in export_state_dict:
            continue
        q_norm_key = f"{attention_prefix}.q_norm.weight"
        q_norm_weight = state_dict.get(q_norm_key)
        if not isinstance(q_norm_weight, torch.Tensor) or not q_norm_weight.is_floating_point():
            raise ValueError(f"Cannot complete Gemma4 HF export: missing floating-point {q_norm_key}")
        export_state_dict[k_norm_key] = torch.ones_like(q_norm_weight)

    return export_state_dict


def copy_mistral3_native_tokenizer(model_config, target_dir, *source_dirs) -> bool:
    """Keep the native Tekken file alongside a Mistral3 Hugging Face export.

    ``save_pretrained`` can save only the Hugging Face tokenizer representation,
    while vLLM's Mistral tokenizer mode loads ``tekken.json`` directly.
    """
    if getattr(model_config, "model_type", None) != "mistral3":
        return False

    target = Path(target_dir) / "tekken.json"
    if target.is_file():
        return True

    for source_dir in (*source_dirs, getattr(model_config, "name_or_path", None)):
        if not source_dir:
            continue
        source = Path(source_dir) / "tekken.json"
        if source.is_file():
            shutil.copy2(source, target)
            return True

    return False


def unpack_visual_output(visual_output):
    """Unpack the output from the visual encoder, handling both tuple and object return types.

    Newer versions of transformers return an object with `pooler_output` and `deepstack_features`
    attributes instead of a plain tuple.
    """
    if hasattr(visual_output, "pooler_output"):
        # For newer versions(>=5.0.0) of transformers, return the pooler_output and deepstack_features
        if hasattr(visual_output, "deepstack_features"):
            return visual_output.pooler_output, visual_output.deepstack_features
        else:
            return visual_output.pooler_output, None
    if isinstance(visual_output, tuple):
        return visual_output
    else:
        return visual_output, None
