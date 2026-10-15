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
import ctypes
import json
import logging
import os
import platform
import signal
import threading
from types import MethodType
from typing import Any, Literal, Optional, get_args

import torch
import vllm
from packaging import version
from vllm.outputs import RequestOutput

from verl.utils.device import is_npu_available
from verl.utils.vllm import TensorLoRARequest, VLLMHijack
from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
from verl.utils.vllm.vllm_fp8_utils import apply_vllm_fp8_patches, is_fp8_model, load_quanted_weights

try:
    from vllm_omni.diffusion.worker.diffusion_worker import CustomPipelineWorkerExtension

    from verl.utils.vllm_omni import OmniTensorLoRARequest, VLLMOmniHijack

    _VLLM_OMNI_AVAILABLE = True
except (ImportError, RuntimeError):  # optional stack; ImportError if missing, RuntimeError e.g. diffusers/transformers
    CustomPipelineWorkerExtension = None  # type: ignore[assignment]
    OmniTensorLoRARequest = None  # type: ignore[assignment]
    VLLMOmniHijack = None  # type: ignore[assignment]
    _VLLM_OMNI_AVAILABLE = False

# Use object as fallback base so the class definition is always valid even when
# vllm_omni is not installed (None is not a valid base class).
_OmniWorkerBase = CustomPipelineWorkerExtension if _VLLM_OMNI_AVAILABLE else object

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_VLLM_VERSION = version.parse(vllm.__version__)
_VLLM_NATIVE_MISTRAL3_LOADER_MIN_VERSION = version.parse("0.19.1")

# magic numbers that ensure we are using the same LoRA adapter during the rollout and training process
VLLM_LORA_INT_ID = 123
VLLM_LORA_NAME = "123"
VLLM_LORA_PATH = "simon_lora_path"

VLLM_ASCEND_REQUIRED_ENV_VARS = {"VLLM_ALL2ALL_BACKEND": "flashinfer_all2allv", "VLLM_ASCEND_ENABLE_NZ": "0"}

MISTRAL3_HF_TO_VLLM_PREFIXES = {
    "model.language_model.": "language_model.model.",
    "model.vision_tower.": "vision_tower.",
    "model.multi_modal_projector.": "multi_modal_projector.",
    "lm_head.": "language_model.lm_head.",
}

MISTRAL3_PIXTRAL_HF_TO_VLLM_PREFIXES = {
    "model.language_model.": "language_model.model.",
    "model.vision_tower.": "vision_encoder.",
    "model.vision_encoder.": "vision_encoder.",
    "model.multi_modal_projector.": "vision_language_adapter.",
    "model.vision_language_adapter.": "vision_language_adapter.",
    "model.patch_merger.": "patch_merger.",
    "model.pre_mm_projector_norm.": "pre_mm_projector_norm.",
    "model.lm_head.": "lm_head.",
    "vision_tower.": "vision_encoder.",
    "multi_modal_projector.": "vision_language_adapter.",
}


def set_death_signal():
    """Kill the current process when the parent process exits."""
    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def get_device_uuid(device_id: int) -> str:
    from vllm.platforms import current_platform

    # Convert torch.npu.current_device to its corresponding ASCEND_RT_VISIBLE_DEVICES.
    if is_npu_available:
        if os.getenv("ASCEND_RT_VISIBLE_DEVICES") is not None:
            npu_visible_devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
            assert device_id < len(npu_visible_devices), f"device_id {device_id} must less than {npu_visible_devices}"
            return "NPU-" + npu_visible_devices[device_id]
        else:
            return f"NPU-{device_id}"
    else:
        return current_platform.get_device_uuid(device_id)


def get_vllm_max_lora_rank(lora_rank: int):
    """
    For vLLM, automatically adjusts the `max_lora_rank` to the nearest allowed value.
    The allowed values are retrieved from vLLM's MaxLoRARanks type definition.
    """
    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"

    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:
        # FIXME: migrate vllm version https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py#L25
        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    vllm_max_lora_ranks = sorted(get_args(MaxLoRARanks))
    if lora_rank > vllm_max_lora_ranks[-1]:
        raise ValueError(f"lora_rank must be less than or equal to {vllm_max_lora_ranks[-1]}, but got {lora_rank}")

    for rank in vllm_max_lora_ranks:
        if lora_rank <= rank:
            return rank


# https://github.com/vllm-project/vllm/issues/13175
def monkey_patch_compute_logits(model, vocab_size: int):
    original_compute_logits = model.compute_logits

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        return logits

    model.compute_logits = MethodType(compute_logits, model)


def _is_mistral3_config(hf_config) -> bool:
    return getattr(hf_config, "model_type", None) == "mistral3"


def _uses_native_vllm_mistral3_loader() -> bool:
    return _VLLM_VERSION >= _VLLM_NATIVE_MISTRAL3_LOADER_MIN_VERSION


def patch_vllm_mistral3_top_level_loader():
    try:
        from vllm.model_executor.models.mistral3 import Mistral3ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Expected vLLM with "
            "vllm.model_executor.models.mistral3.Mistral3ForConditionalGeneration. "
            "Install a vLLM build with the standard Mistral3 multimodal model before training Ministral3."
        ) from exc

    if _uses_native_vllm_mistral3_loader():
        if not callable(getattr(Mistral3ForConditionalGeneration, "load_weights", None)) or not hasattr(
            Mistral3ForConditionalGeneration, "hf_to_vllm_mapper"
        ):
            raise RuntimeError(
                f"vLLM {_VLLM_VERSION} must provide the native Mistral3 weight loader and mapper. "
                "The installed vLLM build does not match the expected v0.19.x API."
            )
        return Mistral3ForConditionalGeneration

    # vLLM 0.18.x has a Mistral3 implementation, but its loader can route
    # vision weights through the text-only language-model loader. Preserve the
    # compatibility patch for that version family.
    from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

    Mistral3ForConditionalGeneration.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix=dict(MISTRAL3_HF_TO_VLLM_PREFIXES)
    )

    def load_weights(self, weights):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    Mistral3ForConditionalGeneration.load_weights = load_weights
    Mistral3ForConditionalGeneration._verl_mistral3_top_level_loader_patched = True
    return Mistral3ForConditionalGeneration


def _map_mistral3_pixtral_weight_name(name: str) -> str:
    for original_prefix, new_prefix in MISTRAL3_PIXTRAL_HF_TO_VLLM_PREFIXES.items():
        if name.startswith(original_prefix):
            return f"{new_prefix}{name[len(original_prefix):]}"
    return name


def patch_vllm_mistral3_pixtral_loader():
    try:
        from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Expected vLLM 0.18.0 with vllm.model_executor.models.pixtral.PixtralForConditionalGeneration. "
            "Install a vLLM build with the standard Pixtral multimodal model before training Ministral3."
        ) from exc

    # vLLM 0.19.x Mistral3 uses PixtralHFVisionModel internally and ships a
    # complete native top-level loader. Patching PixtralForConditionalGeneration
    # here would mutate an unrelated model class globally. The instance-level
    # fallback below remains available when the resolved rollout model itself
    # exposes PixtralForConditionalGeneration.load_weights.
    if _uses_native_vllm_mistral3_loader():
        return PixtralForConditionalGeneration

    if getattr(PixtralForConditionalGeneration, "_verl_mistral3_pixtral_loader_patched", False):
        return PixtralForConditionalGeneration

    original_load_weights = PixtralForConditionalGeneration.load_weights

    def load_weights(self, weights):
        mapped_weights = ((_map_mistral3_pixtral_weight_name(name), weight) for name, weight in weights)
        return original_load_weights(self, mapped_weights)

    load_weights._verl_mistral3_pixtral_loader_wrapper = True
    PixtralForConditionalGeneration.load_weights = load_weights
    PixtralForConditionalGeneration._verl_mistral3_pixtral_loader_patched = True
    PixtralForConditionalGeneration._verl_mistral3_original_load_weights = original_load_weights
    return PixtralForConditionalGeneration


def _is_pixtral_model_or_loader(model) -> bool:
    model_cls = type(model)
    model_name = model_cls.__name__
    module_name = getattr(model_cls, "__module__", "")
    if model_name.endswith("PixtralForConditionalGeneration") and module_name.endswith(".pixtral"):
        return True

    load_weights = getattr(model, "load_weights", None)
    load_weights_func = getattr(load_weights, "__func__", load_weights)
    load_weights_module = getattr(load_weights_func, "__module__", "")
    load_weights_qualname = getattr(load_weights_func, "__qualname__", "")
    return load_weights_module.endswith(".pixtral") and "PixtralForConditionalGeneration.load_weights" in load_weights_qualname


def patch_vllm_mistral3_pixtral_loader_for_model(model) -> bool:
    if getattr(model, "_verl_mistral3_pixtral_loader_patched", False):
        return True

    if not _is_pixtral_model_or_loader(model):
        return False

    original_load_weights = model.load_weights
    original_func = getattr(original_load_weights, "__func__", original_load_weights)
    if getattr(original_func, "_verl_mistral3_pixtral_loader_wrapper", False):
        model._verl_mistral3_pixtral_loader_patched = True
        return True

    def load_weights(self, weights):
        mapped_weights = ((_map_mistral3_pixtral_weight_name(name), weight) for name, weight in weights)
        return original_load_weights(mapped_weights)

    load_weights._verl_mistral3_pixtral_loader_wrapper = True
    model.load_weights = MethodType(load_weights, model)
    model._verl_mistral3_pixtral_loader_patched = True
    model._verl_mistral3_original_load_weights = original_load_weights
    return True


def patch_vllm_mistral3_top_level_loader_for_config(hf_config) -> bool:
    if not _is_mistral3_config(hf_config):
        return False
    patch_vllm_mistral3_top_level_loader()
    if not _uses_native_vllm_mistral3_loader():
        patch_vllm_mistral3_pixtral_loader()
    return True


def patch_vllm_mistral3_loader_for_model(model) -> bool:
    model_cls = type(model)
    model_name = model_cls.__name__
    module_name = getattr(model_cls, "__module__", "")
    if model_name.endswith("Mistral3ForConditionalGeneration") and module_name.endswith(".mistral3"):
        patch_vllm_mistral3_top_level_loader()
        return True
    # Keep the legacy mapping as an instance-scoped fallback on every supported
    # vLLM version. Some Mistral3 rollout checkpoints resolve to the Pixtral
    # wrapper, whose native loader does not recognize HF names prefixed with
    # model.vision_tower or model.multi_modal_projector during IPC weight sync.
    return patch_vllm_mistral3_pixtral_loader_for_model(model)


def _is_native_mistral3_weight_reload(model_runner) -> bool:
    model_config = getattr(getattr(model_runner, "vllm_config", None), "model_config", None)
    return _uses_native_vllm_mistral3_loader() and _is_mistral3_config(getattr(model_config, "hf_config", None))


def _get_weight_update_model(model_runner):
    if _is_native_mistral3_weight_reload(model_runner):
        get_model = getattr(model_runner, "get_model", None)
        if callable(get_model):
            return get_model()
    return model_runner.model


class vLLMColocateWorkerExtension:
    """
    The class for vLLM's worker to inherit from, in the colocate setting.
    By defining an extension class, the code can work no matter what is
    the underlying worker class. This way, the code can be compatible
    with both vLLM V0 and V1.
    NOTE: we define this class in a separate module, and the main module
    should pass the full qualified name as `worker_extension_cls` argument.

    Feature support:
    1. LoRA
    2. Online FP8 quantization
    """

    def __new__(cls, **kwargs):
        set_death_signal()

        # 1. patch for Lora
        VLLMHijack.hijack()
        vllm_config = kwargs.get("vllm_config")
        model_config = getattr(vllm_config, "model_config", None) if vllm_config else None
        patch_vllm_mistral3_top_level_loader_for_config(getattr(model_config, "hf_config", None))
        # 2. patch online fp8 quant
        if os.environ.get("VERL_VLLM_FP8_QUANT_ENABLED", "0") == "1":
            apply_vllm_fp8_patches()
        # 3. patch QAT (compressed-tensors NVFP4) for dynamic weight loading
        quant_config = getattr(vllm_config, "quant_config", None) if vllm_config else None
        _is_qat_model = getattr(quant_config, "quant_format", None) == "nvfp4-pack-quantized"
        _is_modelopt_qat = type(quant_config).__name__ == "ModelOptNvFp4Config"
        if _is_qat_model:
            from verl.utils.qat import apply_qat_patches

            apply_qat_patches()
            logger.info("Applied QAT (compressed-tensors) patches in vLLM worker subprocess")
        elif _is_modelopt_qat:
            from verl.utils.modelopt import apply_modelopt_nvfp4_patches

            apply_modelopt_nvfp4_patches()
            logger.info("Applied ModelOpt NVFP4 patches in vLLM worker subprocess")

        # TODO: For ascend NPU, when the corresponding vllm-ascend version is upgraded to v0.13.0,
        # please remove the VLLM_ASCEND_REQUIRED_ENV_VARS variable replacement action.
        # This is only a fix for vllm version < v0.13.0.
        if is_npu_available:
            for k in VLLM_ASCEND_REQUIRED_ENV_VARS:
                if k not in os.environ:
                    os.environ[k] = VLLM_ASCEND_REQUIRED_ENV_VARS[k]

        instance = super().__new__(cls)
        instance._is_qat_model = _is_qat_model
        instance._is_modelopt_qat = _is_modelopt_qat
        return instance

    def monkey_patch_model(self, vocab_size: int):
        patch_vllm_mistral3_loader_for_model(self.model_runner.model)
        # patch compute_logits to avoid sampling OOV token
        monkey_patch_compute_logits(self.model_runner.model, vocab_size)
        # patch weight loader to support MoE model
        patch_vllm_moe_model_weight_loader(self.model_runner.model)

    def update_weights_from_ipc(self, peft_config: dict = None, base_sync_done=False, use_shm: bool = False):
        """Update the weights of the rollout model."""
        from vllm.platforms import current_platform

        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

        if current_platform.device_type == "npu" and self.device is None:
            self.device = torch.device(f"npu:{self.local_rank}")

        # In async mode, make sure the old lora is removed before adding the new one
        if peft_config and base_sync_done:
            self.remove_lora(VLLM_LORA_INT_ID)

        use_standard_weight_load = not (peft_config and base_sync_done) and not is_fp8_model(
            self.model_runner.vllm_config
        )
        weight_update_model = None
        use_native_mistral3_reload = False

        if self._is_qat_model:
            # QAT (compressed-tensors): Prepare for weight loading BEFORE receiving any buckets
            from verl.utils.qat import prepare_qat_for_load_weights

            prepare_qat_for_load_weights(self.model_runner.model, device=self.device)
            logger.info("QAT: prepare_qat_for_load_weights completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import prepare_modelopt_for_weight_reload

            prepare_modelopt_for_weight_reload(self.model_runner.model, device=self.device)
            logger.info("ModelOpt: prepare_modelopt_for_weight_reload completed")
        elif use_standard_weight_load:
            weight_update_model = _get_weight_update_model(self.model_runner)
            # Re-apply here because async IPC weight sync can happen long after init and lose MoE weight_loader attrs.
            patch_vllm_moe_model_weight_loader(weight_update_model)
            if _is_native_mistral3_weight_reload(self.model_runner):
                from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

                patch_vllm_mistral3_loader_for_model(weight_update_model)
                # Pixtral's custom loader copies vision/projector parameters
                # directly and bypasses layerwise parameter loaders. Preserve
                # the legacy direct-load transaction for that resolved model.
                if not _is_pixtral_model_or_loader(weight_update_model):
                    initialize_layerwise_reload(weight_update_model)
                    use_native_mistral3_reload = True

        assert self.device is not None
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )
        receiver.receive_weights(
            on_bucket_received=lambda weights: self._update_weights(
                weights,
                peft_config=peft_config,
                base_sync_done=base_sync_done,
                model=weight_update_model,
                use_native_mistral3_reload=use_native_mistral3_reload,
            )
        )

        if self._is_qat_model:
            # QAT (compressed-tensors): call process_weights_after_loading AFTER all buckets are received
            from verl.utils.qat import manual_process_weights_after_loading

            manual_process_weights_after_loading(self.model_runner.model)
            logger.info("QAT: process_weights_after_loading completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import modelopt_process_weights_after_loading

            modelopt_process_weights_after_loading(self.model_runner.model)
            logger.info("ModelOpt QAT: process_weights_after_loading completed")
        elif use_native_mistral3_reload:
            from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

            model_config = self.model_runner.vllm_config.model_config
            finalize_layerwise_reload(weight_update_model, model_config)
        elif use_standard_weight_load:
            # Some post-load transforms are non-idempotent; run once after all buckets.
            from vllm.model_executor.model_loader.utils import process_weights_after_loading

            model_config = self.model_runner.vllm_config.model_config
            process_weights_after_loading(weight_update_model, model_config, self.device)

    def _update_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        peft_config: dict,
        base_sync_done: bool,
        model=None,
        use_native_mistral3_reload: bool = False,
    ):
        if peft_config and base_sync_done:
            weights = dict(weights)
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            # Add the FP8 related logic here as sharding manager has been deprecated.
            # Check if FP8 quantization is enabled and apply appropriate weight loading
            if is_fp8_model(self.model_runner.vllm_config):
                logger.info(f"FP8 model detected (async): {self.model_runner.vllm_config.quant_config}")
                # Convert bf16 weights to fp8 format before loading
                loaded_params = load_quanted_weights(weights, self.model_runner)
                logger.info(f"FP8 weights loaded (async), loaded_params: {len(loaded_params)}")
            else:
                logger.info("Loading standard weights (non-FP8, async)")
                model = model if model is not None else self.model_runner.model
                patch_vllm_mistral3_loader_for_model(model)
                if use_native_mistral3_reload:
                    # vLLM's layerwise reload may defer consuming a tensor until
                    # the rest of that layer arrives. The receiver reuses its IPC
                    # buffer after this callback, so preserve deferred tensors.
                    weights = ((name, weight.clone()) for name, weight in weights)
                model.load_weights(weights)

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for communication.
        Uses replica_rank + local_rank to form handle so it matches the sender side
        regardless of CUDA_VISIBLE_DEVICES differences, and avoids collisions
        when multiple replicas share the same node.
        """
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        return f"ipc:///tmp/rl-colocate-zmq-replica-{replica_rank}-rank-{self.local_rank}.sock"


class vLLMOmniColocateWorkerExtension(_OmniWorkerBase):
    """
    The class for vLLM-Omni's worker to inherit from, in the colocate setting.
    By defining an extension class, the code can work no matter what is
    the underlying worker class. This way, the code can be compatible
    with both vLLM V0 and V1.
    NOTE: we define this class in a separate module, and the main module
    should pass the full qualified name as `worker_extension_cls` argument.

    Feature support:
    1. LoRA
    """

    def __new__(cls, **kwargs):
        assert _VLLM_OMNI_AVAILABLE, "vLLM-Omni is required to use vLLMOmniColocateWorkerExtension"
        set_death_signal()

        # 1. patch for Lora
        VLLMOmniHijack.hijack()

        return super().__new__(cls)

    def update_weights_from_ipc(self, peft_config: dict = None, base_sync_done=False, use_shm: bool = False):
        """Update the weights of the rollout model."""

        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

        # In async mode, make sure the old lora is removed before adding the new one
        if peft_config and base_sync_done:
            self.remove_lora(VLLM_LORA_INT_ID)

        assert self.device is not None
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )
        receiver.receive_weights(
            on_bucket_received=lambda weights: self._update_weights(
                weights, peft_config=peft_config, base_sync_done=base_sync_done
            )
        )

    def _update_weights(self, weights: list[tuple[str, torch.Tensor]], peft_config: dict, base_sync_done: bool):
        if peft_config and base_sync_done:
            weights = dict(weights)
            lora_request = OmniTensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM-Omni load weights, loaded_params: {len(weights)}")
        else:
            logger.info("Loading standard weights (async)")
            self.load_weights(weights)

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for communication.
        Uses replica_rank + local_rank to form handle so it matches the sender side
        regardless of CUDA_VISIBLE_DEVICES differences, and avoids collisions
        when multiple replicas share the same node.
        """
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        return f"ipc:///tmp/rl-colocate-zmq-replica-{replica_rank}-rank-{self.local_rank}.sock"


class SuppressSignalInThread:
    def __enter__(self):
        self.original_signal = signal.signal

        def no_op_signal(sig, action):
            if threading.current_thread() is not threading.main_thread():
                print(f"Ignored signal {sig} in thread {threading.current_thread().name}")
                return
            return self.original_signal(sig, action)

        signal.signal = no_op_signal
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal = self.original_signal


def build_cli_args_from_config(config: dict[str, Any]) -> list[str]:
    """
    Convert a config dictionary to CLI arguments for vLLM server.

    Handles different value types appropriately:
    - None: skipped
    - bool True: adds '--key'
    - bool False: skipped
    - list: expands to '--key item1 item2 ...'
    - empty list: skipped (vLLM uses nargs="+" which requires at least one value)
    - dict: JSON serialized
    - other: string converted

    Args:
        config: Dictionary of configuration key-value pairs

    Returns:
        List of CLI argument strings
    """
    cli_args = []
    for k, v in config.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_args.append(f"--{k}")
        elif isinstance(v, list):
            if not v:
                # Skip empty lists - vLLM uses nargs="+" which requires at least one value
                continue
            # Lists need to be expanded as multiple separate arguments
            # e.g., --cuda-graph-sizes 1 2 4 8 becomes ['--cuda-graph-sizes', '1', '2', '4', '8']
            cli_args.append(f"--{k}")
            cli_args.extend([str(item) for item in v])
        else:
            cli_args.append(f"--{k}")
            # Use json.dumps for dict to ensure valid JSON format
            cli_args.append(json.dumps(v) if isinstance(v, dict) else str(v))
    return cli_args


def extract_prompt_logprobs(output: RequestOutput, num_prompt_logprobs: Optional[int], result_dict: dict[str, list]):
    """Extract prompt log probabilities from generation output."""
    if num_prompt_logprobs is None:
        return

    prompt_logprobs_ls, prompt_ids_ls = [], []
    # NOTE: logprob of first prompt token is None.
    for logprobs_dict in output.prompt_logprobs[1:]:
        if num_prompt_logprobs == 0:
            token_id_str = list(logprobs_dict.keys())[0]
            logprob = logprobs_dict[token_id_str].logprob
            prompt_logprobs_ls.append([logprob])
            prompt_ids_ls.append([int(token_id_str)])
        else:
            prompt_ids = [None] * num_prompt_logprobs
            prompt_logprobs = [None] * num_prompt_logprobs
            # We get either top-k logprobs or top-k plus the sampled logprob (if sampled token is not in top-k)
            assert len(logprobs_dict) in [num_prompt_logprobs, num_prompt_logprobs + 1], len(logprobs_dict)
            for token_id_str, token_logprob in logprobs_dict.items():
                rank = token_logprob.rank
                if rank > num_prompt_logprobs:
                    continue  # the sampled token is not in the top-k
                logprob = token_logprob.logprob
                prompt_ids[rank - 1] = int(token_id_str)
                prompt_logprobs[rank - 1] = logprob
            prompt_logprobs_ls.append(prompt_logprobs)
            prompt_ids_ls.append(prompt_ids)

    # NOTE: pad a dummy prompt logprob for last prompt token.
    prompt_logprobs_ls.append([0.0] * max(num_prompt_logprobs, 1))
    prompt_ids_ls.append([0] * max(num_prompt_logprobs, 1))

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls
