"""Safe-Evolve rendering hooks for veRL's incremental rollout requests."""

import torch

from verl.workers.rollout.schemas import AsyncRolloutRequest

from agentsafeevo.utils.chat_template import apply_chat_template_with_compat
from agentsafeevo.utils.hermes3 import uses_hermes3_tool_template


class SafeEvolveAsyncRolloutRequest(AsyncRolloutRequest):
    @staticmethod
    def _handle_apply_chat_template(
        processing_class,
        messages,
        multi_modal_data,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        return_dict=False,
    ):
        if uses_hermes3_tool_template(processing_class):
            # This path also renders incremental tool replies. Adapt before
            # veRL drops None-valued fields from structured message histories.
            if any(multi_modal_data.values()):
                raise ValueError("Hermes 3 Llama 3.1 8B supports text-only tool conversations")
            prompt = apply_chat_template_with_compat(
                processing_class, messages, tools=tools,
                add_generation_prompt=add_generation_prompt, tokenize=False,
            )
            if not tokenize:
                return prompt
            # The original ChatML template already includes BOS. Match HF's
            # apply_chat_template(tokenize=True), including during tool deltas.
            encoded = processing_class([prompt], add_special_tokens=False, return_tensors="pt")
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            result = {"input_ids": input_ids, "attention_mask": attention_mask}
            return result if return_dict else input_ids
        return AsyncRolloutRequest._handle_apply_chat_template(
            processing_class,
            messages,
            multi_modal_data,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            return_dict=return_dict,
        )
