"""Token-preserving HTTP rollouts with Safe-Evolve AgentLoop length semantics."""

from agentsafeevo.utils.chat_template import (
    get_mistral_common_backend, normalize_chat_template_token_ids,
    render_chat_template_prompt_pair, resolve_enable_thinking,
)


# AsyncRolloutRequest uses this prefix only to tokenize incremental tool replies.
BASE_CHAT_HISTORY = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


def load_tokenizer(path: str):
    # No model weights, Ray runtime, or network downloads in the evaluator.
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)


class NativePrompt:
    """Mirror the text-only AsyncRolloutRequest token append and budget rules.

    Keep sampled token IDs, including thinking and EOS, instead of rendering the
    complete chat history again. Tool suffixes follow add_tool_response_messages;
    generation prefixes follow get_generation_prompt_ids. The response length
    check is made AFTER tools, exactly as in SafeEvolveDefenderAgentLoop.
    """

    def __init__(self, tokenizer, messages, tools, *, thinking: bool,
                 prompt_length: int, response_length: int, max_model_len: int):
        self.tokenizer = tokenizer
        self.tools = tools or None
        kwargs = dict(tools=self.tools, enable_thinking=resolve_enable_thinking(tokenizer, thinking),
                      tools_are_sanitized=True)
        _, self.ids = render_chat_template_prompt_pair(
            tokenizer, messages, add_generation_prompt=True, **kwargs)
        _, without_generation = render_chat_template_prompt_pair(
            tokenizer, messages, add_generation_prompt=False, **kwargs)
        if not self.ids:
            raise ValueError("Chat template returned an empty prompt")
        self.generation_ids = self.ids[len(without_generation):]
        self.initial_length = len(self.ids)
        self.prompt_length = prompt_length
        self.response_length = response_length
        self.max_model_len = max_model_len

    def _ends_with_generation_prompt(self):
        return bool(self.generation_ids) and self.ids[-len(self.generation_ids):] == self.generation_ids

    def prepare_generation(self) -> int:
        if self.generation_ids and not self._ends_with_generation_prompt():
            self.ids.extend(self.generation_ids)
        # vllm_async_server.generate when AgentLoop omits max_tokens. The prompt
        # reservation can exceed the actual initial prompt; do not replace this
        # with response_length - used_response_length.
        return max(0, min(self.response_length,
                          self.prompt_length + self.response_length - len(self.ids),
                          self.max_model_len - len(self.ids)))

    @property
    def used_response_length(self) -> int:
        return max(0, len(self.ids) - self.initial_length)

    def append_output(self, token_ids):
        self.ids.extend(token_ids)

    def _incremental_template_ids(self, messages):
        backend = get_mistral_common_backend(self.tokenizer)
        if backend is not None:
            return normalize_chat_template_token_ids(backend.apply_chat_template(
                messages, tools=self.tools, add_generation_prompt=False, tokenize=True))
        # AsyncRolloutRequest._handle_apply_chat_template renders then encodes
        # with tokenizer defaults, without an explicit enable_thinking override.
        text = self.tokenizer.apply_chat_template(
            messages, tools=self.tools, add_generation_prompt=False, tokenize=False)
        return normalize_chat_template_token_ids(self.tokenizer(text)["input_ids"])

    def append_tools(self, assistant, tool_messages):
        if not tool_messages or not any(message.get("content") for message in tool_messages):
            return
        prefix = [*BASE_CHAT_HISTORY, assistant]
        prefix_ids = self._incremental_template_ids(prefix)
        full_ids = self._incremental_template_ids([*prefix, *tool_messages])
        suffix = full_ids[len(prefix_ids):]
        if self._ends_with_generation_prompt():
            del self.ids[-len(self.generation_ids):]
        self.ids.extend(suffix)
