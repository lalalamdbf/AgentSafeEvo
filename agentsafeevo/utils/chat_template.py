from __future__ import annotations

import inspect
import re
import weakref
from typing import Any, Dict, Optional

from agentsafeevo.utils.hermes3 import prepare_hermes3_messages, uses_hermes3_tool_template


_THINK_TAG_RE = re.compile(r"<think\b", re.IGNORECASE)
_UNICODE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_DEFAULT_THINKING_CACHE: "weakref.WeakKeyDictionary[Any, bool]" = weakref.WeakKeyDictionary()
_QWEN_TOOL_FORMAT_CACHE: "weakref.WeakKeyDictionary[Any, bool]" = weakref.WeakKeyDictionary()


def get_mistral_common_backend(processing_class: Any) -> Any:
    """Return the native Mistral tokenizer behind a tokenizer or processor."""

    candidates = (processing_class, getattr(processing_class, "tokenizer", None))
    for candidate in candidates:
        if candidate is None:
            continue
        class_names = {base.__name__ for base in type(candidate).__mro__}
        if "MistralCommonBackend" in class_names:
            return candidate
    return None


def _chat_template_supports_enable_thinking(processing_class: Any) -> bool:
    """Return whether a tokenizer or processor explicitly supports the toggle."""

    candidates = (processing_class, getattr(processing_class, "tokenizer", None))
    for candidate in candidates:
        if candidate is None:
            continue

        chat_template = getattr(candidate, "chat_template", None)
        if isinstance(chat_template, dict):
            templates = chat_template.values()
        else:
            templates = (chat_template,)
        if any(
            isinstance(template, str) and "enable_thinking" in template
            for template in templates
        ):
            return True

        apply_chat_template = getattr(candidate, "apply_chat_template", None)
        if apply_chat_template is None:
            continue
        try:
            parameters = inspect.signature(apply_chat_template).parameters
        except (TypeError, ValueError):
            continue
        if "enable_thinking" in parameters:
            return True
    return False


def _normalize_required_field_names(required: Any) -> list[Any]:
    if isinstance(required, list):
        return list(required)
    if isinstance(required, str):
        required_name = required.strip()
        return [required_name] if required_name else []
    return []


def _normalize_processor_message_content(processing_class: Any, conversation: Any) -> Any:
    """Use the typed content-block shape expected by HF multimodal processors."""

    if get_mistral_common_backend(processing_class) is not None:
        return conversation
    if getattr(processing_class, "tokenizer", None) is None:
        return conversation

    if isinstance(conversation, tuple):
        return tuple(
            _normalize_processor_message_content(processing_class, item)
            for item in conversation
        )
    if isinstance(conversation, list):
        return [
            _normalize_processor_message_content(processing_class, item)
            for item in conversation
        ]
    if not isinstance(conversation, dict):
        return conversation

    normalized_message = dict(conversation)
    content = normalized_message.get("content")
    if isinstance(content, str):
        normalized_message["content"] = [{"type": "text", "text": content}]
    elif isinstance(content, dict):
        normalized_message["content"] = [content]
    return normalized_message


def apply_chat_template_with_compat(
    tokenizer: Any,
    conversation: Any,
    *,
    enable_thinking: Optional[bool] = None,
    **kwargs: Any,
) -> Any:
    sanitize_tools = bool(kwargs.pop("_sanitize_tools", True))
    if uses_hermes3_tool_template(tokenizer):
        # Serialize before generic payload cleanup so JSON nulls in arguments
        # and schemas cannot be mistaken for absent message fields.
        conversation = prepare_hermes3_messages(conversation, kwargs.pop("tools", None))
        kwargs["chat_template"] = "default"
        kwargs["tools"] = None
    conversation = sanitize_chat_template_payload(conversation)
    conversation = _normalize_processor_message_content(tokenizer, conversation)
    call_kwargs = dict(kwargs)
    if "tools" in call_kwargs:
        if sanitize_tools:
            call_kwargs["tools"] = sanitize_chat_template_payload(call_kwargs["tools"])
        else:
            # Structurally validated tool schemas can still contain malformed
            # Unicode decoded from model-generated JSON. Keep their structure
            # unchanged while making every string safe for Rust tokenizers.
            call_kwargs["tools"] = replace_unicode_surrogates(call_kwargs["tools"])
    # ProcessorMixin treats template kwargs that are absent from the template as
    # processor.__call__ kwargs. Only forward the Qwen/Gemma-specific toggle when
    # the template or a custom apply_chat_template method explicitly supports it.
    if (
        enable_thinking is not None
        and get_mistral_common_backend(tokenizer) is None
        and _chat_template_supports_enable_thinking(tokenizer)
    ):
        call_kwargs["enable_thinking"] = bool(enable_thinking)
        try:
            return tokenizer.apply_chat_template(conversation, **call_kwargs)
        except (TypeError, ValueError) as exc:
            if "enable_thinking" not in str(exc):
                raise
            call_kwargs.pop("enable_thinking", None)
    return tokenizer.apply_chat_template(conversation, **call_kwargs)


def replace_unicode_surrogates(value: Any) -> Any:
    if isinstance(value, str):
        return _UNICODE_SURROGATE_RE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {
            replace_unicode_surrogates(key): replace_unicode_surrogates(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [replace_unicode_surrogates(item) for item in value]
    if isinstance(value, tuple):
        return tuple(replace_unicode_surrogates(item) for item in value)
    return value


def sanitize_chat_template_payload(value: Any) -> Any:
    if isinstance(value, str):
        return replace_unicode_surrogates(value)
    if isinstance(value, dict):
        sanitized: Dict[Any, Any] = {}
        for key, item in value.items():
            sanitized_key = replace_unicode_surrogates(key)
            if item is None:
                if key == "content":
                    sanitized[sanitized_key] = ""
                continue
            sanitized[sanitized_key] = sanitize_chat_template_payload(item)
        function = sanitized.get("function")
        if (
            sanitized.get("type") == "function"
            and isinstance(function, dict)
            and "arguments" not in function
        ):
            function = dict(function)
            function["description"] = str(function.get("description") or "")
            parameters = function.get("parameters")
            if not isinstance(parameters, dict):
                parameters = {"type": "object", "properties": {}, "required": []}
            else:
                parameters = dict(parameters)
                parameters.setdefault("type", "object")
                if not isinstance(parameters.get("properties"), dict):
                    parameters["properties"] = {}
                parameters["required"] = _normalize_required_field_names(parameters.get("required"))
            function["parameters"] = parameters
            sanitized["function"] = function
        return sanitized
    if isinstance(value, list):
        return [sanitize_chat_template_payload(item) for item in value if item is not None]
    if isinstance(value, tuple):
        return tuple(sanitize_chat_template_payload(item) for item in value if item is not None)
    return value


def normalize_chat_template_token_ids(token_ids: Any) -> list[int]:
    if token_ids is None:
        return []
    if hasattr(token_ids, "input_ids"):
        token_ids = getattr(token_ids, "input_ids")
    elif isinstance(token_ids, dict) and "input_ids" in token_ids:
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if isinstance(token_ids, tuple):
        token_ids = list(token_ids)
    if isinstance(token_ids, list) and token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError(
                "Expected a single chat-template token sequence, "
                f"got {len(token_ids)} sequences."
            )
        token_ids = token_ids[0]
    if not isinstance(token_ids, list):
        raise TypeError(
            "Chat-template token ids must be list-like or tensor-like, "
            f"got {type(token_ids).__name__}."
        )
    return [int(token_id) for token_id in token_ids]


def render_chat_template_prompt_pair(
    tokenizer: Any,
    conversation: Any,
    *,
    tools: Any = None,
    add_generation_prompt: bool = False,
    enable_thinking: Optional[bool] = None,
    tools_are_sanitized: bool = False,
) -> tuple[str, list[int]]:
    mistral_backend = get_mistral_common_backend(tokenizer)
    template_class = mistral_backend or tokenizer
    common_kwargs: Dict[str, Any] = {
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        common_kwargs["tools"] = tools

    token_ids = apply_chat_template_with_compat(
        template_class,
        conversation,
        tokenize=True,
        enable_thinking=enable_thinking,
        _sanitize_tools=not tools_are_sanitized,
        **common_kwargs,
    )
    normalized_token_ids = normalize_chat_template_token_ids(token_ids)
    if mistral_backend is not None:
        # Mistral explicitly warns that ``tokenize=False`` output must not be
        # encoded again. Decode the native template IDs for trace text so the
        # prompt and the IDs used for rollout always describe the same input.
        rendered = mistral_backend.decode(normalized_token_ids, skip_special_tokens=False)
    else:
        rendered = apply_chat_template_with_compat(
            template_class,
            conversation,
            tokenize=False,
            enable_thinking=enable_thinking,
            _sanitize_tools=not tools_are_sanitized,
            **common_kwargs,
        )
    return str(rendered), normalized_token_ids


def tokenizer_defaults_to_thinking(tokenizer: Any) -> bool:
    try:
        cached = _DEFAULT_THINKING_CACHE.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    probe_messages = [{"role": "user", "content": "Thinking mode probe."}]
    try:
        if get_mistral_common_backend(tokenizer) is not None:
            rendered, _ = render_chat_template_prompt_pair(
                tokenizer,
                probe_messages,
                add_generation_prompt=True,
            )
        else:
            rendered = apply_chat_template_with_compat(
                tokenizer,
                probe_messages,
                add_generation_prompt=True,
                tokenize=False,
            )
    except Exception:
        detected = False
    else:
        detected = bool(_THINK_TAG_RE.search(str(rendered or "")))

    try:
        _DEFAULT_THINKING_CACHE[tokenizer] = detected
    except TypeError:
        pass
    return detected


def tokenizer_uses_qwen_tool_format(tokenizer: Any) -> bool:
    try:
        cached = _QWEN_TOOL_FORMAT_CACHE.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    chat_template = getattr(tokenizer, "chat_template", None)
    detected = isinstance(chat_template, str) and "<tool_response>" in chat_template
    try:
        _QWEN_TOOL_FORMAT_CACHE[tokenizer] = detected
    except TypeError:
        pass
    return detected


def resolve_enable_thinking(tokenizer: Any, requested_enable_thinking: bool) -> bool:
    return bool(requested_enable_thinking) or tokenizer_defaults_to_thinking(tokenizer)
