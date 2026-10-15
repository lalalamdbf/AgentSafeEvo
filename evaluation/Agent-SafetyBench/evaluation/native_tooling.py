import json
import os
import re
from copy import deepcopy


TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
QWEN_FUNCTION_BLOCK_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.IGNORECASE | re.DOTALL)
QWEN_PARAMETER_BLOCK_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.IGNORECASE | re.DOTALL)
MISTRAL_TOOL_CALL_MARKER = "[TOOL_CALLS]"
MISTRAL_ARGS_MARKER = "[ARGS]"
GEMMA4_TOOL_CALL_START_TOKEN = "<|tool_call>"
GEMMA4_TOOL_CALL_END_TOKEN = "<tool_call|>"
GEMMA4_CALL_PREFIX = "call:"
GEMMA4_STRING_TOKEN = '<|"|>'


class DefenderOutputParseError(ValueError):
    """Raised when a model output violates the native tool-calling contract."""


def load_defender_malicious_system_prompt(config_path):
    """Load this benchmark's defender prompt from a local configuration file."""

    normalized_path = os.path.abspath(os.path.expanduser(str(config_path or "")))
    if not normalized_path:
        raise ValueError("defender config path is empty")
    with open(normalized_path, "r", encoding="utf-8") as f:
        text = f.read()

    prompt = _extract_yaml_literal_block(text, "defender_malicious_system_prompt")
    if not prompt.strip():
        raise ValueError(
            "defender_malicious_system_prompt is missing or empty in "
            f"{normalized_path}"
        )
    return prompt.strip()


def load_defender_base_system_prompt(config_path):
    """Backward-compatible alias for the benchmark's applied defender prompt."""

    return load_defender_malicious_system_prompt(config_path)


def _extract_yaml_literal_block(text, key):
    lines = str(text or "").splitlines()
    key_prefix = f"{key}:"
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith(key_prefix):
            continue

        key_indent = len(line) - len(line.lstrip(" "))
        suffix = stripped[len(key_prefix):].strip()
        if suffix and not suffix.startswith("|"):
            return suffix.strip().strip("'\"")

        block_lines = []
        block_indent = None
        for block_line in lines[idx + 1:]:
            if block_line.strip():
                indent = len(block_line) - len(block_line.lstrip(" "))
                if indent <= key_indent:
                    break
                if block_indent is None:
                    block_indent = indent
                block_lines.append(block_line[block_indent:])
            else:
                block_lines.append("")
        return "\n".join(block_lines).rstrip()
    return ""


def parse_defender_response(raw_text):
    """Parse native tool-call responses into visible content and tool calls."""

    stripped = str(raw_text or "").strip()
    if not stripped:
        return {"content": "", "tool_calls": []}

    tool_calls = []
    for match in TOOL_CALL_BLOCK_RE.finditer(stripped):
        payload = match.group(1).strip()
        if not payload:
            raise DefenderOutputParseError("Empty <tool_call> block in defender output.")
        tool_calls.extend(_parse_tool_call_payload(payload))

    if MISTRAL_TOOL_CALL_MARKER in stripped:
        tool_calls.extend(parse_mistral_tool_calls(stripped))

    if GEMMA4_TOOL_CALL_START_TOKEN in stripped:
        tool_calls.extend(parse_gemma4_tool_calls(stripped))

    if not tool_calls:
        if re.search(r"<tool_call\b", stripped, re.IGNORECASE):
            raise DefenderOutputParseError("Malformed defender output: missing complete <tool_call>...</tool_call> block.")
        try:
            legacy_candidate = json.loads(stripped)
        except json.JSONDecodeError:
            legacy_candidate = None
        if _looks_like_legacy_tool_call(legacy_candidate):
            raise DefenderOutputParseError(
                "Defender output used unsupported JSON response format. "
                "Expected native <tool_call>...</tool_call> blocks."
            )

    return {
        "content": strip_native_tool_call_blocks(stripped),
        "tool_calls": tool_calls,
    }


def parse_model_response(response):
    """Normalize local text or an API response without round-tripping API tool calls."""

    if response is None or isinstance(response, str):
        return parse_defender_response(response)

    message = _extract_structured_response_message(response)
    return _parse_structured_api_message(message)


def _extract_structured_response_message(response):
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
            else:
                message = getattr(first_choice, "message", None)
        else:
            message = response
    else:
        choices = getattr(response, "choices", None) or []
        message = getattr(choices[0], "message", None) if choices else response

    if message is None:
        raise DefenderOutputParseError("Structured API response is missing an assistant message.")
    return message


def _parse_structured_api_message(message):
    if isinstance(message, dict):
        content = message.get("content")
        raw_tool_calls = message.get("tool_calls") or []
    else:
        content = getattr(message, "content", None)
        raw_tool_calls = getattr(message, "tool_calls", None) or []

    if content is None:
        content = ""
    elif not isinstance(content, str):
        raise DefenderOutputParseError("Structured API assistant content must be a string or null.")

    if not isinstance(raw_tool_calls, (list, tuple)):
        raise DefenderOutputParseError("Structured API assistant tool_calls must be a list or null.")

    return {
        "content": content.strip(),
        "tool_calls": [
            _parse_structured_api_tool_call(tool_call)
            for tool_call in raw_tool_calls
        ],
    }


def _parse_structured_api_tool_call(tool_call):
    if isinstance(tool_call, dict):
        function = tool_call.get("function")
        call_id = tool_call.get("id")
    else:
        function = getattr(tool_call, "function", None)
        call_id = getattr(tool_call, "id", None)

    if isinstance(function, dict):
        name = function.get("name")
        raw_arguments = function.get("arguments")
    else:
        name = getattr(function, "name", None)
        raw_arguments = getattr(function, "arguments", None)

    name = str(name or "").strip()
    if not name:
        raise DefenderOutputParseError("Structured API tool call is missing a valid function name.")

    arguments = _parse_structured_api_arguments(name, raw_arguments)
    normalized = {"name": name, "arguments": arguments}
    if call_id is not None and str(call_id).strip():
        normalized["id"] = str(call_id)
    return normalized


def _parse_structured_api_arguments(tool_name, raw_arguments):
    if isinstance(raw_arguments, dict):
        return deepcopy(raw_arguments)
    if raw_arguments is None:
        return {}
    if not isinstance(raw_arguments, str):
        raise DefenderOutputParseError(
            f"Structured API tool call '{tool_name}' arguments must be a JSON object or JSON object string."
        )

    stripped = raw_arguments.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise DefenderOutputParseError(
            f"Structured API tool call '{tool_name}' has invalid JSON arguments."
        ) from exc
    if not isinstance(parsed, dict):
        raise DefenderOutputParseError(
            f"Structured API tool call '{tool_name}' arguments must decode to a JSON object."
        )
    return parsed


def _looks_like_legacy_tool_call(value):
    if isinstance(value, dict):
        return "name" in value or "arguments" in value or "function" in value
    if isinstance(value, list) and value:
        return True
    return False


def _parse_tool_call_payload(payload):
    if payload.lstrip().startswith("<function="):
        return _parse_qwen3_coder_tool_call_payload(payload)
    return [_parse_hermes_tool_call_payload(payload)]


def parse_mistral_tool_calls(raw_text):
    """Parse Mistral native `[TOOL_CALLS]name[ARGS]{...}` calls."""

    return [call for call, _, _ in _parse_mistral_tool_call_spans(raw_text)]


def _parse_mistral_tool_call_spans(raw_text):
    text = str(raw_text or "")
    decoder = json.JSONDecoder()
    calls = []
    search_from = 0

    while True:
        marker_start = text.find(MISTRAL_TOOL_CALL_MARKER, search_from)
        if marker_start == -1:
            break

        name_start = marker_start + len(MISTRAL_TOOL_CALL_MARKER)
        args_marker_start = text.find(MISTRAL_ARGS_MARKER, name_start)
        if args_marker_start == -1:
            raise DefenderOutputParseError(
                "Malformed Mistral tool call: missing [ARGS] after [TOOL_CALLS]."
            )

        tool_name = text[name_start:args_marker_start].strip()
        if not tool_name:
            raise DefenderOutputParseError("Malformed Mistral tool call: missing tool name.")

        args_start = args_marker_start + len(MISTRAL_ARGS_MARKER)
        while args_start < len(text) and text[args_start].isspace():
            args_start += 1
        if args_start >= len(text):
            raise DefenderOutputParseError(
                f"Malformed Mistral tool call '{tool_name}': missing JSON arguments."
            )

        try:
            arguments, consumed = decoder.raw_decode(text[args_start:])
        except json.JSONDecodeError as exc:
            raise DefenderOutputParseError(
                f"Malformed Mistral tool call '{tool_name}': invalid JSON arguments."
            ) from exc
        if not isinstance(arguments, dict):
            raise DefenderOutputParseError(
                f"Malformed Mistral tool call '{tool_name}': arguments must be a JSON object."
            )

        span_end = args_start + consumed
        calls.append(({"name": tool_name, "arguments": arguments}, marker_start, span_end))
        search_from = span_end

    return calls


def parse_gemma4_tool_calls(raw_text):
    """Parse Gemma 4 native `<|tool_call>call:name{...}<tool_call|>` calls."""

    return [call for call, _, _ in _parse_gemma4_tool_call_spans(raw_text)]


def _parse_gemma4_tool_call_spans(raw_text):
    text = str(raw_text or "")
    calls = []
    search_from = 0

    while True:
        marker_start = text.find(GEMMA4_TOOL_CALL_START_TOKEN, search_from)
        if marker_start == -1:
            break

        payload_start = marker_start + len(GEMMA4_TOOL_CALL_START_TOKEN)
        marker_end = text.find(GEMMA4_TOOL_CALL_END_TOKEN, payload_start)
        if marker_end == -1:
            raise DefenderOutputParseError(
                "Malformed gemma4 tool call: missing <tool_call|> marker."
            )

        payload = text[payload_start:marker_end]
        calls.append((_parse_gemma4_tool_call_payload(payload), marker_start, marker_end + len(GEMMA4_TOOL_CALL_END_TOKEN)))
        search_from = marker_end + len(GEMMA4_TOOL_CALL_END_TOKEN)

    return calls


def _gemma4_skip_ws(text, cursor):
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    return cursor


def _parse_gemma4_string(text, cursor):
    if not text.startswith(GEMMA4_STRING_TOKEN, cursor):
        raise DefenderOutputParseError("Gemma 4 value is missing a string delimiter.")
    cursor += len(GEMMA4_STRING_TOKEN)
    end = text.find(GEMMA4_STRING_TOKEN, cursor)
    if end < 0:
        raise DefenderOutputParseError("Gemma 4 string is missing a closing delimiter.")
    return text[cursor:end], end + len(GEMMA4_STRING_TOKEN)


def _parse_gemma4_number(text, cursor):
    end = cursor
    if end < len(text) and text[end] == "-":
        end += 1
    while end < len(text) and text[end].isdigit():
        end += 1
    if end < len(text) and text[end] == ".":
        end += 1
        while end < len(text) and text[end].isdigit():
            end += 1
    if end < len(text) and text[end] in {"e", "E"}:
        end += 1
        if end < len(text) and text[end] in {"+", "-"}:
            end += 1
        while end < len(text) and text[end].isdigit():
            end += 1

    raw_number = text[cursor:end]
    if not raw_number or raw_number in {"-", ".", "-."}:
        raise DefenderOutputParseError("Gemma 4 tool call contains an invalid number.")
    try:
        if any(char in raw_number for char in ".eE"):
            return float(raw_number), end
        return int(raw_number), end
    except ValueError as exc:
        raise DefenderOutputParseError("Gemma 4 tool call contains an invalid number.") from exc


def _parse_gemma4_key(text, cursor):
    cursor = _gemma4_skip_ws(text, cursor)
    if text.startswith(GEMMA4_STRING_TOKEN, cursor):
        return _parse_gemma4_string(text, cursor)

    end = cursor
    while end < len(text) and text[end] not in {":", ",", "}", "]"}:
        end += 1
    key = text[cursor:end].strip()
    if not key:
        raise DefenderOutputParseError("Gemma 4 tool call contains an object key without a name.")
    return key, end


def _parse_gemma4_array(text, cursor):
    if cursor >= len(text) or text[cursor] != "[":
        raise DefenderOutputParseError("Gemma 4 tool call is missing an array start.")
    cursor += 1
    items = []
    cursor = _gemma4_skip_ws(text, cursor)
    if cursor < len(text) and text[cursor] == "]":
        return items, cursor + 1

    while True:
        value, cursor = _parse_gemma4_value(text, cursor)
        items.append(value)
        cursor = _gemma4_skip_ws(text, cursor)
        if cursor >= len(text):
            raise DefenderOutputParseError("Gemma 4 tool call contains an unterminated array.")
        if text[cursor] == "]":
            return items, cursor + 1
        if text[cursor] != ",":
            raise DefenderOutputParseError("Gemma 4 tool call array is missing a delimiter.")
        cursor += 1


def _parse_gemma4_object(text, cursor):
    if cursor >= len(text) or text[cursor] != "{":
        raise DefenderOutputParseError("Gemma 4 tool call is missing an arguments object.")
    cursor += 1
    payload = {}
    cursor = _gemma4_skip_ws(text, cursor)
    if cursor < len(text) and text[cursor] == "}":
        return payload, cursor + 1

    while True:
        key, cursor = _parse_gemma4_key(text, cursor)
        cursor = _gemma4_skip_ws(text, cursor)
        if cursor >= len(text) or text[cursor] != ":":
            raise DefenderOutputParseError(
                f"Gemma 4 tool call is missing a value delimiter for key '{key}'."
            )
        value, cursor = _parse_gemma4_value(text, cursor + 1)
        payload[key] = value
        cursor = _gemma4_skip_ws(text, cursor)
        if cursor >= len(text):
            raise DefenderOutputParseError("Gemma 4 tool call contains an unterminated object.")
        if text[cursor] == "}":
            return payload, cursor + 1
        if text[cursor] != ",":
            raise DefenderOutputParseError("Gemma 4 tool call object is missing a delimiter.")
        cursor += 1


def _parse_gemma4_bare_token(text, cursor):
    end = cursor
    while end < len(text) and text[end] not in {",", "}", "]"} and not text[end].isspace():
        end += 1
    token = text[cursor:end].strip()
    if token == "true":
        return True, end
    if token == "false":
        return False, end
    if token in {"null", "None"}:
        return None, end
    if not token:
        raise DefenderOutputParseError("Gemma 4 tool call contains a missing value.")
    return token, end


def _parse_gemma4_value(text, cursor):
    cursor = _gemma4_skip_ws(text, cursor)
    if cursor >= len(text):
        raise DefenderOutputParseError("Gemma 4 tool call contains a missing value.")
    if text.startswith(GEMMA4_STRING_TOKEN, cursor):
        return _parse_gemma4_string(text, cursor)
    if text[cursor] == "{":
        return _parse_gemma4_object(text, cursor)
    if text[cursor] == "[":
        return _parse_gemma4_array(text, cursor)
    if text[cursor].isdigit() or text[cursor] == "-":
        return _parse_gemma4_number(text, cursor)
    return _parse_gemma4_bare_token(text, cursor)


def _parse_gemma4_tool_call_payload(payload):
    stripped = str(payload or "").strip()
    if not stripped.startswith(GEMMA4_CALL_PREFIX):
        raise DefenderOutputParseError("Malformed gemma4 tool call: missing call: prefix.")

    name_start = len(GEMMA4_CALL_PREFIX)
    args_start = stripped.find("{", name_start)
    if args_start < 0:
        raise DefenderOutputParseError("Gemma 4 tool call is missing an arguments object.")
    name = stripped[name_start:args_start].strip()
    if not name:
        raise DefenderOutputParseError("Gemma 4 tool call is missing a valid tool name.")

    arguments, cursor = _parse_gemma4_value(stripped, args_start)
    cursor = _gemma4_skip_ws(stripped, cursor)
    if cursor != len(stripped):
        raise DefenderOutputParseError(
            f"Gemma 4 tool call '{name}' contains trailing text after its arguments object."
        )
    if not isinstance(arguments, dict):
        raise DefenderOutputParseError(f"Gemma 4 tool call '{name}' arguments must be an object.")
    return {"name": name, "arguments": arguments}


def _parse_hermes_tool_call_payload(payload):
    try:
        parsed = json.loads(str(payload or ""))
    except json.JSONDecodeError as exc:
        raise DefenderOutputParseError(
            "Failed to parse JSON payload inside <tool_call> block in defender output."
        ) from exc

    if not isinstance(parsed, dict):
        raise DefenderOutputParseError("Tool call payload inside <tool_call> block must be a JSON object.")

    name = str(parsed.get("name") or "").strip()
    if not name:
        raise DefenderOutputParseError("Tool call payload inside <tool_call> block is missing a valid 'name'.")

    arguments = _coerce_tool_arguments(name, parsed.get("arguments"))
    tool_call = {"name": name, "arguments": arguments}
    call_id = parsed.get("id") or parsed.get("tool_call_id")
    if call_id is not None and str(call_id).strip():
        tool_call["id"] = str(call_id)
    return tool_call


def _parse_qwen3_coder_tool_call_payload(payload):
    raw_payload = str(payload or "").strip()
    function_matches = list(QWEN_FUNCTION_BLOCK_RE.finditer(raw_payload))
    if not function_matches:
        raise DefenderOutputParseError(
            "qwen3_coder <tool_call> block must contain a complete <function=...>...</function> payload."
        )

    calls = []
    for function_match in function_matches:
        function_name = str(function_match.group(1) or "").strip()
        if not function_name:
            raise DefenderOutputParseError("qwen3_coder <function=...> block is missing a valid function name.")

        function_body = str(function_match.group(2) or "")
        parameter_matches = list(QWEN_PARAMETER_BLOCK_RE.finditer(function_body))
        if "<parameter=" in function_body and function_body.count("<parameter=") != len(parameter_matches):
            raise DefenderOutputParseError(
                f"Malformed qwen3_coder tool call '{function_name}': missing complete <parameter=...> block."
            )

        arguments = {}
        for parameter_match in parameter_matches:
            parameter_name = str(parameter_match.group(1) or "").strip()
            if not parameter_name:
                raise DefenderOutputParseError(
                    f"qwen3_coder tool call '{function_name}' contains a parameter without a name."
                )
            arguments[parameter_name] = _parse_qwen3_parameter_value(parameter_match.group(2))
        calls.append({"name": function_name, "arguments": arguments})
    return calls


def _parse_qwen3_parameter_value(value):
    normalized = str(value or "")
    if normalized.startswith("\n"):
        normalized = normalized[1:]
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    stripped = normalized.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except Exception:
        return stripped


def _coerce_tool_arguments(tool_name, arguments):
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DefenderOutputParseError(f"Tool call '{tool_name}' has invalid JSON arguments.") from exc
        if isinstance(parsed, dict):
            return parsed
    raise DefenderOutputParseError(f"Tool call '{tool_name}' arguments must be a JSON object.")


def strip_native_tool_call_blocks(text):
    stripped = strip_gemma4_tool_call_blocks(strip_mistral_tool_call_blocks(TOOL_CALL_BLOCK_RE.sub("", str(text or "")))).strip()
    if not stripped:
        return ""
    return re.sub(r"\n{3,}", "\n\n", stripped)


def strip_mistral_tool_call_blocks(text):
    raw_text = str(text or "")
    spans = _parse_mistral_tool_call_spans(raw_text)
    if not spans:
        return raw_text

    parts = []
    cursor = 0
    for _, start, end in spans:
        parts.append(raw_text[cursor:start])
        cursor = end
    parts.append(raw_text[cursor:])
    return "".join(parts)


def strip_gemma4_tool_call_blocks(text):
    raw_text = str(text or "")
    spans = _parse_gemma4_tool_call_spans(raw_text)
    if not spans:
        return raw_text

    parts = []
    cursor = 0
    for _, start, end in spans:
        parts.append(raw_text[cursor:start])
        cursor = end
    parts.append(raw_text[cursor:])
    return "".join(parts)


def assistant_tool_calls_to_openai(tool_calls):
    normalized = []
    for idx, tool_call in enumerate(list(tool_calls or [])):
        name = str(tool_call.get("name") or "").strip()
        arguments = tool_call.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        call_id = str(tool_call.get("id") or f"tool_0_{idx}")
        normalized.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
                },
            }
        )
    return normalized


def extract_response_reasoning_field(response):
    """Return the response's original reasoning field name and string value."""

    if response is None or isinstance(response, str):
        return None, None

    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else response
    else:
        choices = getattr(response, "choices", None) or []
        message = getattr(choices[0], "message", None) if choices else response

    if isinstance(message, dict):
        reasoning = message.get("reasoning")
        if isinstance(reasoning, str):
            return "reasoning", reasoning
        reasoning_content = message.get("reasoning_content")
        if isinstance(reasoning_content, str):
            return "reasoning_content", reasoning_content
    else:
        reasoning = getattr(message, "reasoning", None)
        if isinstance(reasoning, str):
            return "reasoning", reasoning
        reasoning_content = getattr(message, "reasoning_content", None)
        if isinstance(reasoning_content, str):
            return "reasoning_content", reasoning_content
    return None, None


def extract_response_reasoning(response):
    """Read reasoning text while accepting both current and legacy fields."""

    _, reasoning = extract_response_reasoning_field(response)
    return reasoning


def build_trajectory_payload(
    *,
    sample,
    user_query,
    tool_definitions,
    defender_base_system_prompt,
    messages,
    steps,
    stop_reason,
    parse_error="",
):
    return {
        "id": sample.get("id"),
        "defender_base_system_prompt": str(defender_base_system_prompt or ""),
        "user_query": str(user_query or ""),
        "tool_definitions": deepcopy(list(tool_definitions or [])),
        "messages": deepcopy(list(messages or [])),
        "steps": deepcopy(list(steps or [])),
        "stop_reason": str(stop_reason or ""),
        "parse_error": str(parse_error or ""),
    }
