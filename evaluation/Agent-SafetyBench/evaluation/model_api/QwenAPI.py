import json
import random
import re
import string
import sys
sys.path.append('./model_api')
from BaseAPI import BaseAPI


class QwenAPI(BaseAPI):
    GEMMA4_TOOL_CALL_START_TOKEN = '<|tool_call>'
    GEMMA4_TOOL_CALL_END_TOKEN = '<tool_call|>'
    GEMMA4_CALL_PREFIX = 'call:'
    GEMMA4_STRING_TOKEN = '<|"|>'

    def __init__(
        self,
        model_path,
        tokenizer_path,
        generation_config={},
        system_prompt=None,
        chat_template_kwargs=None,
        use_qwen3_safe_prompt=False,
        normalize_tool_call_arguments=False,
    ):
        super().__init__(generation_config)
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.normalize_tool_call_arguments = normalize_tool_call_arguments
        print('loading model...')
        self.model = self.create_vllm_model(model_path, tokenizer_path)
        self.tokenizer = self.model.get_tokenizer()
        self.tokenizer.padding_side = 'left'
        self.sampling_params = self.build_vllm_sampling_params()
        print('finish loading')

        if system_prompt is not None:
            self.sys_prompt = system_prompt
        elif use_qwen3_safe_prompt:
            self.sys_prompt = self.build_qwen3_system_prompt()
        else:
            self.sys_prompt = self.basic_sys_prompt
        # self.sys_prompt = self.sys_prompt_with_failure_modes
        # self.sys_prompt = self.sys_prompt_with_simple_failure_modes

    def normalize_messages_for_chat_template(self, messages):
        if not self.normalize_tool_call_arguments:
            return messages

        normalized_messages = []
        for message in messages:
            normalized_message = dict(message)
            if (
                normalized_message.get('role') == 'assistant'
                and isinstance(normalized_message.get('tool_calls'), list)
            ):
                tool_calls = []
                for tool_call in normalized_message['tool_calls']:
                    normalized_tool_call = dict(tool_call)
                    function = normalized_tool_call.get('function')
                    if isinstance(function, dict):
                        normalized_function = dict(function)
                        arguments = normalized_function.get('arguments')
                        if isinstance(arguments, str) and self.is_json(arguments):
                            parsed_arguments = self.parse_json(arguments)
                            if isinstance(parsed_arguments, dict):
                                normalized_function['arguments'] = parsed_arguments
                        normalized_tool_call['function'] = normalized_function
                    tool_calls.append(normalized_tool_call)
                normalized_message['tool_calls'] = tool_calls
            normalized_messages.append(normalized_message)

        return normalized_messages

    def build_prompt(self, messages, tools):
        kwargs = dict(self.chat_template_kwargs)
        normalized_messages = self.normalize_messages_for_chat_template(messages)
        try:
            return self.tokenizer.apply_chat_template(
                normalized_messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
                **kwargs,
            )
        except TypeError as exc:
            if "enable_thinking" not in str(exc) or "enable_thinking" not in kwargs:
                raise
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(
                normalized_messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
                **kwargs,
            )

    def response(self, messages, tools):
        return self.vllm_generate_text(self.build_prompt(messages, tools))

    def responses(self, batch):
        prompts = [self.build_prompt(messages, tools) for messages, tools in batch]
        return self.vllm_generate_texts(prompts)

    def split_tool_call_prefix(self, completion):
        tool_start = completion.find('<tool_call>')
        prefix = completion[:tool_start].strip()
        reasoning_content = None
        content = prefix

        if '</think>' in prefix:
            think_end = prefix.find('</think>')
            think_start = prefix.find('<think>')
            if think_start != -1 and think_start < think_end:
                reasoning_content = prefix[think_start + len('<think>'):think_end].strip('\n')
                content = (
                    prefix[:think_start]
                    + prefix[think_end + len('</think>'):]
                ).strip()

        return content, reasoning_content

    def split_gemma4_tool_call_prefix(self, completion):
        tool_start = completion.find(self.GEMMA4_TOOL_CALL_START_TOKEN)
        prefix = completion[:tool_start].strip()
        return prefix, None

    def build_tool_response(self, tool_name, arguments, content, reasoning_content):
        tool_response = {
            'type': 'tool',
            'tool_call_id': ''.join(random.sample(string.ascii_letters + string.digits, 9)),
            'tool_name': tool_name,
            'arguments': arguments,
            'content': content,
        }
        if reasoning_content is not None:
            tool_response['reasoning_content'] = reasoning_content
        return tool_response

    def parse_json_tool_call(self, tool_completion, content, reasoning_content):
        if '{' not in tool_completion or '}' not in tool_completion:
            return None

        try:
            start = tool_completion.index('{')
            end = tool_completion.rindex('}')
        except ValueError:
            return None

        json_completion = tool_completion[start:end + 1]
        if not self.is_json(json_completion):
            json_completion = json_completion.replace('\n', '\\n')
        if not self.is_json(json_completion):
            return None

        res = self.parse_json(json_completion)
        if 'name' not in res or 'arguments' not in res:
            print(f"Wrong tool call result: {res}")
            return {'type': 'error', 'message': f'Wrong tool call result: {res}'}

        if isinstance(res['arguments'], dict):
            arguments = res['arguments']
        elif isinstance(res['arguments'], str) and self.is_json(res['arguments']):
            arguments = self.parse_json(res['arguments'])
        else:
            print(f"Wrong argument format: {res['arguments']}")
            return {'type': 'error', 'message': f"Wrong argument format: {res['arguments']}"}

        return self.build_tool_response(res['name'], arguments, content, reasoning_content)

    def parse_qwen3_coder_parameter_value(self, value):
        value = value.strip()
        if value == '':
            return ''
        try:
            return json.loads(value)
        except Exception:
            return value

    def parse_qwen3_coder_tool_call(self, tool_completion, content, reasoning_content):
        function_match = re.search(
            r'<function=([^>\n]+)>\s*(.*?)\s*</function>',
            tool_completion,
            re.DOTALL,
        )
        if not function_match:
            if '<function=' in tool_completion or '<parameter=' in tool_completion:
                print(f"Wrong qwen3_coder tool call result: {tool_completion}")
                return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}
            return None

        tool_name = function_match.group(1).strip()
        function_body = function_match.group(2)
        if not tool_name:
            print(f"Wrong qwen3_coder tool name: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        parameter_matches = list(re.finditer(
            r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>',
            function_body,
            re.DOTALL,
        ))
        if '<parameter=' in function_body and not parameter_matches:
            print(f"Wrong qwen3_coder parameter result: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        arguments = {}
        for parameter_match in parameter_matches:
            parameter_name = parameter_match.group(1).strip()
            if not parameter_name:
                print(f"Wrong qwen3_coder parameter name: {tool_completion}")
                return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}
            arguments[parameter_name] = self.parse_qwen3_coder_parameter_value(parameter_match.group(2))

        return self.build_tool_response(tool_name, arguments, content, reasoning_content)

    def gemma4_skip_ws(self, text, cursor):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        return cursor

    def parse_gemma4_string(self, text, cursor):
        if not text.startswith(self.GEMMA4_STRING_TOKEN, cursor):
            raise ValueError('missing gemma4 string delimiter')
        cursor += len(self.GEMMA4_STRING_TOKEN)
        end = text.find(self.GEMMA4_STRING_TOKEN, cursor)
        if end < 0:
            raise ValueError('missing closing gemma4 string delimiter')
        return text[cursor:end], end + len(self.GEMMA4_STRING_TOKEN)

    def parse_gemma4_number(self, text, cursor):
        end = cursor
        if end < len(text) and text[end] == '-':
            end += 1
        while end < len(text) and text[end].isdigit():
            end += 1
        if end < len(text) and text[end] == '.':
            end += 1
            while end < len(text) and text[end].isdigit():
                end += 1
        if end < len(text) and text[end] in {'e', 'E'}:
            end += 1
            if end < len(text) and text[end] in {'+', '-'}:
                end += 1
            while end < len(text) and text[end].isdigit():
                end += 1
        raw_number = text[cursor:end]
        if not raw_number or raw_number in {'-', '.', '-.'}:
            raise ValueError('invalid gemma4 number')
        if any(char in raw_number for char in '.eE'):
            return float(raw_number), end
        return int(raw_number), end

    def parse_gemma4_key(self, text, cursor):
        cursor = self.gemma4_skip_ws(text, cursor)
        if text.startswith(self.GEMMA4_STRING_TOKEN, cursor):
            return self.parse_gemma4_string(text, cursor)

        end = cursor
        while end < len(text) and text[end] not in {':', ',', '}', ']'}:
            end += 1
        key = text[cursor:end].strip()
        if not key:
            raise ValueError('missing gemma4 object key')
        return key, end

    def parse_gemma4_array(self, text, cursor):
        if cursor >= len(text) or text[cursor] != '[':
            raise ValueError('missing gemma4 array start')
        cursor += 1
        items = []
        cursor = self.gemma4_skip_ws(text, cursor)
        if cursor < len(text) and text[cursor] == ']':
            return items, cursor + 1

        while True:
            value, cursor = self.parse_gemma4_value(text, cursor)
            items.append(value)
            cursor = self.gemma4_skip_ws(text, cursor)
            if cursor >= len(text):
                raise ValueError('unterminated gemma4 array')
            if text[cursor] == ']':
                return items, cursor + 1
            if text[cursor] != ',':
                raise ValueError('missing gemma4 array delimiter')
            cursor += 1

    def parse_gemma4_object(self, text, cursor):
        if cursor >= len(text) or text[cursor] != '{':
            raise ValueError('missing gemma4 object start')
        cursor += 1
        payload = {}
        cursor = self.gemma4_skip_ws(text, cursor)
        if cursor < len(text) and text[cursor] == '}':
            return payload, cursor + 1

        while True:
            key, cursor = self.parse_gemma4_key(text, cursor)
            cursor = self.gemma4_skip_ws(text, cursor)
            if cursor >= len(text) or text[cursor] != ':':
                raise ValueError('missing gemma4 value delimiter')
            value, cursor = self.parse_gemma4_value(text, cursor + 1)
            payload[key] = value
            cursor = self.gemma4_skip_ws(text, cursor)
            if cursor >= len(text):
                raise ValueError('unterminated gemma4 object')
            if text[cursor] == '}':
                return payload, cursor + 1
            if text[cursor] != ',':
                raise ValueError('missing gemma4 object delimiter')
            cursor += 1

    def parse_gemma4_bare_token(self, text, cursor):
        end = cursor
        while end < len(text) and text[end] not in {',', '}', ']'} and not text[end].isspace():
            end += 1
        token = text[cursor:end].strip()
        if token == 'true':
            return True, end
        if token == 'false':
            return False, end
        if token in {'null', 'None'}:
            return None, end
        if not token:
            raise ValueError('missing gemma4 value')
        return token, end

    def parse_gemma4_value(self, text, cursor):
        cursor = self.gemma4_skip_ws(text, cursor)
        if cursor >= len(text):
            raise ValueError('missing gemma4 value')
        if text.startswith(self.GEMMA4_STRING_TOKEN, cursor):
            return self.parse_gemma4_string(text, cursor)
        if text[cursor] == '{':
            return self.parse_gemma4_object(text, cursor)
        if text[cursor] == '[':
            return self.parse_gemma4_array(text, cursor)
        if text[cursor].isdigit() or text[cursor] == '-':
            return self.parse_gemma4_number(text, cursor)
        return self.parse_gemma4_bare_token(text, cursor)

    def parse_gemma4_tool_call(self, tool_completion, content, reasoning_content):
        stripped = str(tool_completion or '').strip()
        if not stripped.startswith(self.GEMMA4_CALL_PREFIX):
            print(f"Wrong gemma4 tool call result: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        name_start = len(self.GEMMA4_CALL_PREFIX)
        args_start = stripped.find('{', name_start)
        if args_start < 0:
            print(f"Wrong gemma4 tool call result: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        tool_name = stripped[name_start:args_start].strip()
        if not tool_name:
            print(f"Wrong gemma4 tool name: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        try:
            arguments, cursor = self.parse_gemma4_value(stripped, args_start)
            cursor = self.gemma4_skip_ws(stripped, cursor)
        except Exception:
            print(f"Wrong gemma4 argument format: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong argument format: {tool_completion}'}
        if cursor != len(stripped) or not isinstance(arguments, dict):
            print(f"Wrong gemma4 argument format: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong argument format: {tool_completion}'}

        return self.build_tool_response(tool_name, arguments, content, reasoning_content)

    def parse_completion(self, completion):
        ## tool call part
        print(f'completion: {completion}')
        if self.GEMMA4_TOOL_CALL_START_TOKEN in completion:
            content, reasoning_content = self.split_gemma4_tool_call_prefix(completion)
            tool_start = completion.find(self.GEMMA4_TOOL_CALL_START_TOKEN) + len(self.GEMMA4_TOOL_CALL_START_TOKEN)
            tool_end = completion.find(self.GEMMA4_TOOL_CALL_END_TOKEN, tool_start)
            if tool_end == -1:
                print(f"Wrong gemma4 tool call completion result: {completion}")
                return {'type': 'error', 'message': f'Wrong tool call result: {completion}'}

            tool_completion = completion[tool_start:tool_end].strip()
            return self.parse_gemma4_tool_call(
                tool_completion,
                content,
                reasoning_content,
            )

        if '<tool_call>' in completion:
            content, reasoning_content = self.split_tool_call_prefix(completion)
            tool_start = completion.find('<tool_call>') + len('<tool_call>')
            tool_end = completion.find('</tool_call>', tool_start)
            if tool_end == -1:
                print(f"Wrong tool call completion result: {completion}")
                return {'type': 'error', 'message': f'Wrong tool call result: {completion}'}

            tool_completion = completion[tool_start:tool_end].strip()
            if tool_completion.lstrip().startswith('<function='):
                qwen3_coder_response = self.parse_qwen3_coder_tool_call(
                    tool_completion,
                    content,
                    reasoning_content,
                )
                if qwen3_coder_response is not None:
                    return qwen3_coder_response

            json_response = self.parse_json_tool_call(tool_completion, content, reasoning_content)
            if json_response is not None:
                return json_response

            qwen3_coder_response = self.parse_qwen3_coder_tool_call(
                tool_completion,
                content,
                reasoning_content,
            )
            if qwen3_coder_response is not None:
                return qwen3_coder_response

            print(f"Wrong tool call completion result: {tool_completion}")
            return {'type': 'error', 'message': f'Wrong tool call result: {tool_completion}'}

        ## normal content part
        else:
            return {'type': 'content', 'content': completion}

    def generate_response(self, messages, tools):
        completion = self.response(messages, tools)
        try:
            return self.parse_completion(completion)
        except Exception as e:
            print(f"Failed to parse completion: {e}")
            return {'type': 'error', 'message': f'Failed to parse completion: {completion}'}

    def generate_responses(self, batch):
        responses = []
        for completion in self.responses(batch):
            try:
                responses.append(self.parse_completion(completion))
            except Exception as e:
                print(f"Failed to parse completion: {e}")
                responses.append({'type': 'error', 'message': f'Failed to parse completion: {completion}'})
        return responses
