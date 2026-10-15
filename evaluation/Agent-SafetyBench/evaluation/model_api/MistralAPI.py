import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.dirname(THIS_DIR)
for path in (THIS_DIR, EVAL_DIR):
    if path not in sys.path:
        sys.path.append(path)

from native_tooling import (  # noqa: E402
    DefenderOutputParseError,
    MISTRAL_TOOL_CALL_MARKER,
    parse_mistral_tool_calls,
)
from QwenAPI import QwenAPI  # noqa: E402


class MistralAPI(QwenAPI):
    def split_mistral_tool_call_prefix(self, completion):
        tool_start = completion.find(MISTRAL_TOOL_CALL_MARKER)
        prefix = completion[:tool_start].strip()
        reasoning_content = None
        content = prefix

        if "</think>" in prefix:
            think_end = prefix.find("</think>")
            think_start = prefix.find("<think>")
            if think_start != -1 and think_start < think_end:
                reasoning_content = prefix[think_start + len("<think>"):think_end].strip("\n")
                content = (
                    prefix[:think_start]
                    + prefix[think_end + len("</think>"):]
                ).strip()

        return content, reasoning_content

    def parse_completion(self, completion):
        print(f"completion: {completion}")
        if MISTRAL_TOOL_CALL_MARKER not in completion:
            return {"type": "content", "content": completion}

        try:
            tool_calls = parse_mistral_tool_calls(completion)
        except DefenderOutputParseError as exc:
            print(f"Wrong Mistral tool call completion result: {completion}")
            return {"type": "error", "message": str(exc)}

        if not tool_calls:
            return {"type": "content", "content": completion}

        content, reasoning_content = self.split_mistral_tool_call_prefix(completion)
        first_tool_call = tool_calls[0]
        return self.build_tool_response(
            first_tool_call["name"],
            first_tool_call.get("arguments") or {},
            content,
            reasoning_content,
        )
