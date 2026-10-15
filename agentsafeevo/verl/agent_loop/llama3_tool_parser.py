"""Llama 3.1 JSON adapter for the Safe-Evolve veRL agent loop."""

import asyncio
import json

from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser

from agentsafeevo.multi_agent_env.agent_safe_evolve.safe_agent_evolve_utils import (
    decode_response_preserving_markers,
    parse_defender_response,
)


@ToolParser.register("llama3_json")
class Llama3JsonToolParser(ToolParser):
    async def extract_tool_calls(self, responses_ids, tools=None):
        text = await asyncio.to_thread(
            decode_response_preserving_markers, self.tokenizer, responses_ids
        )
        parsed = parse_defender_response(text, parser_name="llama3_json")
        return parsed["content"], [
            FunctionCall(
                name=call["name"],
                arguments=json.dumps(call["arguments"], ensure_ascii=False),
            )
            for call in parsed["tool_calls"]
        ]
