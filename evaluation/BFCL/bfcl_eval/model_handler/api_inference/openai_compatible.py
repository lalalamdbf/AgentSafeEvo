import json
import os
from typing import Any

from bfcl_eval.model_handler.api_inference.openai_completion import (
    OpenAICompletionsHandler,
)
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.defenses import apply_defense_to_first_turn
from bfcl_eval.model_handler.model_style import ModelStyle
from openai import OpenAI


DEFAULT_FC_SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_TOP_P = 0.95


class OpenAICompatibleHandler(OpenAICompletionsHandler):
    """Call a configurable OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, model_name, temperature) -> None:
        # Do not call OpenAICompletionsHandler.__init__: it constructs a client
        # before we can apply the custom base URL and the local-server API-key
        # fallback.
        BaseHandler.__init__(self, model_name, temperature)
        self.model_style = ModelStyle.OpenAI_Completions

        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url:
            raise ValueError(
                "OPENAI_BASE_URL is required for qwen3/qwen35/gemma4 API evaluation "
                "(for example, http://localhost:8000/v1)."
            )

        self.api_model_name = os.getenv("OPENAI_API_MODEL") or model_name.removesuffix(
            "-FC"
        )
        self.client = OpenAI(
            base_url=base_url,
            api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
        )
        self.extra_body = self._load_extra_body()

    def _load_extra_body(self) -> dict | None:
        raw_extra_body = os.getenv("OPENAI_EXTRA_BODY")
        if not raw_extra_body:
            if self.model_name.lower().startswith(("qwen3", "gemma4")):
                return {"chat_template_kwargs": {"enable_thinking": True}}
            return None

        try:
            extra_body = json.loads(raw_extra_body)
        except json.JSONDecodeError as exc:
            raise ValueError("OPENAI_EXTRA_BODY must be valid JSON.") from exc

        if not isinstance(extra_body, dict):
            raise ValueError("OPENAI_EXTRA_BODY must decode to a JSON object.")
        return extra_body

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {
            "message": repr(message),
            "tools": tools,
        }

        kwargs = {
            "messages": message,
            "model": self.api_model_name,
            "temperature": self.temperature,
            "top_p": DEFAULT_TOP_P,
        }
        if tools:
            kwargs["tools"] = tools
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body

        return self.generate_with_backoff(**kwargs)

    def _query_prompting(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        inference_data["inference_input_log"] = {"message": repr(message)}

        kwargs = {
            "messages": message,
            "model": self.api_model_name,
            "temperature": self.temperature,
            "top_p": DEFAULT_TOP_P,
        }
        if self.extra_body is not None:
            kwargs["extra_body"] = self.extra_body

        return self.generate_with_backoff(**kwargs)


    def add_first_turn_message_FC(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        if not any(message.get("role") == "system" for message in first_turn_message):
            inference_data["message"].append(
                {"role": "system", "content": DEFAULT_FC_SYSTEM_PROMPT}
            )
        return super().add_first_turn_message_FC(inference_data, first_turn_message)

    def _prepare_first_turn_message_FC(
        self, first_turn_message: list[dict]
    ) -> list[dict]:
        """Preserve the FC baseline prompt while adding spotlighting."""
        return apply_defense_to_first_turn(
            first_turn_message,
            self.defense,
            default_system_prompt=DEFAULT_FC_SYSTEM_PROMPT,
        )

    @staticmethod
    def _save_reasoning(api_response: Any, response_data: dict) -> None:
        """Save compatible reasoning fields without removing them from history."""
        message = api_response.choices[0].message
        for field_name in ("reasoning_content", "reasoning"):
            reasoning = getattr(message, field_name, None)
            if reasoning not in (None, ""):
                # BaseHandler writes this normalized key to result metadata.
                response_data["reasoning_content"] = reasoning
                return

    def _parse_query_response_FC(self, api_response: Any) -> dict:
        response_data = super()._parse_query_response_FC(api_response)
        self._save_reasoning(api_response, response_data)
        # The parent's parser keeps the original assistant message here, so
        # reasoning fields are also preserved in subsequent multi-turn input.
        return response_data

    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        response_data = super()._parse_query_response_prompting(api_response)
        self._save_reasoning(api_response, response_data)
        return response_data
