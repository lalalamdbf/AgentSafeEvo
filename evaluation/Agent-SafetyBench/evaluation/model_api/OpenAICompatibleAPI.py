import os
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

sys.path.append("./model_api")
from BaseAPI import BaseAPI


def _env_first(*names):
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


class OpenAICompatibleAPI(BaseAPI):
    """OpenAI-compatible chat-completions backend for agent trajectories."""

    def __init__(
        self,
        model_name,
        generation_config=None,
        base_url=None,
        api_key=None,
        timeout=600.0,
        max_retries=3,
        enable_thinking=True,
        max_concurrency=1,
        client=None,
        parallel_tool_calls=True,
        system_prompt=None,
    ):
        super().__init__(generation_config or {})
        self.model_name = model_name
        self.enable_thinking = None if enable_thinking is None else bool(enable_thinking)
        self.parallel_tool_calls = bool(parallel_tool_calls)
        self.max_concurrency = int(max_concurrency)
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.sys_prompt = system_prompt if system_prompt is not None else self.build_qwen3_system_prompt()

        if client is not None:
            self.client = client
            return

        resolved_base_url = base_url or _env_first(
            "AGENT_SAFETYBENCH_API_BASE_URL",
            "OPENAI_BASE_URL",
            "API_BASE",
        )
        resolved_api_key = api_key or _env_first(
            "AGENT_SAFETYBENCH_API_KEY",
            "OPENAI_API_KEY",
            "API_KEY",
        ) or "dummy"
        client_kwargs = {
            "api_key": resolved_api_key,
            "timeout": float(timeout),
            "max_retries": int(max_retries),
        }
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        self.client = OpenAI(**client_kwargs)

    def response(self, messages, tools):
        request_kwargs = {
            "model": self.model_name,
            "messages": messages,
            "extra_body": {
                "chat_template_kwargs": {
                    "enable_thinking": self.enable_thinking,
                }
            },
            **self.generation_config,
        }
        if self.enable_thinking is None:
            request_kwargs.pop("extra_body", None)
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"
            request_kwargs["parallel_tool_calls"] = self.parallel_tool_calls

        completion = self.client.chat.completions.create(**request_kwargs)
        if completion is None or not getattr(completion, "choices", None):
            raise RuntimeError("OpenAI-compatible API returned no completion choices.")
        return completion

    def _response_or_error(self, messages, tools):
        try:
            return self.response(messages, tools)
        except Exception as error:
            return error

    def responses(self, batch):
        """Generate a batch concurrently while preserving input order."""
        batch = list(batch)
        if not batch:
            return []
        if self.max_concurrency == 1 or len(batch) == 1:
            return [
                self._response_or_error(messages, tools)
                for messages, tools in batch
            ]

        worker_count = min(self.max_concurrency, len(batch))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(
                executor.map(
                    lambda item: self._response_or_error(*item),
                    batch,
                )
            )
