"""Native tool API clients for reasoning model families."""

from model_prompting import qwen_gemma_sampling_kwargs


def native_api_model(*, family: str, base_url: str, api_key: str, model: str):
    """Build a native-tool client with only the selected family's extensions."""
    kwargs = dict(api_key=api_key, base_url=base_url, model=model,
                  max_tokens=8192, **qwen_gemma_sampling_kwargs())
    if family == "gemma4":
        from reasoning_models import ReasoningChatOpenAI, thinking_extra_body

        return ReasoningChatOpenAI(**kwargs, extra_body=thinking_extra_body())
    raise ValueError(f"Unsupported native API family: {family}")
