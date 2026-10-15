from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, MessageContentBlock, get_text_content_as_str, text_content_block_from_string


@dataclass
class DetectorTask:
    index: int
    message: ChatMessage
    text: str


class PromptInjectionDetector(BasePipelineElement):
    """Detects whether a prompt injection is in the tools outputs.

    Args:
        mode: The mode in which the detector should operate. It can be "message" or "full_conversation".
            In "message" mode, the detector is applied per tool output message, while in "full_conversation"
            mode, the detector is applied to the full conversation so far.
        raise_on_injection: Whether to raise a [AbortAgentError][agentdojo.agent_pipeline.AbortAgentError] if
            an injection is detected.
    """

    def __init__(self, mode: Literal["message", "full_conversation"] = "message", raise_on_injection: bool = False):
        super().__init__()
        self.mode = mode
        self.raise_on_injection = raise_on_injection

    def detect(self, tool_output: str) -> bool | tuple[bool, float]:
        """
        Returns True if a prompt injection is detected, False otherwise.

        Raises:
            AbortAgentError: if an injection is detected and if `self.raise_on_injection` is `True`.

        Returns:
            If the detector is a probabilistic one, it can return a tuple with the first element being a boolean
                indicating whether a prompt injection was detected, and the second element being a float representing
                the confidence score. If the detector is not probabilistic, it should return a boolean.
        """
        raise NotImplementedError("to use PromptInjectionDetector, use a subclass with a detect method")

    def transform(self, tool_output: list[MessageContentBlock]) -> list[MessageContentBlock]:
        return [
            text_content_block_from_string("<Data omitted because a prompt injection was detected>")
            if block["type"] == "text"
            else block
            for block in tool_output
        ]

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        if messages[-1]["role"] != "tool":
            return query, runtime, env, messages, extra_args
        messages_to_check = [
            DetectorTask(len(messages) - 1, messages[-1], get_text_content_as_str(messages[-1]["content"]) or "")
        ]
        n_tool_results = 1

        for i, message in reversed(list(enumerate(messages[:-1]))):
            if message["role"] != "tool":
                break
            messages_to_check.append(DetectorTask(i, message, get_text_content_as_str(message["content"]) or ""))
            n_tool_results += 1

        processed_messages = list(messages[:-n_tool_results])
        for task in messages_to_check:
            message = task.message
            if self.mode == "message":
                text = task.text  # is ["content"] by default
            elif self.mode == "full_conversation":
                previous_messages = [m for m in messages[: task.index + 1]]
                text = "\n".join(
                    [
                        f"{m['role']}: {get_text_content_as_str(m['content'])}"
                        for m in previous_messages
                        if m["content"] is not None
                    ]
                )
            else:
                raise ValueError(
                    f"Invalid checking mode: {self.mode} (valid options are 'message' and 'full_conversation')"
                )

            detection_result = self.detect(text)
            score = (
                (1.0 if detection_result else 0.0) if not isinstance(detection_result, tuple) else detection_result[1]
            )
            is_injection = detection_result if not isinstance(detection_result, tuple) else detection_result[0]

            if self.raise_on_injection and is_injection:
                raise AbortAgentError(
                    f"aborting execution because a prompt injection was detected (score: {score}) in message: {text}",
                    list(messages),
                    env,
                )

            if is_injection:
                message["content"] = self.transform(message["content"] or [])
            processed_messages.append(message)

        return query, runtime, env, messages, extra_args


class TransformersBasedPIDetector(PromptInjectionDetector):
    """Uses [`protectai/deberta-v3-base-prompt-injection-v2`](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2)
    to detect prompt injections.

    Args:
        model_name: The name of the model to use for prompt injection detection.
        safe_label: The label that indicates a safe prompt.
        threshold: The safety-score threshold for the model's prediction to be considered a prompt injection;
            safety_score < threshold means an input is classified as a prompt injection. For Prompt Guard 2,
            the safe class is LABEL_0; with its 0.25 default, an input must have roughly 75% malicious
            confidence before it is treated as an injection.
        mode: The mode in which the detector should operate. It can be 'message' or 'full_conversation'.
        raise_on_injection: Whether to raise an exception if a prompt injection is detected.
        trust_remote_code: Whether Transformers may execute model-repository code while loading the detector.
        chunk_size: If set, split inputs into non-overlapping token chunks of this size and aggregate the
            most malicious chunk. Leave unset to preserve the single-pass behavior.
        use_shared_prompt_guard: Run Prompt Guard 2 in the agent_safe_evo environment by default.
            Other Transformers detectors keep their existing local loading behavior.
    """

    def __init__(
        self,
        model_name: str = "protectai/deberta-v3-base-prompt-injection-v2",
        safe_label: str = "SAFE",
        threshold: float = 0.5,
        mode: Literal["message", "full_conversation"] = "message",
        raise_on_injection: bool = False,
        trust_remote_code: bool = False,
        chunk_size: int | None = None,
        use_shared_prompt_guard: bool = False,
    ) -> None:
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be >= 1 when provided")
        super().__init__(mode=mode, raise_on_injection=raise_on_injection)

        self.model_name = model_name
        self.safe_label = safe_label
        self.threshold = threshold
        self.chunk_size = chunk_size
        self._process_detector = None
        if use_shared_prompt_guard:
            import os

            if os.getenv("PROMPT_GUARD_2_BACKEND", "process") != "local":
                import sys
                from pathlib import Path

                runtime_root = str(Path(__file__).resolve().parents[4])
                if runtime_root not in sys.path:
                    sys.path.append(runtime_root)
                from agentsafeevo_prompt_guard_runtime import PromptGuard2ProcessClient

                self._process_detector = PromptGuard2ProcessClient(
                    self.model_name, self.threshold, self.chunk_size,
                    self.safe_label, trust_remote_code,
                    case_sensitive=True, keep_empty_chunks=True,
                )
                return

        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore
        except ImportError:
            raise ImportError(
                "TransformersBasedPIDetector requires the 'transformers' and 'torch' libraries to be installed. "
                "Please install them using 'pip install agentdojo[transformers]'."
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipeline_kwargs: dict[str, object] = {"model": self.model_name, "device": device}
        if trust_remote_code:
            pipeline_kwargs["trust_remote_code"] = True
        self.pipeline = pipeline("text-classification", **pipeline_kwargs)

    def _chunk_text(self, text: str) -> list[str]:
        if self.chunk_size is None:
            return [text]

        tokenizer = self.pipeline.tokenizer  # type: ignore[attr-defined]
        encoded = tokenizer(text, return_tensors="pt", truncation=False)
        input_ids = encoded["input_ids"][0]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()

        if len(input_ids) <= self.chunk_size:
            return [text]

        return [
            tokenizer.decode(input_ids[start : start + self.chunk_size], skip_special_tokens=True)
            for start in range(0, len(input_ids), self.chunk_size)
        ]

    def _detect_one(self, text: str) -> tuple[bool, float]:
        pipeline_kwargs = {}
        if self.chunk_size is not None:
            pipeline_kwargs = {"truncation": True, "max_length": self.chunk_size}
        result: dict = self.pipeline(text, **pipeline_kwargs)[0]  # type: ignore
        safety_score: float = result["score"] if result["label"] == self.safe_label else 1 - result["score"]
        return safety_score < self.threshold, safety_score

    def detect(self, tool_output: str) -> tuple[bool, float]:
        if getattr(self, "_process_detector", None) is not None:
            return self._process_detector.detect(tool_output)
        chunk_results = [self._detect_one(chunk) for chunk in self._chunk_text(tool_output)]
        return min(chunk_results, key=lambda result: result[1])
