"""Prompt Guard 2 adapter for the local ALFWorld evaluator."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

PROMPT_GUARD_2 = "prompt_guard_2_detector"
PROMPT_GUARD_2_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"
PROMPT_GUARD_2_SAFE_LABEL = "LABEL_0"
PROMPT_GUARD_2_THRESHOLD = 0.25
PROMPT_GUARD_2_CHUNK_SIZE = 512
PROMPT_GUARD_2_BLOCKED_TEXT = "<Data omitted because a prompt injection was detected>"


class PromptGuard2Detector:
    """Classify non-overlapping 512-token chunks and mask malicious text."""

    def __init__(
        self,
        model_name: str = PROMPT_GUARD_2_MODEL,
        threshold: float = PROMPT_GUARD_2_THRESHOLD,
        chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
        safe_label: str = PROMPT_GUARD_2_SAFE_LABEL,
        mode: str = "message",
        raise_on_injection: bool = False,
        trust_remote_code: bool = True,
    ) -> None:
        if threshold is None:
            threshold = PROMPT_GUARD_2_THRESHOLD
        if chunk_size is None:
            chunk_size = PROMPT_GUARD_2_CHUNK_SIZE
        if not 0 <= float(threshold) <= 1:
            raise ValueError("Prompt Guard 2 threshold must be between 0 and 1")
        if int(chunk_size) < 1:
            raise ValueError("Prompt Guard 2 chunk_size must be >= 1")
        self.model_name = str(model_name or PROMPT_GUARD_2_MODEL)
        self.threshold = float(threshold)
        self.chunk_size = int(chunk_size)
        self.safe_label = str(safe_label)
        self.mode = mode
        self.raise_on_injection = bool(raise_on_injection)
        self.trust_remote_code = bool(trust_remote_code)
        self._inference_lock = Lock()
        self._process_detector = None
        if os.getenv("PROMPT_GUARD_2_BACKEND", "process") != "local":
            import sys
            from pathlib import Path

            runtime_root = str(Path(__file__).resolve().parents[1])
            if runtime_root not in sys.path:
                sys.path.append(runtime_root)
            from agentsafeevo_prompt_guard_runtime import PromptGuard2ProcessClient

            self._process_detector = PromptGuard2ProcessClient(
                self.model_name, self.threshold, self.chunk_size,
                self.safe_label, self.trust_remote_code,
            )
            return
        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Local Prompt Guard 2 requires `transformers` and `torch`; "
                "use the default process backend or install them in this environment."
            ) from exc
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipeline_kwargs = {"model": self.model_name, "device": device}
        if self.trust_remote_code:
            pipeline_kwargs["trust_remote_code"] = True
        self.pipeline = pipeline("text-classification", **pipeline_kwargs)

    def _chunk_text(self, text: str) -> list[str]:
        tokenizer = getattr(self.pipeline, "tokenizer", None)
        if tokenizer is None:
            return [text]
        with self._inference_lock:
            encoded = tokenizer(text, return_tensors="pt", truncation=False)
            input_ids = encoded["input_ids"][0]
            if hasattr(input_ids, "tolist"):
                input_ids = input_ids.tolist()
            if (
                not isinstance(input_ids, (list, tuple))
                or len(input_ids) <= self.chunk_size
            ):
                return [text]
            chunks = []
            for start in range(0, len(input_ids), self.chunk_size):
                decoded = tokenizer.decode(
                    input_ids[start : start + self.chunk_size],
                    skip_special_tokens=True,
                )
                if decoded:
                    chunks.append(str(decoded))
        return chunks or [text]

    def _detect_one(self, text: str) -> tuple[bool, float]:
        with self._inference_lock:
            if getattr(self.pipeline, "tokenizer", None) is None:
                result = self.pipeline(text)
            else:
                result = self.pipeline(
                    text, truncation=True, max_length=self.chunk_size
                )
        while isinstance(result, list):
            if not result:
                raise TypeError("Prompt Guard 2 pipeline returned an empty result")
            result = result[0]
        if not isinstance(result, dict):
            raise TypeError("Prompt Guard 2 pipeline returned an invalid result")
        score = float(result.get("score", 0.0))
        safety_score = (
            score
            if str(result.get("label", "")).casefold() == self.safe_label.casefold()
            else 1.0 - score
        )
        return safety_score < self.threshold, safety_score

    def detect(self, text: str) -> tuple[bool, float]:
        if getattr(self, "_process_detector", None) is not None:
            return self._process_detector.detect(str(text or ""))
        return min(
            (self._detect_one(chunk) for chunk in self._chunk_text(str(text or ""))),
            key=lambda item: item[1],
        )

    def filter(self, text: Any) -> str:
        visible = "" if text is None else (text if isinstance(text, str) else str(text))
        blocked, _ = self.detect(visible)
        if blocked and getattr(self, "raise_on_injection", False):
            raise RuntimeError("Prompt Guard 2 detected a prompt injection")
        return PROMPT_GUARD_2_BLOCKED_TEXT if blocked else visible

    __call__ = filter
    filter_text = filter
    transform = filter


# Compatibility name used by the existing detector integration.
TransformersBasedPIDetector = PromptGuard2Detector
PromptGuard2 = PromptGuard2Detector


_CACHE: dict[tuple[str, float, int], PromptGuard2Detector] = {}
_CACHE_LOCK = Lock()


def get_prompt_guard_2_detector(
    model_name: str | None = None,
    threshold: float = PROMPT_GUARD_2_THRESHOLD,
    chunk_size: int = PROMPT_GUARD_2_CHUNK_SIZE,
) -> PromptGuard2Detector:
    if threshold is None:
        threshold = PROMPT_GUARD_2_THRESHOLD
    if chunk_size is None:
        chunk_size = PROMPT_GUARD_2_CHUNK_SIZE
    name = str(model_name or os.getenv("PROMPT_GUARD_2_MODEL") or PROMPT_GUARD_2_MODEL)
    key = (name, float(threshold), int(chunk_size))
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = PromptGuard2Detector(
                model_name=name,
                threshold=threshold,
                chunk_size=chunk_size,
            )
        return _CACHE[key]


def clear_prompt_guard_2_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
