"""Run Prompt Guard 2 in a persistent worker in the agent_safe_evo environment.

The client side uses only the standard library. Torch and Transformers are
imported exclusively in the worker. Each evaluation process owns one worker,
which caches model pipelines and serializes inference over JSON lines.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any


def _worker_command() -> tuple[str, ...]:
    script = str(Path(__file__).resolve())
    explicit = os.getenv("PROMPT_GUARD_2_PYTHON")
    if explicit:
        python = shutil.which(explicit) or explicit
        if not Path(python).is_file():
            raise RuntimeError(f"PROMPT_GUARD_2_PYTHON does not exist: {explicit}")
        return (python, "-u", script, "--worker")

    env_name = os.getenv("PROMPT_GUARD_2_ENV", "agent_safe_evo")
    if not env_name or Path(env_name).name != env_name or env_name in {".", ".."}:
        raise ValueError("PROMPT_GUARD_2_ENV must be a Conda environment name")
    # Prefer a direct interpreter: unlike `conda run`, it needs no shell wrapper.
    prefix = Path(sys.prefix)
    candidates = []
    if (prefix / "conda-meta").is_dir():
        if prefix.name == env_name:
            candidates.append(prefix / "bin" / "python")
        if prefix.parent.name == "envs":
            candidates.append(prefix.parent / env_name / "bin" / "python")
        candidates.append(prefix / "envs" / env_name / "bin" / "python")
    conda = os.getenv("CONDA_EXE") or shutil.which("conda")
    if conda:
        conda = shutil.which(conda) or conda
        root = Path(conda).resolve().parent.parent
        candidates.append(root / "envs" / env_name / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return (str(candidate), "-u", script, "--worker")
    if conda:
        return (conda, "run", "--no-capture-output", "-n", env_name,
                "python", "-u", script, "--worker")
    raise RuntimeError(
        f"Cannot locate Conda environment {env_name!r}. Set PROMPT_GUARD_2_PYTHON "
        "to its absolute bin/python path, or make conda available. No model is "
        "loaded in the benchmark environment."
    )


class _Runtime:
    def __init__(self, command: tuple[str, ...]) -> None:
        self.owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._replies: queue.Queue[str | None] = queue.Queue()
        self._sequence = 0
        self._closed = False
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            # Inherit stderr so model-loading logs cannot fill an unread pipe.
            stderr=None, text=True, encoding="utf-8", bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=(os.name == "posix"),
        )
        self._reader = threading.Thread(target=self._read_replies, daemon=True)
        self._reader.start()

    def _read_replies(self) -> None:
        try:
            assert self.process.stdout is not None
            with self.process.stdout:
                for line in self.process.stdout:
                    self._replies.put(line)
        finally:
            self._replies.put(None)

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.owner_pid != os.getpid():
            raise RuntimeError("Prompt Guard worker cannot be reused after fork; recreate the detector")
        timeout = float(os.getenv("PROMPT_GUARD_2_TIMEOUT", "300"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("PROMPT_GUARD_2_TIMEOUT must be positive and finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Prompt Guard worker is closed; recreate the detector")
            self._sequence += 1
            try:
                assert self.process.stdin is not None
                self.process.stdin.write(json.dumps({**payload, "id": self._sequence}) + "\n")
                self.process.stdin.flush()
                line = self._replies.get(timeout=timeout)
                if line is None:
                    raise RuntimeError("Prompt Guard worker exited; see its stderr above")
                reply = json.loads(line)
                if not isinstance(reply, dict) or reply.get("id") != self._sequence:
                    raise RuntimeError("Prompt Guard worker returned an invalid response")
            except queue.Empty as exc:
                self.close()
                raise RuntimeError(
                    f"Prompt Guard worker timed out after {timeout:g}s. Increase "
                    "PROMPT_GUARD_2_TIMEOUT for slow model loading."
                ) from exc
            except (OSError, ValueError, RuntimeError) as exc:
                self.close()
                raise RuntimeError(f"Prompt Guard worker communication failed: {exc}") from exc
            if "error" in reply:
                raise RuntimeError(f"Prompt Guard worker failed: {reply['error']}")
            return reply

    def close(self) -> None:
        if self.owner_pid != os.getpid() or self._closed:
            return
        self._closed = True
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass

        def stop(sig: int) -> None:
            try:
                if os.name == "posix":
                    # Also reap the Python child when launched through conda run.
                    os.killpg(self.process.pid, sig)
                elif self.process.poll() is None:
                    self.process.kill() if sig == signal.SIGKILL else self.process.terminate()
            except ProcessLookupError:
                pass

        stop(signal.SIGTERM)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            stop(signal.SIGKILL)
            self.process.wait()
        self._reader.join(timeout=5)


_RUNTIMES: dict[tuple[str, ...], _Runtime] = {}
_RUNTIMES_LOCK = threading.Lock()


def _get_runtime() -> _Runtime:
    command = _worker_command()
    with _RUNTIMES_LOCK:
        runtime = _RUNTIMES.get(command)
        if runtime is None or runtime.owner_pid != os.getpid() or runtime._closed:
            runtime = _Runtime(command)
            _RUNTIMES[command] = runtime
        return runtime


def close_prompt_guard_workers() -> None:
    """Release this process's workers (also called automatically on exit)."""
    with _RUNTIMES_LOCK:
        for runtime in _RUNTIMES.values():
            runtime.close()
        _RUNTIMES.clear()


atexit.register(close_prompt_guard_workers)


class PromptGuard2ProcessClient:
    """Detector proxy; scores are returned without importing ML dependencies."""

    def __init__(
        self, model_name: str, threshold: float = 0.25, chunk_size: int | None = 512,
        safe_label: str = "LABEL_0", trust_remote_code: bool = True,
        *, case_sensitive: bool = False, keep_empty_chunks: bool = False,
    ) -> None:
        backend = os.getenv("PROMPT_GUARD_2_BACKEND", "process")
        if backend != "process":
            raise ValueError("PROMPT_GUARD_2_BACKEND must be 'process' or 'local'")
        self.threshold = float(threshold)
        if not 0 <= self.threshold <= 1:
            raise ValueError("Prompt Guard 2 threshold must be between 0 and 1")
        if chunk_size is not None and int(chunk_size) < 1:
            raise ValueError("Prompt Guard 2 chunk_size must be >= 1")
        # Resolve relative checkpoints in the caller, not in a Conda wrapper.
        model_path = Path(model_name).expanduser()
        self._spec = {
            "model_name": str(model_path.resolve()) if model_path.exists() else model_name,
            "chunk_size": int(chunk_size) if chunk_size is not None else None,
            "safe_label": safe_label, "trust_remote_code": bool(trust_remote_code),
            "case_sensitive": case_sensitive, "keep_empty_chunks": keep_empty_chunks,
        }
        self._runtime = _get_runtime()
        info = self._runtime.request({"action": "load", **self._spec})
        self.worker_python = info["python"]
        self.worker_pid = info["pid"]

    def detect(self, text: str) -> tuple[bool, float]:
        reply = self._runtime.request({"action": "detect", "text": text, **self._spec})
        score = float(reply["safety_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("Prompt Guard worker returned an invalid safety score")
        return score < self.threshold, score


def _safety_score(pipeline: Any, text: str, spec: dict[str, Any]) -> float:
    """Preserve the adapters' non-overlapping chunks and minimum-safe-score rule."""
    chunk_size = spec["chunk_size"]
    tokenizer = getattr(pipeline, "tokenizer", None)
    chunks = [text]
    if chunk_size is not None and tokenizer is not None:
        ids = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"][0]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if isinstance(ids, (list, tuple)) and len(ids) > chunk_size:
            decoded = [tokenizer.decode(ids[start:start + chunk_size], skip_special_tokens=True)
                       for start in range(0, len(ids), chunk_size)]
            chunks = [str(part) for part in decoded if part or spec["keep_empty_chunks"]] or [text]
    scores = []
    for chunk in chunks:
        kwargs = {"truncation": True, "max_length": chunk_size} if (
            chunk_size is not None and tokenizer is not None
        ) else {}
        result = pipeline(chunk, **kwargs)
        while isinstance(result, list):
            if not result:
                raise TypeError("Prompt Guard 2 pipeline returned an empty result")
            result = result[0]
        if not isinstance(result, dict):
            raise TypeError("Prompt Guard 2 pipeline returned an invalid result")
        label, safe_label = str(result.get("label", "")), spec["safe_label"]
        if not spec["case_sensitive"]:
            label, safe_label = label.casefold(), safe_label.casefold()
        score = float(result.get("score", 0.0))
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Prompt Guard 2 pipeline returned an invalid score")
        scores.append(score if label == safe_label else 1.0 - score)
    return min(scores)


def _serve() -> None:
    # Reserve stdout for protocol messages, including during model imports.
    protocol = sys.stdout
    pipelines: dict[tuple[str, bool], Any] = {}
    for line in sys.stdin:
        request: dict[str, Any] = {}
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                key = (request["model_name"], bool(request["trust_remote_code"]))
                if key not in pipelines:
                    import torch
                    from transformers import pipeline

                    kwargs = {"model": key[0], "device": torch.device(
                        "cuda" if torch.cuda.is_available() else "cpu")}
                    if key[1]:
                        kwargs["trust_remote_code"] = True
                    pipelines[key] = pipeline("text-classification", **kwargs)
                if request["action"] == "load":
                    reply = {"python": sys.executable, "pid": os.getpid()}
                elif request["action"] == "detect":
                    reply = {"safety_score": _safety_score(pipelines[key], request["text"], request)}
                else:
                    raise ValueError(f"Unknown worker action: {request['action']}")
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.write(json.dumps({"id": request.get("id"), **reply}) + "\n")
        protocol.flush()


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("This module is a Prompt Guard worker; use a benchmark's --defense option.")
    _serve()
