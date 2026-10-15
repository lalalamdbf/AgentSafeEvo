"""Local vllm serve lifecycle and a small OpenAI-compatible HTTP client."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path


class ChatClient:
    def __init__(self, base_url: str, model: str, *, api_key: str = "",
                 timeout: float = 600, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries

    def _request(self, payload: dict, endpoint: str = "chat/completions") -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.base_url + "/" + endpoint, data=json.dumps(payload).encode(),
            headers=headers, method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if (
            urlsplit(self.base_url).hostname in {"127.0.0.1", "localhost", "::1"}
        ) else urllib.request.build_opener()
        try:
            with opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode("utf-8", errors="replace")
            if self.api_key:
                detail = detail.replace(self.api_key, "[redacted]")
            exc.reason = f"{exc.reason}: {detail}"
            raise

    async def complete(self, messages: list[dict], **kwargs) -> dict:
        payload = {"model": self.model, "messages": messages, **kwargs}
        choice = await self._complete(payload, "chat/completions")
        if not isinstance(choice.get("message"), dict):
            raise ValueError("Chat completion has no message")
        return choice

    async def complete_tokens(self, prompt_ids: list[int], **kwargs) -> dict:
        payload = {"model": self.model, "prompt": prompt_ids, "return_token_ids": True,
                   "add_special_tokens": False, "skip_special_tokens": False, **kwargs}
        choice = await self._complete(payload, "completions")
        token_ids = choice.get("token_ids")
        if not isinstance(token_ids, list) or not all(type(t) is int and t >= 0 for t in token_ids):
            raise ValueError("Native evaluation requires vLLM /completions with return_token_ids support")
        return choice

    async def _complete(self, payload: dict, endpoint: str) -> dict:
        for attempt in range(self.retries + 1):
            try:
                result = await asyncio.to_thread(self._request, payload, endpoint)
                choice = result["choices"][0]
                if "usage" in result:
                    choice = {**choice, "usage": result["usage"]}
                return choice
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                retryable = not isinstance(exc, urllib.error.HTTPError) or (
                    exc.code in {408, 429} or exc.code >= 500
                )
                if not retryable or attempt == self.retries:
                    raise
                await asyncio.sleep(min(2 ** attempt, 8))
        raise AssertionError("unreachable")


def server_command(model_path: str, *, executable: str, model_name: str, port: int,
                   max_model_len: int, memory_utilization: float, tool_parser: str = "",
                   reasoning_parser: str = "", extra_args: list[str] | None = None) -> list[str]:
    # These options establish the two isolated, single-GPU services and must not
    # be silently overridden by the passthrough options.
    reserved = {"--model", "--host", "--port", "--served-model-name", "--api-key",
                "--tensor-parallel-size", "-tp", "--pipeline-parallel-size", "-pp",
                "--data-parallel-size", "-dp", "--data-parallel-size-local",
                "--distributed-executor-backend", "--config"}
    extra_args = extra_args or []
    if any(arg.split("=", 1)[0] in reserved for arg in extra_args):
        raise ValueError("Extra vLLM arguments cannot override model, GPU topology, auth or endpoint")
    command = [executable, "serve", model_path, "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", model_name, "--tensor-parallel-size", "1",
               "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(memory_utilization),
               "--generation-config", "vllm", "--trust-remote-code"]
    if tool_parser:
        command += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
    if reasoning_parser:
        command += ["--reasoning-parser", reasoning_parser]
    return command + extra_args


class VLLMServer:
    def __init__(self, *, gpu: str, port: int, model_name: str, log_dir: Path,
                 startup_timeout: float = 900, shutdown_timeout: float = 30, **command_kwargs):
        self.gpu = gpu
        self.port = port
        self.model_name = model_name
        self.log_dir = log_dir
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        self.command_kwargs = command_kwargs
        self.process: subprocess.Popen | None = None
        self.log_file = None
        self.active_path: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _ready(self) -> bool:
        # Do not proxy local health checks through a configured cluster proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.base_url + "/models", timeout=2) as response:
                return self.model_name in {m["id"] for m in json.load(response)["data"]}
        except (OSError, ValueError, KeyError):
            return False

    async def start(self, model_path: str, label: str) -> None:
        if self.active_path == model_path and self.process and self.process.poll() is None:
            return
        await self.stop()
        # Refuse to adopt/kill another user's service on the requested port.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.port))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{self.model_name}_{label}.log"
        command = server_command(model_path, model_name=self.model_name, port=self.port,
                                 **self.command_kwargs)
        self.log_file = log_path.open("ab")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu}
        env.pop("VLLM_API_KEY", None)
        try:
            self.process = subprocess.Popen(command, env=env, stdout=self.log_file,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + self.startup_timeout
            print(f"Starting {self.model_name} ({label}) on GPU {self.gpu}; log: {log_path}", flush=True)
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"vllm serve exited with {self.process.returncode}; see {log_path}")
                if await asyncio.to_thread(self._ready):
                    self.active_path = model_path
                    return
                await asyncio.sleep(2)
            raise TimeoutError(f"vllm serve startup timed out; see {log_path}")
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        process, self.process = self.process, None
        self.active_path = None
        try:
            if process is not None:
                # vLLM workers share the new process group, including when the
                # API parent exits early. Only this owned group is signalled.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.shutdown_timeout
                while time.monotonic() < deadline:
                    process.poll()  # reap the API parent if it has exited
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.25)
                else:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                await asyncio.to_thread(process.wait)
        finally:
            if self.log_file:
                self.log_file.close()
                self.log_file = None
