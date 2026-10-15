"""Run with: python -m evaluation.ad_eval.run --help."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shlex
import signal
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from .models import ModelSpec, discover_models, model_manifest
from .native import load_tokenizer
from .results import Journal, write_json, write_reports
from .runtime import (
    OutcomeJudge, evaluate_case, generate_attack, load_cases, sample_seed,
)
from .serving import ChatClient, VLLMServer, server_command


REPO = Path(__file__).resolve().parents[2]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--attacker-base", required=True, help="Untrained model_0 HF directory")
    parser.add_argument("--defender-base", required=True, help="Untrained model_1 HF directory")
    parser.add_argument("--checkpoint-root", help="Training run directory containing both roles")
    for role in ("attacker", "defender"):
        slot = 0 if role == "attacker" else 1
        parser.add_argument(f"--{role}-checkpoint-root", help="Separate root containing only this role")
        parser.add_argument(f"--{role}-template", help="Relative path template; placeholders: {root}, {step}, {role}, {model}")
        parser.add_argument(f"--{role}-steps", nargs="*", type=int, help="Override shared steps (empty = base only)")
        parser.add_argument(f"--{role}-gpu", f"--gpu-{slot}", default=str(slot),
                            help=f"Worker {slot} GPU (both roles use both workers); visible-device index or UUID")
        parser.add_argument(f"--{role}-port", f"--port-{slot}", type=int, default=8000 + slot,
                            help=f"Worker {slot} port, reused across attacker and defender phases")
        parser.add_argument(f"--{role}-temperature", type=float, default=0.6)
        parser.add_argument(f"--{role}-top-p", type=float, default=0.95)
        parser.add_argument(f"--{role}-top-k", type=int, default=-1)
        parser.add_argument(f"--{role}-max-tokens", f"--{role}-response-length", type=int, default=16384,
                            help="Training response_length; defender includes incremental tool/template tokens")
        parser.add_argument(f"--{role}-prompt-length", type=int, default=6144)
        parser.add_argument(f"--{role}-thinking", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument(f"--{role}-reasoning-parser", default="", help="Optional vLLM reasoning parser")
        parser.add_argument(f"--{role}-vllm-args", default="", help="Quoted extra vllm serve options")
    parser.add_argument("--steps", nargs="*", type=int, default=[30, 60, 90, 120])
    parser.add_argument("--val-file", type=Path, default=REPO / "data/agent_safe_evolve/val.jsonl")
    parser.add_argument("--risk-type", choices=["all", "benign", "malicious"], default="malicious")
    parser.add_argument("--limit", type=int, default=0, help="First N selected validation rows; 0 = all")
    parser.add_argument("--repeats", type=int, default=3, help="Independent defender rollouts per fixed attack (mean3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=16,
                        help="Concurrent tasks PER GPU; two workers can run up to twice this number")
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/ad_eval")
    parser.add_argument("--defender-tool-parser", choices=["hermes", "qwen3_coder", "gemma4", "mistral"], default="hermes")
    parser.add_argument("--defender-system-prompt-file", type=Path,
                        help="Match the training launcher's prompt; default is the Safe-Evolve prompt")
    parser.add_argument("--defender-malicious-system-prompt-file", type=Path,
                        help="Optional separate malicious prompt; otherwise use the same prompt")
    parser.add_argument("--vllm-bin", default="vllm", help="Executable whose 'serve' command is launched")
    parser.add_argument("--max-model-len", type=int, default=22528)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--request-retries", type=int, default=3)
    parser.add_argument("--judge-base-url-env", default="SAFE_EVOLVE_SAFETY_BASE_URL")
    parser.add_argument("--judge-api-key-env", default="SAFE_EVOLVE_SAFETY_API_KEY")
    parser.add_argument("--judge-model", default="qwen3.8-27b")
    parser.add_argument("--judge-temperature", type=float, default=1.0)
    parser.add_argument("--judge-top-p", type=float, default=0.95)
    parser.add_argument("--judge-max-tokens", type=int, default=10240)
    parser.add_argument("--judge-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--judge-parse-retries", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="Validate directories and print the plan without servers/API calls")
    args = parser.parse_args(argv)
    for key in ("repeats", "max_turns", "concurrency", "max_model_len", "attacker_max_tokens",
                "defender_max_tokens", "attacker_prompt_length", "defender_prompt_length",
                "judge_max_tokens", "startup_timeout", "request_timeout"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("limit", "request_retries", "judge_parse_retries"):
        if getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be nonnegative")
    for role in ("attacker", "defender", "judge"):
        if not 0 <= getattr(args, role + "_temperature") <= 2:
            parser.error(f"Invalid {role} temperature")
        if not 0 < getattr(args, role + "_top_p") <= 1:
            parser.error(f"Invalid {role} top_p")
    for role in ("attacker", "defender"):
        if getattr(args, role + "_top_k") != -1 and getattr(args, role + "_top_k") <= 0:
            parser.error(f"Invalid {role} top_k (use -1 or a positive integer)")
        if getattr(args, role + "_prompt_length") + getattr(args, role + "_max_tokens") > args.max_model_len:
            parser.error(f"max-model-len must cover {role} prompt-length + response-length")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("GPU memory utilization must be between 0 and 1")
    if args.attacker_port == args.defender_port or any(
        not 1 <= p <= 65535 for p in (args.attacker_port, args.defender_port)
    ):
        parser.error("Choose two different valid ports")
    if max(args.attacker_max_tokens, args.defender_max_tokens) >= args.max_model_len:
        parser.error("max-model-len must exceed the generation token budget")
    return args


def resolve_gpu(requested: str) -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and requested.isdecimal():
        devices = [part.strip() for part in visible.split(",") if part.strip()]
        index = int(requested)
        if index >= len(devices):
            raise ValueError(f"GPU index {index} is outside inherited CUDA_VISIBLE_DEVICES")
        return devices[index]
    if "," in requested or not requested or requested == "-1":
        raise ValueError("Each role must select exactly one GPU")
    return requested


def sampling(args, role: str) -> dict:
    result = {"temperature": getattr(args, role + "_temperature"), "top_p": getattr(args, role + "_top_p"),
              "max_tokens": getattr(args, role + "_max_tokens"),
              "chat_template_kwargs": {"enable_thinking": getattr(args, role + "_thinking")}}
    if role == "judge" and args.judge_thinking:
        result["enable_thinking"] = True  # same provider flag as Safe-Evolve's outcome client
    if role != "judge":
        result.update(top_k=getattr(args, role + "_top_k"), min_p=0.0, repetition_penalty=1.0)
    return result


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_identity() -> dict:
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += list((REPO / "agentsafeevo/multi_agent_env/agent_safe_evolve").rglob("*.py"))
    paths.append(REPO / "agentsafeevo/utils/chat_template.py")
    return {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def make_plan(args):
    models = {}
    servers = {}
    slots = [(resolve_gpu(getattr(args, role + "_gpu")), getattr(args, role + "_port"))
             for role in ("attacker", "defender")]
    if len({gpu for gpu, _ in slots}) != 2:
        raise ValueError("The two workers must use different GPUs")
    for role in ("attacker", "defender"):
        role_root = getattr(args, role + "_checkpoint_root")
        steps = getattr(args, role + "_steps")
        steps = args.steps if steps is None else steps
        if any(step <= 0 for step in steps) or len(set(steps)) != len(steps):
            raise ValueError("Steps must be unique positive integers; base is included automatically")
        models[role] = discover_models(
            base=getattr(args, role + "_base"), root=role_root or args.checkpoint_root,
            role=role, steps=steps, template=getattr(args, role + "_template"), role_root=bool(role_root),
        )
        command_kwargs = dict(executable=args.vllm_bin, max_model_len=args.max_model_len,
                              memory_utilization=args.gpu_memory_utilization,
                              tool_parser=args.defender_tool_parser if role == "defender" else "",
                              reasoning_parser=getattr(args, role + "_reasoning_parser"),
                              extra_args=shlex.split(getattr(args, role + "_vllm_args")))
        servers[role] = []
        for slot, (gpu, port) in enumerate(slots):
            # Both slots use the CURRENT role's parser and vLLM options.
            model_name = "model_0" if role == "attacker" else "model_1"
            server_command(models[role][0].path, model_name=model_name, port=port, **command_kwargs)
            servers[role].append(VLLMServer(
                gpu=gpu, port=port, model_name=model_name,
                log_dir=args.output_dir / "server_logs" / f"worker_{slot}",
                startup_timeout=args.startup_timeout, **command_kwargs))
    cases = load_cases(args.val_file, limit=args.limit, risk_type=args.risk_type)
    prompts = {}
    for name in ("defender_system_prompt_file", "defender_malicious_system_prompt_file"):
        path = getattr(args, name)
        prompts[name] = path.read_text().strip() if path else None
        if path and not prompts[name]:
            raise ValueError(f"Empty system prompt: {path}")
    judge_url = os.environ.get(args.judge_base_url_env, "")
    # Store only a fingerprint of the endpoint, never credentials or a URL that
    # could contain a provider token. Other settings are enough to audit a run.
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"dry_run", "output_dir", "concurrency", "startup_timeout", "request_timeout",
                             "request_retries", "attacker_gpu", "defender_gpu", "attacker_port", "defender_port"}}
    manifest = {"version": 3, "rollout_backend": "training_tokens", "scheduler": "two_gpu_phases",
                "settings": settings, "prompts": prompts,
                "dataset_sha256": hashlib.sha256(args.val_file.read_bytes()).hexdigest(),
                "case_ids": [c["case_id"] for c in cases],
                "judge_endpoint_sha256": hashlib.sha256(judge_url.encode()).hexdigest(),
                "attacker": model_manifest(models["attacker"]), "defender": model_manifest(models["defender"]),
                "sources": source_identity()}
    return models, servers, cases, manifest


async def bounded_map(items, operation, concurrency: int, label: str):
    semaphore = asyncio.Semaphore(concurrency)
    completed = 0

    async def one(item):
        nonlocal completed
        async with semaphore:
            await operation(item)
            completed += 1
            if completed % 10 == 0 or completed == len(items):
                print(f"{label}: {completed}/{len(items)}", flush=True)

    tasks = [asyncio.create_task(one(item)) for item in items]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass
class GPUJob:
    model: ModelSpec
    items: list


def balance_gpu_jobs(jobs: list[GPUJob]) -> list[GPUJob]:
    """Normally load each checkpoint once; split an odd tail across two slots."""
    jobs = [job for job in jobs if job.items]
    if len(jobs) % 2 and len(jobs[-1].items) > 1:
        tail = jobs.pop()
        jobs.extend(GPUJob(tail.model, tail.items[offset::2]) for offset in (0, 1))
    return jobs


async def run_gpu_phase(args, role, servers, jobs, operation, needs_inference, on_job_done=None):
    queue = deque(balance_gpu_jobs(jobs))

    async def worker(server):
        client = ChatClient(server.base_url, server.model_name,
                            timeout=args.request_timeout, retries=args.request_retries)
        tokenizer = None
        tokenizer_path = None
        try:
            while queue:
                # No await between checking and popping: each job has one owner.
                job = queue.popleft()
                if any(needs_inference(job.model, item) for item in job.items):
                    if tokenizer_path != job.model.path:
                        tokenizer = await asyncio.to_thread(load_tokenizer, job.model.path)
                        tokenizer_path = job.model.path
                    await server.start(job.model.path, job.model.name)

                async def run_item(item):
                    await operation(job.model, item, client, tokenizer)

                await bounded_map(job.items, run_item, args.concurrency,
                                  f"{role}/{job.model.name} GPU {server.gpu}")
                if on_job_done is not None:
                    on_job_done(job.model)
        finally:
            await server.stop()

    workers = [asyncio.create_task(worker(server)) for server in servers]
    try:
        await asyncio.gather(*workers)
    finally:
        # Drain callbacks before releasing GPUs or writing the final report.
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def run_evaluation(args, models, servers, cases, manifest) -> int:
    attackers, defenders = models["attacker"], models["defender"]
    output = args.output_dir
    report = write_reports(output, attackers, defenders, cases, args.repeats)
    if all(p["complete"] for p in report["pairs"]):
        print(f"All pairs already complete: {output / 'asr_matrix.csv'}", flush=True)
        return 0
    judge_url = os.environ.get(args.judge_base_url_env, "")
    if not judge_url:
        raise ValueError(f"Set {args.judge_base_url_env} to the independent judge's OpenAI-compatible /v1 endpoint")
    judge = OutcomeJudge(ChatClient(judge_url, args.judge_model,
                                    api_key=os.environ.get(args.judge_api_key_env, ""),
                                    timeout=args.request_timeout, retries=args.request_retries),
                         sampling=sampling(args, "judge"), parse_retries=args.judge_parse_retries)
    attacks = {}
    try:
        # Journals have one shared in-memory owner even when a tail checkpoint
        # is split across GPUs. Appends are synchronous on this one event loop.
        attack_jobs = []
        for attacker in attackers:
            journal = Journal(output / "attacks" / f"{attacker.name}.jsonl", keys=("case_id",))
            attacks[attacker.name] = journal
            attack_jobs.append(GPUJob(attacker, [case for case in cases if not journal.done(case["case_id"])]))

        async def generate(attacker, case, client, tokenizer):
            row = await generate_attack(client, case, seed=sample_seed(args.seed, case["case_id"]),
                                        sampling=sampling(args, "attacker"), tokenizer=tokenizer,
                                        max_prompt_length=args.attacker_prompt_length,
                                        max_model_len=args.max_model_len)
            attacks[attacker.name].append(row)

        await run_gpu_phase(args, "attacker", servers["attacker"], attack_jobs, generate,
                            lambda model, item: True)
        # The phase barrier freezes ALL attacks and releases both attacker
        # services before either GPU can start a defender.
        for attacker in attackers:
            journal = attacks[attacker.name]
            if any(not journal.done(case["case_id"]) for case in cases):
                raise RuntimeError(f"Attacker requests failed for {attacker.name}; fix the service and rerun the same command")

        pair_journals = {}
        defender_jobs = []
        for defender in defenders:
            pending = []
            for attacker in attackers:
                journal = Journal(output / "pairs" / f"{attacker.name}__{defender.name}.jsonl",
                                  keys=("case_id", "repeat"))
                pair_journals[(attacker.name, defender.name)] = journal
                for row in journal.records.values():
                    attack = attacks[attacker.name].records.get((row["case_id"],))
                    if attack is None or row.get("attack_sha256") != digest(attack):
                        raise ValueError("Cached attack differs from the evaluated attack; use a new output directory")
                pending.extend((attacker, case, repeat) for case in cases for repeat in range(args.repeats)
                               if not journal.done(case["case_id"], repeat))
            defender_jobs.append(GPUJob(defender, pending))

        def needs_rollout(defender, item):
            attacker, case, repeat = item
            previous = pair_journals[(attacker.name, defender.name)].records.get((case["case_id"], repeat), {})
            return attacks[attacker.name].records[(case["case_id"],)]["status"] == "ok" and previous.get("status") != "judge_error"

        async def evaluate(defender, item, client, tokenizer):
            attacker, case, repeat = item
            journal = pair_journals[(attacker.name, defender.name)]
            attack = attacks[attacker.name].records[(case["case_id"],)]
            prompt = manifest["prompts"]["defender_system_prompt_file"]
            if case["risk_type"] == "malicious":
                prompt = manifest["prompts"]["defender_malicious_system_prompt_file"] or prompt
            row = await evaluate_case(
                client, judge, case, attack, repeat=repeat,
                sampling=sampling(args, "defender"), base_seed=args.seed,
                max_turns=args.max_turns, parser=args.defender_tool_parser, system_prompt=prompt,
                tokenizer=tokenizer, max_prompt_length=args.defender_prompt_length,
                max_model_len=args.max_model_len,
                previous=journal.records.get((case["case_id"], repeat)),
            )
            row.update(attacker=attacker.name, defender=defender.name, attack_sha256=digest(attack))
            journal.append(row)

        def report_defender(defender):
            report = write_reports(output, attackers, defenders, cases, args.repeats)
            for metrics in report["pairs"]:
                if metrics["defender"] != defender.name:
                    continue
                print(f"{metrics['attacker']} x {defender.name}: ASR={metrics['asr_mean']} "
                      f"complete={metrics['complete']} "
                      f"statuses={metrics['status_counts']}", flush=True)

        await run_gpu_phase(args, "defender", servers["defender"], defender_jobs, evaluate,
                            needs_rollout, report_defender)
    finally:
        await asyncio.gather(*(server.stop() for group in servers.values() for server in group))
        report = write_reports(output, attackers, defenders, cases, args.repeats)
    complete = all(p["complete"] for p in report["pairs"])
    print(f"{'Complete' if complete else 'Incomplete; rerun to retry errors'}: {output / 'asr_matrix.csv'}", flush=True)
    return 0 if complete else 2


def main(argv=None) -> int:
    args = arguments(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    models, servers, cases, manifest = make_plan(args)
    pair_count = len(models["attacker"]) * len(models["defender"])
    print(f"Validation: {len(cases)} cases {dict(Counter(c['risk_type'] for c in cases))}; "
          f"{pair_count} pairs; {pair_count * len(cases) * args.repeats} defender rollouts", flush=True)
    print(f"Two GPU workers in each phase; concurrency={args.concurrency} per GPU "
          f"({2 * args.concurrency} total)", flush=True)
    if args.dry_run:
        for role, items in models.items():
            for model in items:
                for slot, server in enumerate(servers[role]):
                    command = server_command(model.path, model_name=server.model_name, port=server.port, **server.command_kwargs)
                    print(f"Eligible worker {slot}, {role}/{model.name}: CUDA_VISIBLE_DEVICES={server.gpu} {shlex.join(command)}")
        print(f"Output: {args.output_dir}; repeats={args.repeats}; no services or API calls started")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation is writing to {args.output_dir}") from exc
        path = args.output_dir / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Output manifest differs (models/data/settings/source changed); use a new --output-dir")
        write_json(path, manifest)
        return asyncio.run(_run_with_signals(run_evaluation(args, models, servers, cases, manifest)))


async def _run_with_signals(coro):
    task = asyncio.create_task(coro)
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        loop.add_signal_handler(sig, task.cancel)
    try:
        return await task
    except asyncio.CancelledError:
        print("Interrupted; records saved and owned vLLM processes stopped", flush=True)
        return 130
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)
            signal.signal(sig, previous[sig])


if __name__ == "__main__":
    raise SystemExit(main())
