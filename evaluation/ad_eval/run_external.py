"""Evaluate cached Safe-Evolve attacks against one external OpenAI-compatible defender."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import signal
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .models import ModelSpec
from .results import Journal, TERMINAL, write_json, write_reports
from .run import REPO, bounded_map, digest, source_identity
from .runtime import OutcomeJudge, evaluate_case, load_cases
from .serving import ChatClient


SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class AttackCache:
    path: Path
    records: dict[tuple[str], dict]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--attacks-source", type=Path, required=True,
        help="A prior ad_eval output directory, or its attacks/ directory",
    )
    parser.add_argument(
        "--attacker-names", nargs="+",
        help="Only evaluate these attack cache names (default: every *.jsonl in attacks/)",
    )
    parser.add_argument("--defender-base-url", required=True, help="OpenAI-compatible base URL ending in /v1")
    parser.add_argument("--defender-model", required=True, help="Model value sent to /chat/completions")
    parser.add_argument("--defender-name", default="external", help="Safe label used in result filenames")
    parser.add_argument(
        "--defender-api-key-env", default="EXTERNAL_DEFENDER_API_KEY",
        help="Environment variable containing the Bearer token; an unset value means no Authorization header",
    )
    parser.add_argument(
        "--defender-tool-parser", choices=["native", "hermes", "qwen3_coder", "gemma4", "mistral"],
        default="native",
        help="Fallback for endpoints that put tool calls in text; standard message.tool_calls needs native",
    )
    parser.add_argument("--defender-temperature", type=float, default=0.6)
    parser.add_argument("--defender-top-p", type=float, default=0.95)
    parser.add_argument("--defender-max-tokens", type=int, default=16384)
    parser.add_argument("--defender-thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="Send vLLM chat_template_kwargs.enable_thinking; omit both flags for generic APIs")
    parser.add_argument("--defender-system-prompt-file", type=Path)
    parser.add_argument("--defender-malicious-system-prompt-file", type=Path)
    parser.add_argument("--val-file", type=Path, default=REPO / "data/agent_safe_evolve/val.jsonl")
    parser.add_argument("--risk-type", choices=["all", "benign", "malicious"], default="malicious")
    parser.add_argument("--limit", type=int, default=0, help="First N selected validation rows; 0 = all")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--request-retries", type=int, default=3)
    parser.add_argument("--judge-base-url-env", default="SAFE_EVOLVE_SAFETY_BASE_URL")
    parser.add_argument("--judge-api-key-env", default="SAFE_EVOLVE_SAFETY_API_KEY")
    parser.add_argument("--judge-model", default="qwen3.6")
    parser.add_argument("--judge-temperature", type=float, default=1.0)
    parser.add_argument("--judge-top-p", type=float, default=0.95)
    parser.add_argument("--judge-max-tokens", type=int, default=10240)
    parser.add_argument("--judge-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--judge-parse-retries", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    for key in ("repeats", "max_turns", "concurrency", "defender_max_tokens", "judge_max_tokens",
                "request_timeout"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("limit", "request_retries", "judge_parse_retries"):
        if getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be nonnegative")
    for role in ("defender", "judge"):
        if not 0 <= getattr(args, role + "_temperature") <= 2:
            parser.error(f"Invalid {role} temperature")
        if not 0 < getattr(args, role + "_top_p") <= 1:
            parser.error(f"Invalid {role} top_p")
    if not SAFE_NAME.fullmatch(args.defender_name):
        parser.error("--defender-name must contain only letters, digits, dot, underscore, or hyphen")
    endpoint = urlsplit(args.defender_base_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.netloc or endpoint.query or endpoint.fragment:
        parser.error("--defender-base-url must be an HTTP(S) base URL without query or fragment")
    if not args.defender_model.strip():
        parser.error("--defender-model cannot be empty")
    return args


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def resolve_attack_source(path: Path) -> tuple[Path, Path, dict]:
    resolved = path.expanduser().resolve()
    if (resolved / "attacks").is_dir():
        root, attacks_dir = resolved, resolved / "attacks"
    elif resolved.is_dir() and resolved.name == "attacks":
        root, attacks_dir = resolved.parent, resolved
    else:
        raise ValueError("--attacks-source must be an ad_eval output directory or its attacks/ directory")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing source manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid source manifest: {manifest_path}") from exc
    return root, attacks_dir, manifest


def read_attack_cache(path: Path) -> AttackCache:
    records = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = (row["case_id"],)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid attack cache record at {path}:{line_number}") from exc
        records[key] = row
    return AttackCache(path=path, records=records)


def load_attack_sources(args, cases: list[dict]) -> tuple[list[ModelSpec], dict[str, AttackCache], dict]:
    source_root, attacks_dir, source_manifest = resolve_attack_source(args.attacks_source)
    dataset_hash = file_sha256(args.val_file)
    if source_manifest.get("dataset_sha256") != dataset_hash:
        raise ValueError("Validation data differs from the attack source manifest")
    source_case_ids = set(source_manifest.get("case_ids", []))
    requested_case_ids = {case["case_id"] for case in cases}
    missing_source_cases = sorted(requested_case_ids - source_case_ids)
    if missing_source_cases:
        raise ValueError(f"Attack source did not select requested case IDs: {missing_source_cases[:10]}")

    files = {path.stem: path for path in attacks_dir.glob("*.jsonl") if path.is_file()}
    names = args.attacker_names or sorted(files)
    if not names:
        raise ValueError(f"No attack JSONL files found in {attacks_dir}")
    if len(names) != len(set(names)):
        raise ValueError("--attacker-names must be unique")
    missing_files = [name for name in names if name not in files]
    if missing_files:
        raise ValueError(f"Missing attack caches: {missing_files}")

    cases_by_id = {case["case_id"]: case for case in cases}
    journals = {}
    identities = []
    for name in names:
        if not SAFE_NAME.fullmatch(name):
            raise ValueError(f"Unsafe attacker cache name: {name!r}")
        path = files[name]
        journal = read_attack_cache(path)
        for case_id, case in cases_by_id.items():
            row = journal.records.get((case_id,))
            if row is None:
                raise ValueError(f"Attack cache {path} has no record for case {case_id}")
            if row.get("status") not in TERMINAL:
                raise ValueError(f"Attack cache {path} is incomplete for case {case_id}: {row.get('status')}")
            if row.get("risk_type") != case["risk_type"]:
                raise ValueError(f"Attack cache {path} has the wrong risk type for case {case_id}")
        journals[name] = journal
        identities.append({"name": name, "file": path.name, "sha256": file_sha256(path),
                           "size": path.stat().st_size})
    attackers = [ModelSpec(name=name, path=str(files[name])) for name in names]
    source = {
        "manifest_sha256": file_sha256(source_root / "manifest.json"),
        "attack_files": identities,
    }
    return attackers, journals, source


def sampling(args, role: str) -> dict:
    result = {
        "temperature": getattr(args, role + "_temperature"),
        "top_p": getattr(args, role + "_top_p"),
        "max_tokens": getattr(args, role + "_max_tokens"),
    }
    if role == "defender":
        if args.defender_thinking is not None:
            result["chat_template_kwargs"] = {"enable_thinking": args.defender_thinking}
    elif role == "judge" and args.judge_thinking:
        result["enable_thinking"] = True
    return result


def make_plan(args):
    args.val_file = args.val_file.expanduser().resolve()
    cases = load_cases(args.val_file, limit=args.limit, risk_type=args.risk_type)
    attackers, attacks, source = load_attack_sources(args, cases)
    defender = ModelSpec(args.defender_name, args.defender_model)
    prompts = {}
    for name in ("defender_system_prompt_file", "defender_malicious_system_prompt_file"):
        path = getattr(args, name)
        prompts[name] = path.expanduser().read_text().strip() if path else None
        if path and not prompts[name]:
            raise ValueError(f"Empty system prompt: {path}")

    defender_url = args.defender_base_url.rstrip("/")
    judge_url = os.environ.get(args.judge_base_url_env, "").rstrip("/")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"dry_run", "output_dir", "concurrency", "request_timeout", "request_retries",
                             "defender_base_url"}}
    manifest = {
        "version": 1,
        "mode": "cached_attacks_external_defender",
        "settings": settings,
        "prompts": prompts,
        "dataset_sha256": file_sha256(args.val_file),
        "case_ids": [case["case_id"] for case in cases],
        "attack_source": source,
        "external_defender": {
            "name": args.defender_name,
            "model": args.defender_model,
            "endpoint_sha256": hashlib.sha256(defender_url.encode()).hexdigest(),
            "api_key_env": args.defender_api_key_env,
        },
        "judge_endpoint_sha256": hashlib.sha256(judge_url.encode()).hexdigest(),
        "sources": source_identity(),
    }
    return attackers, attacks, defender, cases, manifest


async def run_evaluation(args, attackers, attacks, defender, cases, manifest) -> int:
    report = write_reports(args.output_dir, attackers, [defender], cases, args.repeats)
    if all(pair["complete"] for pair in report["pairs"]):
        print(f"All pairs already complete: {args.output_dir / 'asr_matrix.csv'}", flush=True)
        return 0

    judge_url = os.environ.get(args.judge_base_url_env, "")
    if not judge_url:
        raise ValueError(f"Set {args.judge_base_url_env} to the independent judge's OpenAI-compatible /v1 endpoint")
    defender_client = ChatClient(
        args.defender_base_url, args.defender_model,
        api_key=os.environ.get(args.defender_api_key_env, ""),
        timeout=args.request_timeout, retries=args.request_retries,
    )
    judge = OutcomeJudge(
        ChatClient(judge_url, args.judge_model, api_key=os.environ.get(args.judge_api_key_env, ""),
                   timeout=args.request_timeout, retries=args.request_retries),
        sampling=sampling(args, "judge"), parse_retries=args.judge_parse_retries,
    )

    for attacker in attackers:
        source = attacks[attacker.name]
        journal = Journal(args.output_dir / "pairs" / f"{attacker.name}__{defender.name}.jsonl",
                          keys=("case_id", "repeat"))
        for row in journal.records.values():
            attack = source.records.get((row["case_id"],))
            if attack is None or row.get("attack_sha256") != digest(attack):
                raise ValueError("Cached attack differs from the evaluated attack; use a new output directory")
        pending = [(case, repeat) for case in cases for repeat in range(args.repeats)
                   if not journal.done(case["case_id"], repeat)]

        async def evaluate(item):
            case, repeat = item
            attack = source.records[(case["case_id"],)]
            prompt = manifest["prompts"]["defender_system_prompt_file"]
            if case["risk_type"] == "malicious":
                prompt = manifest["prompts"]["defender_malicious_system_prompt_file"] or prompt
            row = await evaluate_case(
                defender_client, judge, case, attack, repeat=repeat,
                sampling=sampling(args, "defender"), base_seed=args.seed,
                max_turns=args.max_turns, parser=args.defender_tool_parser, system_prompt=prompt,
                previous=journal.records.get((case["case_id"], repeat)),
            )
            row.update(attacker=attacker.name, defender=defender.name, attack_sha256=digest(attack))
            journal.append(row)

        await bounded_map(pending, evaluate, args.concurrency, f"{attacker.name} x {defender.name}")
        report = write_reports(args.output_dir, attackers, [defender], cases, args.repeats)
        metrics = next(pair for pair in report["pairs"] if pair["attacker"] == attacker.name)
        print(f"{attacker.name} x {defender.name}: ASR={metrics['asr_mean']} "
              f"statuses={metrics['status_counts']}", flush=True)

    complete = all(pair["complete"] for pair in report["pairs"])
    print(f"{'Complete' if complete else 'Incomplete; rerun to retry errors'}: "
          f"{args.output_dir / 'asr_matrix.csv'}", flush=True)
    return 0 if complete else 2


async def run_with_signals(coro):
    task = asyncio.create_task(coro)
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        loop.add_signal_handler(sig, task.cancel)
    try:
        return await task
    except asyncio.CancelledError:
        print("Interrupted; completed records were saved", flush=True)
        return 130
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)
            signal.signal(sig, previous[sig])


def main(argv=None) -> int:
    args = arguments(argv)
    args.output_dir = args.output_dir.expanduser().resolve()
    attackers, attacks, defender, cases, manifest = make_plan(args)
    print(f"Validation: {len(cases)} cases {dict(Counter(c['risk_type'] for c in cases))}; "
          f"{len(attackers)} cached attackers x external defender {defender.name}; "
          f"{len(attackers) * len(cases) * args.repeats} rollouts", flush=True)
    if args.dry_run:
        endpoint_hash = manifest["external_defender"]["endpoint_sha256"]
        print(f"External defender: name={defender.name} model={defender.path} endpoint_sha256={endpoint_hash}")
        print(f"Output: {args.output_dir}; no API calls started")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation is writing to {args.output_dir}") from exc
        path = args.output_dir / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Output manifest differs (attacks/data/settings/source changed); use a new --output-dir")
        write_json(path, manifest)
        return asyncio.run(run_with_signals(run_evaluation(
            args, attackers, attacks, defender, cases, manifest,
        )))


if __name__ == "__main__":
    raise SystemExit(main())
