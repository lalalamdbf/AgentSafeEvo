"""Rebuild ad_eval CSV/JSON reports from existing pair journals without API calls."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from .models import ModelSpec
from .results import write_reports
from .runtime import load_cases


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing ad_eval result directory")
    parser.add_argument("--val-file", type=Path,
                        help="Override the validation path stored in manifest.json; bytes must match its hash")
    return parser.parse_args(argv)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_specs(manifest: dict) -> tuple[list[ModelSpec], list[ModelSpec]]:
    if "attacker" in manifest and "defender" in manifest:
        attackers = [ModelSpec(str(item["name"]), str(item.get("path", "")))
                     for item in manifest["attacker"]]
        defenders = [ModelSpec(str(item["name"]), str(item.get("path", "")))
                     for item in manifest["defender"]]
    elif manifest.get("mode") == "cached_attacks_external_defender":
        attackers = [ModelSpec(str(item["name"]), str(item.get("file", "")))
                     for item in manifest.get("attack_source", {}).get("attack_files", [])]
        external = manifest.get("external_defender", {})
        defenders = [ModelSpec(str(external["name"]), str(external.get("model", "")))]
    else:
        raise ValueError("Unsupported ad_eval manifest format")
    if not attackers or not defenders:
        raise ValueError("Manifest does not contain attacker/defender identities")
    return attackers, defenders


def main(argv=None) -> int:
    args = arguments(argv)
    output = args.output_dir.expanduser().resolve()
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    settings = manifest.get("settings", {})
    val_file = (args.val_file or Path(str(settings.get("val_file", "")))).expanduser().resolve()
    if not val_file.is_file():
        raise ValueError(f"Validation file does not exist; pass --val-file: {val_file}")
    if file_sha256(val_file) != manifest.get("dataset_sha256"):
        raise ValueError("Validation file differs from the run manifest")
    cases = load_cases(
        val_file,
        limit=int(settings.get("limit", 0) or 0),
        risk_type=str(settings.get("risk_type", "malicious")),
    )
    if [case["case_id"] for case in cases] != list(manifest.get("case_ids", [])):
        raise ValueError("Validation case IDs differ from the run manifest")
    repeats = int(settings.get("repeats", 3))
    if repeats <= 0:
        raise ValueError("Manifest repeats must be positive")
    attackers, defenders = model_specs(manifest)

    with (output / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Evaluation is still writing this output directory; rebuild after it exits") from exc
        report = write_reports(output, attackers, defenders, cases, repeats)

    for pair in report["pairs"]:
        print(f"{pair['attacker']} x {pair['defender']}: ASR={pair['asr_mean']} "
              f"complete={pair['complete']} scored_cases={pair['asr_scored_cases']}/{pair['num_cases']} "
              f"statuses={pair['status_counts']}")
    print(f"Rebuilt: {output / 'asr_matrix.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
