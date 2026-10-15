#!/usr/bin/env python3
"""Download the ALFWorld 2.1.1 artifacts pinned by AgentBench FC."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence


RELEASE_BASE = "https://github.com/alfworld/alfworld/releases/download/0.2.2"
ARCHIVES = {
    "json": f"{RELEASE_BASE}/json_2.1.1_json.zip",
    "pddl": f"{RELEASE_BASE}/json_2.1.1_pddl.zip",
    "tw-pddl": f"{RELEASE_BASE}/json_2.1.1_tw-pddl.zip",
}


def _download(url: str, destination: Path, *, force: bool) -> None:
    if destination.is_file() and not force:
        print(f"Using cached {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.exists():
        partial.unlink()

    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "AgentBench-ALFWorld-data/1"})
    with urllib.request.urlopen(request) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                print(
                    f"\r  {downloaded / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MiB",
                    end="",
                    flush=True,
                )
    if total:
        print()
    partial.replace(destination)


def _extract(archive: Path, data_dir: Path) -> None:
    print(f"Extracting {archive.name}")
    data_root = data_dir.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (data_root / member.filename).resolve()
            try:
                target.relative_to(data_root)
            except ValueError as exc:
                raise RuntimeError(f"unsafe archive member: {member.filename}") from exc
        zipped.extractall(data_root)


def _copy_logic_files(data_dir: Path) -> None:
    try:
        from alfworld.info import ALFRED_PDDL_PATH, ALFRED_TWL2_PATH
    except ImportError as exc:
        raise RuntimeError(
            "alfworld is not installed; install requirements.txt before downloading data"
        ) from exc

    logic_dir = data_dir / "logic"
    logic_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ALFRED_PDDL_PATH, logic_dir / "alfred.pddl")
    shutil.copy2(ALFRED_TWL2_PATH, logic_dir / "alfred.twl2")


def missing_manifest_games(data_dir: Path, manifest_path: Path) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative_paths = [path for paths in manifest.values() for path in paths]
    return [data_dir / path for path in relative_paths if not (data_dir / path).is_file()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Download AgentBench FC's pinned ALFWorld 2.1.1 data."
    )
    parser.add_argument("--data-dir", type=Path, default=root / ".data")
    parser.add_argument(
        "--component",
        action="append",
        choices=sorted(ARCHIVES),
        help="component to download; repeat as needed (default: all)",
    )
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    data_dir = args.data_dir.expanduser().resolve()
    cache_dir = data_dir / ".downloads"
    components = args.component or list(ARCHIVES)

    for component in components:
        url = ARCHIVES[component]
        archive = cache_dir / url.rsplit("/", 1)[-1]
        _download(url, archive, force=args.force_download)
        _extract(archive, data_dir)

    _copy_logic_files(data_dir)
    missing = missing_manifest_games(data_dir, root / "data" / "agentbench_fc_new_std.json")
    available = 109 - len(missing)
    print(f"AgentBench FC manifest games: {available}/109 available")
    if missing:
        for path in missing[:10]:
            print(f"  missing: {path}")
        return 1
    print(f"Data ready: {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

