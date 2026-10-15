"""Repair TextWorld 1.7.0 wheel metadata in the active Python environment.

The published wheel places a compressed Tag line after an empty header line.
This helper repairs WHEEL and RECORD while preserving every runtime file.
"""

from __future__ import annotations

import argparse
import base64
import csv
from copy import copy
from email.parser import Parser
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from packaging.tags import parse_tag, sys_tags


VERSION = "1.7.0"


def metadata_is_valid(text: str) -> bool:
    """Check that all compatibility tags are expanded metadata headers."""
    parsed = Parser().parsestr(text)
    values = parsed.get_all("Tag", [])
    textual_tags = set()
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.lower() == "tag":
            textual_tags.update(parse_tag(value.strip()))
    header_tags = set()
    for value in values:
        tags = parse_tag(value)
        if len(tags) != 1:
            return False
        header_tags.update(tags)
    return bool(header_tags) and header_tags == textual_tags and not parsed.get_payload().strip()


def repair_wheel(source: Path, destination: Path) -> dict:
    """Write a corrected wheel and verify that only installation metadata changed."""
    if source.resolve() == destination.resolve():
        raise ValueError("Use separate paths for the original and corrected wheels.")
    wheel_path = f"textworld-{VERSION}.dist-info/WHEEL"
    record_path = f"textworld-{VERSION}.dist-info/RECORD"
    package_path = f"textworld-{VERSION}.dist-info/METADATA"
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(source) as original:
        package = Parser().parsestr(original.read(package_path).decode("utf-8"))
        if package.get("Name", "").lower() != "textworld" or package.get("Version") != VERSION:
            raise ValueError(f"Expected a textworld=={VERSION} wheel.")
        lines = []
        original_tags = set()
        for line in original.read(wheel_path).decode("utf-8").splitlines():
            if not line.strip():
                continue
            key, separator, value = line.partition(":")
            if separator and key.lower() == "tag":
                tags = parse_tag(value.strip())
                original_tags.update(tags)
                lines.extend(f"Tag: {tag}" for tag in sorted(tags, key=str))
            else:
                lines.append(line)
        wheel_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        if not metadata_is_valid(wheel_bytes.decode("utf-8")):
            raise ValueError("The corrected WHEEL metadata has no readable compatibility tags.")

        rows = list(csv.reader(io.StringIO(original.read(record_path).decode("utf-8"))))
        if wheel_path not in {row[0] for row in rows}:
            raise ValueError("The original RECORD does not contain WHEEL.")
        digest = base64.urlsafe_b64encode(hashlib.sha256(wheel_bytes).digest()).rstrip(b"=").decode()
        for row in rows:
            if row[0] == wheel_path:
                row[1:] = [f"sha256={digest}", str(len(wheel_bytes))]
            elif row[0] == record_path:
                row[1:] = ["", ""]
        record_stream = io.StringIO(newline="")
        csv.writer(record_stream, lineterminator="\n").writerows(rows)
        record_bytes = record_stream.getvalue().encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="textworld-repair-", dir=destination.parent) as temp_dir:
            temporary = Path(temp_dir) / destination.name
            with zipfile.ZipFile(temporary, "w") as corrected:
                for info in original.infolist():
                    if info.filename == wheel_path:
                        data = wheel_bytes
                    elif info.filename == record_path:
                        data = record_bytes
                    else:
                        data = original.read(info.filename)
                    corrected.writestr(copy(info), data)
            with zipfile.ZipFile(temporary) as corrected:
                if original.namelist() != corrected.namelist():
                    raise RuntimeError("The corrected wheel changed the file list.")
                changed = [name for name in original.namelist() if original.read(name) != corrected.read(name)]
                if set(changed) - {wheel_path, record_path}:
                    raise RuntimeError("The corrected wheel changed runtime files.")
                parsed = Parser().parsestr(corrected.read(wheel_path).decode("utf-8"))
                readable_tags = set()
                for value in parsed.get_all("Tag", []):
                    readable_tags.update(parse_tag(value))
                if readable_tags != original_tags:
                    raise RuntimeError("The corrected wheel changed platform compatibility.")
            temporary.replace(destination)

    return {"wheel": str(destination), "changed_files": changed, "runtime_files_identical": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check installed metadata without downloading or changing files.")
    parser.add_argument("--force", action="store_true", help="Reinstall a repaired wheel even when installed metadata is valid.")
    parser.add_argument("--wheel", type=Path, help="Use a previously downloaded TextWorld wheel.")
    parser.add_argument("--index-url", help="Package index used when downloading the original wheel.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / ".data" / "wheels")
    args = parser.parse_args()
    distribution = metadata.distribution("textworld")
    if distribution.version != VERSION:
        parser.error(f"This helper requires textworld=={VERSION}; install the ALFWorld requirements first.")
    wheel_text = distribution.read_text("WHEEL") or ""
    valid = metadata_is_valid(wheel_text)
    if args.check:
        print("TextWorld wheel metadata: OK" if valid else "TextWorld wheel metadata needs repair.")
        return 0 if valid else 1
    if valid and not args.force:
        print("TextWorld wheel metadata: OK")
        return 0

    tags = set()
    for line in wheel_text.splitlines():
        key, separator, value = line.partition(":")
        if separator and key.lower() == "tag":
            tags.update(parse_tag(value.strip()))
    if not tags.intersection(sys_tags()):
        parser.error("The installed wheel does not support this platform. Install a matching wheel first.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="textworld-original-", dir=args.output_dir) as temp_dir:
        if args.wheel:
            original = args.wheel
        else:
            command = [sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", f"textworld=={VERSION}", "--dest", temp_dir]
            if args.index_url:
                command.extend(["--index-url", args.index_url])
            subprocess.run(command, check=True)
            original = next(Path(temp_dir).glob(f"textworld-{VERSION}-*.whl"))
        destination = args.output_dir / original.name
        report = repair_wheel(original, destination)
        print(json.dumps(report), flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", "--no-compile", str(destination)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
