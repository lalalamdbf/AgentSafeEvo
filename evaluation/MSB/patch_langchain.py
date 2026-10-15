"""Install the MSB compatibility patch in the active Python environment."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import shutil


def patch_langchain(*, check: bool = False) -> int:
    """Apply or verify the patch without rewriting MCP configuration templates."""
    if metadata.version("langchain") != "0.3.27":
        raise RuntimeError("Install MSB requirements in its evaluation environment first; this patch requires langchain==0.3.27.")

    import langchain

    source = Path(__file__).resolve().parent / "scripts" / "agent.py"
    target = Path(langchain.__file__).resolve().parent / "agents" / "agent.py"
    if target.read_bytes() == source.read_bytes():
        print("MSB LangChain compatibility patch: OK")
        return 0
    if check:
        print("MSB LangChain compatibility patch is missing. Run this script without --check.")
        return 1
    shutil.copy2(source, target)
    print(f"Installed MSB LangChain compatibility patch: {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the installed patch without changing files.")
    args = parser.parse_args()
    return patch_langchain(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
