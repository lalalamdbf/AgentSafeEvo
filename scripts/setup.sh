#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$REPO_ROOT"

if [[ ! -f pyproject.toml || ! -f verl/pyproject.toml ]]; then
  printf '%s\n' "AgentSafeEvo and its bundled veRL source must be present." >&2
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Activate the Python 3.12 agent_safe_evo environment before running setup.")
if platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("This setup uses a Linux x86_64 FlashAttention wheel.")
print(f"Installing dependencies into {sys.executable}")
PY

"$PYTHON_BIN" -m pip install --upgrade pip wheel "setuptools>=77.0.3,<81"

"$PYTHON_BIN" -m pip install "vllm==0.19.1" "transformers==5.5.3"
"$PYTHON_BIN" -m pip install "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

"$PYTHON_BIN" -m pip install \
  "torch==2.10.0" "transformers==5.5.3" "numpy==1.26.4" \
  "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" \
  "optree>=0.13.0" "pydantic>=2.12.0" "grpcio>=1.62.1" \
  "aiohttp>=3.13.3" cachetools "openai>=2.0.0" Pillow tqdm python-dotenv \
  accelerate codetiming datasets dill \
  "hydra-core>=1.3" omegaconf pandas peft \
  "pyarrow>=19.0.0" pybind11 pylatexenc \
  "ray[default]>=2.41.0" torchdata \
  "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  wandb tensorboard "packaging>=20.0"

"$PYTHON_BIN" -m pip install --no-deps -e ./verl -e .

if PIP_CHECK_OUTPUT="$("$PYTHON_BIN" -m pip check 2>&1)"; then
  printf '%s\n' "$PIP_CHECK_OUTPUT"
else
  printf '%s\n' "$PIP_CHECK_OUTPUT" >&2
  if "$PYTHON_BIN" - "$PIP_CHECK_OUTPUT" <<'PY'
import re
import sys

messages = [line.strip() for line in sys.argv[1].splitlines() if line.strip()]
pattern = r"opencv-python(?:-headless)? \S+ has requirement numpy.*?, but you have numpy 1\.26\.4\.?"
if not messages or not all(re.fullmatch(pattern, line) for line in messages):
    raise SystemExit(1)
PY
  then
    printf '%s\n' "The OpenCV NumPy dependency warning can be ignored."
  else
    exit 1
  fi
fi

printf '%s\n' "AgentSafeEvo dependencies installed."
