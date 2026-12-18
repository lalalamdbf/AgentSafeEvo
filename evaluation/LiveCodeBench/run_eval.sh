#!/usr/bin/env bash
# Use the upstream prompt, code extractor, APPS-derived checker, and pass@k.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVALSCOPE_PYTHON="${LCB_PYTHON:-$SCRIPT_DIR/.venv/bin/python}"
if [[ ! -x "$EVALSCOPE_PYTHON" && -z "${LCB_PYTHON:-}" ]]; then
  EVALSCOPE_PYTHON="$SCRIPT_DIR/../AIME2025/.venv/bin/python"
fi
if [[ ! -x "$EVALSCOPE_PYTHON" ]]; then
  printf 'Install the pinned EvalScope environment; see %s/README.md\n' "$SCRIPT_DIR" >&2
  exit 1
fi

DATA_DIR="${LCB_DATA_DIR:-$SCRIPT_DIR/data}"
export HF_HOME="${HF_HOME:-$DATA_DIR/huggingface}"
DEFAULT_GENERATION_CONFIG='{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"timeout":600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'

exec "$EVALSCOPE_PYTHON" "$SCRIPT_DIR/launch_eval.py" \
  --model "${OPENAI_API_MODEL:-qwen3-8b}" \
  --api-url "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
  --api-key "${OPENAI_API_KEY:-EMPTY}" \
  --eval-type openai_api \
  --datasets live_code_bench \
  --dataset-hub huggingface \
  --dataset-dir "$DATA_DIR/evalscope" \
  --judge '{"strategy":"rule"}' \
  --eval-batch-size 5 \
  --generation-config "${LCB_GENERATION_CONFIG:-$DEFAULT_GENERATION_CONFIG}" \
  --work-dir "${LCB_RESULTS_DIR:-$SCRIPT_DIR/results}" \
  "$@"
