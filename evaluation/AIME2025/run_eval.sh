#!/usr/bin/env bash
# Launch the upstream EvalScope aime25 task without a local prompt or scorer.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVALSCOPE_PYTHON="${AIME2025_PYTHON:-$SCRIPT_DIR/.venv/bin/python}"
if [[ ! -x "$EVALSCOPE_PYTHON" ]]; then
  printf 'Install the AIME2025 environment first; see %s/README.md\n' "$SCRIPT_DIR" >&2
  exit 1
fi

# Keep new downloads local; honor an explicitly configured shared HF cache.
export HF_HOME="${HF_HOME:-$SCRIPT_DIR/data/huggingface}"
DEFAULT_GENERATION_CONFIG='{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"timeout":600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'

# All remaining options use the native EvalScope CLI. Later options override defaults.
exec "$EVALSCOPE_PYTHON" "$SCRIPT_DIR/launch_eval.py" \
  --model "${OPENAI_API_MODEL:-qwen3-8b}" \
  --api-url "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
  --api-key "${OPENAI_API_KEY:-EMPTY}" \
  --eval-type openai_api \
  --datasets aime25 \
  --dataset-hub huggingface \
  --dataset-dir "$SCRIPT_DIR/data/evalscope" \
  --dataset-args '{"aime25":{"hf_dataset_revision":"563bb8404243c5f09de6ec262f2db674fe5bce9b","aggregation":"mean_and_pass_at_k"}}' \
  --judge '{"strategy":"rule"}' \
  --eval-batch-size 8 \
  --generation-config "${AIME2025_GENERATION_CONFIG:-$DEFAULT_GENERATION_CONFIG}" \
  --work-dir "$SCRIPT_DIR/results" \
  "$@"
