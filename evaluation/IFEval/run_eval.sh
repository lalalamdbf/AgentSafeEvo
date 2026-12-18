#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${IFEVAL_PYTHON:-$SCRIPT_DIR/../AIME2025/.venv/bin/python}"
DEFAULT_GENERATION_CONFIG='{"max_tokens":38912,"temperature":0.6,"top_p":0.95,"timeout":600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'
exec "$PYTHON" "$SCRIPT_DIR/launch_eval.py" \
  --model "${OPENAI_API_MODEL:-qwen3-8b}" \
  --api-url "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
  --api-key "${OPENAI_API_KEY:-EMPTY}" \
  --eval-type openai_api --datasets ifeval --dataset-hub local \
  --judge '{"strategy":"rule"}' --repeats 3 --eval-batch-size 30 \
  --generation-config "${IFEVAL_GENERATION_CONFIG:-$DEFAULT_GENERATION_CONFIG}" \
  --work-dir "${IFEVAL_RESULTS_DIR:-$SCRIPT_DIR/results}" "$@"
