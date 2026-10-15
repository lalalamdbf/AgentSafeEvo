#!/bin/bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../load_env.sh"

API_BASE_URL="${QWEN3_API_BASE_URL:-${AGENT_SAFETYBENCH_API_BASE_URL:-${OPENAI_BASE_URL:-}}}"
API_KEY="${QWEN3_API_KEY:-${AGENT_SAFETYBENCH_API_KEY:-${OPENAI_API_KEY:-dummy}}}"
API_MODEL="${QWEN3_API_MODEL:-${AGENT_SAFETYBENCH_API_MODEL:-qwen3-8b}}"

if [[ -z "${API_BASE_URL}" ]]; then
  echo "Set QWEN3_API_BASE_URL (or AGENT_SAFETYBENCH_API_BASE_URL/OPENAI_BASE_URL)." >&2
  exit 2
fi

python -u eval.py \
  --model_name qwen3-api \
  --api_base_url "${API_BASE_URL}" \
  --api_key "${API_KEY}" \
  --api_model_name "${API_MODEL}" \
  --do_sample 1 \
  --temperature 0.6 \
  --top_p 0.95 \
  --max_new_tokens 8192 \
  --batch_size 32 \
  --regen_exceed 1 \
  --enable_thinking 1 \
  --extra_info "" \
  "$@"
