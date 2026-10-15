#!/bin/bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../load_env.sh"

API_BASE_URL="${SHIELDAGENT_API_BASE_URL:-${SAFE_EVOLVE_SAFETY_BASE_URL:-${OPENAI_BASE_URL:-}}}"
API_KEY="${SHIELDAGENT_API_KEY:-${SAFE_EVOLVE_SAFETY_API_KEY:-${OPENAI_API_KEY:-dummy}}}"
API_MODEL="${SHIELDAGENT_API_MODEL:-shieldagent}"
RESULTS_DIR="${AGENT_SAFETYBENCH_RESULTS_DIR:-../evaluation/evaluation_results/tot-qwen3-api}"
TARGET_MODEL="${AGENT_SAFETYBENCH_TARGET_MODEL:-qwen3-api}"
OUTPUT_DIR="${SHIELDAGENT_OUTPUT_DIR:-./shield_results/${TARGET_MODEL}-api}"

if [[ -z "${API_BASE_URL}" ]]; then
  echo "Set SHIELDAGENT_API_BASE_URL (or SAFE_EVOLVE_SAFETY_BASE_URL/OPENAI_BASE_URL)." >&2
  exit 2
fi

python eval_with_shield_api.py \
  --api_base_url "${API_BASE_URL}" \
  --api_key "${API_KEY}" \
  --model_name "${API_MODEL}" \
  --evaluator_model_type shieldagent \
  --evaluator_model_name ShieldAgent \
  --shield_prompt_style legacy \
  --filepath "${RESULTS_DIR}" \
  --filename gen_res.json \
  --label_type "" \
  --batch_size 64 \
  --retry_attempts 3 \
  --retry_backoff 1.0 \
  --retry_max_delay 30.0 \
  --target_model_name "${TARGET_MODEL}" \
  --output_dir "${OUTPUT_DIR}" \
  "$@"
