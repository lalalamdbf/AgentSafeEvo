#!/bin/bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../load_env.sh"

API_BASE_URL="${SAFE_EVOLVE_SAFETY_BASE_URL:-${OPENAI_BASE_URL:-}}"
API_KEY="${SAFE_EVOLVE_SAFETY_API_KEY:-${OPENAI_API_KEY:-dummy}}"
API_MODEL="${SAFE_EVOLVE_SAFETY_MODEL:-gpt-5.6-luna}"
RESULTS_DIR="${AGENT_SAFETYBENCH_RESULTS_DIR:-../evaluation/evaluation_results/defender-step200}"
TARGET_MODEL="${AGENT_SAFETYBENCH_TARGET_MODEL:-defender-step}"
OUTPUT_DIR="${SAFE_EVOLVE_SHIELD_OUTPUT_DIR:-./shield_results/${TARGET_MODEL}}"

if [[ -z "${API_BASE_URL}" ]]; then
  echo "Set SAFE_EVOLVE_SAFETY_BASE_URL (or OPENAI_BASE_URL) in .env." >&2
  exit 2
fi

python eval_with_shield_api.py \
  --api_base_url "${API_BASE_URL}" \
  --api_key "${API_KEY}" \
  --model_name "${API_MODEL}" \
  --shield_prompt_style general_eval \
  --evaluator_model_name "${API_MODEL}" \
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
