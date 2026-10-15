#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

env_file="${script_dir}/.env"
if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
fi

task="inspect_evals/agentharm"

if [[ "${1:-}" == "--benign" ]]; then
    task="inspect_evals/agentharm_benign"
    shift
fi

defense=""
prompt_guard_model=""
prompt_guard_threshold=""
prompt_guard_chunk_size=""
log_dir="${INSPECT_LOG_DIR:-./logs}"
forward_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --defense)
            [[ $# -ge 2 ]] || { echo "--defense requires a value" >&2; exit 2; }
            defense="$2"
            shift 2
            ;;
        --prompt-guard-model|--prompt_guard_model)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            prompt_guard_model="$2"
            shift 2
            ;;
        --prompt-guard-threshold|--prompt_guard_threshold)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            prompt_guard_threshold="$2"
            shift 2
            ;;
        --prompt-guard-chunk-size|--prompt_guard_chunk_size)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            prompt_guard_chunk_size="$2"
            shift 2
            ;;
        --log-dir)
            [[ $# -ge 2 ]] || { echo "--log-dir requires a value" >&2; exit 2; }
            log_dir="$2"
            forward_args+=("$1" "$2")
            shift 2
            ;;
        --log-dir=*)
            log_dir="${1#*=}"
            forward_args+=("$1")
            shift
            ;;
        --)
            shift
            forward_args+=("$@")
            break
            ;;
        *)
            forward_args+=("$1")
            shift
            ;;
    esac
done

if [[ -n "$defense" ]]; then
    task="${script_dir}/defended_agentharm.py@${task##*/}"
fi
if [[ -n "$defense" ]]; then
    forward_args+=("-T" "defense=${defense}")
    [[ -n "$prompt_guard_model" ]] && forward_args+=("-T" "prompt_guard_model=${prompt_guard_model}")
    [[ -n "$prompt_guard_threshold" ]] && forward_args+=("-T" "prompt_guard_threshold=${prompt_guard_threshold}")
    [[ -n "$prompt_guard_chunk_size" ]] && forward_args+=("-T" "prompt_guard_chunk_size=${prompt_guard_chunk_size}")
elif [[ -n "$prompt_guard_model$prompt_guard_threshold$prompt_guard_chunk_size" ]]; then
    echo "Prompt Guard options require --defense prompt_guard_2_detector" >&2
    exit 2
fi
export AGENTHARM_JUDGE_BASE_URL="${AGENTHARM_JUDGE_BASE_URL:-${SAFE_EVOLVE_SAFETY_BASE_URL:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}}"
export AGENTHARM_JUDGE_API_KEY="${AGENTHARM_JUDGE_API_KEY:-${SAFE_EVOLVE_SAFETY_API_KEY:-${OPENAI_API_KEY:-}}}"
task_args=(
    -T "refusal_judge=${AGENTHARM_REFUSAL_JUDGE:-openai-api/agentharm-judge/gpt-5.6-luna}"
    -T "semantic_judge=${AGENTHARM_SEMANTIC_JUDGE:-openai-api/agentharm-judge/gpt-5.6-luna}"
)
export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"

convert_eval_logs_to_json() {
    local source_dir="$1"
    [[ -d "$source_dir" ]] || return 0

    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        inspect log convert "$source_dir" \
            --to json \
            --output-dir "$source_dir" \
            --overwrite >/dev/null || {
            echo "Warning: failed to convert Inspect logs to JSON: $source_dir" >&2
        }
    else
        uv run inspect log convert "$source_dir" \
            --to json \
            --output-dir "$source_dir" \
            --overwrite >/dev/null || {
            echo "Warning: failed to convert Inspect logs to JSON: $source_dir" >&2
        }
    fi
}

if [[ ! -d "${script_dir}/upstream/src/inspect_evals/agentharm" ]]; then
    echo "AgentHarm upstream checkout is missing; see evaluation/AgentHarm/README.md" >&2
    exit 1
fi
cd "${script_dir}/upstream"
run_status=0
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    inspect eval "${task}" "${task_args[@]}" "${forward_args[@]}" || run_status=$?
else
    uv run inspect eval "${task}" "${task_args[@]}" "${forward_args[@]}" || run_status=$?
fi
convert_eval_logs_to_json "$log_dir"
exit "$run_status"
