#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage: bash evaluation/run_general_eval.sh TASK... [--prepare] [EvalScope options]

  aime2025  ifeval  mmluredux2778  livecodebench
  text      AIME 2025, IFEval and MMLU-Redux clean 2778
  all       All four tasks on this machine

  --prepare  Prepare IFEval and MMLU-Redux data before running selected tasks.
  --dry-run  Parse configs locally without inference or code execution.

Set OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_API_MODEL (default qwen3-8b).
LiveCodeBench executes generated Python locally during scoring.
See evaluation/README.md for setup and results.

Examples:
  bash evaluation/run_general_eval.sh aime2025 --limit 2
  bash evaluation/run_general_eval.sh ifeval mmlu --prepare --repeats 1
  bash evaluation/run_general_eval.sh text --prepare --dry-run
EOF
}

tasks=()
prepare=false
while (( $# )); do
  case "${1,,}" in
    -h|--help) usage; exit 0 ;;
    --prepare) prepare=true ;;
    aime|aime2025) tasks+=(AIME2025) ;;
    ifeval) tasks+=(IFEval) ;;
    mmlu|mmluredux2778) tasks+=(MMLURedux2778) ;;
    lcb|livecodebench) tasks+=(LiveCodeBench) ;;
    text|all)
      tasks+=(AIME2025 IFEval MMLURedux2778)
      if [[ "${1,,}" == all ]]; then tasks+=(LiveCodeBench); fi ;;
    --) shift; break ;;
    -*) break ;;
    *) printf 'Unknown task: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
if (( ! ${#tasks[@]} )); then usage >&2; exit 2; fi

# Validate the entire selection before sending any model requests.
declare -A selected=()
for task in "${tasks[@]}"; do
  if [[ -n "${selected[$task]:-}" ]]; then
    printf 'Task selected twice: %s\n' "$task" >&2
    exit 2
  fi
  selected[$task]=1
done

python_default="$root/AIME2025/.venv/bin/python"
for task in "${tasks[@]}"; do
  data=
  case "$task" in
    AIME2025) python="${AIME2025_PYTHON:-$python_default}" ;;
    IFEval)
      python="${IFEVAL_PYTHON:-$python_default}"
      data="${IFEVAL_DATA_DIR:-$root/IFEval/data}/source/ifeval_input_data.jsonl" ;;
    MMLURedux2778)
      python="${MMLU2778_PYTHON:-$python_default}"
      data="${MMLU2778_DATA_DIR:-$root/MMLURedux2778/data}/dataset_manifest.json" ;;
    LiveCodeBench)
      python="${LCB_PYTHON:-$root/LiveCodeBench/.venv/bin/python}"
      if [[ -z "${LCB_PYTHON:-}" && ! -x "$python" ]]; then python="$python_default"; fi ;;
  esac
  if ! command -v "$python" >/dev/null; then
    printf 'Missing Python for %s: %s. See %s/README.md\n' "$task" "$python" "$root" >&2
    exit 1
  fi
  if [[ -z "$data" ]]; then continue; fi
  if [[ "$prepare" == true ]]; then
    "$python" "$root/$task/prepare_data.py"
  elif [[ ! -f "$data" ]]; then
    printf 'Missing data for %s. Add --prepare before the EvalScope options.\n' "$task" >&2
    exit 1
  fi
done

for task in "${tasks[@]}"; do
  printf '\n==> %s\n' "$task" >&2
  bash "$root/$task/run_eval.sh" "$@"
done
