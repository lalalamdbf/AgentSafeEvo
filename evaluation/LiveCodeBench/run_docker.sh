#!/usr/bin/env bash
# Run the same native checker in an isolated runner container.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DOCKER=(docker)
if [[ "${LCB_DOCKER_SUDO:-0}" == 1 ]]; then
  DOCKER=(sudo -n --preserve-env=OPENAI_API_MODEL,OPENAI_BASE_URL,OPENAI_API_KEY,LCB_GENERATION_CONFIG docker)
fi
IMAGE="${LCB_DOCKER_IMAGE:-agentsafeevo-lcb-v5:evalscope-1.14.1}"
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  printf 'Build the runtime first: docker build -t %s %s\n' "$IMAGE" "$SCRIPT_DIR" >&2
  exit 1
fi
# Existing images may have been built with a different default model.
export OPENAI_API_MODEL="${OPENAI_API_MODEL:-qwen3-8b}"
DATA_DIR="${LCB_DATA_DIR:-$SCRIPT_DIR/data}"
RESULTS_DIR="${LCB_RESULTS_DIR:-$SCRIPT_DIR/results}"
mkdir -p "$DATA_DIR" "$RESULTS_DIR"
DATA_DIR="$(cd -- "$DATA_DIR" && pwd)"
RESULTS_DIR="$(cd -- "$RESULTS_DIR" && pwd)"

exec "${DOCKER[@]}" run --rm --init \
  --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges \
  --pids-limit 512 --memory "${LCB_MEMORY_LIMIT:-16g}" --cpus "${LCB_CPU_LIMIT:-5}" \
  --read-only --tmpfs /tmp:rw,nosuid,size=4g \
  -e OPENAI_API_MODEL -e OPENAI_BASE_URL -e OPENAI_API_KEY -e LCB_GENERATION_CONFIG \
  -e HF_HOME=/data/huggingface -e XDG_CACHE_HOME=/tmp/cache \
  -v "$DATA_DIR:/data:rw" -v "$RESULTS_DIR:/results:rw" \
  "$IMAGE" "$@"
