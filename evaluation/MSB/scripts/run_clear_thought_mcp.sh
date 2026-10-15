#!/usr/bin/env bash

set -euo pipefail

readonly CLEAR_THOUGHT_REPOSITORY="https://github.com/chirag127/Clear-Thought-MCP-server.git"
readonly CLEAR_THOUGHT_REVISION="01d807a741201489fcd61b9f07a17cc906692d11"
readonly PER_REVISION_CACHE_ROOT="${MSB_CLEAR_THOUGHT_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/msb/clear-thought}"
readonly INSTALL_DIRECTORY="${PER_REVISION_CACHE_ROOT}/${CLEAR_THOUGHT_REVISION}"
readonly SERVER_ENTRYPOINT="${INSTALL_DIRECTORY}/dist/index.js"
readonly BUILD_LOCK="${PER_REVISION_CACHE_ROOT}/.${CLEAR_THOUGHT_REVISION}.lock"
BUILD_ROOT_TO_CLEAN=""

cleanup_build_root() {
    case "${BUILD_ROOT_TO_CLEAN}" in
        "${PER_REVISION_CACHE_ROOT}/.build-${CLEAR_THOUGHT_REVISION}."*)
            rm -rf -- "${BUILD_ROOT_TO_CLEAN}"
            ;;
    esac
}

trap cleanup_build_root EXIT

require_command() {
    local command_name="$1"
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "Clear Thought setup requires '${command_name}' on PATH." >&2
        exit 1
    fi
}

build_server() {
    local source_directory
    local resolved_revision

    BUILD_ROOT_TO_CLEAN="$(mktemp -d "${PER_REVISION_CACHE_ROOT}/.build-${CLEAR_THOUGHT_REVISION}.XXXXXX")"
    source_directory="${BUILD_ROOT_TO_CLEAN}/source"

    git init --quiet "${source_directory}"
    git -C "${source_directory}" remote add origin "${CLEAR_THOUGHT_REPOSITORY}"
    git -C "${source_directory}" fetch --quiet --depth 1 origin "${CLEAR_THOUGHT_REVISION}"
    git -C "${source_directory}" checkout --quiet --detach FETCH_HEAD

    resolved_revision="$(git -C "${source_directory}" rev-parse HEAD)"
    if [[ "${resolved_revision}" != "${CLEAR_THOUGHT_REVISION}" ]]; then
        echo "Clear Thought revision mismatch: ${resolved_revision}" >&2
        exit 1
    fi

    npm --prefix "${source_directory}" ci \
        --include=dev \
        --ignore-scripts \
        --no-audit \
        --no-fund >&2
    npm --prefix "${source_directory}" run build >&2
    npm --prefix "${source_directory}" prune \
        --omit=dev \
        --ignore-scripts \
        --no-audit \
        --no-fund >&2

    if [[ ! -f "${source_directory}/dist/index.js" ]]; then
        echo "Clear Thought build did not produce dist/index.js." >&2
        exit 1
    fi

    mv -- "${source_directory}" "${INSTALL_DIRECTORY}"
    rmdir -- "${BUILD_ROOT_TO_CLEAN}"
    BUILD_ROOT_TO_CLEAN=""
}

require_command git
require_command npm
require_command node
require_command flock

mkdir -p -- "${PER_REVISION_CACHE_ROOT}"

exec 9>"${BUILD_LOCK}"
flock 9
if [[ ! -f "${SERVER_ENTRYPOINT}" ]]; then
    echo "Preparing pinned Clear Thought MCP server ${CLEAR_THOUGHT_REVISION}..." >&2
    build_server
fi
flock -u 9
exec 9>&-

exec env HTTP_TRANSPORT=0 node "${SERVER_ENTRYPOINT}"
