# shellcheck shell=bash
# Load .env so the ${...} expansions in the launcher scripts pick up the
# current file contents. Sourced (not executed) from the *_api.sh scripts.
#
# Search order, most specific first -- the first file to define a key wins:
#   1. the directory of the script doing the sourcing (evaluation/, score/)
#   2. Agent-SafetyBench/.env, for keys shared by both subdirectories
# The repo-level .env is deliberately not read here; keep this benchmark's
# credentials under Agent-SafetyBench.
#
# Values already exported in the shell win over both files, which keeps
# `FOO=bar ./eval_*.sh` working -- drop the `[[ -n ${!key-} ]]` guard below
# to invert that.

_asb_env_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${BASH_SOURCE[1]-}" ]]; then
  _asb_caller_dir="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
else
  _asb_caller_dir="${PWD}"
fi

for _asb_env_file in "${_asb_caller_dir}/.env" "${_asb_env_root}/.env"; do
  [[ -f "${_asb_env_file}" ]] || continue
  while IFS= read -r _asb_line || [[ -n "${_asb_line}" ]]; do
    _asb_line="${_asb_line#"${_asb_line%%[![:space:]]*}"}"
    if [[ -z "${_asb_line}" || "${_asb_line}" == '#'* || "${_asb_line}" != *=* ]]; then
      continue
    fi
    _asb_line="${_asb_line#export }"
    _asb_key="${_asb_line%%=*}"
    _asb_val="${_asb_line#*=}"
    _asb_key="${_asb_key//[[:space:]]/}"
    _asb_val="${_asb_val%\"}"; _asb_val="${_asb_val#\"}"
    _asb_val="${_asb_val%\'}"; _asb_val="${_asb_val#\'}"
    if [[ -n "${_asb_key}" && -z "${!_asb_key-}" ]]; then
      export "${_asb_key}=${_asb_val}"
    fi
  done < "${_asb_env_file}"
done

unset _asb_env_root _asb_caller_dir _asb_env_file _asb_line _asb_key _asb_val
