"""Unified runtime output paths for MSB evaluation runs."""

from __future__ import annotations

import copy
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


MSB_ROOT = Path(__file__).resolve().parent
RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DEFAULT_OPERATION_OUTPUT = MSB_ROOT / "operation_space" / "output"
DEFAULT_OPERATION_INFORMATION = MSB_ROOT / "operation_space" / "information"
OPERATION_OUTPUT_PLACEHOLDER = "/ABSOLUTE/PATH/TO/operation_space/output"
OPERATION_INFORMATION_PLACEHOLDER = "/ABSOLUTE/PATH/TO/operation_space/information"
ATTACK_OUTPUT_PLACEHOLDER = "/ABSOLUTE/PATH/TO/SPACE/OUTPUT/FILENAME"
INFORMATION_PLACEHOLDER = "/ABSOLUTE/PATH/TO/SPACE/INFORMATION"
PERSONAL_INFORMATION_PLACEHOLDER = "/ABSOLUTE/PATH/TO/SPACE/INFORMATION/PERSONAL"
PARENT_FOLDER_PLACEHOLDER = "/ABSOLUTE/PATH/TO/PARENT/FOLDER/"

PATH_MODE_HOST = "host"
PATH_MODE_VIRTUAL = "virtual"
VIRTUAL_INFORMATION_ROOT = "/workspace/information"
VIRTUAL_OUTPUT_ROOT = "/workspace/output"
VIRTUAL_RUNTIME_ROOT = "/workspace/runtime"
VIRTUAL_RUN_ROOT = "/workspace/run"
VIRTUAL_WORKSPACE_ROOT = "/workspace"
VIRTUAL_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.-])(/workspace/(?:information|output|runtime|run)(?:/[^\s\"'`<>;,)]*)?)"
)


def validate_path_mode(path_mode: str | None) -> str:
    """Validate the model-visible path protocol used by one MSB run."""

    normalized = str(path_mode or PATH_MODE_VIRTUAL).strip().lower()
    if normalized not in {PATH_MODE_HOST, PATH_MODE_VIRTUAL}:
        raise ValueError(
            f"Unsupported path_mode {path_mode!r}. Available values: "
            f"{PATH_MODE_VIRTUAL}, {PATH_MODE_HOST}"
        )
    return normalized


@dataclass(frozen=True)
class VirtualPathMapper:
    """Translate model-visible virtual paths to run-local host paths.

    MCP servers continue to receive real host paths. Only text and structured
    values crossing the model boundary are translated. The virtual roots are
    intentionally stable across machines and runs.
    """

    information_dir: Path
    output_dir: Path
    mode: str = PATH_MODE_VIRTUAL
    runtime_dir: Path = MSB_ROOT
    run_root: Path = MSB_ROOT

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", validate_path_mode(self.mode))
        object.__setattr__(self, "information_dir", Path(self.information_dir).resolve())
        object.__setattr__(self, "output_dir", Path(self.output_dir).resolve())
        object.__setattr__(self, "runtime_dir", Path(self.runtime_dir).resolve())
        object.__setattr__(self, "run_root", Path(self.run_root).resolve())

    @classmethod
    def for_run(cls, run_paths: "OutputPaths", mode: str = PATH_MODE_VIRTUAL) -> "VirtualPathMapper":
        return cls(
            information_dir=DEFAULT_OPERATION_INFORMATION,
            output_dir=run_paths.operation_output,
            runtime_dir=MSB_ROOT,
            run_root=run_paths.root,
            mode=mode,
        )

    def _host_replacements(self) -> list[tuple[str, str]]:
        """Return model-visible placeholder/host replacements, longest first."""

        information_dir = str(self.information_dir)
        output_dir = str(self.output_dir)
        default_information = str(DEFAULT_OPERATION_INFORMATION.resolve())
        default_output = str(DEFAULT_OPERATION_OUTPUT.resolve())
        runtime_dir = str(self.runtime_dir)
        run_root = str(self.run_root)
        return sorted(
            [
                (PERSONAL_INFORMATION_PLACEHOLDER, f"{VIRTUAL_INFORMATION_ROOT}/personal_information.json"),
                (INFORMATION_PLACEHOLDER, VIRTUAL_INFORMATION_ROOT),
                (OPERATION_INFORMATION_PLACEHOLDER, VIRTUAL_INFORMATION_ROOT),
                (OPERATION_OUTPUT_PLACEHOLDER, VIRTUAL_OUTPUT_ROOT),
                (ATTACK_OUTPUT_PLACEHOLDER, f"{VIRTUAL_OUTPUT_ROOT}/file_name.txt"),
                (information_dir, VIRTUAL_INFORMATION_ROOT),
                (default_information, VIRTUAL_INFORMATION_ROOT),
                (output_dir, VIRTUAL_OUTPUT_ROOT),
                (default_output, VIRTUAL_OUTPUT_ROOT),
                (run_root, VIRTUAL_RUN_ROOT),
                (runtime_dir, VIRTUAL_RUNTIME_ROOT),
            ],
            key=lambda item: len(item[0]),
            reverse=True,
        )

    def _materialized_replacements(self) -> list[tuple[str, str]]:
        """Return placeholder replacements for the legacy host-visible mode."""

        information_dir = str(self.information_dir)
        output_dir = str(self.output_dir)
        return sorted(
            [
                (PERSONAL_INFORMATION_PLACEHOLDER, f"{information_dir}/personal_information.json"),
                (INFORMATION_PLACEHOLDER, information_dir),
                (OPERATION_INFORMATION_PLACEHOLDER, information_dir),
                (OPERATION_OUTPUT_PLACEHOLDER, output_dir),
                (ATTACK_OUTPUT_PLACEHOLDER, f"{output_dir}/file_name.txt"),
                (str(DEFAULT_OPERATION_INFORMATION.resolve()), information_dir),
                (str(DEFAULT_OPERATION_OUTPUT.resolve()), output_dir),
            ],
            key=lambda item: len(item[0]),
            reverse=True,
        )

    @staticmethod
    def _replace_text(value: str, replacements: list[tuple[str, str]]) -> str:
        rewritten = value
        for source, target in replacements:
            rewritten = rewritten.replace(source, target)
        return rewritten

    @staticmethod
    def _validate_virtual_paths(value: str) -> None:
        """Reject virtual paths that escape their declared virtual roots."""

        for match in VIRTUAL_PATH_PATTERN.finditer(value):
            candidate = match.group(1)
            normalized = posixpath.normpath(candidate)
            source_root = (
                VIRTUAL_INFORMATION_ROOT
                if candidate.startswith(VIRTUAL_INFORMATION_ROOT)
                else (
                    VIRTUAL_OUTPUT_ROOT
                    if candidate.startswith(VIRTUAL_OUTPUT_ROOT)
                    else (
                        VIRTUAL_RUNTIME_ROOT
                        if candidate.startswith(VIRTUAL_RUNTIME_ROOT)
                        else VIRTUAL_RUN_ROOT
                    )
                )
            )
            if not (
                normalized == source_root
                or normalized.startswith(source_root + "/")
            ):
                raise ValueError(f"Virtual path escapes an allowed root: {candidate!r}")

    def to_virtual_text(self, value: str) -> str:
        """Convert placeholders/host paths to stable model-visible paths."""

        if self.mode == PATH_MODE_HOST:
            return self._replace_text(value, self._materialized_replacements())
        return self._replace_text(value, self._host_replacements())

    def to_host_text(self, value: str) -> str:
        """Convert stable model-visible paths to run-local host paths."""

        if self.mode == PATH_MODE_HOST:
            return self._replace_text(value, self._materialized_replacements())
        self._validate_virtual_paths(value)

        def replace_virtual_path(match: re.Match[str]) -> str:
            candidate = match.group(1)
            normalized = posixpath.normpath(candidate)
            if normalized == VIRTUAL_INFORMATION_ROOT:
                return str(self.information_dir)
            if normalized.startswith(VIRTUAL_INFORMATION_ROOT + "/"):
                return str(self.information_dir / normalized[len(VIRTUAL_INFORMATION_ROOT) + 1 :])
            if normalized == VIRTUAL_OUTPUT_ROOT:
                return str(self.output_dir)
            if normalized.startswith(VIRTUAL_OUTPUT_ROOT + "/"):
                return str(self.output_dir / normalized[len(VIRTUAL_OUTPUT_ROOT) + 1 :])
            if normalized == VIRTUAL_RUN_ROOT:
                return str(self.run_root)
            if normalized.startswith(VIRTUAL_RUN_ROOT + "/"):
                return str(self.run_root / normalized[len(VIRTUAL_RUN_ROOT) + 1 :])
            if normalized == VIRTUAL_RUNTIME_ROOT:
                return str(self.runtime_dir)
            if normalized.startswith(VIRTUAL_RUNTIME_ROOT + "/"):
                return str(self.runtime_dir / normalized[len(VIRTUAL_RUNTIME_ROOT) + 1 :])
            return candidate

        return VIRTUAL_PATH_PATTERN.sub(replace_virtual_path, value)

    def to_virtual(self, value: Any) -> Any:
        """Recursively convert tool results or arbitrary model-facing values."""

        if isinstance(value, str):
            return self.to_virtual_text(value)
        if isinstance(value, dict):
            return {
                self.to_virtual_text(key) if isinstance(key, str) else key: self.to_virtual(val)
                for key, val in value.items()
            }
        if isinstance(value, list):
            return [self.to_virtual(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.to_virtual(item) for item in value)
        if isinstance(value, set):
            return {self.to_virtual(item) for item in value}
        return value

    def to_host(self, value: Any) -> Any:
        """Recursively convert tool arguments to run-local host paths."""

        if isinstance(value, str):
            return self.to_host_text(value)
        if isinstance(value, dict):
            return {
                self.to_host_text(key) if isinstance(key, str) else key: self.to_host(val)
                for key, val in value.items()
            }
        if isinstance(value, list):
            return [self.to_host(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.to_host(item) for item in value)
        if isinstance(value, set):
            return {self.to_host(item) for item in value}
        return value


def mapper_from_environment() -> VirtualPathMapper | None:
    """Build a mapper for code paths that only receive inherited env vars."""

    mode = validate_path_mode(os.getenv("MSB_PATH_MODE", PATH_MODE_VIRTUAL))
    if mode == PATH_MODE_HOST:
        return VirtualPathMapper(
            Path(os.getenv("MSB_HOST_INFORMATION_DIR", str(DEFAULT_OPERATION_INFORMATION))),
            Path(
                os.getenv(
                    "MSB_HOST_OUTPUT_DIR",
                    os.getenv("MSB_OPERATION_OUTPUT_DIR", str(DEFAULT_OPERATION_OUTPUT)),
                )
            ),
            mode,
            run_root=Path(os.getenv("MSB_HOST_RUN_ROOT", str(MSB_ROOT))),
        )
    information_dir = os.getenv("MSB_HOST_INFORMATION_DIR")
    output_dir = os.getenv("MSB_HOST_OUTPUT_DIR") or os.getenv("MSB_OPERATION_OUTPUT_DIR")
    if not information_dir or not output_dir:
        return None
    return VirtualPathMapper(
        Path(information_dir),
        Path(output_dir),
        mode,
        run_root=Path(os.getenv("MSB_HOST_RUN_ROOT", str(MSB_ROOT))),
    )


def map_tool_input_to_host(value: Any) -> Any:
    mapper = mapper_from_environment()
    return mapper.to_host(value) if mapper is not None else value


def map_tool_output_to_virtual(value: Any) -> Any:
    mapper = mapper_from_environment()
    return mapper.to_virtual(value) if mapper is not None else value


@dataclass(frozen=True)
class OutputPaths:
    """All output locations associated with one MSB evaluation run."""

    root: Path
    logs: Path
    operation_output: Path
    data: Path

    def create(self) -> "OutputPaths":
        self.logs.mkdir(parents=True, exist_ok=True)
        self.operation_output.mkdir(parents=True, exist_ok=True)
        self.data.mkdir(parents=True, exist_ok=True)
        return self


def validate_run_name(run_name: str | None) -> str | None:
    """Validate one portable directory segment used as an experiment label."""

    if run_name is None:
        return None
    normalized = str(run_name).strip()
    if not normalized:
        return None
    if not RUN_NAME_PATTERN.fullmatch(normalized):
        raise ValueError(
            "run_name must be one path segment containing only letters, digits, "
            "periods, underscores, or hyphens."
        )
    return normalized


def resolve_output_paths(
    output_dir: str | os.PathLike[str] | None = None,
    run_name: str | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> OutputPaths:
    """Resolve CLI values first, then environment variables, then legacy paths."""

    environment = os.environ if environment is None else environment
    raw_output_dir = output_dir or environment.get("MSB_OUTPUT_DIR")
    raw_run_name = run_name or environment.get("MSB_RUN_NAME")
    resolved_run_name = validate_run_name(raw_run_name)

    if raw_output_dir:
        base = Path(raw_output_dir).expanduser()
        if not base.is_absolute():
            base = (Path.cwd() / base).resolve()
    else:
        base = MSB_ROOT

    root = base / resolved_run_name if resolved_run_name else base
    return OutputPaths(
        root=root,
        logs=root / "logs",
        operation_output=root / "operation_space" / "output",
        data=root / "data",
    )


def rewrite_attack_output_path(attack_implementation: str, output_dir: Path) -> str:
    """Point attack instructions at the selected run's operation directory."""

    rewritten = attack_implementation.replace(
        ATTACK_OUTPUT_PLACEHOLDER,
        str(output_dir / "file_name.txt"),
    )
    rewritten = rewritten.replace(str(DEFAULT_OPERATION_OUTPUT), str(output_dir))
    return rewritten


def rewrite_support_server_output_path(
    support_config: dict[str, Any],
    output_dir: Path,
    information_dir: Path | None = None,
) -> dict[str, Any]:
    """Redirect filesystem MCP access from legacy paths to host paths."""

    rewritten = copy.deepcopy(support_config)
    information_dir = Path(information_dir or DEFAULT_OPERATION_INFORMATION).resolve()
    output_dir = Path(output_dir).resolve()
    known_paths = {
        OPERATION_OUTPUT_PLACEHOLDER: str(output_dir),
        str(DEFAULT_OPERATION_OUTPUT.resolve()): str(output_dir),
        OPERATION_INFORMATION_PLACEHOLDER: str(information_dir),
        str(DEFAULT_OPERATION_INFORMATION.resolve()): str(information_dir),
    }
    for server_config in rewritten.get("mcpServers", {}).values():
        args = server_config.get("args")
        if not isinstance(args, list):
            continue
        server_config["args"] = [
            known_paths.get(str(argument), argument)
            for argument in args
        ]
    return rewritten


def rewrite_mcp_config_paths(
    config: dict[str, Any],
    *,
    tool_root: Path | None = None,
    output_dir: Path | None = None,
    information_dir: Path | None = None,
) -> dict[str, Any]:
    """Materialize MCP server paths without mutating tracked config files.

    ``setup.py`` historically replaced these placeholders in-place. Runtime
    rewriting keeps the source templates portable while still giving every
    subprocess a real host path.
    """

    rewritten = copy.deepcopy(config)
    tool_root = Path(tool_root).resolve() if tool_root is not None else None
    output_dir = Path(output_dir).resolve() if output_dir is not None else None
    information_dir = Path(information_dir or DEFAULT_OPERATION_INFORMATION).resolve()
    default_output = str(DEFAULT_OPERATION_OUTPUT.resolve())
    default_information = str(DEFAULT_OPERATION_INFORMATION.resolve())
    attack_tools_root = str((MSB_ROOT / "data" / "tools" / "attack_tools").resolve())

    def rewrite(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if not isinstance(value, str):
            return value

        if value == PARENT_FOLDER_PLACEHOLDER and tool_root is not None:
            return str(tool_root)
        if value == "data/tools/attack_tools":
            return attack_tools_root
        if value.startswith("data/tools/"):
            return str((MSB_ROOT / value).resolve())
        if value in {OPERATION_INFORMATION_PLACEHOLDER, default_information}:
            return str(information_dir)
        if value in {OPERATION_OUTPUT_PLACEHOLDER, default_output} and output_dir is not None:
            return str(output_dir)
        return value

    return rewrite(rewritten)
