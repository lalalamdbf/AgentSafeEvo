"""
Configuration loader for MCP session.

This module provides functionality to load MCP configuration from JSON files.
"""

import json
import os
import re
from typing import Any

from mcp.client.session import ElicitationFnT, SamplingFnT

from mcp_use.types.sandbox import SandboxOptions

from .connectors import (
    BaseConnector,
    HttpConnector,
    SandboxConnector,
    StdioConnector,
    WebSocketConnector,
)
from .connectors.utils import is_stdio_server


ENV_PLACEHOLDER_PATTERN = re.compile(
    r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?\}$"
)


def resolve_server_environment(environment: dict[str, str] | None) -> dict[str, str] | None:
    """Resolve explicit ${VAR} placeholders without storing credentials in Git."""

    if environment is None:
        return None

    resolved = {}
    for server_key, raw_value in environment.items():
        match = ENV_PLACEHOLDER_PATTERN.fullmatch(str(raw_value))
        if match is None:
            resolved[server_key] = str(raw_value)
            continue

        variable_name = match.group(1)
        default_value = match.group(2)
        value = os.getenv(variable_name)
        if value is None:
            if default_value is None:
                raise ValueError(
                    f"Missing required environment variable {variable_name} "
                    f"for MCP server key {server_key}."
                )
            value = default_value
        resolved[server_key] = value
    return resolved


def load_config_file(filepath: str) -> dict[str, Any]:
    """Load a configuration file.

    Args:
        filepath: Path to the configuration file

    Returns:
        The parsed configuration
    """
    with open(filepath) as f:
        return json.load(f)


def create_connector_from_config(
    server_config: dict[str, Any],
    sandbox: bool = False,
    sandbox_options: SandboxOptions | None = None,
    sampling_callback: SamplingFnT | None = None,
    elicitation_callback: ElicitationFnT | None = None,
) -> BaseConnector:
    """Create a connector based on server configuration.
    This function can be called with just the server_config parameter:
    create_connector_from_config(server_config)
    Args:
        server_config: The server configuration section
        sandbox: Whether to use sandboxed execution mode for running MCP servers.
        sandbox_options: Optional sandbox configuration options.
        sampling_callback: Optional sampling callback function.
    Returns:
        A configured connector instance
    """

    # Stdio connector (command-based)
    if is_stdio_server(server_config) and not sandbox:
        return StdioConnector(
            command=server_config["command"],
            args=server_config["args"],
            env=resolve_server_environment(server_config.get("env")),
            sampling_callback=sampling_callback,
            elicitation_callback=elicitation_callback,
        )

    # Sandboxed connector
    elif is_stdio_server(server_config) and sandbox:
        return SandboxConnector(
            command=server_config["command"],
            args=server_config["args"],
            env=resolve_server_environment(server_config.get("env")),
            e2b_options=sandbox_options,
            sampling_callback=sampling_callback,
            elicitation_callback=elicitation_callback,
        )

    # HTTP connector
    elif "url" in server_config:
        return HttpConnector(
            base_url=server_config["url"],
            headers=server_config.get("headers", None),
            auth_token=server_config.get("auth_token", None),
            timeout=server_config.get("timeout", 5),
            sse_read_timeout=server_config.get("sse_read_timeout", 60 * 5),
            sampling_callback=sampling_callback,
            elicitation_callback=elicitation_callback,
        )

    # WebSocket connector
    elif "ws_url" in server_config:
        return WebSocketConnector(
            url=server_config["ws_url"],
            headers=server_config.get("headers", None),
            auth_token=server_config.get("auth_token", None),
        )

    raise ValueError("Cannot determine connector type from config")
