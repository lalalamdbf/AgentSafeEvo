"""
StdIO connection management for MCP implementations.

This module provides a connection manager for stdio-based MCP connections
that ensures proper task isolation and resource cleanup.
"""

import sys
import time
from typing import Any, TextIO

from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client

from process_tree import descendants, reap
from runtime_timeouts import timeout_seconds

from ..logging import logger
from .base import ConnectionManager


class StdioConnectionManager(ConnectionManager[tuple[Any, Any]]):
    """Connection manager for stdio-based MCP connections.

    This class handles the proper task isolation for stdio_client context managers
    to prevent the "cancel scope in different task" error. It runs the stdio_client
    in a dedicated task and manages its lifecycle.
    """

    def __init__(
        self,
        server_params: StdioServerParameters,
        errlog: TextIO = sys.stderr,
    ):
        """Initialize a new stdio connection manager.

        Args:
            server_params: The parameters for the stdio server
            errlog: The error log stream
        """
        super().__init__()
        self.server_params = server_params
        self.errlog = errlog
        self._stdio_ctx = None
        self._server_pid: int | None = None
        self._terminate_grace_seconds = timeout_seconds(
            "MSB_PROCESS_TERMINATE_GRACE_SECONDS", 0.25
        )

    async def _establish_connection(self) -> tuple[Any, Any]:
        """Establish a stdio connection.

        Returns:
            A tuple of (read_stream, write_stream)

        Raises:
            Exception: If connection cannot be established.
        """
        # Create the context manager
        self._stdio_ctx = stdio_client(self.server_params, self.errlog)

        # Enter the context manager
        read_stream, write_stream = await self._stdio_ctx.__aenter__()

        # Remember the spawned pid so its whole tree can be reaped on close.
        self._server_pid = self._spawned_pid()

        # Return the streams
        return (read_stream, write_stream)

    def _spawned_pid(self) -> int | None:
        """Read the pid stdio_client spawned, which it does not expose."""
        generator = getattr(self._stdio_ctx, "gen", None)
        frame = getattr(generator, "ag_frame", None)
        process = frame.f_locals.get("process") if frame is not None else None
        return getattr(process, "pid", None)

    async def _close_connection(self) -> None:
        """Close the stdio connection and reap the whole server process tree."""
        started = time.monotonic()
        # Snapshot descendants first: mcp only SIGTERMs the process it spawned,
        # and once that wrapper (npx, uv, bash) exits its children are
        # reparented to PID 1 and can no longer be attributed to this server.
        leftovers = descendants(self._server_pid) if self._server_pid else []

        try:
            # Reap descendants *before* exiting the context. They inherited the
            # wrapper's stdout, so while any of them lives the transport's
            # stdout reader never sees EOF and __aexit__ blocks until the
            # caller's cleanup timeout fires.
            try:
                if leftovers:
                    survivors = await reap(leftovers, self._terminate_grace_seconds)
                    if survivors:
                        logger.warning(f"MCP server processes survived cleanup: {survivors}")
            finally:
                # Also exit after cancellation during descendant cleanup, in
                # the same task that entered the transport's AnyIO scopes.
                if self._stdio_ctx:
                    try:
                        await self._stdio_ctx.__aexit__(None, None, None)
                    except Exception as e:
                        logger.warning(f"Error closing stdio context: {e}")
                    finally:
                        self._stdio_ctx = None
        finally:
            # Runs even if the context exit hangs and this task is cancelled,
            # so a timed-out cleanup still cannot leak the server process.
            try:
                if self._server_pid:
                    survivors = await reap([self._server_pid], self._terminate_grace_seconds)
                    if survivors:
                        logger.warning(f"MCP wrapper survived cleanup: {survivors}")
            finally:
                self._server_pid = None
                logger.info("MCP stdio cleanup finished in %.3f seconds", time.monotonic() - started)
