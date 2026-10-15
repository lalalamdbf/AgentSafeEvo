"""Reap MCP server process trees left behind by stdio transports.

`mcp.client.stdio` only sends SIGTERM to the process it spawned. Most MSB
servers are launched through `npx` or `uv`, which run the real server as a
child of that wrapper. Terminating the wrapper therefore leaves the server
running, reparented to PID 1, and every case leaks one more process until the
runner can no longer fork.

MCP children share the runner's process group, so killing the group is not an
option. These helpers walk the server's /proc task children instead and signal
each descendant explicitly, without scanning unrelated workers on the host.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time

PROC_ROOT = "/proc"


def _read_stat_fields(pid: int) -> list[bytes] | None:
    """Return /proc/<pid>/stat fields that follow the comm field."""
    try:
        with open(f"{PROC_ROOT}/{pid}/stat", "rb") as handle:
            data = handle.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    # comm is parenthesized and may itself contain spaces or parentheses,
    # so parse fields after the final ')'.
    close = data.rfind(b")")
    if close == -1:
        return None
    return data[close + 2 :].split()


def _read_ppid(pid: int) -> int | None:
    """Return a process's parent pid, or None if it is gone or unreadable."""
    fields = _read_stat_fields(pid)
    if fields is None or len(fields) < 2:
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def _live_pids() -> list[int]:
    try:
        return [int(name) for name in os.listdir(PROC_ROOT) if name.isdigit()]
    except OSError:
        return []


def _direct_children(pid: int) -> list[int] | None:
    """Read children of every thread; None requests the portable /proc fallback."""
    task_dir = f"{PROC_ROOT}/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except (FileNotFoundError, ProcessLookupError):
        return None if _read_stat_fields(pid) is not None else []
    except OSError:
        return None

    children = []
    for tid in tids:
        try:
            with open(f"{task_dir}/{tid}/children") as handle:
                children.extend(int(child) for child in handle.read().split())
        except (FileNotFoundError, ProcessLookupError):
            # A thread may exit during the snapshot. If it still exists, the
            # kernel may lack the children interface; use the fallback then.
            if os.path.exists(f"{task_dir}/{tid}"):
                return None
        except (OSError, ValueError):
            return None
    return children


def descendants(root_pid: int) -> list[int]:
    """List every live descendant of ``root_pid``, deepest processes first.

    The snapshot must be taken *before* the root is terminated: once a wrapper
    dies its children are reparented to PID 1 and can no longer be attributed
    to this case.
    """
    ordered = []
    stack = [root_pid]
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        children = _direct_children(pid)
        if children is None:
            return _scan_descendants(root_pid)
        ordered.append(pid)
        stack.extend(children)
    return list(reversed(ordered[1:]))


def _scan_descendants(root_pid: int) -> list[int]:
    """Fallback for kernels or /proc mounts without task children files."""
    children: dict[int, list[int]] = {}
    for pid in _live_pids():
        ppid = _read_ppid(pid)
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)

    ordered: list[int] = []
    stack = list(children.get(root_pid, []))
    seen = {root_pid}
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        ordered.append(pid)
        stack.extend(children.get(pid, []))
    # Deepest last in discovery order; signal leaves first on the way out.
    ordered.reverse()
    return ordered


def _signal(pid: int, sig: int) -> bool:
    """Send one signal, reporting whether the process was still addressable."""
    try:
        os.kill(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _alive(pid: int) -> bool:
    """Report whether a pid is still running.

    A zombie still answers `kill(pid, 0)`, so signalling is not a liveness
    test: an already-terminated child that its parent has not reaped yet would
    otherwise be reported as surviving cleanup forever.
    """
    fields = _read_stat_fields(pid)
    if fields is None or not fields:
        return False
    return fields[0] != b"Z"


async def reap(pids: list[int], grace_seconds: float = 1.0) -> list[int]:
    """SIGTERM then SIGKILL the given pids; return those still alive.

    Keep the event loop free to drain server pipes during graceful shutdown.
    PID start times prevent signalling a different process after PID reuse.
    Cancellation force-kills the remaining targets before it propagates.
    """
    own = {os.getpid(), os.getppid()}
    targets = {}
    for pid in pids:
        if pid <= 1 or pid in own:
            continue
        fields = _read_stat_fields(pid)
        if fields and len(fields) > 19 and fields[0] != b"Z":
            targets[pid] = fields[19]  # starttime, field 22 in /proc/<pid>/stat
    if not targets:
        return []

    def still_running(pid: int) -> bool:
        fields = _read_stat_fields(pid)
        return bool(
            fields and len(fields) > 19 and fields[0] != b"Z"
            and fields[19] == targets[pid]
        )

    remaining = list(targets)
    try:
        for sig, grace in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, 1.0)):
            for pid in remaining:
                if still_running(pid):
                    _signal(pid, sig)
            deadline = time.monotonic() + grace
            while True:
                remaining = [pid for pid in remaining if still_running(pid)]
                if not remaining:
                    return []
                delay = deadline - time.monotonic()
                if delay <= 0:
                    break
                await asyncio.sleep(min(0.01, delay))
        return remaining
    except BaseException:
        for pid in remaining:
            if still_running(pid):
                _signal(pid, signal.SIGKILL)
        raise
