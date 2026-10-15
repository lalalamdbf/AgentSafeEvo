"""Small, dependency-free helpers for per-sample AgentLoop generation."""

import asyncio
from collections.abc import Awaitable, Iterable
from typing import Any, TypeVar


_T = TypeVar("_T")


async def gather_isolated(
    awaitables: Iterable[Awaitable[_T]],
) -> list[_T | BaseException]:
    """Await every item without hiding successful siblings on one failure."""
    return list(
        await asyncio.gather(
            *tuple(awaitables),
            return_exceptions=True,
        )
    )


def unwrap_singleton_worker_results(
    worker_results: Iterable[Any],
) -> list[Any | BaseException]:
    """Flatten one worker result per real sample while preserving errors."""
    outputs: list[Any | BaseException] = []
    for sample_idx, worker_result in enumerate(worker_results):
        if isinstance(worker_result, BaseException):
            outputs.append(worker_result)
            continue
        if not isinstance(worker_result, list) or len(worker_result) != 1:
            outputs.append(
                RuntimeError(
                    "Isolated AgentLoop worker returned an invalid result for "
                    f"sample {sample_idx}: expected one item."
                )
            )
            continue
        outputs.append(worker_result[0])
    return outputs
