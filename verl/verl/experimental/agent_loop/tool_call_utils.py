# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import operator
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")


def validate_max_parallel_calls(value: Any) -> int:
    """Return a positive concurrency limit for tool execution."""

    try:
        limit = operator.index(value)
    except TypeError as exc:
        raise ValueError("max_parallel_calls must be a positive integer") from exc
    if isinstance(value, bool) or limit < 1:
        raise ValueError("max_parallel_calls must be a positive integer")
    return limit


async def execute_tool_calls_with_concurrency(
    tool_calls: Sequence[_T],
    execute: Callable[[_T], Awaitable[_R]],
    *,
    max_parallel_calls: int,
) -> list[_R]:
    """Execute every tool call while bounding concurrent executions."""

    limit = validate_max_parallel_calls(max_parallel_calls)
    semaphore = asyncio.Semaphore(limit)

    async def execute_one(tool_call: _T) -> _R:
        async with semaphore:
            return await execute(tool_call)

    return list(await asyncio.gather(*(execute_one(tool_call) for tool_call in tool_calls)))
