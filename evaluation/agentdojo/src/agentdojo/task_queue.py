"""Bounded task scheduling for benchmark trajectory workers."""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import TypeVar

_K = TypeVar("_K")
_T = TypeVar("_T")


def _run_task_queue(
    task_workers: int,
    tasks: Iterable[tuple[_K, Callable[[], _T]]],
) -> Iterator[tuple[_K, Future[_T]]]:
    """Keep worker slots filled without waiting for earlier blocked tasks."""
    if task_workers < 1:
        raise ValueError("task_workers must be >= 1")

    task_iter = iter(tasks)
    with ThreadPoolExecutor(max_workers=task_workers) as executor:
        in_flight: dict[Future[_T], _K] = {}

        def submit_next() -> bool:
            try:
                task_key, task = next(task_iter)
            except StopIteration:
                return False
            in_flight[executor.submit(task)] = task_key
            return True

        for _ in range(task_workers):
            if not submit_next():
                break

        while in_flight:
            future = next(as_completed(in_flight))
            task_key = in_flight.pop(future)
            submit_next()
            yield task_key, future
