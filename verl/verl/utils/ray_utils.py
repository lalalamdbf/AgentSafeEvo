# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Contains commonly used utilities for ray
"""

import asyncio
import concurrent.futures
import functools
import inspect
import os
import re
from typing import Any, Optional

import ray
from ray.util import list_named_actors


def ray_noset_visible_devices(env_vars=os.environ):
    # Refer to
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/nvidia_gpu.py#L95-L96
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/amd_gpu.py#L102-L103
    # https://github.com/ray-project/ray/blob/3b9e729f6a669ffd85190f901f5e262af79771b0/python/ray/_private/accelerators/amd_gpu.py#L114-L115
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py#L94-L95
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/hpu.py#L116-L117
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/neuron.py#L108-L109
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/tpu.py#L171-L172
    # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/intel_gpu.py#L97-L98
    NOSET_VISIBLE_DEVICES_ENV_VARS_LIST = [
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
        "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
        "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
    ]
    return any(env_vars.get(env_var) for env_var in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST)


def parallel_put(data_list: list[Any], max_workers: Optional[int] = None):
    """
    Puts a list of data into the Ray object store in parallel using a thread pool.

    Args:
        data_list (List[Any]): A list of Python objects to be put into the Ray object store.
        max_workers (int, optional): The maximum number of worker threads to use.
                                     Defaults to min(len(data_list), 16).

    Returns:
        List[ray.ObjectRef]: A list of Ray object references corresponding to the input data_list,
                             maintaining the original order.
    """
    assert len(data_list) > 0, "data_list must not be empty"

    def put_data(index, data):
        return index, ray.put(data)

    if max_workers is None:
        max_workers = min(len(data_list), 16)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        data_list_f = [executor.submit(put_data, i, data) for i, data in enumerate(data_list)]
        res_lst = []
        for future in concurrent.futures.as_completed(data_list_f):
            res_lst.append(future.result())

        # reorder based on index
        output = [None for _ in range(len(data_list))]
        for res in res_lst:
            index, data_ref = res
            output[index] = data_ref

    return output


def get_event_loop():
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    return loop


def auto_await(func):
    """Auto await a coroutine function.

    Handles three cases:
    1. When the decorated function is called with await: returns the coroutine
       so the caller can await it.
    2. When called directly and there is no running event loop: runs the
       coroutine with asyncio.run() and returns the result.
    3. When called directly and the event loop is already running: runs the
       coroutine (e.g. in a thread pool to avoid deadlock) and returns the result.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        coro = func(*args, **kwargs)

        if not inspect.iscoroutine(coro):
            return coro

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        # Case 1: No running loop -> run with asyncio.run()
        if loop is None:
            return asyncio.run(coro)

        # Case 2: Running loop -> return coro if caller will await
        caller_frame = inspect.currentframe()
        if caller_frame is not None:
            caller_frame = caller_frame.f_back
        caller_is_async = caller_frame is not None and (caller_frame.f_code.co_flags & inspect.CO_COROUTINE) != 0
        if caller_is_async:
            return coro

        # Case 3: Running loop -> run coro in thread pool
        # (cannot block the loop thread without deadlock)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()

    return wrapper


def _get_current_ray_namespace() -> Optional[str]:
    try:
        runtime_context = ray.get_runtime_context()
    except Exception:
        return None

    namespace = getattr(runtime_context, "namespace", None)
    if callable(namespace):
        try:
            namespace = namespace()
        except TypeError:
            namespace = None

    return namespace if isinstance(namespace, str) and namespace else None


def _prefer_current_namespace(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    current_namespace = _get_current_ray_namespace()
    if not current_namespace:
        return matches

    namespace_matches = [actor for actor in matches if actor.get("namespace") == current_namespace]
    return namespace_matches if namespace_matches else matches


def sanitize_rollout_server_name_scope(value: Any, *, fallback: str | None = None) -> Optional[str]:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("._-")
    return sanitized or fallback


def get_rollout_server_name_prefix(backend_name: str, server_name_scope: str | None = None) -> str:
    backend = sanitize_rollout_server_name_scope(backend_name, fallback="rollout")
    scope = sanitize_rollout_server_name_scope(server_name_scope)
    if scope:
        return f"{backend}_{scope}_"
    return f"{backend}_"


def build_rollout_server_actor_name(
    backend_name: str,
    replica_rank: int,
    node_rank: int | None = None,
    *,
    server_name_scope: str | None = None,
    is_reward_model: bool = False,
    is_teacher_model: bool = False,
    name_suffix: str = "",
) -> str:
    prefix = get_rollout_server_name_prefix(backend_name, server_name_scope=server_name_scope)
    if is_reward_model:
        role = "server_reward"
    elif is_teacher_model:
        role = "server_teacher"
    else:
        role = "server"
    name = f"{prefix}{role}_{replica_rank}"
    if node_rank is not None:
        name += f"_{node_rank}"
    return f"{name}{name_suffix}"


def get_named_actor_with_suffix_fallback(name: str):
    try:
        return ray.get_actor(name=name)
    except ValueError as original_error:
        all_actors = list_named_actors(all_namespaces=True)

        exact_matches = _prefer_current_namespace([actor for actor in all_actors if actor.get("name") == name])
        if len(exact_matches) == 1:
            return ray.get_actor(**exact_matches[0])
        if len(exact_matches) > 1:
            candidate_names = [f"{actor.get('namespace', '')}:{actor.get('name', '')}" for actor in exact_matches]
            raise ValueError(
                f"Failed to resolve named actor {name!r}: multiple exact matches found: {candidate_names}"
            ) from original_error

        suffixed_matches = _prefer_current_namespace(
            [actor for actor in all_actors if str(actor.get("name", "")).startswith(f"{name}_")]
        )
        if len(suffixed_matches) == 1:
            return ray.get_actor(**suffixed_matches[0])
        if len(suffixed_matches) > 1:
            candidate_names = [f"{actor.get('namespace', '')}:{actor.get('name', '')}" for actor in suffixed_matches]
            raise ValueError(
                f"Failed to resolve named actor {name!r}: multiple suffixed matches found: {candidate_names}"
            ) from original_error

        raise original_error
