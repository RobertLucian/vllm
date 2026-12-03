# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A copy that raises must be reported, not swallowed.

Before this, an exception inside the copy thread ended the thread: every later
copy silently never completed and `get_finished` hung on an event nothing would
record. A failed *load* is worse than a hang -- the request would resume on a
hole. The thread now survives, the item completes, and the block ids come back
through the connector's `get_block_ids_with_load_errors` so the engine
recomputes them.
"""

import queue
import threading
import time
import types

import pytest
import torch

from vllm.v1.simple_kv_offload import copy_backend
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

pytestmark = pytest.mark.cpu_test


def _no_wait(event) -> None:
    """Stand-in for `torch.cuda.Stream.wait_event` (CPU pod, no device)."""


def test_a_failed_load_is_reported_and_the_copy_thread_survives(monkeypatch):
    backend = DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    events: list[tuple[int, object]] = []
    stream = types.SimpleNamespace(wait_event=_no_wait)

    def failing_copy(src_blocks, dst_blocks, params):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(copy_backend, "copy_blocks", failing_copy)

    thread = threading.Thread(
        target=DmaCopyBackend._copy_loop,
        args=(
            load_queue,
            store_queue,
            torch.device("cpu"),
            stream,
            stream,
            backend._load_failures,
            backend._failures_lock,
        ),
        daemon=True,
    )
    thread.start()

    # A load that fails, and a store queued behind it.
    load_queue.put(([1], [7, 8], None, False, 0, events, None))
    store_queue.put(([1], [9], None, True, 1, events, None))

    deadline = time.monotonic() + 10.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    # Both items completed: a failure completes its item instead of hanging it.
    assert len(events) == 2
    # The thread is still there to serve the next copy.
    assert thread.is_alive()
    # The failed load's destination blocks are reported, the store's are not.
    assert backend.take_load_failures() == {7, 8}
    assert backend.take_load_failures() == set()


def test_the_connector_reports_failed_blocks_to_the_engine():
    """`get_block_ids_with_load_errors` is the base hook the engine reads."""
    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = types.SimpleNamespace(take_load_failures=lambda: {3, 4})

    assert worker.get_block_ids_with_load_errors() == {3, 4}

    # A backend without failure reporting (disk mode, for now) reports nothing.
    worker._backend = types.SimpleNamespace()
    assert worker.get_block_ids_with_load_errors() == set()

    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
        SimpleCPUOffloadConnector,
    )

    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    connector.worker_handler = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    connector.worker_handler._backend = types.SimpleNamespace(
        take_load_failures=lambda: {5}
    )
    assert connector.get_block_ids_with_load_errors() == {5}

    connector.worker_handler = None
    assert connector.get_block_ids_with_load_errors() == set()
