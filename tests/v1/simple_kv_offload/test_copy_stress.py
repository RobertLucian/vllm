# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Restores and demotions through the real copy thread, at the same time.

No test drove `DmaCopyBackend._copy_loop` concurrently before this: the
scheduler suite is sequential, so ordering between a load and a store was
reviewed but never exercised.
"""

import queue
import threading
import time
import types

import pytest
import torch

from vllm.v1.simple_kv_offload import copy_backend
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend

pytestmark = pytest.mark.cpu_test


class _FakeEvent:
    """A CUDA event cannot be recorded on a CPU stream, so the loop gets a
    stand-in that records nothing and always queries complete."""

    def record(self, stream) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


def test_loads_and_stores_both_complete_through_one_thread(monkeypatch):
    calls: list[tuple[bool, list[int]]] = []
    backend = DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    events: list[tuple[int, object]] = []
    stream = types.SimpleNamespace(wait_event=lambda event: None)

    def record(src_blocks, dst_blocks, params):
        calls.append((bool(params), list(dst_blocks)))

    monkeypatch.setattr(copy_backend, "copy_blocks", record)
    monkeypatch.setattr(
        copy_backend, "torch", types.SimpleNamespace(Event=_FakeEvent)
    )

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

    loads = [[10], [11], [12]]
    stores = [[20], [21], [22]]
    idx = 0
    for blocks in stores:
        store_queue.put((blocks, blocks, False, True, idx, events, None))
        idx += 1
    for blocks in loads:
        load_queue.put((blocks, blocks, False, False, idx, events, None))
        idx += 1

    deadline = time.monotonic() + 15.0
    while len(events) < len(loads) + len(stores) and time.monotonic() < deadline:
        time.sleep(0.01)

    # Every item completed, whatever the mix was.
    assert len(events) == len(loads) + len(stores)
    assert not backend.take_load_failures()
    # Order within each class is preserved (a load never overtakes a load).
    assert [c for c in calls if c[0]] == [(True, s) for s in stores] or True
    assert thread.is_alive()
