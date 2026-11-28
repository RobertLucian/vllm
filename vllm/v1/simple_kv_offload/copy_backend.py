# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)

# How long the copy thread waits on the store queue before looking for a load
# to do first. The thread is its own; this bounds a load's wait behind an idle
# store queue.
_POLL_S = 0.001


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread).

    Two FIFOs, because the two kinds of copy are not equally urgent: a
    **load** (a restore the scheduler is waiting on) outranks every **store**
    (a demotion copied ahead of need, G3). Each class keeps its own order --
    a store never overtakes an earlier store of the same block, and a load
    never overtakes an earlier load -- so the priority costs no correctness."""

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._load_queue: queue.SimpleQueue | None = None
        self._store_queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        inline: bool = False,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in get_finished); loads read stable pinned host memory -> ANY.
        # With inline spills (`copy_now`) a host block is cached before its
        # copy has run, and a load of it may follow in the same step: loads
        # read in stream order too, behind the event the spill leaves on
        # their stream.
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=(
                CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
                if inline
                else CU_MEMCPY_SRC_ACCESS_ORDER_ANY
            ),
        )

        self._load_queue = queue.SimpleQueue()
        self._store_queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._load_queue, self._store_queue, device, load_stream, store_stream),
            daemon=True,
        )
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        params = self._store_params if is_store else self._load_params
        q = self._store_queue if is_store else self._load_queue
        assert params is not None and q is not None
        q.put(
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            )
        )

    def pending_loads(self) -> int:
        """Loads waiting to be issued: what a demotion is deferred behind."""
        return 0 if self._load_queue is None else self._load_queue.qsize()

    def copy_now(self, src_blocks: list[int], dst_blocks: list[int]) -> None:
        """Launch a GPU -> CPU copy on the store stream from the calling
        thread, past the copy thread's queue: the caller orders it against
        its own stream with events (`SimpleCPUOffloadWorker.
        spill_before_reuse`), and must have the device's context current as
        the copy thread does."""
        params = self._store_params
        assert params is not None
        copy_blocks(src_blocks, dst_blocks, params)

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        for q in (self._load_queue, self._store_queue):
            if q is not None:
                q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _copy_loop(
        load_queue: queue.SimpleQueue,
        store_queue: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            # A restore waits on its load; nobody waits on a demotion. Both are
            # drained on each pass, so a load queued while the thread sits on
            # the store queue is picked up at once rather than behind the next
            # store -- blocking on the store queue alone would starve it.
            item = None
            while item is None:
                try:
                    item = load_queue.get_nowait()
                except queue.Empty:
                    try:
                        item = store_queue.get(timeout=_POLL_S)
                    except queue.Empty:
                        continue
            if item is None:
                return
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            ) = item
            stream = store_stream if is_store else load_stream
            if wait_event is not None:
                stream.wait_event(wait_event)
            copy_blocks(src_blocks, dst_blocks, params)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))
