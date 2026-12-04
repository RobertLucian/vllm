# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prometheus metrics for SimpleCPUOffloadConnector.

The stats payload uses the same self-describing wire format as the
offloading connector, so it survives IPC serialization without the
metric classes on the receiving side.
"""

from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)


class MetricName:
    """Metric names for SimpleCPUOffloadConnector."""

    SAVE_OUTCOMES = "vllm:simple_kv_offload_save_outcomes_total"
    LAZY_SPILL = "vllm:simple_kv_offload_lazy_spill_total"
    LOAD_BLOCKS = "vllm:simple_kv_offload_load_blocks_total"
    USED_BLOCKS = "vllm:simple_kv_offload_used_blocks"
    PENDING_STORE_BLOCKS = "vllm:simple_kv_offload_pending_store_blocks"
    STORE_ACK_PASSES = "vllm:simple_kv_offload_store_ack_passes_total"
    INFO = "vllm:simple_kv_offload_info"


# outcome label value -> BoundaryStoreStats field name.
# ``published`` is the sum of all outcomes and is not labeled.
OUTCOME_TO_FIELD = {
    "stored": "stored",
    "dropped_cpu_full": "dropped_cpu_full",
    "dropped_request_gone": "dropped_request_gone",
    "dropped_null_block": "dropped_null_block",
    "dropped_not_hashed": "dropped_not_hashed",
    "skipped_already_cached": "skipped_already_cached",
    "skipped_in_flight": "skipped_in_flight",
}

# event label value -> LazySpillStats field name.
LAZY_SPILL_EVENT_TO_FIELD = {
    "stored_blocks": "stored_blocks",
    "held_allocations": "held_allocations",
    "unspilled_evicted_blocks": "unspilled_evicted_blocks",
    "guard_releases": "guard_releases",
    "guard_releases_in_flight": "guard_releases_in_flight",
    "cpu_evicted_blocks": "cpu_evicted_blocks",
    "uncopied_evicted_blocks": "uncopied_evicted_blocks",
    "hold_episodes": "hold_episodes",
    "hold_ms": "hold_ms",
    "holds_over_100ms": "holds_over_100ms",
    "holds_over_1s": "holds_over_1s",
    "holds_over_5s": "holds_over_5s",
    "held_stops_running": "held_stops_running",
    "held_stops_waiting": "held_stops_waiting",
    "held_skips_running": "held_skips_running",
    "held_skips_waiting": "held_skips_waiting",
    "held_stop_untried": "held_stop_untried",
    "store_acks": "store_acks",
    "store_ack_ms": "store_ack_ms",
    "inline_spilled_blocks": "inline_spilled_blocks",
    "inline_units_lost": "inline_units_lost",
    "inline_unwritten_blocks": "inline_unwritten_blocks",
    "inline_spill_calls": "inline_spill_calls",
    "inline_spill_us": "inline_spill_us",
}

INFO_LABELS = ["backend", "page_cache", "lazy_offload", "capacity_blocks"]


class TieredMetricName:
    """Metric names for TieredCPUOffloadConnector, beside SimpleCPU's."""

    RESTORES = "vllm:tiered_kv_restores_total"
    LANE_OUTCOMES = "vllm:tiered_kv_lane_outcomes_total"
    RESUMES = "vllm:tiered_kv_resumes_total"
    RESUME_RECOMPUTE_TOKENS = "vllm:tiered_kv_resume_recompute_tokens_total"
    RESUMES_BY_RECOMPUTE = "vllm:tiered_kv_resumes_by_recompute_total"
    RAM_FRONTIERS = "vllm:tiered_kv_ram_frontiers"
    RAM_EVICTIONS = "vllm:tiered_kv_ram_evictions_total"
    RAM_RECLAIMS = "vllm:tiered_kv_ram_reclaims_total"
    RAM_RECLAIM_AGE_MS = "vllm:tiered_kv_ram_reclaim_age_ms_total"
    GPU_STATES_PRUNED = "vllm:tiered_kv_gpu_states_pruned_total"
    GPU_STATE_PRUNES = "vllm:tiered_kv_gpu_state_prunes_total"
    GPU_STATE_BLOCKS = "vllm:tiered_kv_gpu_state_blocks"
    RAM_STATES_DROPPED = "vllm:tiered_kv_ram_states_dropped_total"
    RAM_SESSIONS_LOST = "vllm:tiered_kv_ram_sessions_lost_total"
    ADMISSION = "vllm:tiered_kv_admission_total"
    SEARCH = "vllm:tiered_kv_search_total"
    LOOKUPS = "vllm:tiered_kv_lookups_total"
    LANDED_WAITS = "vllm:tiered_kv_landed_waits_total"
    SCHEDULER_SECONDS = "vllm:tiered_kv_scheduler_seconds_total"
    RESTORE_PEAKS = "vllm:tiered_kv_restore_peaks"
    TIER_BLOCKS = "vllm:tiered_kv_tier_blocks"
    DUPLICATE_BLOCKS = "vllm:tiered_kv_duplicate_blocks"
    # Distinct keys a tier holds, and RAM blocks holding a key twice.
    DISTINCT_BLOCKS = "vllm:tiered_kv_distinct_blocks"
    DUPLICATE_RAM_BLOCKS = "vllm:tiered_kv_duplicate_ram_blocks"
    RAM_UNRANKED_BLOCKS = "vllm:tiered_kv_ram_unranked_blocks"
    LADDER = "vllm:tiered_kv_ladder_total"
    RESUMES_BY_POINT = "vllm:tiered_kv_resumes_by_point_total"
    UNCOPIED_EVICTIONS = "vllm:tiered_kv_uncopied_evictions_total"
    # The chat class's share of the RAM tier, and whether it is over it.
    CHAT_BLOCKS = "vllm:tiered_kv_chat_blocks"
    CHAT_OVER = "vllm:tiered_kv_chat_over"
    MASKED_DEMOTIONS = "vllm:tiered_kv_masked_demotions_total"


class _MetricType:
    """Type tags embedded in the serialized stats payload."""

    COUNTER = "counter"
    GAUGE = "gauge"


class _StatsKey:
    """Top-level keys in the serialized stats dict."""

    # Maps metric name -> _MetricType value
    TYPES = "types"
    # Maps metric name -> {label values tuple -> observed value}
    DATA = "data"


@dataclass
class SimpleCPUOffloadStats(KVConnectorStats):
    """Stats payload for SimpleCPUOffloadConnector.

    The `data` dict is structured as::

        {
            _StatsKey.TYPES: {name: _MetricType.*, ...},
            _StatsKey.DATA:  {name: {labelvalues: value, ...}, ...},
        }

    Counter values are summed when aggregating, gauge values keep the
    latest snapshot, and unlabeled metrics use `()` as their
    labelvalues tuple.
    """

    def __post_init__(self):
        if _StatsKey.DATA not in self.data:
            self.reset()

    def reset(self):
        self.data: dict[str, Any] = {
            _StatsKey.TYPES: {},
            _StatsKey.DATA: {},
        }

    @property
    def _types(self) -> dict[str, str]:
        return self.data[_StatsKey.TYPES]

    @property
    def _values(self) -> dict[str, Any]:
        return self.data[_StatsKey.DATA]

    def aggregate(self, other: "KVConnectorStats") -> "KVConnectorStats":
        if other.is_empty():
            return self
        assert isinstance(other, SimpleCPUOffloadStats)
        for key, other_label_values in other._values.items():
            type_str = other._types.get(key)
            if type_str is None:
                raise AssertionError(f"Unknown simple KV offload stats key: {key}")
            self._types.setdefault(key, type_str)
            current_label_values = self._values.setdefault(key, {})
            for labelvalues, value in other_label_values.items():
                if type_str == _MetricType.COUNTER:
                    assert isinstance(value, int | float)
                    current_label_values[labelvalues] = (
                        current_label_values.get(labelvalues, 0) + value
                    )
                elif type_str == _MetricType.GAUGE:
                    assert isinstance(value, int | float)
                    current_label_values[labelvalues] = value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return self

    def reduce(self) -> dict[str, int | float]:
        """Reduce the interval observations to a flat summary for logging."""
        return_dict: dict[str, int | float] = {}
        for key, label_value_map in self._values.items():
            if key == MetricName.INFO:
                # Constant config fingerprint; exclude from the log summary.
                continue
            type_str = self._types.get(key)
            if type_str is None:
                raise AssertionError(f"Unknown simple KV offload stats key: {key}")
            for labelvalues, value in label_value_map.items():
                key_with_labels = f"{key}:{labelvalues}" if labelvalues else key
                if type_str in (_MetricType.COUNTER, _MetricType.GAUGE):
                    assert isinstance(value, int | float)
                    return_dict[key_with_labels] = value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return return_dict

    def is_empty(self) -> bool:
        return not self.data.get(_StatsKey.DATA)

    def increase_counter(
        self,
        counter_name: str,
        counter_increase_value: int | float = 1,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Increase a counter on the stats payload."""
        self._types.setdefault(counter_name, _MetricType.COUNTER)
        counter_values = self._values.setdefault(counter_name, {})
        counter_values[labelvalues] = (
            counter_values.get(labelvalues, 0) + counter_increase_value
        )

    def set_gauge(
        self,
        gauge_name: str,
        gauge_value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Set a gauge snapshot on the stats payload."""
        self._types.setdefault(gauge_name, _MetricType.GAUGE)
        gauge_values = self._values.setdefault(gauge_name, {})
        gauge_values[labelvalues] = gauge_value


class SimpleCPUOffloadPromMetrics(KVConnectorPromMetrics):
    """Prometheus registration and recording for SimpleCPUOffloadConnector."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        # (engine_idx, metric_name, labelvalues) -> bound child metric
        self._metrics: dict[tuple[int, str, tuple[str, ...]], PromMetricT] = {}

        self._counter_save_outcomes = self._counter_cls(
            name="vllm:simple_kv_offload_save_outcomes_total",
            documentation=(
                "Store admission decisions in SimpleCPUOffloadConnector, by "
                "outcome. Outcomes classify eager-mode boundary hand-off "
                "stores; lazy-mode stores are not classified."
            ),
            labelnames=self._labelnames + ["outcome"],
        )
        self._counter_lazy_spill = self._counter_cls(
            name="vllm:simple_kv_offload_lazy_spill_total",
            documentation=(
                "Lazy mode's spill guard, by event: GPU blocks stored as "
                "they neared eviction, steps an admission waited for them, "
                "blocks evicted without a copy (should stay 0), times a held "
                "admission was let go, and cached CPU blocks evicted to "
                "store new ones; holds (runs of steps with allocations held), "
                "their total ms and those over 100 ms / 1 s / 5 s; held "
                "allocations that stopped the scheduler's running or waiting "
                "loop or were skipped, and the requests stops left untried; "
                "stores acknowledged and the ms from their issue to that; "
                "with inline spills, blocks copied in the step that reused "
                "them, exact-end states lost with a block in use, and the "
                "calls and microseconds of the hook that takes the copies."
            ),
            labelnames=self._labelnames + ["event"],
        )
        self._counter_load_blocks = self._counter_cls(
            name="vllm:simple_kv_offload_load_blocks_total",
            documentation=(
                "KV blocks restored to GPU from the offload pool, counted "
                "when a load finishes. This is prefill work avoided "
                "through offload cache hits."
            ),
            labelnames=self._labelnames,
        )
        self._gauge_used_blocks = self._gauge_cls(
            name="vllm:simple_kv_offload_used_blocks",
            documentation=(
                "Offload-pool blocks currently pinned by in-flight "
                "transfers or cache hits (capacity minus free). Evictable "
                "cached blocks are not counted; capacity_blocks is on "
                "vllm:simple_kv_offload_info."
            ),
            labelnames=self._labelnames,
            multiprocess_mode="mostrecent",
        )
        self._gauge_pending_store_blocks = self._gauge_cls(
            name="vllm:simple_kv_offload_pending_store_blocks",
            documentation=(
                "Offload blocks in pending stores: queued for dispatch, "
                "issued to workers, or awaiting release after a cache "
                "reset. A persistently growing value indicates a stuck "
                "transfer."
            ),
            labelnames=self._labelnames,
            multiprocess_mode="mostrecent",
        )
        self._counter_store_ack_passes = self._counter_cls(
            name="vllm:simple_kv_offload_store_ack_passes_total",
            documentation=(
                "Stores acknowledged, by the scheduling passes from the one "
                "that issued the store to the first that sees it landed "
                "(1, 2, 3, 4, 5+)."
            ),
            labelnames=self._labelnames + ["bucket"],
        )
        self._gauge_info = self._gauge_cls(
            name="vllm:simple_kv_offload_info",
            documentation=(
                "SimpleCPUOffloadConnector deployment facts. Value is "
                "always 1. backend is cpu or disk; page_cache and "
                "lazy_offload are true/false; capacity_blocks is the "
                "offload pool size."
            ),
            labelnames=self._labelnames + INFO_LABELS,
            multiprocess_mode="mostrecent",
        )

        self._defs: dict[str, PromMetricT] = {
            MetricName.SAVE_OUTCOMES: self._counter_save_outcomes,
            MetricName.LAZY_SPILL: self._counter_lazy_spill,
            MetricName.LOAD_BLOCKS: self._counter_load_blocks,
            MetricName.USED_BLOCKS: self._gauge_used_blocks,
            MetricName.PENDING_STORE_BLOCKS: self._gauge_pending_store_blocks,
            MetricName.STORE_ACK_PASSES: self._counter_store_ack_passes,
            MetricName.INFO: self._gauge_info,
        }
        self._num_label_values: dict[str, int] = {
            MetricName.SAVE_OUTCOMES: 1,
            MetricName.LAZY_SPILL: 1,
            MetricName.LOAD_BLOCKS: 0,
            MetricName.USED_BLOCKS: 0,
            MetricName.PENDING_STORE_BLOCKS: 0,
            MetricName.STORE_ACK_PASSES: 1,
            MetricName.INFO: len(INFO_LABELS),
        }

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        """Observe transfer statistics."""
        metric_types = transfer_stats_data.get(_StatsKey.TYPES, {})
        metric_data = transfer_stats_data.get(_StatsKey.DATA, {})
        for key, label_value_map in metric_data.items():
            prom_metric = self._defs.get(key)
            if prom_metric is None:
                raise AssertionError(f"Unknown simple KV offload stats key: {key}")
            type_str = metric_types.get(key)
            for labelvalues, value in label_value_map.items():
                if len(labelvalues) != self._num_label_values[key]:
                    raise AssertionError(
                        f"Metric {key} expects "
                        f"{self._num_label_values[key]} labels, "
                        f"got {len(labelvalues)}"
                    )
                child = self._metrics.get((engine_idx, key, labelvalues))
                if child is None:
                    engine_labelvalues = self.per_engine_labelvalues[engine_idx]
                    child = prom_metric.labels(
                        *(engine_labelvalues + list(labelvalues))
                    )
                    self._metrics[(engine_idx, key, labelvalues)] = child
                if type_str == _MetricType.COUNTER:
                    assert isinstance(value, int | float)
                    child.inc(value)
                elif type_str == _MetricType.GAUGE:
                    assert isinstance(value, int | float)
                    child.set(value)
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )


class TieredCPUOffloadPromMetrics(SimpleCPUOffloadPromMetrics):
    """SimpleCPU's metrics plus TieredCPUOffloadConnector's restores, resumes
    and RAM tier."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        definitions: list[tuple[str, str, str, list[str]]] = [
            (
                TieredMetricName.RESTORES,
                _MetricType.COUNTER,
                (
                    "RAM -> VRAM restores, by event: started, completed, blocks "
                    "and exact-end states loaded, steps a restore waited for the "
                    "spill guard or the pin cap, requests that gave up waiting, "
                    "pins that timed out, and restores whose request left first."
                ),
                ["event"],
            ),
            (
                TieredMetricName.LANE_OUTCOMES,
                _MetricType.COUNTER,
                (
                    "Returns that did not take the return lane, by reason: no "
                    "resume point, a local hit, a point with no state, pieces "
                    "already on the GPU, no free load slot, a window tail, no "
                    "RAM room, the chat class's share, or a hit the request "
                    "left before taking."
                ),
                ["reason"],
            ),
            (
                TieredMetricName.RESUMES,
                _MetricType.COUNTER,
                (
                    "Admitted requests that extend a finished request's end, by "
                    "the tier they resumed from (gpu, ram, cold)."
                ),
                ["tier"],
            ),
            (
                TieredMetricName.RESUME_RECOMPUTE_TOKENS,
                _MetricType.COUNTER,
                (
                    "Tokens such resumes recomputed that the finished request "
                    "had already processed, by tier."
                ),
                ["tier"],
            ),
            (
                TieredMetricName.RESUMES_BY_RECOMPUTE,
                _MetricType.COUNTER,
                (
                    "Such resumes that recomputed at most `le` already processed "
                    "tokens (cumulative buckets), by tier."
                ),
                ["tier", "le"],
            ),
            (
                TieredMetricName.RAM_EVICTIONS,
                _MetricType.COUNTER,
                "Blocks the RAM tier evicted, by the kind of unit they held.",
                ["kind"],
            ),
            (
                TieredMetricName.RAM_RECLAIMS,
                _MetricType.COUNTER,
                "RAM copies reclaimed after their key returned to the GPU.",
                [],
            ),
            (
                TieredMetricName.RAM_RECLAIM_AGE_MS,
                _MetricType.COUNTER,
                (
                    "Total milliseconds RAM copies sat reclaimable before being "
                    "taken. Divide by tiered_kv_ram_reclaims_total for the mean."
                ),
                [],
            ),
            (
                TieredMetricName.RAM_FRONTIERS,
                _MetricType.GAUGE,
                "Exact-end states the RAM tier holds whole.",
                [],
            ),
            (
                TieredMetricName.GPU_STATES_PRUNED,
                _MetricType.COUNTER,
                (
                    "Blocks of block-boundary states the GPU released when a "
                    "request finished: states between its resume points."
                ),
                [],
            ),
            (
                TieredMetricName.GPU_STATE_PRUNES,
                _MetricType.COUNTER,
                (
                    "Block-boundary states a finished request left on the GPU, "
                    "by what happened to each: pruned, or why it stayed."
                ),
                ["outcome"],
            ),
            (
                TieredMetricName.GPU_STATE_BLOCKS,
                _MetricType.GAUGE,
                "Cached recurrent-state blocks on the GPU, all Mamba groups.",
                [],
            ),
            (
                TieredMetricName.RAM_STATES_DROPPED,
                _MetricType.COUNTER,
                (
                    "Blocks of block-boundary states RAM dropped once no live "
                    "session resumed there."
                ),
                [],
            ),
            (
                TieredMetricName.RAM_SESSIONS_LOST,
                _MetricType.COUNTER,
                (
                    "Sessions RAM evictions left with no point to resume at "
                    "(their next turn re-reads them whole), by the kind of "
                    "eviction that took the last one."
                ),
                ["kind"],
            ),
            (
                TieredMetricName.ADMISSION,
                _MetricType.COUNTER,
                (
                    "How waiting requests got room, by event: steps a restore "
                    "waited for room (asking for copies or not) and waits over "
                    "1/10/60 s; requests that passed a waiting restore; restores "
                    "admitted 0, 1, 2-4 or more steps after landing; the room a "
                    "restore kept for its first chunk (exact, short and by how "
                    "many blocks, unused blocks, released unadmitted, grown or "
                    "shrunk as the load landed, 0-token chunks); admissions at "
                    "another point than the restore's; steps starting several "
                    "restores; the claim (steps, deferred, blocked admissions "
                    "and restores, claimant changes); copies made a chunk ahead."
                ),
                ["event"],
            ),
            (
                TieredMetricName.SEARCH,
                _MetricType.COUNTER,
                (
                    "Searches for a resume point: calls, points visited and hash "
                    "units scanned, the whole walk's (verify mode), and searches whose "
                    "bounded result differed from the whole walk's (mismatches "
                    "must stay 0) or only in the GPU-only point."
                ),
                ["event"],
            ),
            (
                TieredMetricName.LOOKUPS,
                _MetricType.COUNTER,
                (
                    "The connector's lookups for waiting requests, by outcome: "
                    "GPU-only, a restore started (whole or in chunks), loading, "
                    "landed, behind a restore, waiting for room beside other "
                    "restores or the claimant, waiting for copies, the same RAM "
                    "blocks loading, gave up, skipped."
                ),
                ["outcome"],
            ),
            (
                TieredMetricName.LANDED_WAITS,
                _MetricType.COUNTER,
                (
                    "Steps a restore that had landed went unadmitted, by why: "
                    "its allocation found no room, would take room others keep "
                    "(reserved) or the claimant's (claim), waited for copies, "
                    "did not fit whole, needed a state cached this step; the "
                    "scheduler scheduled nothing for it (prefill deferred, "
                    "speculative padding, the low-priority cap, a chunk of 0 "
                    "tokens, other), or did not reach it."
                ),
                ["reason"],
            ),
            (
                TieredMetricName.SCHEDULER_SECONDS,
                _MetricType.COUNTER,
                (
                    "Scheduler time the tiered connector took, by part: its "
                    "lookups (of which the search, the junction's chain, the "
                    "room checks), its queue observation, its per-step work, "
                    "its stats, and the GPU pool's spill-guard scans."
                ),
                ["part"],
            ),
            (
                TieredMetricName.RESTORE_PEAKS,
                _MetricType.GAUGE,
                (
                    "Most restores started in one step, most loading at "
                    "once, and most chunks of a chunked restore taken and not "
                    "yet landed, since the engine started."
                ),
                ["kind"],
            ),
            (
                TieredMetricName.TIER_BLOCKS,
                _MetricType.GAUGE,
                (
                    "Blocks each tier holds, by kind: free, in use (running, or "
                    "a copy between the tiers), RAM orphans, attention pages "
                    "(an exact end's or not), recurrent states by role (exact "
                    "end, queued, held by a running request, ladder rung, other "
                    "resume point, shared, prompt tail, other)."
                ),
                ["tier", "kind"],
            ),
            (
                TieredMetricName.DUPLICATE_BLOCKS,
                _MetricType.GAUGE,
                "RAM blocks the GPU caches too, pages and states.",
                ["kind"],
            ),
            (
                TieredMetricName.DISTINCT_BLOCKS,
                _MetricType.GAUGE,
                (
                    "Distinct block keys the tier holds: one prefill counted "
                    "once, however many blocks carry it. The extending tier's "
                    "advantage is this number against the GPU's."
                ),
                ["tier"],
            ),
            (
                TieredMetricName.DUPLICATE_RAM_BLOCKS,
                _MetricType.GAUGE,
                (
                    "RAM blocks holding a key another RAM block holds. Not "
                    "capacity: the same prefill stored twice."
                ),
                [],
            ),
            (
                TieredMetricName.RAM_UNRANKED_BLOCKS,
                _MetricType.GAUGE,
                (
                    "Live sessions' exclusive RAM blocks no eviction ranks (the "
                    "GPU holds their tail), pages and states."
                ),
                ["kind"],
            ),
            (
                TieredMetricName.CHAT_BLOCKS,
                _MetricType.GAUGE,
                (
                    "RAM blocks the chat class holds (priority <= 0). Its cap is "
                    "chat_pool_fraction x GPU blocks; under the cap nothing is "
                    "reserved, so agents borrow whatever it does not use."
                ),
                [],
            ),
            (
                TieredMetricName.CHAT_OVER,
                _MetricType.GAUGE,
                (
                    "1 while the chat class holds more than its share of the "
                    "tier (its oldest turns are then evicted first), 0 while "
                    "under it."
                ),
                [],
            ),
            (
                TieredMetricName.MASKED_DEMOTIONS,
                _MetricType.COUNTER,
                (
                    "Demotions the chat reserve held back: a session that would "
                    "have been demoted but sits inside the class's share."
                ),
                [],
            ),
            (
                TieredMetricName.LADDER,
                _MetricType.COUNTER,
                (
                    "Checkpoint-ladder points, by event: resumes at a rung and "
                    "the tokens it saved over the point below, and rungs whose "
                    "states were dropped with the tail above them."
                ),
                ["event"],
            ),
            (
                TieredMetricName.RESUMES_BY_POINT,
                _MetricType.COUNTER,
                (
                    "Admitted requests that resume a finished request's "
                    "session, by the kind of point they landed on (its exact "
                    "end, a kept block boundary near its end, its prompt tail, "
                    "a ladder rung, a shared point, another state, none) and "
                    "the tier."
                ),
                ["kind", "tier"],
            ),
            (
                TieredMetricName.UNCOPIED_EVICTIONS,
                _MetricType.COUNTER,
                (
                    "GPU blocks a lookup could restore that left with no copy "
                    "in RAM, by what they held: an attention page, a state at "
                    "a block boundary a session resumes at or another, a live "
                    "exact-end state, another state inside a block (one the "
                    "GPU released itself, as a rule)."
                ),
                ["kind"],
            ),
        ]
        for name, kind, documentation, extra_labels in definitions:
            if kind == _MetricType.COUNTER:
                metric = self._counter_cls(
                    name=name,
                    documentation=documentation,
                    labelnames=self._labelnames + extra_labels,
                )
            else:
                metric = self._gauge_cls(
                    name=name,
                    documentation=documentation,
                    labelnames=self._labelnames + extra_labels,
                    multiprocess_mode="mostrecent",
                )
            self._defs[name] = metric
            self._num_label_values[name] = len(extra_labels)
