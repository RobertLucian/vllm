# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieredCPUOffloadConnector: a RAM tier that extends VRAM.

One connector owns everything that moves KV between VRAM and RAM:
- What leaves VRAM: the GPU prefix cache's LRU order (``--prefix-cache-eviction
  lru``, required), except that what queued requests resume from goes last,
  in either tier.
- How it leaves: copied to RAM before the GPU may drop it, with the other
  groups' blocks under the same keys (SimpleCPU's lazy walk and spill guard),
  ``copy_ahead_blocks`` at the eviction end ahead of need. Recurrent states at
  block boundaries are copied only where live sessions resume, where shared
  prefixes end (a system prompt sessions start with), and every
  ``ram_state_spacing_blocks`` blocks if set; with ``prune_gpu_states``
  (default) the GPU releases the others when a request finishes.
- What leaves RAM: ``ram_eviction`` (``lru`` or ``gdsf``).
- How it comes back: restored into the GPU prefix cache before the request's
  lookup, which then hits it like any GPU-resident prefix
  (vllm/v1/simple_kv_offload/tiered.py).

Configuration (``kv_connector_extra_config``): SimpleCPU's ``cpu_bytes_to_use``
/ ``num_cpu_blocks``, plus ``ram_eviction``, ``prefill_cost_coefficients``
(``[D, E]``, seconds per token and per token per 100k of context, used by
``gdsf``), ``frequency_half_life_seconds``, ``ram_state_spacing_blocks``
(default 0, off), ``prune_gpu_states`` (default true),
``copy_ahead_blocks`` (default 0: the lazy walk's own target),
``restore_chunk_blocks`` (default 16: a restore the GPU lacks room for loads
in chunks of this many blocks, a swap; 0 restores whole),
``spill`` (default ``walk``: the lazy walk copies a block ahead of its
eviction, and the GPU reuses it once the copy is acknowledged, which holds
allocations for scheduling passes; ``inline``: a block RAM lacks is copied
in the step that reuses it, ordered on the device before anything in that
step writes it, so nothing is held or acknowledged; RAM in host memory
only),
``ram_ladder_blocks`` (default 8: a session keeps a state per doubling
stretch from this many blocks back from its end, so RAM evicts its tail down
to a rung, not all of it; 0, off),
``chat_resident_s`` (default 86400: a chat session's blocks stay in the tier
this long after its last turn, so the conversation's next turn resumes
instead of re-reading; 0, off) and ``chat_pool_fraction`` (default 0.15: the
share of the RAM tier the chat class may hold, its oldest turns going first
once it is over it, the rest borrowable by agents),
``max_outstanding_store_bytes`` (default 0: an eighth of the host tier; the
demoter's GPU->RAM copies in flight at once, the walk stopping when the copy
road is full) and ``abandon_gap_multiplier`` /
``abandon_floor_seconds`` (default 2.5 / 30: RAM GDSF evicts a session idle
that many times its turn gap, at least the floor, before any live one; 0,
off), ``admission`` (default ``legacy``; ``pack``, ``pass``: window T, 2026-11-24,
had pack below legacy at TP 2) and
``claim_after_seconds`` (default 1), ``bounded_search`` (default true: a
lookup searches no deeper than the restore gain it checks; false walks the
whole session), ``verify_search`` (default false: each bounded lookup is
checked against the whole walk, for tests), ``log_restores`` (default false:
each restore's start, landing and admission logged at INFO, else DEBUG) and
``summary_log_seconds`` (default 60: a summary line at most this often after
activity; 0, off).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.logger import init_logger
from vllm.v1.simple_kv_offload.metrics import TieredCPUOffloadPromMetrics
from vllm.v1.simple_kv_offload.tiered import TieredCPUOffloadScheduler

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


@dataclass(frozen=True)
class PrefillCostHandshake(KVConnectorHandshakeMetadata):
    """The prefill-cost polynomial a worker measured at startup.

    Carried to the core over the connector handshake, which runs after the KV
    cache exists (so a measurement is possible) and after the scheduler is
    built (so the model can be replaced before the first eviction).
    """

    polynomial: dict[str, list[float]]


class TieredCPUOffloadConnector(SimpleCPUOffloadConnector):
    """A RAM tier that extends VRAM (module docstring)."""

    scheduler_manager_cls = TieredCPUOffloadScheduler
    always_lazy = True

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        # Restores land in the GPU prefix cache before the lookup: every hit
        # is a local one.
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        policy = vllm_config.cache_config.prefix_cache_eviction
        if policy != "lru":
            raise ValueError(
                "TieredCPUOffloadConnector moves blocks from VRAM to RAM in the "
                "GPU prefix cache's LRU order; use --prefix-cache-eviction lru "
                f"(got {policy!r}). Its RAM policy is ram_eviction."
            )
        super().__init__(vllm_config, role, kv_cache_config)

    # --- startup calibration of the prefill-cost model ------------------
    # The ranking divides modelled prefill seconds by blocks; those seconds
    # come from a polynomial that is flag-only, and the shipped default is
    # measurably wrong at depth. When the operator passes no coefficients this
    # measures the curve, fits it and carries the fit to the scheduler.

    CALIBRATION_POINTS = 6

    def needs_prefill_calibration(self) -> bool:
        """Whether this run should measure its own prefill cost.

        Only when the operator passed neither form of coefficients (passing one
        is the recovery path and always wins) and the env flag is on.
        """
        cache_config = self._vllm_config.cache_config
        if (
            cache_config.prefill_cost_polynomial
            or cache_config.prefill_cost_coefficients
        ):
            logger.info("prefill cost: flag (calibration skipped)")
            return False
        if not envs.VLLM_PREFILL_COST_CALIBRATION:
            logger.warning(
                "prefill cost: shipped default (VLLM_PREFILL_COST_CALIBRATION=0, "
                "calibration skipped) -- the shipped pair is -7/-16/-36 %% off at "
                "4k/40k/190k"
            )
            return False
        return True

    def calibrate_prefill_cost(self, measure: "Callable[[int, int], float]") -> None:
        """Measure the prefill curve and keep the fitted polynomial.

        `measure(num_tokens, context_len)` returns milliseconds for a prefill of
        `num_tokens` tokens attending to `context_len` of history. The sweep goes
        from two blocks to the user's own `max_model_len` in geometric steps: the
        marginal cost of a token depends on the position it attends from, and the
        deepest point is the one a polynomial always gets wrong.

        A failure raises: a fork whose ranking is fitted to a broken measurement
        is worse than one that refuses to start. The operator's ways out are an
        explicit `--prefill-cost-polynomial` (always wins) or
        `VLLM_PREFILL_COST_CALIBRATION=0`.
        """
        import time as _time

        from vllm.v1.core.hybrid_checkpoint.cost import fit_prefill_cost

        scheduler_config = self._vllm_config.scheduler_config
        model_config = self._vllm_config.model_config
        block = max(1, int(self._vllm_config.cache_config.block_size))
        max_len = int(model_config.max_model_len)
        budget = int(scheduler_config.max_num_batched_tokens or 0) or block * 16
        chunk = max(block, min(budget // 2, block * 4, max_len))
        # Geometric from two blocks to the operator's own limit, and the last
        # point *is* that limit: the deepest context is the one a polynomial gets
        # wrong, so a sweep that stops short measures the easy part only.
        start = min(max_len, max(block * 2, chunk * 2))
        points_n = max(2, self.CALIBRATION_POINTS)
        factor = (max_len / start) ** (1.0 / (points_n - 1)) if start < max_len else 1.0
        depths: list[int] = []
        depth = float(start)
        for _i in range(points_n):
            depths.append(int(min(max_len, round(depth))))
            depth *= factor
        depths[-1] = max_len
        depths = sorted(set(depths))
        points: list[tuple[int, float]] = []
        began = _time.perf_counter()
        for depth in depths:
            context = max(0, depth - chunk)
            try:
                ms = float(measure(chunk, context))
            except Exception as exc:  # noqa: BLE001 - turned into a refusal
                raise RuntimeError(
                    "prefill cost calibration failed at "
                    f"{depth} tokens of context ({exc!r}). Measured so far: "
                    f"{[(d, round(t * 1e3, 1)) for d, t in points]} ms. Pass "
                    "--prefill-cost-polynomial explicitly, or set "
                    "VLLM_PREFILL_COST_CALIBRATION=0 to accept the shipped "
                    "default knowingly."
                ) from exc
            if ms <= 0:
                raise RuntimeError(
                    f"prefill cost calibration measured {ms} ms at {depth} tokens; "
                    "timing is broken. Pass --prefill-cost-polynomial explicitly."
                )
            points.append((depth, ms / 1e3 / chunk))
        try:
            fit = fit_prefill_cost(points, marginal=True)
        except ValueError as exc:
            raise RuntimeError(
                f"prefill cost calibration could not fit the measured curve: {exc}. "
                f"Points: {[(d, round(t * 1e6, 2)) for d, t in points]} us/token. "
                "Pass --prefill-cost-polynomial explicitly, or set "
                "VLLM_PREFILL_COST_CALIBRATION=0."
            ) from exc
        self._calibrated = PrefillCostHandshake(
            polynomial={k: [float(c) for c in v] for k, v in fit.polynomial().items()}
        )
        logger.info(
            "\n%s",
            fit.report(elapsed_s=_time.perf_counter() - began),
        )

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Hand the fitted polynomial to the core (None when nothing was fitted)."""
        metadata = getattr(self, "_calibrated", None)
        if metadata is None:
            return None
        return metadata

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        super().set_xfer_handshake_metadata_pp_aware(metadata)
        manager = getattr(self, "scheduler_manager", None)
        if manager is None:
            return
        for value in (metadata or {}).values():
            if isinstance(value, PrefillCostHandshake):
                manager.set_prefill_polynomial(value.polynomial)

    def _scheduler_manager_kwargs(self, extra_config: dict[str, Any]) -> dict[str, Any]:
        coefficients = extra_config.get("prefill_cost_coefficients")
        polynomial = extra_config.get("prefill_cost_polynomial")
        return {
            "ram_eviction": str(extra_config.get("ram_eviction", "lru")),
            # One pair for the whole span (`prefill_cost_coefficients`, the form
            # the connector shipped first), or one polynomial per KV cache
            # group (`prefill_cost_polynomial`, "default" plus group indices).
            "prefill_cost_coefficients": (
                tuple(float(c) for c in coefficients) if coefficients else None
            ),
            "prefill_cost_polynomial": (
                {
                    str(key): [float(c) for c in value]
                    for key, value in polynomial.items()
                }
                if polynomial
                else None
            ),
            "frequency_half_life_s": float(
                extra_config.get("frequency_half_life_seconds", 600.0)
            ),
            "ram_state_spacing_blocks": int(
                extra_config.get("ram_state_spacing_blocks", 0)
            ),
            "prune_gpu_states": bool(extra_config.get("prune_gpu_states", True)),
            "copy_ahead_blocks": int(extra_config.get("copy_ahead_blocks", 0)),
            "restore_chunk_blocks": int(extra_config.get("restore_chunk_blocks", 16)),
            "ram_ladder_blocks": int(extra_config.get("ram_ladder_blocks", 8)),
            "chat_resident_s": float(extra_config.get("chat_resident_s", 86400.0)),
            "chat_pool_fraction": float(extra_config.get("chat_pool_fraction", 0.15)),
            "max_outstanding_store_bytes": int(
                extra_config.get("max_outstanding_store_bytes", 0)
            ),
            "abandon_gap_multiplier": float(
                extra_config.get("abandon_gap_multiplier", 2.5)
            ),
            "abandon_floor_s": float(extra_config.get("abandon_floor_seconds", 30.0)),
            "admission": str(extra_config.get("admission", "legacy")),
            "claim_after_s": float(extra_config.get("claim_after_seconds", 1.0)),
            "bounded_search": bool(extra_config.get("bounded_search", True)),
            "verify_search": bool(extra_config.get("verify_search", False)),
            "log_restores": bool(extra_config.get("log_restores", False)),
            "summary_log_s": float(extra_config.get("summary_log_seconds", 60.0)),
        }

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        manager = self.scheduler_manager
        if isinstance(manager, TieredCPUOffloadScheduler):
            manager.bind_kv_cache_manager(kv_cache_manager)

    def bind_first_chunk(
        self,
        first_chunk: Callable[["Request", int, int, tuple[int, ...]], tuple[int, int]],
    ) -> None:
        """The scheduler's sizing of a restored request's first chunk
        (`Scheduler.first_chunk`)."""
        manager = self.scheduler_manager
        if isinstance(manager, TieredCPUOffloadScheduler):
            manager.bind_first_chunk(first_chunk)

    def observe_admission(self, request: "Request", num_computed_tokens: int) -> None:
        """The scheduler admitted `request` `num_computed_tokens` tokens in."""
        manager = self.scheduler_manager
        if isinstance(manager, TieredCPUOffloadScheduler):
            manager.observe_admission(request, num_computed_tokens)

    def observe_queue(self, waiting: Iterable["Request"]) -> None:
        """The requests waiting for admission as a scheduler step starts."""
        manager = self.scheduler_manager
        if isinstance(manager, TieredCPUOffloadScheduler):
            manager.observe_queue(waiting)

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return TieredCPUOffloadPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
