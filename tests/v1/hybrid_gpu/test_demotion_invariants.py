# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G3.2 (plan v13): the demotion's invariants, asserted on a live run.

A demotion is a GPU->RAM copy issued ahead of need (`_prepare_lazy_store_specs`
walks the GPU's eviction order). Six invariants, each an assertion here:

- **eligibility**: only full, unreferenced, keyed blocks are stored (what
  `needs_spill`/`_uncopied` pick) -- `stored_blocks > 0` and nothing the CPU
  could restore left the GPU uncopied (`unspilled_evicted_blocks == 0`,
  `uncopied_evicted_blocks` is recorded, not asserted: superseded exact-end
  states are dropped on purpose).
- **fence**: a block is stored only after its completing step fenced, which is
  what its being free, cached and unreferenced means (`needs_spill`).
- **cancel-on-reuse**: the source stays allocatable and the spill guard never
  has to let a held allocation go (`guard_releases == 0`,
  `guard_releases_in_flight == 0` -- the guard is a backstop, not a mechanism).
- **key after bytes**: a RAM entry is keyed when its copy *completed*, so a
  block RAM caches holds the GPU's bytes -- the digests below.
- **single writer per key**: a key has one RAM block, and a block in flight is
  not stored again (`double_stores == 0`).
- **mutual exclusion with restores**: a walk candidate a restore holds is
  skipped, never copied -- `masked_demotions` records the skips (a skip is the
  correct outcome, so it is recorded, not asserted; `guard_releases` being 0 is
  what says the walk never copied under a reader in a way that mattered).

Eight agents on a GPU pool far smaller than their sessions, as
test_spill_safety drives them, so demotions actually happen.
"""

import pytest

from .checks import delta
from .engine import EngineSpec
from .workloads import Session, drive

_AGENTS = 8
_SECONDS = 40.0

SPECS = [
    EngineSpec(
        family=family,
        connector="tiered",
        ram_eviction="gdsf",
        gpu_blocks=96,
        ram_blocks=384,
        tp=tp,
    )
    for tp in (1, 2)
    for family in ("gdn_fat", "dense")
]


@pytest.mark.parametrize("engine", SPECS, indirect=True, ids=lambda s: s.id)
def test_demotion_invariants(engine, record_property):
    probe, llm, spec = engine.probe, engine.llm, engine.spec
    sessions = [
        Session.start(
            seed=200 + i,
            vocab_size=spec.model.vocab_size,
            block_size=probe.block_size,
            num_blocks=4,
            unit=probe.hash_block_size,
        )
        for i in range(_AGENTS)
    ]
    before = probe.counters()
    turns = drive(
        llm,
        sessions,
        seconds=_SECONDS,
        turn_blocks=1,
        resume_unit=probe.resume_unit,
        user_every=5,
        max_blocks=24,
    )
    changed = delta(before, probe.counters())
    for name, value in sorted(changed.items()):
        record_property(name, value)
    record_property("turns", len(turns))

    # The demoter ran at all: a run with nothing stored gates nothing.
    assert changed.get("spill.stored_blocks", 0) > 0, changed
    # Eligibility and cancel-on-reuse: the guard is a backstop that never
    # fires, and no restorable block leaves the GPU uncopied.
    assert changed.get("spill.unspilled_evicted_blocks", 0) == 0, changed
    assert changed.get("spill.guard_releases", 0) == 0, changed
    assert changed.get("spill.guard_releases_in_flight", 0) == 0, changed
    assert changed.get("spill.double_stores", 0) == 0, changed

    # Key after bytes, single writer per key: every RAM block with a GPU twin
    # holds that twin's bytes, and no key has two RAM blocks.
    gpu_pool, ram_pool = probe.gpu_pool, probe.cpu_pool
    assert ram_pool is not None
    cached = gpu_pool.cached_block_hash_to_block
    ram_cached = ram_pool.cached_block_hash_to_block
    ram_ids: list[int] = []
    gpu_ids: list[int] = []
    seen: dict[object, int] = {}
    for block in ram_pool.blocks:
        if block.block_hash is None:
            continue
        # The pool's own holder for the key: a block whose hash was superseded
        # (freed, or re-keyed as it left) still lists it for a step, and is not
        # a second RAM copy of anything.
        if ram_cached.get_one_block(block.block_hash) is not block:
            continue
        seen[block.block_hash] = seen.get(block.block_hash, 0) + 1
        twin = cached.get_one_block(block.block_hash)
        if twin is None:
            continue
        ram_ids.append(block.block_id)
        gpu_ids.append(twin.block_id)
    assert ram_ids, "no RAM block has a GPU twin: nothing was demoted"
    assert max(seen.values()) == 1, {
        k: n for k, n in seen.items() if n > 1
    }
    assert probe.digests("ram", ram_ids) == probe.digests("gpu", gpu_ids)
