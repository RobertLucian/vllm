# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Our prefill cap on top of #65283's first-tokens window: the window holds
lower-priority prefill while a high-priority request awaits its first tokens,
and once the window closes and that request prefills, the cap bounds how much
prefill a step gives the others."""

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .test_scheduler import (
    create_requests_with_priority,
    create_scheduler_with_priority,
)

pytestmark = pytest.mark.cpu_test

AGENT, CHAT = 10, 0


def make(*, prefill_cap: int = 0, budget: int = 512) -> Scheduler:
    """Chunks of at most 128 tokens, `budget` tokens a step."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=16,
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=128,
        max_model_len=2048,
    )
    scheduler.low_priority_prefill_tokens = prefill_cap
    return scheduler


def add(
    scheduler: Scheduler, req_id: str, priority: int, num_tokens: int, arrival: float
) -> Request:
    request = create_requests_with_priority(
        1, [priority], [arrival], num_tokens=num_tokens, req_ids=[req_id]
    )[0]
    scheduler.add_request(request)
    return request


def step(scheduler: Scheduler) -> dict[str, int]:
    """One step; a request whose prompt is done samples a token."""
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    sampled = [
        [1]
        if scheduler.requests[r].num_computed_tokens >= scheduler.requests[r].num_tokens
        else []
        for r in req_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return dict(output.num_scheduled_tokens)


def test_our_cap_bounds_lower_priority_prefill_while_their_window_is_active():
    """Two agents prefill, then a chat arrives. While it awaits its first
    tokens #65283's window holds the agents' prefill; once it is prefilling,
    the cap is what keeps the agents off the step: together they take at most
    128 prefill tokens, and the chat keeps its chunk."""
    scheduler = make(prefill_cap=128)
    add(scheduler, "a1", AGENT, 1000, 1.0)
    add(scheduler, "a2", AGENT, 1000, 2.0)
    assert step(scheduler) == {"a1": 128, "a2": 128}
    add(scheduler, "chat", CHAT, 300, 3.0)
    # The window: the chat's first chunk, the agents' prefill held.
    first = step(scheduler)
    assert "chat" in first
    # The chat is prefilling: the cap bounds the agents.
    second = step(scheduler)
    assert "chat" in second
    assert sum(v for k, v in second.items() if k.startswith("a")) <= 128
