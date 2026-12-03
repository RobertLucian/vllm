# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capabilities the connector advertises to the engine, and the guard that must
survive `python -O`."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.tiered_cpu_offload_connector import (
    TieredCPUOffloadConnector,
)
from vllm.v1.simple_kv_offload.cuda_mem_ops import build_params

pytestmark = pytest.mark.cpu_test


def test_sleep_mode_is_not_claimed():
    """Sleep mode remaps the KV cache on wake. Our host copies are addressed by
    block id and nothing tests that remap, so the connector must not inherit the
    base class's True."""
    assert TieredCPUOffloadConnector.supports_sleep_mode(None) is False


def test_batch_memcpy_refuses_mismatched_layer_order():
    """The layer-order check used to be an `assert`, which `python -O` strips --
    leaving a wrong-layer write with no guard at all."""
    src = {"k": torch.zeros(1, dtype=torch.int8)}
    dst = {"v": torch.zeros(1, dtype=torch.int8)}

    with pytest.raises(ValueError, match="same layers in the same order"):
        build_params(src, dst, None)  # type: ignore[arg-type]
