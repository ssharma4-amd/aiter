# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check that shared-expert tiling preserves every output row on gfx950."""

import pytest
import torch

from aiter.iq2r_glm53 import (
    IQ2RGlm53Workspace,
    iq2r_glm53_moe_out,
    iq2r_glm53_pack_shared_block_fp8,
)
from aiter.ops.iq2r_v5 import iq2r_v5_aux_bytes, iq2r_v5_down_bytes, iq2r_v5_gate_bytes


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="requires gfx950",
)
@pytest.mark.parametrize("intermediate", [256, 512])
def test_block_fp8_shared_rows(intermediate):
    """Compare multi-atom tiles, including partial tails, with 16-row tiles."""
    gen = torch.Generator(device="cuda").manual_seed(5315)
    hidden = 6144

    def block_weight(n, k):
        weights = torch.randn(n, k, generator=gen, device="cuda").to(
            torch.float8_e4m3fn
        )
        scales = torch.rand(n // 128, k // 128, generator=gen, device="cuda")
        return weights, (scales + 0.5) * 0.02

    shared = iq2r_glm53_pack_shared_block_fp8(
        *block_weight(intermediate, hidden),
        *block_weight(intermediate, hidden),
        *block_weight(hidden, intermediate),
    )

    # Keep route slot 8 isolated. Zero data, codebooks and gains make the
    # routed contribution zero regardless of the expert selected.
    def zeros(width):
        return torch.zeros(256, width, device="cuda", dtype=torch.uint8)

    packed = (
        zeros(iq2r_v5_gate_bytes(2 * intermediate)),
        zeros(iq2r_v5_aux_bytes(2 * intermediate, hidden, gate=True)),
        zeros(iq2r_v5_down_bytes(hidden, intermediate)),
        zeros(iq2r_v5_aux_bytes(hidden, intermediate, gate=False)),
    )
    tokens = 512
    x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
    ids = torch.arange(8, device="cuda", dtype=torch.int32).repeat(tokens, 1)
    weights = torch.full((tokens, 8), 0.125, device="cuda", dtype=torch.float32)
    workspace = IQ2RGlm53Workspace.allocate(tokens, intermediate, device="cuda")

    def run(rows):
        out = torch.empty_like(rows)
        n = len(rows)
        iq2r_glm53_moe_out(
            rows, *packed, weights[:n], ids[:n], out, workspace, shared=shared
        )
        return out

    expected = torch.cat([run(chunk) for chunk in x.split(16)])
    assert torch.isfinite(expected).all() and expected.count_nonzero() > 0
    for n in (32, 33, 64, 127, 128, 129, 255, 256, 511, 512):
        assert torch.equal(run(x[:n]), expected[:n]), f"mismatch at M={n}"
