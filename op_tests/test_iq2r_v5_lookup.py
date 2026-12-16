# SPDX-License-Identifier: MIT
"""Check the v5 signed gate against the byte-packed GPU path."""

import pytest
import torch

from aiter.iq2r_glm53 import IQ2RGlm53Workspace, iq2r_glm53_moe_out
from aiter.ops.iq2r_v5 import iq2r_v5_aux_bytes, iq2r_v5_down_bytes, iq2r_v5_gate_bytes
from aiter.ops.iq2r_v5_lookup import iq2r_v5_gate_lookup


def test_lookup_rejects_non_tp4():
    with pytest.raises(ValueError, match="TP4"):
        iq2r_v5_gate_lookup(torch.empty((256, iq2r_v5_gate_bytes(512)), device="meta", dtype=torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="requires gfx950",
)
def test_lookup_expert_stride_and_kernels():
    gen = torch.Generator(device="cuda").manual_seed(5316)

    def data(width):
        return torch.randint(0, 256, (256, width), dtype=torch.uint8, device="cuda", generator=gen)

    def aux(n, k, gate):
        a = data(iq2r_v5_aux_bytes(n, k, gate=gate))
        a[:, :1024].remainder_(24).add_(40)
        a[:, 1024:-8].fill_(120)
        a[:, -8:].view(torch.float32).fill_(1)
        return a

    original = data(iq2r_v5_gate_bytes(1024))
    gate = iq2r_v5_gate_lookup(original)
    assert gate.shape == (256, 16, 48, 640) and gate.dtype == torch.int32
    assert gate.nbytes == original.nbytes and gate.data_ptr() != original.data_ptr()
    weights = (aux(1024, 6144, True), data(iq2r_v5_down_bytes(6144, 512)), aux(6144, 512, False))
    workspace = IQ2RGlm53Workspace.allocate(2048, 512, device="cuda")
    for m in (1, 4, 8, 128, 256, 2048):
        x = torch.randn(m, 6144, device="cuda", generator=gen).bfloat16()
        scale = torch.rand(m, 8, device="cuda", generator=gen)
        # Force nonzero expert offsets on every path, including M1.
        ids = torch.tensor([255, 1, 64, 127, 128, 192, 254, 10], device="cuda", dtype=torch.int32).repeat(m, 1)
        if m > 1:
            ids[1::5, 0] = -1
            ids[1::7, 1] = 256
        ref = torch.empty_like(x)
        out = torch.empty_like(x)
        iq2r_glm53_moe_out(x, original, *weights, scale, ids, ref, workspace)
        iq2r_glm53_moe_out(x, gate, *weights, scale, ids, out, workspace)
        assert torch.isfinite(ref).all() and ref.count_nonzero()
        assert torch.equal(out, ref), f"lookup mismatch at M={m}"
