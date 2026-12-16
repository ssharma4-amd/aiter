# SPDX-License-Identifier: MIT
"""Check the v5 signed layouts against the byte-packed GPU path."""

import pytest
import torch

from aiter.iq2r_glm53 import IQ2RGlm53Workspace, iq2r_glm53_moe_out
from aiter.ops.iq2r_v5 import iq2r_v5_aux_bytes, iq2r_v5_down_bytes, iq2r_v5_gate_bytes
from aiter.ops.iq2r_v5_lookup import iq2r_v5_down_lookup, iq2r_v5_gate_lookup


def test_lookup_rejects_unsupported_widths():
    with pytest.raises(ValueError, match="TP4"):
        iq2r_v5_gate_lookup(
            torch.empty(
                (256, iq2r_v5_gate_bytes(256)), device="meta", dtype=torch.uint8
            )
        )

    with pytest.raises(ValueError, match="TP4"):
        iq2r_v5_down_lookup(
            torch.empty(
                (256, iq2r_v5_down_bytes(6144, 256)), device="meta", dtype=torch.uint8
            )
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="requires gfx950",
)
@pytest.mark.parametrize("intermediate", [256, 512])
def test_lookup_expert_stride_and_kernels(intermediate):
    gen = torch.Generator(device="cuda").manual_seed(5316)

    def data(width):
        return torch.randint(
            0, 256, (256, width), dtype=torch.uint8, device="cuda", generator=gen
        )

    def aux(n, k, gate):
        a = data(iq2r_v5_aux_bytes(n, k, gate=gate))
        a[:, :1024].remainder_(24).add_(40)
        a[:, 1024:-8].fill_(120)
        a[:, -8:].view(torch.float32).fill_(1)
        return a

    original = data(iq2r_v5_gate_bytes(2 * intermediate))
    gate = iq2r_v5_gate_lookup(original)
    assert (
        gate.shape == (256, intermediate // 32, 24, 1280) and gate.dtype == torch.int32
    )
    assert gate.nbytes == original.nbytes and gate.data_ptr() != original.data_ptr()
    weights = (
        aux(2 * intermediate, 6144, True),
        data(iq2r_v5_down_bytes(6144, intermediate)),
        aux(6144, intermediate, False),
    )
    down = weights[1]
    if intermediate == 512:
        down = iq2r_v5_down_lookup(weights[1])
        assert down.shape == (256, 128, 4, 480) and down.dtype == torch.int32
        assert (
            down.nbytes == weights[1].nbytes
            and down.data_ptr() != weights[1].data_ptr()
        )
    workspace = IQ2RGlm53Workspace.allocate(2048, intermediate, device="cuda")
    for m in (1, 2, 3, 4, 8, 16, 17, 128, 256, 2048):
        x = torch.randn(m, 6144, device="cuda", generator=gen).bfloat16()
        scale = torch.rand(m, 8, device="cuda", generator=gen)
        # Force nonzero expert offsets on every path, including M1.
        ids = torch.tensor(
            [255, 1, 64, 127, 128, 192, 254, 10], device="cuda", dtype=torch.int32
        ).repeat(m, 1)
        if m > 1:
            ids[1::5, 0] = -1
            ids[1::7, 1] = 256
        ref = torch.empty_like(x)
        out = torch.empty_like(x)
        iq2r_glm53_moe_out(x, original, *weights, scale, ids, ref, workspace)
        iq2r_glm53_moe_out(x, gate, *weights, scale, ids, out, workspace)
        assert torch.isfinite(ref).all() and ref.count_nonzero()
        assert torch.equal(out, ref), f"lookup mismatch at M={m}"
        for inp in (original, gate):
            iq2r_glm53_moe_out(
                x, inp, weights[0], down, weights[2], scale, ids, out, workspace
            )
            assert torch.equal(out, ref), f"down lookup mismatch at M={m}"
        if m == 2048:
            shared_add = torch.randn(
                x.shape, device=x.device, dtype=x.dtype, generator=gen
            )
            expected = ref + shared_add
            iq2r_glm53_moe_out(
                x,
                gate,
                weights[0],
                down,
                weights[2],
                scale,
                ids,
                out,
                workspace,
                shared_add=shared_add,
            )
            assert torch.equal(out, expected)
            with pytest.raises(ValueError, match="separate contiguous BF16"):
                iq2r_glm53_moe_out(
                    x,
                    gate,
                    weights[0],
                    down,
                    weights[2],
                    scale,
                    ids,
                    out,
                    workspace,
                    shared_add=out,
                )
