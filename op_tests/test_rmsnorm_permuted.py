# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# add_rmsnorm_permuted / add_rmsnorm_permuted_fp8: residual RMSNorm whose input
# is stored as permuted slabs (64 KiB or 1 KiB) indexed by an int32 order. This
# file is their only test: each case checks the outputs against an fp32 torch
# reference, and checks that the permuted read is bit-identical to the same op
# on the unpermuted input with the identity order, so a wrong slab mapping fails.

import argparse
import itertools

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.rmsnorm import add_rmsnorm_permuted, add_rmsnorm_permuted_fp8
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]  # validated on gfx950 (the GLM-5.3 IQ2R prefill path)
SLAB_BITS = {"64KiB": 15, "1KiB": 9}
EPS = 1e-6


def run_torch(x, residual, weight, out):
    # Reference only: fp32 math, not timed.
    res = x.float() + residual.float()
    norm = F.rms_norm(res, (x.shape[-1],), weight.float(), EPS).to(dtypes.bf16)
    if out == "bf16":
        return res.to(dtypes.bf16), norm, None, None
    fp8_max = torch.finfo(dtypes.fp8).max
    scale = norm.float().abs().amax(dim=-1, keepdim=True) / fp8_max
    q = (norm.float() / scale).clamp(-fp8_max, fp8_max)
    return res.to(dtypes.bf16), norm, q, scale


def _permute(x, slab_bits, seed):
    # Storage slab order[i] holds logical slab i.
    flat = x.reshape(-1, 1 << slab_bits)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    order = torch.randperm(flat.shape[0], generator=gen, device="cuda").to(torch.int32)
    stored = torch.empty_like(flat)
    stored[order.long()] = flat
    return stored.view_as(x), order


def _call(out, x, residual, weight, order):
    # Fresh NaN-filled outputs so an unwritten element fails the comparison.
    nan = float("nan")
    res_out = torch.full_like(x, nan)
    if out == "bf16":
        norm = torch.full_like(x, nan)
        add_rmsnorm_permuted(norm, x, residual, res_out, weight, order, EPS)
        return res_out, norm, None, None
    norm = torch.full_like(x, nan)
    q = torch.full(x.shape, 0x7F, dtype=torch.uint8).view(dtypes.fp8)  # E4M3 NaN
    scale = torch.full((x.shape[0],), nan, dtype=dtypes.fp32)
    add_rmsnorm_permuted_fp8(q, scale, norm, x, residual, res_out, weight, order, EPS)
    return res_out, norm, q, scale


def _bits(t):
    return t.contiguous().view(torch.uint8)


@benchmark()
def test_rmsnorm_permuted(m, n, slab, out):
    slab_bits = SLAB_BITS[slab]
    x = torch.randn(m, n, dtype=dtypes.bf16)
    # Distinct per-row magnitudes so a row read from the wrong slab changes its scale.
    x *= torch.linspace(0.25, 4.0, m, dtype=dtypes.bf16).unsqueeze(1)
    residual = torch.randn(m, n, dtype=dtypes.bf16)
    weight = torch.randn(n, dtype=dtypes.bf16)
    stored, order = _permute(x, slab_bits, seed=m * 131 + n)
    identity = torch.arange(order.numel(), dtype=torch.int32)

    ref_res, ref_norm, ref_q, ref_scale = run_torch(x, residual, weight, out)
    got = _call(out, stored, residual, weight, order)
    flat = _call(out, x, residual, weight, identity)

    # The permuted read must not change a single bit.
    for name, a, b in zip(("residual_out", "norm", "q", "scale"), got, flat):
        if a is not None:
            assert torch.equal(
                _bits(a), _bits(b)
            ), f"{name}: permuted != identity order"

    res_out, norm, q, scale = got
    err = checkAllclose(
        ref_res.float(), res_out.float(), rtol=0, atol=0, msg="residual_out"
    )
    assert err == 0, f"residual_out: {err:.2%} mismatched"
    err = checkAllclose(
        ref_norm.float(), norm.float(), rtol=1e-2, atol=1e-2, msg="norm"
    )
    assert err == 0, f"norm: {err:.2%} outside rtol/atol"
    if out == "fp8":
        err_s = checkAllclose(
            ref_scale.squeeze(1), scale, rtol=1e-2, atol=0, msg="fp8 scale"
        )
        assert err_s == 0, f"fp8 scale: {err_s:.2%} outside rtol"
        # In units of the row scale: half an E4M3 ulp relative, plus subnormal slack.
        err = checkAllclose(ref_q, q.float(), rtol=0.07, atol=0.05, msg="fp8 q")
        assert err == 0, f"fp8 q: {err:.2%} outside rtol/atol"
        # An empty norm skips the BF16 store and leaves q and scale unchanged.
        q2 = torch.zeros_like(q)
        s2 = torch.empty_like(scale)
        add_rmsnorm_permuted_fp8(
            q2,
            s2,
            torch.empty(0, dtype=dtypes.bf16),
            stored,
            residual,
            torch.empty_like(x),
            weight,
            order,
            EPS,
        )
        assert torch.equal(_bits(q2), _bits(q)) and torch.equal(_bits(s2), _bits(scale))

    if out == "bf16":
        _, us = run_perftest(
            add_rmsnorm_permuted, norm, stored, residual, res_out, weight, order, EPS
        )
    else:
        _, us = run_perftest(
            add_rmsnorm_permuted_fp8,
            q,
            scale,
            norm,
            stored,
            residual,
            res_out,
            weight,
            order,
            EPS,
        )
    elems = m * n
    out_bytes = elems * 2 + (elems + 4 * m if out == "fp8" else 0)
    nbytes = 3 * elems * 2 + n * 2 + order.numel() * 4 + out_bytes
    return {
        "gfx": get_gfx_runtime(),
        "hip us": us,
        "hip TFLOPS": 4 * elems / us / 1e6,
        "hip TB/s": nbytes / us / 1e6,
        "hip err": err,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "permuted RMSNorm not validated on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="add_rmsnorm_permuted(_fp8) against an fp32 torch reference",
    )
    parser.add_argument(
        "-m", type=int, nargs="*", default=[3, 16, 256, 4096], help="rows"
    )
    parser.add_argument(
        "-n", type=int, nargs="*", default=[4096, 6144, 8192], help="row width"
    )
    parser.add_argument(
        "--slab", nargs="*", default=list(SLAB_BITS), choices=list(SLAB_BITS)
    )
    parser.add_argument("--out", nargs="*", default=["bf16", "fp8"])
    args = parser.parse_args()

    df = []
    for out, slab, n, m in itertools.product(args.out, args.slab, args.n, args.m):
        # A 64 KiB slab order needs whole slabs: m * n a multiple of 2^15.
        if (m * n) % (1 << SLAB_BITS[slab]):
            continue
        df.append(test_rmsnorm_permuted(m, n, slab, out))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "permuted RMSNorm summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
