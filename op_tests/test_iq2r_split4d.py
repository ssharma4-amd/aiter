# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IQ2R-v5 Split 4-D encoder: parity holds, the 7 stored sign bits rebuild the
byte, the compact records decode to the encoder's reconstruction, and the
parity constraint costs little LDLQ error."""

import torch

from aiter.quantization.iq2r.glm5.split4d import (
    check_parity,
    decode_bit7,
    encode_split4d,
    ldlq_factor_4,
    ldlq_level_sweep_4d,
    ldlq_level_sweep_4d_parity,
    materialize_split4d,
    pack_signs,
    seed_codebook_4d,
)


def _problem(n=32, k=512):
    torch.manual_seed(0)
    w = torch.randn(n, k) * 0.02
    x = torch.randn(4096, k) * (torch.rand(k) * 2 + 0.2)
    h = x.T @ x / x.shape[0]
    exp = torch.log2(w.abs().reshape(n, k // 256, 256).amax(-1) / 8).floor() + 127
    d_u8 = exp.clamp(0, 254).to(torch.uint8)
    lev = torch.full((n, k // 32), 6, dtype=torch.uint8)
    return w, h, d_u8, lev


def test_parity_sweep_records_decode_to_reconstruction():
    w, h, d_u8, lev = _problem()
    u4, inv4 = ldlq_factor_4(h)
    book = seed_codebook_4d(w, d_u8, lev, 64, rounds=5)
    ref = ldlq_level_sweep_4d(w, d_u8, book, u4, inv4)
    par = ldlq_level_sweep_4d_parity(w, d_u8, book, u4, inv4)
    signs = pack_signs(par[1])
    assert check_parity(signs)
    assert torch.equal(decode_bit7(signs & 0x7F), signs)
    dec = materialize_split4d(
        book.to(torch.float8_e4m3fn).view(torch.uint8),
        par[0],
        decode_bit7(signs & 0x7F),
        par[2],
        d_u8,
        torch.tensor([1.0, 1.0]),
    )
    assert torch.allclose(dec, par[3], rtol=1e-5, atol=1e-8)
    # The constraint removes one sign bit per 8 weights; LDLQ absorbs most of it.
    assert ref[4] <= par[4] < 1.5 * ref[4]


def test_encode_split4d_parity():
    w, h, d_u8, lev = _problem()
    u4, inv4 = ldlq_factor_4(h)
    book, (idx, neg, levels, rec) = encode_split4d(w, d_u8, lev, u4, inv4, seed=1)
    assert book.shape == (64, 4) and idx.dtype == torch.uint8 and int(idx.max()) < 64
    assert check_parity(pack_signs(neg))
    assert levels.shape == (w.shape[0], w.shape[1] // 32) and int(levels.max()) < 16
    assert torch.isfinite(rec).all()
