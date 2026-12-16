# SPDX-License-Identifier: MIT
"""Size-preserving v5 gate layout for the gfx950 signed lookup kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_lookup_kernel(x, y, B: tl.constexpr):
    # A program handles one of four atoms in B/64 consecutive K tiles.
    group = tl.program_id(0)
    atom = group % 4
    i = tl.arange(0, B)
    lane = i % 64
    tile = group // 4 * (B // 64) + i // 64
    base = tile * 2560
    off = base + (atom // 2) * 1024 + lane * 16 + (atom % 2) * 8
    end = base + 2048 + lane * 8 + atom * 2
    xx = x.to(tl.pointer_type(tl.uint32))
    yy = y.to(tl.pointer_type(tl.uint32))
    codes = tl.load(xx + off // 4)
    signs = tl.load(xx + off // 4 + 1)
    high = tl.load(x.to(tl.pointer_type(tl.uint16)) + end // 2).to(tl.uint32)
    even = tl.full((B,), 0, tl.uint32)
    odd = tl.full((B,), 0, tl.uint32)
    for j in tl.static_range(4):
        if j == 3:
            idx = (high >> 4) & 4095
        elif j == 2:
            idx = (codes >> 24) | ((high & 15) << 8)
        else:
            idx = (codes >> (12 * j)) & 4095
        # Each 8-value codeword has two sign nibbles with equal parity.
        # Store it once. The other parity bit carries one bit of the level.
        s0 = signs >> (2 * j)
        s1 = s0 >> 1
        se = (s0 & 1) | ((s0 >> 7) & 2) | ((s0 >> 14) & 4)
        so = (s1 & 1) | ((s1 >> 7) & 2) | ((s1 >> 14) & 4)
        parity = (s0 ^ (s0 >> 8) ^ (s0 >> 16) ^ (s0 >> 24)) & 1
        level_bit = (signs >> (25 + 2 * ((j + 1) % 4))) & 1
        a = (idx & 63) | (se << 6) | (parity << 9)
        b = (idx >> 6) | (so << 6) | (level_bit << 9)
        if j == 3:
            # The fourth pair wraps into bits 0 and 1 of each low word.
            even = even | (a >> 8)
            odd = odd | (b >> 8)
            tl.store(y.to(tl.pointer_type(tl.uint16)) + end // 2, (a & 255) | ((b & 255) << 8))
        else:
            even = even | (a << (2 + 10 * j))
            odd = odd | (b << (2 + 10 * j))
    tl.store(yy + off // 4, even)
    tl.store(yy + off // 4 + 1, odd)


def iq2r_v5_gate_lookup(data: torch.Tensor) -> torch.Tensor:
    """Reorder a TP4 v5 gate shard once after loading.

    The checkpoint and auxiliary tensor stay unchanged. The four-dimensional
    int32 result identifies the signed layout at dispatch without a device
    read. Both layouts contain 80 bits per lane per 16x128 atom.
    """
    if data.dtype != torch.uint8 or data.shape != (256, 16 * 48 * 2560):
        raise ValueError("expected packed GLM-5.3 TP4 v5 gate bytes")
    if not data.is_cuda or not data.is_contiguous() or data.data_ptr() % 4:
        raise ValueError("v5 gate must be contiguous and word-aligned on GPU")
    out = torch.empty_like(data)
    block = 256
    with torch.cuda.device(data.device):
        _gate_lookup_kernel[(data.numel() // (10 * block),)](data, out, block)
    return out.view(torch.int32).view(256, 16, 48, 640)
