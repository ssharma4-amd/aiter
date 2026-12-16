# SPDX-License-Identifier: MIT
"""Size-preserving v5 layouts for the gfx950 signed lookup kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup_kernel(x, y, gate: tl.constexpr, B: tl.constexpr):
    # A program handles one atom in B/64 consecutive K tiles.
    group = tl.program_id(0)
    atoms: tl.constexpr = 4 if gate else 3
    atom = group % atoms
    i = tl.arange(0, B)
    lane = i % 64
    tile = group // atoms * (B // 64) + i // 64
    if gate:
        base = tile * 2560
        off = base + (atom // 2) * 1024 + lane * 16 + (atom % 2) * 8
        end = base + 2048 + lane * 8 + atom * 2
    else:
        base = tile * 1920
        # A triplet stores two atoms in its first 1 KiB. The third
        # shares a 12-byte record with the first two 16-bit tails.
        off = base + tl.where(atom < 2, lane * 16 + atom * 8, 1024 + lane * 12)
        end = base + tl.where(
            atom < 2, 1024 + lane * 12 + 8 + atom * 2, 1792 + lane * 2
        )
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
        if gate:
            # Change the LDS bank by the low three sign bits. The high
            # parity bit selects the same permutation in the other half.
            a = a ^ (se << 3)
            b = b ^ (so << 3)
        if j == 3:
            # The fourth pair wraps into bits 0 and 1 of each low word.
            even = even | (a >> 8)
            odd = odd | (b >> 8)
            tl.store(
                y.to(tl.pointer_type(tl.uint16)) + end // 2,
                (a & 255) | ((b & 255) << 8),
            )
        else:
            even = even | (a << (2 + 10 * j))
            odd = odd | (b << (2 + 10 * j))
    tl.store(yy + off // 4, even)
    tl.store(yy + off // 4 + 1, odd)


def iq2r_v5_gate_lookup(data: torch.Tensor) -> torch.Tensor:
    """Reorder a TP4 or TP8 v5 gate shard once after loading.

    The checkpoint and auxiliary tensor stay unchanged. The four-dimensional
    int32 result identifies the signed layout at dispatch without a device
    read. K128 tiles are paired to distinguish this permutation from the
    earlier signed gate layout. Both layouts contain 80 bits per lane per 16x128 atom.
    """
    if data.dtype != torch.uint8 or data.shape not in (
        (256, 16 * 48 * 2560),
        (256, 8 * 48 * 2560),
    ):
        raise ValueError("expected packed GLM-5.3 TP4 or TP8 v5 gate bytes")
    if not data.is_cuda or not data.is_contiguous() or data.data_ptr() % 4:
        raise ValueError("v5 gate must be contiguous and word-aligned on GPU")
    out = torch.empty_like(data)
    block = 256
    with torch.cuda.device(data.device):
        _lookup_kernel[(data.numel() // (10 * block),)](data, out, True, block)
    return out.view(torch.int32).view(256, -1, 24, 1280)


def iq2r_v5_down_lookup(data: torch.Tensor) -> torch.Tensor:
    """Reorder a packed TP4 down shard without changing its byte count."""
    if data.dtype != torch.uint8 or data.shape != (256, 128 * 4 * 1920):
        raise ValueError("expected packed GLM-5.3 TP4 v5 down bytes")
    if not data.is_cuda or not data.is_contiguous() or data.data_ptr() % 4:
        raise ValueError("v5 down must be contiguous and word-aligned on GPU")
    out = torch.empty_like(data)
    block = 256
    with torch.cuda.device(data.device):
        _lookup_kernel[(data.numel() // (10 * block),)](data, out, False, block)
    return out.view(torch.int32).view(256, 128, 4, 480)
