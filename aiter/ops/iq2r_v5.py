# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IQ2R v5 (Split 4-D 6-bit codebook + 7-bit sign parity, ~2.53 b/w) native format.

Each 16 x 128 atom (64 MFMA lanes, 32 weights/lane = 8 four-weight vectors)
packs into 10 bytes per lane (2.50 b/w data + 0.031 b/w E8M0 d = 2.531 b/w):

* ``idx_lo`` (uint32): 6-bit indices i0..i4 in bits 0..29, i5[1:0] in bits 30..31.
* ``signs_lev`` (uint32): four 7-bit parity-compressed signs s0..s3 in bits
  0..27 (bit 7 of each 8-weight sign byte is ``popcount(bits 0..6) & 1``), and
  the 4-bit per-32-block level nibble in bits 28..31 (same partner permutation
  ``(0, 2, 1, 3)`` as IQ2R-v2/v3).
* ``idx_hi`` (uint16): i5[5:2] in bits 0..3, i6 in bits 4..9, i7 in bits 10..15.

Gate/up packs 4 atoms (64 rows) per quad K-tile (2,560 bytes):
  [0..1024)   64 x 16B: (a0.idx_lo, a0.signs_lev, a1.idx_lo, a1.signs_lev)
  [1024..2048) 64 x 16B: (a2.idx_lo, a2.signs_lev, a3.idx_lo, a3.signs_lev)
  [2048..2560) 64 x 8B:  (a0.idx_hi, a1.idx_hi, a2.idx_hi, a3.idx_hi)

Down packs 3 atoms (48 rows) per triplet K-tile (1,920 bytes):
  [0..1024)   64 x 16B: (a0.idx_lo, a0.signs_lev, a1.idx_lo, a1.signs_lev)
  [1024..1792) 64 x 12B: (a2.idx_lo, a2.signs_lev, a0.idx_hi | (a1.idx_hi << 16))
  [1792..1920) 64 x 2B:  (a2.idx_hi)

Auxiliary per expert:
  [0..1024)   4 x 64 x 4 E4M3 codebook copies: E4M3(book * 2^(c/4)), c=0..3
  [1024..+d)  E8M0 d table: [N/(16*atoms), K/256, 16, 4] uint8 (pad 127)
  [-8..)      two FP32 output gains (even rows, odd rows)
"""

from __future__ import annotations

import torch
from torch import Tensor

from .iq2r_v2 import IQ2R_V2_LEVELS_C4

IQ2R_V5_LAYOUT = "glm53-packed-v5"
IQ2R_V5_CODEBOOK_ENTRIES = 64
IQ2R_V5_VECTOR_SIZE = 4
IQ2R_V5_CLASSES = 4
IQ2R_V5_CODEBOOK_BYTES = (
    IQ2R_V5_CLASSES * IQ2R_V5_CODEBOOK_ENTRIES * IQ2R_V5_VECTOR_SIZE
)  # 1024
IQ2R_V5_QUAD_TILE_BYTES = 2560  # 4 atoms * 64 lanes * 10 bytes
IQ2R_V5_TRIPLET_TILE_BYTES = 1920  # 3 atoms * 64 lanes * 10 bytes
_PARTNER = (0, 2, 1, 3)

# Precomputed popcount & 1 for 0..127 (parity bit 7).
_PARITY_LUT = torch.tensor(
    [((x.bit_count() & 1) << 7) | x for x in range(128)], dtype=torch.uint8
)


def iq2r_v5_gate_bytes(n: int, k: int = 6144) -> int:
    if n % 64 != 0 or k % 128 != 0:
        raise ValueError(f"v5 gate_up requires N%64==0, K%128==0; got N={n}, K={k}")
    return (n // 64) * (k // 128) * IQ2R_V5_QUAD_TILE_BYTES


def iq2r_v5_down_bytes(n: int, k: int) -> int:
    if n % 48 != 0 or k % 128 != 0:
        raise ValueError(f"v5 down requires N%48==0, K%128==0; got N={n}, K={k}")
    return (n // 48) * (k // 128) * IQ2R_V5_TRIPLET_TILE_BYTES


def iq2r_v5_aux_bytes(n: int, k: int, *, gate: bool) -> int:
    atoms = 4 if gate else 3
    if n % (16 * atoms) != 0 or k % 256 != 0:
        raise ValueError(f"v5 aux requires N%{16*atoms}==0, K%256==0; got N={n}, K={k}")
    return IQ2R_V5_CODEBOOK_BYTES + (n // (16 * atoms)) * (k // 256) * 64 + 8


def iq2r_v5_codebook_copies(book_u8: Tensor) -> Tensor:
    """``book_u8 [..., 64, 4] uint8`` (E4M3) -> ``[..., 4, 64, 4] uint8`` (E4M3)."""
    dev = book_u8.device
    book_f = book_u8.view(torch.float8_e4m3fn).float()
    mult = torch.tensor(IQ2R_V2_LEVELS_C4.multipliers, device=dev, dtype=torch.float32)
    copies = book_f.unsqueeze(-3) * mult.view(*([1] * (book_f.ndim - 2)), 4, 1, 1)
    return copies.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def _pack_d(d: Tensor, atoms: int) -> Tensor:
    """``d [E, N, K/256]`` -> ``[E, N/(16*atoms), K/256, 16, 4]`` uint8."""
    e, n, cols = d.shape
    blocks = n // (16 * atoms)
    grouped = d.reshape(e, blocks, atoms, 16, cols).permute(0, 1, 4, 3, 2)
    out = torch.full((e, blocks, cols, 16, 4), 127, dtype=torch.uint8, device=d.device)
    out[..., :atoms] = grouped
    return out


def _unpack_d(d_packed: Tensor, atoms: int) -> Tensor:
    """``[E, blocks, cols, 16, 4]`` -> ``[E, blocks*atoms*16, cols]``."""
    e, blocks, cols, _, _ = d_packed.shape
    return (
        d_packed[..., :atoms]
        .permute(0, 1, 4, 3, 2)
        .reshape(e, blocks * atoms * 16, cols)
        .contiguous()
    )


def _lane_reorder_8vec_to_lane(x: Tensor) -> Tensor:
    """Reorder ``[E, blocks, atoms, 16(rr), kt, 16(vec8), ...]`` -> ``[E, blocks, kt, atoms, 64(lane), 4(word), ...]``.

    Matches the gfx950 16x16x128 MFMA lane mapping:
      block = vec8 // 4, pos = vec8 % 4
      group = 2*(block%2) + pos//2, word = 2*(block//2) + pos%2, lane = group*16 + rr
    """
    # x: [E, B, A, 16(rr), KT, 4(blk), 4(pos), ...]
    tail = x.shape[6:]
    # split blk into (b_hi=blk//2, b_lo=blk%2) and pos into (p_hi=pos//2, p_lo=pos%2)
    y = x.unflatten(
        5, (2, 2, 2, 2)
    )  # [E, B, A, 16(rr), KT, b_hi, b_lo, p_hi, p_lo, *tail]
    # group = 2*b_lo + p_hi -> dims (b_lo, p_hi); word = 2*b_hi + p_lo -> dims (b_hi, p_lo)
    # target: [E, B, KT, A, b_lo, p_hi, 16(rr), b_hi, p_lo, *tail]
    perm = [0, 1, 4, 2, 6, 7, 3, 5, 8] + list(range(9, 9 + len(tail)))
    y = y.permute(*perm).contiguous()
    e, b, kt, a = y.shape[:4]
    return y.reshape(e, b, kt, a, 64, 4, *tail)


def _lane_reorder_lane_to_8vec(y: Tensor) -> Tensor:
    """Inverse of ``_lane_reorder_8vec_to_lane``."""
    e, b, kt, a = y.shape[:4]
    tail = y.shape[6:]
    # y: [E, B, KT, A, 2(b_lo), 2(p_hi), 16(rr), 2(b_hi), 2(p_lo), *tail]
    z = y.reshape(e, b, kt, a, 2, 2, 16, 2, 2, *tail)
    # target: [E, B, A, 16(rr), KT, b_hi, b_lo, p_hi, p_lo, *tail]
    perm = [0, 1, 3, 6, 2, 7, 4, 5, 8] + list(range(9, 9 + len(tail)))
    z = z.permute(*perm).contiguous()
    return z.reshape(e, b, a, 16, kt, 16, *tail)


@torch.no_grad()
def iq2r_v5_pack_matrix(
    book_u8: Tensor,
    idx_u8: Tensor,
    sgn_u8: Tensor,
    lev_u8: Tensor,
    d_u8: Tensor,
    gains_f32: Tensor,
    *,
    gate: bool,
    check_parity: bool = True,
) -> tuple[Tensor, Tensor]:
    """Pack one v5 matrix (gate_up or down) for all experts ``E``.

    Inputs:
      book_u8:   [E, 64, 4] uint8 (E4M3)
      idx_u8:    [E, N, K/4] uint8 (0..63)
      sgn_u8:    [E, N, K/8] uint8 (even parity per byte)
      lev_u8:    [E, N, K/32] uint8 (0..15)
      d_u8:      [E, N, K/256] uint8 (E8M0)
      gains_f32: [E, 2] float32 (even row, odd row)
    Returns:
      (packed_data [E, data_bytes] uint8, packed_aux [E, aux_bytes] uint8)
    """
    dev = idx_u8.device
    e, n, k4 = idx_u8.shape
    k = k4 * 4
    atoms = 4 if gate else 3
    blocks = n // (16 * atoms)
    kt = k // 128

    if check_parity:
        lut = _PARITY_LUT.to(dev)
        expected_sgn = lut[(sgn_u8 & 0x7F).long()]
        if not torch.equal(sgn_u8, expected_sgn):
            bad = int((sgn_u8 != expected_sgn).sum().item())
            raise ValueError(f"v5 sign parity violated on {bad} bytes")

    # 1. Indices: [E, N, K/4] -> [E, B, A, 16, KT, 16(vec8), 2(half)] -> [E, B, KT, A, 64, 8]
    idx_8 = idx_u8.reshape(e, blocks, atoms, 16, kt, 16, 2)
    idx_lane = (
        _lane_reorder_8vec_to_lane(idx_8)
        .reshape(e, blocks, kt, atoms, 64, 8)
        .to(torch.int64)
    )
    # idx_lo: i0..i4 (bits 0..29) | i5[1:0] (bits 30..31)
    idx_lo = (
        idx_lane[..., 0]
        | (idx_lane[..., 1] << 6)
        | (idx_lane[..., 2] << 12)
        | (idx_lane[..., 3] << 18)
        | (idx_lane[..., 4] << 24)
        | ((idx_lane[..., 5] & 3) << 30)
    ).to(torch.uint32)
    # idx_hi: i5[5:2] (bits 0..3) | i6 (bits 4..9) | i7 (bits 10..15)
    idx_hi = (
        (idx_lane[..., 5] >> 2) | (idx_lane[..., 6] << 4) | (idx_lane[..., 7] << 10)
    ).to(torch.uint16)

    # 2. Signs: [E, N, K/8] -> [E, B, A, 16, KT, 16] -> [E, B, KT, A, 64, 4]
    # Transposed bit-planes (matching v3's glm53_sign_pair):
    #   byte k (k=0..2): bit 2j = s_j[k], bit 2j+1 = s_j[k+4]
    #   byte 3:          bit 2j = s_j[3], bit 2j+1 = lev[j]  (s_j[7] implied by parity!)
    sgn_8 = (sgn_u8 & 0x7F).reshape(e, blocks, atoms, 16, kt, 16)
    sgn_lane = _lane_reorder_8vec_to_lane(sgn_8).to(torch.int64)  # [E, B, KT, A, 64, 4]

    # 3. Levels: partner-permuted nibble per (b, rr), stored in lane = b*16 + rr
    lev_t = lev_u8.to(torch.int64).reshape(e, blocks, atoms, 16, kt, 4)
    partner = lev_t[..., list(_PARTNER)]
    nib = (lev_t // 4) * 4 + (partner % 4)  # [E, B, A, 16(rr), KT, 4(b)]
    nib_lane = (
        nib.permute(0, 1, 4, 2, 5, 3).contiguous().reshape(e, blocks, kt, atoms, 64)
    )

    sl = torch.zeros_like(nib_lane)
    for j in range(4):
        sj = sgn_lane[..., j]
        for k_bit in range(3):
            sl |= ((sj >> k_bit) & 1) << (8 * k_bit + 2 * j)
            sl |= ((sj >> (k_bit + 4)) & 1) << (8 * k_bit + 2 * j + 1)
        sl |= ((sj >> 3) & 1) << (24 + 2 * j)
        sl |= ((nib_lane >> j) & 1) << (24 + 2 * j + 1)
    signs_lev = sl.to(torch.uint32)

    # 4. Assemble tile bytes
    if gate:
        # [E, B, KT, 64, 4] uint32 for first (a0, a1) and second (a2, a3), [E, B, KT, 64, 4] uint16 for hi
        first = (
            torch.stack(
                (
                    idx_lo[:, :, :, 0],
                    signs_lev[:, :, :, 0],
                    idx_lo[:, :, :, 1],
                    signs_lev[:, :, :, 1],
                ),
                dim=-1,
            )
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 1024)
        )
        second = (
            torch.stack(
                (
                    idx_lo[:, :, :, 2],
                    signs_lev[:, :, :, 2],
                    idx_lo[:, :, :, 3],
                    signs_lev[:, :, :, 3],
                ),
                dim=-1,
            )
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 1024)
        )
        hi = (
            idx_hi.permute(0, 1, 2, 4, 3)
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 512)
        )
        packed_data = torch.cat((first, second, hi), dim=-1).reshape(e, -1).contiguous()
    else:
        first = (
            torch.stack(
                (
                    idx_lo[:, :, :, 0],
                    signs_lev[:, :, :, 0],
                    idx_lo[:, :, :, 1],
                    signs_lev[:, :, :, 1],
                ),
                dim=-1,
            )
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 1024)
        )
        hi01 = (
            idx_hi[:, :, :, 0].to(torch.int64)
            | (idx_hi[:, :, :, 1].to(torch.int64) << 16)
        ).to(torch.uint32)
        second = (
            torch.stack(
                (idx_lo[:, :, :, 2], signs_lev[:, :, :, 2], hi01),
                dim=-1,
            )
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 768)
        )
        hi2 = (
            idx_hi[:, :, :, 2]
            .contiguous()
            .view(torch.uint8)
            .reshape(e, blocks, kt, 128)
        )
        packed_data = (
            torch.cat((first, second, hi2), dim=-1).reshape(e, -1).contiguous()
        )

    # 5. Auxiliary: copies (1024B) + packed d + gains (8B)
    copies = iq2r_v5_codebook_copies(book_u8).reshape(e, IQ2R_V5_CODEBOOK_BYTES)
    d_packed = _pack_d(d_u8, atoms).reshape(e, -1)
    gains_u8 = gains_f32.to(torch.float32).contiguous().view(torch.uint8).reshape(e, 8)
    packed_aux = torch.cat((copies, d_packed, gains_u8), dim=1).contiguous()

    return packed_data, packed_aux


@torch.no_grad()
def iq2r_v5_unpack_matrix(
    packed_data: Tensor,
    packed_aux: Tensor,
    n: int,
    k: int,
    *,
    gate: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Invert ``iq2r_v5_pack_matrix``, reconstructing sign bit 7 by parity."""
    dev = packed_data.device
    e = packed_data.shape[0]
    atoms = 4 if gate else 3
    blocks = n // (16 * atoms)
    kt = k // 128
    tile_bytes = IQ2R_V5_QUAD_TILE_BYTES if gate else IQ2R_V5_TRIPLET_TILE_BYTES

    tiles = packed_data.reshape(e, blocks, kt, tile_bytes)
    first = (
        tiles[..., :1024].reshape(e, blocks, kt, 64, 16).contiguous().view(torch.uint32)
    )
    if gate:
        second = (
            tiles[..., 1024:2048]
            .reshape(e, blocks, kt, 64, 16)
            .contiguous()
            .view(torch.uint32)
        )
        hi_u16 = (
            tiles[..., 2048:2560]
            .reshape(e, blocks, kt, 64, 8)
            .contiguous()
            .view(torch.uint16)
        )
        idx_lo = torch.stack(
            (first[..., 0], first[..., 2], second[..., 0], second[..., 2]), dim=3
        )
        signs_lev = torch.stack(
            (first[..., 1], first[..., 3], second[..., 1], second[..., 3]), dim=3
        )
        idx_hi = hi_u16.permute(0, 1, 2, 4, 3).contiguous()
    else:
        second = (
            tiles[..., 1024:1792]
            .reshape(e, blocks, kt, 64, 12)
            .contiguous()
            .view(torch.uint32)
        )
        hi2_u16 = (
            tiles[..., 1792:1920]
            .reshape(e, blocks, kt, 64, 2)
            .contiguous()
            .view(torch.uint16)[..., 0]
        )
        idx_lo = torch.stack((first[..., 0], first[..., 2], second[..., 0]), dim=3)
        signs_lev = torch.stack((first[..., 1], first[..., 3], second[..., 1]), dim=3)
        sec2 = second[..., 2].to(torch.int64)
        hi0 = (sec2 & 0xFFFF).to(torch.uint16)
        hi1 = ((sec2 >> 16) & 0xFFFF).to(torch.uint16)
        idx_hi = torch.stack((hi0, hi1, hi2_u16), dim=3)

    lo64 = idx_lo.to(torch.int64)
    hi64 = idx_hi.to(torch.int64)
    idx_lane = torch.stack(
        (
            lo64 & 63,
            (lo64 >> 6) & 63,
            (lo64 >> 12) & 63,
            (lo64 >> 18) & 63,
            (lo64 >> 24) & 63,
            ((lo64 >> 30) & 3) | ((hi64 & 15) << 2),
            (hi64 >> 4) & 63,
            (hi64 >> 10) & 63,
        ),
        dim=-1,
    ).to(
        torch.uint8
    )  # [E, B, KT, A, 64, 8]
    idx_8 = _lane_reorder_lane_to_8vec(idx_lane.unflatten(-1, (4, 2)))
    idx_u8 = idx_8.reshape(e, n, k // 4).contiguous()

    sl64 = signs_lev.to(torch.int64)
    lut = _PARITY_LUT.to(dev)
    sgn_parts = []
    for j in range(4):
        sj = torch.zeros_like(sl64)
        for k_bit in range(3):
            sj |= ((sl64 >> (8 * k_bit + 2 * j)) & 1) << k_bit
            sj |= ((sl64 >> (8 * k_bit + 2 * j + 1)) & 1) << (k_bit + 4)
        sj |= ((sl64 >> (24 + 2 * j)) & 1) << 3
        sgn_parts.append(lut[sj])
    sgn_lane = torch.stack(sgn_parts, dim=-1)
    sgn_u8 = _lane_reorder_lane_to_8vec(sgn_lane).reshape(e, n, k // 8).contiguous()

    nib_flat = (
        ((sl64 >> 25) & 1)
        | (((sl64 >> 27) & 1) << 1)
        | (((sl64 >> 29) & 1) << 2)
        | (((sl64 >> 31) & 1) << 3)
    )
    nib_lane = nib_flat.reshape(e, blocks, kt, atoms, 4, 16)
    nib = nib_lane.permute(0, 1, 3, 5, 2, 4).contiguous()  # [E, B, A, 16, KT, 4]
    exp_part = nib // 4
    cls_part = (nib % 4)[..., list(_PARTNER)]  # _PARTNER is self-inverse!
    lev_u8 = (
        (exp_part * 4 + cls_part).to(torch.uint8).reshape(e, n, k // 32).contiguous()
    )

    copies_u8 = packed_aux[:, :IQ2R_V5_CODEBOOK_BYTES].reshape(e, 4, 64, 4).contiguous()
    d_packed = packed_aux[:, IQ2R_V5_CODEBOOK_BYTES:-8].reshape(
        e, blocks, k // 256, 16, 4
    )
    d_u8 = _unpack_d(d_packed, atoms)
    gains_f32 = packed_aux[:, -8:].contiguous().view(torch.float32).reshape(e, 2)
    return copies_u8, idx_u8, sgn_u8, lev_u8, d_u8, gains_f32


@torch.no_grad()
def iq2r_v5_materialize(
    packed_data: Tensor,
    packed_aux: Tensor,
    n: int,
    k: int,
    *,
    gate: bool,
) -> Tensor:
    """Bit-exact float32 reference decode of packed v5 weights -> ``[E, N, K]``."""
    copies_u8, idx_u8, sgn_u8, lev_u8, d_u8, gains_f32 = iq2r_v5_unpack_matrix(
        packed_data, packed_aux, n, k, gate=gate
    )
    e = packed_data.shape[0]
    dev = packed_data.device
    copies_f = copies_u8.view(torch.float8_e4m3fn).float()  # [E, 4, 64, 4]
    lev = lev_u8.long()
    cls = (lev % 4).repeat_interleave(8, dim=2)  # [E, N, K/4]
    exp_g = (d_u8.float() - 127.0).repeat_interleave(8, dim=2) + (lev // 4).float()
    scale = torch.exp2(exp_g).repeat_interleave(32, dim=2)  # [E, N, K]

    e_idx = torch.arange(e, device=dev)[:, None, None]
    mag = copies_f[e_idx, cls, idx_u8.long()].reshape(e, n, k)

    bits = torch.arange(8, device=dev, dtype=torch.uint8)
    neg = ((sgn_u8.unsqueeze(-1) >> bits) & 1).bool().reshape(e, n, k)
    w = torch.where(neg, -mag, mag) * scale

    if gate:
        g = torch.where(
            (torch.arange(n, device=dev) & 1).bool()[None, :],
            gains_f32[:, 1:2],
            gains_f32[:, 0:1],
        )
    else:
        g = gains_f32[:, 0:1]
    return (w * g.unsqueeze(-1)).contiguous()


def iq2r_v5_slice_gate(
    data: Tensor,
    aux: Tensor,
    rank: int,
    tp_size: int,
    full_n: int = 4096,
    k: int = 6144,
) -> tuple[Tensor, Tensor]:
    """TP-slice packed v5 gate_up along N (commutes with packing)."""
    e = data.shape[0]
    quads = full_n // 64
    q_per_rank = quads // tp_size
    q0, q1 = rank * q_per_rank, (rank + 1) * q_per_rank
    kt = k // 128
    d_shard = (
        data.reshape(e, quads, kt * IQ2R_V5_QUAD_TILE_BYTES)[:, q0:q1]
        .reshape(e, -1)
        .contiguous()
    )
    copies = aux[:, :IQ2R_V5_CODEBOOK_BYTES]
    d_tab = (
        aux[:, IQ2R_V5_CODEBOOK_BYTES:-8]
        .reshape(e, quads, (k // 256) * 64)[:, q0:q1]
        .reshape(e, -1)
    )
    gains = aux[:, -8:]
    return d_shard, torch.cat((copies, d_tab, gains), dim=1).contiguous()


def iq2r_v5_slice_down(
    data: Tensor,
    aux: Tensor,
    rank: int,
    tp_size: int,
    n: int = 6144,
    full_k: int = 2048,
) -> tuple[Tensor, Tensor]:
    """TP-slice packed v5 down along K (commutes with packing)."""
    e = data.shape[0]
    triplets = n // 48
    kt = full_k // 128
    kt_per_rank = kt // tp_size
    k0, k1 = rank * kt_per_rank, (rank + 1) * kt_per_rank
    d_shard = (
        data.reshape(e, triplets, kt, IQ2R_V5_TRIPLET_TILE_BYTES)[:, :, k0:k1]
        .reshape(e, -1)
        .contiguous()
    )
    cols = full_k // 256
    c_per_rank = cols // tp_size
    c0, c1 = rank * c_per_rank, (rank + 1) * c_per_rank
    copies = aux[:, :IQ2R_V5_CODEBOOK_BYTES]
    d_tab = (
        aux[:, IQ2R_V5_CODEBOOK_BYTES:-8]
        .reshape(e, triplets, cols, 64)[:, :, c0:c1]
        .reshape(e, -1)
    )
    gains = aux[:, -8:]
    return d_shard, torch.cat((copies, d_tab, gains), dim=1).contiguous()
