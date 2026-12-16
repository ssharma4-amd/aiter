# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IQ2R-v5 encoder: Split 4-D 6-bit codebook with 7-bit parity signs.

Each 4-weight vector stores one 6-bit index into a per-matrix 64 x 4 E4M3
codebook; the scales are IQ2R-v2's c4e4q (E8M0 ``d`` per 256 weights, 4-bit
level per 32). Every 8 consecutive weights along K (one sign byte) hold an
even number of negative signs, so bit 7 of each sign byte is the parity of
bits 0-6 and only 7 sign bits are stored: 1.5 + 0.875 + 0.125 + 0.031 = 2.53
bits per weight. ``aiter.ops.iq2r_v5`` packs the result for the kernels.

The recipe, per matrix (``encode_split4d``):

1. Seed the codebook by k-means on the 4-vectors at the base encoding's
   scales (``d`` and the group levels of an IQ2R-v2 1,024-entry encoding).
2. LDLQ sweep with the exact 4 x 4 block inverses of the damped inverse
   Hessian. Each 32-weight group picks the best of its 16 levels by LDLQ
   cost. Within a group, each pair of 4-vectors (one sign byte) takes the
   cheaper of two paths: half 0 natural and half 1 forced to its parity, or
   both halves forced to the other parity. "Forced" keeps the natural signs if
   their parity already fits, otherwise flips one of the ``flip_k`` smallest
   coordinates and re-picks the codeword.
3. Up to ``rounds`` codebook re-fits on the moved LDLQ targets, each kept only
   if the total LDLQ cost drops.

The gain (``iq2r_v2_gains``, target 0.98) is fitted by the caller.
``ldlq_level_sweep_4d`` is the same sweep without the sign constraint (the
2.66 b/w variant); the shipped v5 checkpoint uses the parity sweep.
"""

from __future__ import annotations

import torch
from torch import Tensor

from aiter.ops.iq2r_v2 import IQ2R_V2_LEVELS_C4

LEVELS = IQ2R_V2_LEVELS_C4
CODEBOOK_ENTRIES = 64
CODEBOOK_MIN = 2.0**-6
CODEBOOK_MAX = 16.0
# Smallest-|target| coordinates tried when a sign byte must change parity.
FLIP_K = 2
# Codebook re-fit rounds after the first sweep.
ROUNDS = 3
LDLQ_DAMP = 1.0


def e4m3(x: Tensor) -> Tensor:
    return x.to(torch.float8_e4m3fn).float()


@torch.no_grad()
def ldlq_factor_4(hessian: Tensor, damp: float = LDLQ_DAMP) -> tuple[Tensor, Tensor]:
    """Upper Cholesky factor U of (H + damp * mean(diag) * I)^-1 and the
    inverses of its 4 x 4 diagonal blocks ([K/4, 4, 4])."""
    k = hessian.shape[0]
    h = hessian.double()
    h = h + damp * h.diagonal().mean() * torch.eye(k, dtype=h.dtype, device=h.device)
    u = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True
    )
    blocks = u.unfold(0, 4, 4).unfold(1, 4, 4).diagonal(dim1=0, dim2=1)  # [4, 4, K/4]
    inverses = torch.linalg.inv(blocks.permute(2, 0, 1))  # [K/4, 4, 4]
    return u.float().contiguous(), inverses.float().contiguous()


@torch.no_grad()
def seed_codebook_4d(
    weight: Tensor,
    d_u8: Tensor,
    levels_u8: Tensor,
    entries: int = CODEBOOK_ENTRIES,
    rounds: int = 5,
    seed: int = 0,
) -> Tensor:
    """Initial [entries, 4] positive E4M3 codebook: k-means on the 4-vectors
    normalised by the base encoding's scales."""
    dev = weight.device
    mult = torch.tensor(LEVELS.multipliers, device=dev)
    lev = levels_u8.long()
    exp_g = (d_u8.float() - 127.0).repeat_interleave(8, dim=1) + (lev // 4).float()
    t4 = (torch.exp2(exp_g) * mult[lev % 4]).repeat_interleave(8, dim=1).reshape(-1)
    mag = weight.abs().reshape(-1, 4)
    m = mag.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx_s = torch.randperm(m, generator=gen)[: min(m, 131072)].to(dev)
    v_s, t_s = mag[idx_s], t4[idx_s]
    norm_s = (v_s / t_s[:, None].clamp_min(1e-12)).clamp(CODEBOOK_MIN, 12.0)
    book = e4m3(norm_s[:entries].clone())

    for _ in range(rounds):
        b2 = book.square().sum(-1)
        assign = (t_s[:, None] * b2[None, :] - 2.0 * (v_s @ book.T)).argmin(-1)
        num = torch.zeros(book.shape, dtype=torch.float64, device=dev).index_add_(
            0, assign, (t_s[:, None] * v_s).double()
        )
        den = torch.zeros(entries, dtype=torch.float64, device=dev).index_add_(
            0, assign, t_s.double().square()
        )
        occ = den > 0
        book = torch.where(
            occ[:, None], (num / den.clamp_min(1e-30)[:, None]).float(), book
        )
        book = e4m3(book.clamp(CODEBOOK_MIN, CODEBOOK_MAX))
    return book.contiguous()


def _sweep_tables(book: Tensor, d_u8: Tensor):
    dev = book.device
    classes = 4
    mult = torch.tensor(LEVELS.multipliers, device=dev)
    copies = torch.stack(
        [e4m3(book * mult[c]) for c in range(classes)], dim=0
    )  # [4, E, 4]
    norms = copies.square().sum(-1)  # [4, E]
    all_levels = torch.arange(16, device=dev)
    all_classes = all_levels % classes
    book_t = copies[all_classes].transpose(1, 2).contiguous()  # [16, 4, E]
    level_norms = norms[all_classes]  # [16, E]
    exponent = (d_u8.float() - 127.0).repeat_interleave(8, dim=1)  # [N, K/32]
    return classes, mult, copies, all_levels, all_classes, book_t, level_norms, exponent


@torch.no_grad()
def ldlq_level_sweep_4d(
    weight: Tensor, d_u8: Tensor, book: Tensor, u: Tensor, block_inverses: Tensor
):
    """LDLQ sweep with a 16-level choice per 32-weight group, no sign constraint.

    Returns (indices [N, K/4] u8, negative [N, K] bool, group levels [N, K/32]
    u8, reconstruction [N, K], total cost, picked magnitudes [N, K], scales
    [N, K/4]); the last two feed the codebook re-fit.
    """
    n, k = weight.shape
    dev = weight.device
    classes, mult, copies, all_levels, all_classes, book_t, level_norms, exponent = (
        _sweep_tables(book, d_u8)
    )
    rows = torch.arange(n, device=dev)

    target = weight.float().clone()
    recon = torch.empty_like(target)
    negative = torch.empty(n, k, dtype=torch.bool, device=dev)
    indices = torch.empty(n, k // 4, dtype=torch.uint8, device=dev)
    group_levels = torch.empty(n, k // 32, dtype=torch.uint8, device=dev)
    picked = torch.empty_like(target)
    scales = torch.empty(n, k // 4, device=dev)
    cost = torch.zeros(n, dtype=torch.float64, device=dev)

    for b0 in range(0, k, 256):
        block = target[:, b0 : b0 + 256].clone()
        errors = torch.empty_like(block)
        for g in range(8):
            c0 = b0 + g * 32
            gi = c0 // 32
            r0 = g * 32
            scale = torch.exp2(
                exponent[:, gi][None] + (all_levels // classes).float()[:, None]
            )  # [16, N]
            t32 = block[:, r0 : r0 + 32][None].expand(16, -1, -1).clone()
            q32 = torch.empty_like(t32)
            e32 = torch.empty_like(t32)
            idx8 = torch.empty(16, n, 8, dtype=torch.long, device=dev)
            group_cost = torch.zeros(16, n, device=dev)
            for v in range(8):
                col = c0 + 4 * v
                j = col // 4
                t = t32[:, :, 4 * v : 4 * v + 4]
                mag = t.abs() / scale[..., None]
                score = level_norms[:, None, :] - 2.0 * torch.bmm(mag, book_t)
                idx = score.argmin(-1)  # [16, N]
                q = copies[all_classes[:, None], idx] * scale[..., None]
                q = torch.where(t < 0, -q, q)
                e = (t - q) @ block_inverses[j]
                group_cost += e.square().sum(-1)
                q32[:, :, 4 * v : 4 * v + 4] = q
                e32[:, :, 4 * v : 4 * v + 4] = e
                idx8[:, :, v] = idx
                if v < 7:
                    t32[:, :, 4 * v + 4 :] -= e @ u[col : col + 4, col + 4 : c0 + 32]
            best = group_cost.argmin(0)
            q = q32[best, rows]
            e = e32[best, rows]
            t = t32[best, rows]
            sl = slice(c0, c0 + 32)
            recon[:, sl] = q
            negative[:, sl] = t < 0
            picked[:, sl] = t.abs()
            indices[:, gi * 8 : gi * 8 + 8] = idx8[best, rows].to(torch.uint8)
            group_levels[:, gi] = best.to(torch.uint8)
            lscale = torch.exp2(exponent[:, gi] + (best // classes).float())
            scales[:, gi * 8 : gi * 8 + 8] = (lscale * mult[best % classes])[:, None]
            cost += group_cost[best, rows].double()
            errors[:, r0 : r0 + 32] = e
            if r0 + 32 < 256:
                block[:, r0 + 32 :] -= e @ u[sl, c0 + 32 : b0 + 256]
        if b0 + 256 < k:
            target[:, b0 + 256 :] -= errors @ u[b0 : b0 + 256, b0 + 256 :]
    return indices, negative, group_levels, recon, float(cost.sum()), picked, scales


@torch.no_grad()
def _quant4(t, scale, copies, book_t, level_norms, all_classes, flip=None):
    """Quantize 4-vectors t [16, N, 4] at per-level scales [16, N]; ``flip``
    [16, N] forces one coordinate's sign to the opposite of its target's."""
    neg = t < 0
    if flip is not None:
        onehot = torch.nn.functional.one_hot(flip, 4).bool()
        neg = neg ^ onehot
    s = 1.0 - 2.0 * neg.float()
    mag = t * s / scale[..., None]  # a flipped coordinate's target is <= 0
    score = level_norms[:, None, :] - 2.0 * torch.bmm(mag, book_t)
    idx = score.argmin(-1)
    q = copies[all_classes[:, None], idx] * scale[..., None] * s
    return q, neg, idx


@torch.no_grad()
def _forced(t, scale, want, inv, copies, book_t, level_norms, all_classes, flip_k):
    """Best quantization of t [16, N, 4] whose negative-sign count has parity
    ``want`` [16, N]."""
    q, neg, idx = _quant4(t, scale, copies, book_t, level_norms, all_classes)
    e = (t - q) @ inv
    cost = e.square().sum(-1)
    bad = (neg.sum(-1) % 2) != want
    if bad.any():
        order = t.abs().argsort(-1)
        best = None
        for r in range(flip_k):
            fq, fneg, fidx = _quant4(
                t, scale, copies, book_t, level_norms, all_classes, flip=order[..., r]
            )
            fe = (t - fq) @ inv
            fc = fe.square().sum(-1)
            if best is None:
                best = [fq, fneg, fidx, fe, fc]
            else:
                take = fc < best[4]
                best = [
                    torch.where(take[..., None], fq, best[0]),
                    torch.where(take[..., None], fneg, best[1]),
                    torch.where(take, fidx, best[2]),
                    torch.where(take[..., None], fe, best[3]),
                    torch.where(take, fc, best[4]),
                ]
        b = bad[..., None]
        q, neg = torch.where(b, best[0], q), torch.where(b, best[1], neg)
        idx, e, cost = (
            torch.where(bad, best[2], idx),
            torch.where(b, best[3], e),
            torch.where(bad, best[4], cost),
        )
    return q, neg, idx, e, cost


@torch.no_grad()
def ldlq_level_sweep_4d_parity(
    weight: Tensor,
    d_u8: Tensor,
    book: Tensor,
    u: Tensor,
    block_inverses: Tensor,
    flip_k: int = FLIP_K,
):
    """``ldlq_level_sweep_4d`` with an even number of negatives per 8 weights.

    ``picked`` holds the sign-adjusted magnitudes (a flipped coordinate
    contributes -|t|) for the codebook re-fit.
    """
    n, k = weight.shape
    dev = weight.device
    classes, mult, copies, all_levels, all_classes, book_t, level_norms, exponent = (
        _sweep_tables(book, d_u8)
    )
    rows = torch.arange(n, device=dev)
    qa = (copies, book_t, level_norms, all_classes)

    target = weight.float().clone()
    recon = torch.empty_like(target)
    negative = torch.empty(n, k, dtype=torch.bool, device=dev)
    indices = torch.empty(n, k // 4, dtype=torch.uint8, device=dev)
    group_levels = torch.empty(n, k // 32, dtype=torch.uint8, device=dev)
    picked = torch.empty_like(target)
    scales = torch.empty(n, k // 4, device=dev)
    cost = torch.zeros(n, dtype=torch.float64, device=dev)

    for b0 in range(0, k, 256):
        block = target[:, b0 : b0 + 256].clone()
        errors = torch.empty_like(block)
        for g in range(8):
            c0 = b0 + g * 32
            gi = c0 // 32
            r0 = g * 32
            scale = torch.exp2(
                exponent[:, gi][None] + (all_levels // classes).float()[:, None]
            )
            t32 = block[:, r0 : r0 + 32][None].expand(16, -1, -1).clone()
            q32 = torch.empty_like(t32)
            e32 = torch.empty_like(t32)
            n32 = torch.empty(t32.shape, dtype=torch.bool, device=dev)
            idx8 = torch.empty(16, n, 8, dtype=torch.long, device=dev)
            group_cost = torch.zeros(16, n, device=dev)
            for m in range(4):
                col0 = c0 + 8 * m
                col1 = col0 + 4
                j0, j1 = col0 // 4, col1 // 4
                inv0, inv1 = block_inverses[j0], block_inverses[j1]
                u01 = u[col0 : col0 + 4, col1 : col1 + 4]
                t0 = t32[:, :, 8 * m : 8 * m + 4]
                t1_base = t32[:, :, 8 * m + 4 : 8 * m + 8]
                # path A: half 0 natural, half 1 forced to its parity
                qA0, nA0, iA0 = _quant4(t0, scale, *qa)
                eA0 = (t0 - qA0) @ inv0
                p = nA0.sum(-1) % 2
                tA1 = t1_base - eA0 @ u01
                qA1, nA1, iA1, eA1, cA1 = _forced(tA1, scale, p, inv1, *qa, flip_k)
                cA = eA0.square().sum(-1) + cA1
                # path B: both halves forced to the other parity
                qB0, nB0, iB0, eB0, cB0 = _forced(t0, scale, 1 - p, inv0, *qa, flip_k)
                tB1 = t1_base - eB0 @ u01
                qB1, nB1, iB1, eB1, cB1 = _forced(tB1, scale, 1 - p, inv1, *qa, flip_k)
                cB = cB0 + cB1
                take = cB < cA
                tk = take[..., None]

                def sel(a, b, tk=tk):
                    return torch.where(tk, b, a)

                q32[:, :, 8 * m : 8 * m + 4] = sel(qA0, qB0)
                q32[:, :, 8 * m + 4 : 8 * m + 8] = sel(qA1, qB1)
                e0, e1 = sel(eA0, eB0), sel(eA1, eB1)
                e32[:, :, 8 * m : 8 * m + 4] = e0
                e32[:, :, 8 * m + 4 : 8 * m + 8] = e1
                n32[:, :, 8 * m : 8 * m + 4] = sel(nA0, nB0)
                n32[:, :, 8 * m + 4 : 8 * m + 8] = sel(nA1, nB1)
                t32[:, :, 8 * m + 4 : 8 * m + 8] = sel(tA1, tB1)
                idx8[:, :, 2 * m] = torch.where(take, iB0, iA0)
                idx8[:, :, 2 * m + 1] = torch.where(take, iB1, iA1)
                group_cost += torch.where(take, cB, cA)
                if m < 3:
                    ep = torch.cat([e0, e1], dim=-1)
                    t32[:, :, 8 * m + 8 :] -= (
                        ep @ u[col0 : col0 + 8, col0 + 8 : c0 + 32]
                    )
            best = group_cost.argmin(0)
            q = q32[best, rows]
            e = e32[best, rows]
            t = t32[best, rows]
            ng = n32[best, rows]
            sl = slice(c0, c0 + 32)
            recon[:, sl] = q
            negative[:, sl] = ng
            picked[:, sl] = t * (1.0 - 2.0 * ng.float())
            indices[:, gi * 8 : gi * 8 + 8] = idx8[best, rows].to(torch.uint8)
            group_levels[:, gi] = best.to(torch.uint8)
            lscale = torch.exp2(exponent[:, gi] + (best // classes).float())
            scales[:, gi * 8 : gi * 8 + 8] = (lscale * mult[best % classes])[:, None]
            cost += group_cost[best, rows].double()
            errors[:, r0 : r0 + 32] = e
            if r0 + 32 < 256:
                block[:, r0 + 32 :] -= e @ u[sl, c0 + 32 : b0 + 256]
        if b0 + 256 < k:
            target[:, b0 + 256 :] -= errors @ u[b0 : b0 + 256, b0 + 256 :]
    return indices, negative, group_levels, recon, float(cost.sum()), picked, scales


@torch.no_grad()
def encode_split4d(
    weight: Tensor,
    d_u8: Tensor,
    levels_u8: Tensor,
    u: Tensor,
    block_inverses: Tensor,
    *,
    entries: int = CODEBOOK_ENTRIES,
    rounds: int = ROUNDS,
    seed: int = 0,
    parity: bool = True,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Encode one [N, K] matrix; returns (codebook [entries, 4] float on the
    E4M3 grid, (indices, negative, group levels, reconstruction))."""
    sweep_fn = ldlq_level_sweep_4d_parity if parity else ldlq_level_sweep_4d
    dev = weight.device
    n = weight.shape[0]
    metric = (block_inverses @ block_inverses.transpose(1, 2)).diagonal(
        dim1=1, dim2=2
    )  # [K/4, 4]
    book = seed_codebook_4d(weight, d_u8, levels_u8, entries, rounds=5, seed=seed)
    sweep = sweep_fn(weight, d_u8, book, u, block_inverses)
    for _ in range(rounds):
        idx_t, _, _, _, cost, picked, scales = sweep
        vectors = picked.reshape(-1, 4)
        scale = scales.reshape(-1)
        index = idx_t.long().reshape(-1)
        w_m = metric.repeat(n, 1).double()
        num = torch.zeros(book.shape, dtype=torch.float64, device=dev).index_add_(
            0, index, w_m * (scale[:, None] * vectors).double()
        )
        den = torch.zeros(book.shape, dtype=torch.float64, device=dev).index_add_(
            0, index, w_m * scale[:, None].double().square()
        )
        occ = den > 0
        cand = torch.where(occ, (num / torch.where(occ, den, 1.0)).float(), book)
        cand = e4m3(cand.clamp(CODEBOOK_MIN, CODEBOOK_MAX)).contiguous()
        trial = sweep_fn(weight, d_u8, cand, u, block_inverses)
        if trial[4] >= cost:
            break
        book, sweep = cand, trial
    return book, sweep[:4]


def pack_signs(negative: Tensor) -> Tensor:
    """[N, K] bool -> [N, K/8] uint8, bit j = weight 8i + j is negative."""
    n, k = negative.shape
    b = negative.view(n, k // 8, 8).to(torch.uint8)
    shifts = torch.arange(8, device=b.device, dtype=torch.uint8)
    return (b << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def check_parity(signs_u8: Tensor) -> bool:
    """True iff every sign byte has an even popcount (bit 7 = parity of bits 0-6)."""
    s = signs_u8.to(torch.int32)
    pc = torch.zeros_like(s)
    for b in range(8):
        pc += (s >> b) & 1
    return bool((pc % 2 == 0).all())


def decode_bit7(signs7_u8: Tensor) -> Tensor:
    """Rebuild sign bytes from their 7 stored bits (bit 7 = parity of bits 0-6)."""
    s = signs7_u8.to(torch.int32) & 0x7F
    pc = torch.zeros_like(s)
    for b in range(7):
        pc += (s >> b) & 1
    return (s | ((pc & 1) << 7)).to(torch.uint8)


def materialize_split4d(
    book_u8: Tensor,
    indices_u8: Tensor,
    signs_u8: Tensor,
    levels_u8: Tensor,
    d_u8: Tensor,
    gains_f32: Tensor,
    interleaved: bool = False,
) -> Tensor:
    """Reference decoder of one [N, K] matrix from the compact Split 4-D
    tensors. ``interleaved``: gate_up rows (even gate, odd up) take gains 0/1;
    otherwise every row takes gain 0."""
    dev = book_u8.device
    n, k4 = indices_u8.shape
    k = k4 * 4
    book = book_u8.view(torch.float8_e4m3fn).float()
    mult = torch.tensor(LEVELS.multipliers, device=dev)
    copies = torch.stack([e4m3(book * mult[c]) for c in range(4)], dim=0)  # [4, E, 4]
    lev = levels_u8.long()  # [N, K/32]
    exp_g = (d_u8.float() - 127.0).repeat_interleave(8, dim=1) + (lev // 4).float()
    scale4 = torch.exp2(exp_g).repeat_interleave(8, dim=1)  # [N, K/4]
    cls4 = (lev % 4).repeat_interleave(8, dim=1)  # [N, K/4]
    mag = (copies[cls4, indices_u8.long()] * scale4[..., None]).reshape(n, k)
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    neg = ((signs_u8[..., None] >> shifts) & 1).bool().reshape(n, k)
    q = torch.where(neg, -mag, mag)
    g0, g1 = float(gains_f32[0]), float(gains_f32[1])
    if interleaved:
        q[0::2] *= g0
        q[1::2] *= g1
    else:
        q *= g0
    return q


__all__ = [
    "CODEBOOK_ENTRIES",
    "FLIP_K",
    "LEVELS",
    "check_parity",
    "decode_bit7",
    "encode_split4d",
    "ldlq_factor_4",
    "ldlq_level_sweep_4d",
    "ldlq_level_sweep_4d_parity",
    "materialize_split4d",
    "pack_signs",
    "seed_codebook_4d",
]
