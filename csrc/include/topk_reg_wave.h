// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// Register-resident single-group top-k (one row per wave). topk_reg_kernel in
// topk_softmax_kernels_group.cu runs it one row per workgroup; other kernels
// (the IQ2R GLM-5.3 fused router) call topk_reg_wave on rows they stage.
#pragma once

#include "aiter_opus_plus.h"
#include "hip_reduce.h"
#include "topk_pad_rows.h"
#include "warp_sort.h"
#include <cstdint>

#ifndef C_LOG2E
#define C_LOG2E 1.44269504088896340736 // log2(e)
#endif

namespace aiter {

// Compact form of the legacy wave64 DPP tie-priority table.
constexpr int kLegacyTopKLocalBits      = 5;
constexpr int kTopKRegMaxExpertsPerLane = 1 << kLegacyTopKLocalBits;
// Candidates the register path stages before its fallback: one slot per lane
// on wave64, two on wave32. At topk 16, one per lane on wave32 would overflow
// on some random rows (E = 512 and 1024), and each such row takes the much
// slower fallback below.
constexpr int kTopKRegCandCap = 64;

// Wave64 rank; its low five bits are the wave32 rank (permlanex16 for row_bcast).
__device__ __forceinline__ int legacy_topk_lane_rank(int lane)
{
    const int low2 = (lane & 3) ^ ((lane & 4) ? 3 : 0);
    const int bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2;
    return ((~lane) & 0x38) | bit2 | low2;
}

// Legacy float4 order: lane + WARP_SIZE * round, then element 0..3.
__device__ __forceinline__ int legacy_topk_tie_rank(int expert_id)
{
    if(expert_id < 0)
        return 0x7fffffff;
    const int vec4_id   = expert_id >> 2;
    const int lane      = vec4_id & (WARP_SIZE - 1);
    const int local_pos = ((vec4_id / WARP_SIZE) << 2) | (expert_id & 3);
    return (legacy_topk_lane_rank(lane) << kLegacyTopKLocalBits) | local_pos;
}

__device__ __forceinline__ bool
topk_candidate_better(float a_score, int a_id, float b_score, int b_id)
{
    if(a_score != b_score)
        return a_score > b_score;
    return legacy_topk_tie_rank(a_id) < legacy_topk_tie_rank(b_id);
}

// warp_rank_desc over kSlots keys per lane: lane L holds slots L + s * WARP_SIZE,
// and rank[s] counts the slots in [0, n) with a larger key.
template <int kSlots>
__device__ __forceinline__ void
warp_rank_desc_slots(const uint64_t (&key)[kSlots], int (&rank)[kSlots], int n)
{
#pragma unroll
    for(int s = 0; s < kSlots; ++s)
        rank[s] = 0;
    // n is wave-uniform; most rows fit in the first slot row.
    if(n <= WARP_SIZE)
    {
        rank[0] = warp_rank_desc(key[0], n);
        return;
    }
#pragma unroll
    for(int t = 0; t < kSlots; ++t)
    {
        const uint32_t hi = uint32_t(key[t] >> 32), lo = uint32_t(key[t]);
        const int cnt = min(n - t * WARP_SIZE, WARP_SIZE);
#pragma unroll 8
        for(int j = 0; j < cnt; ++j)
        {
            const uint64_t other = (uint64_t(uint32_t(__builtin_amdgcn_readlane(hi, j))) << 32) |
                                   uint32_t(__builtin_amdgcn_readlane(lo, j));
#pragma unroll
            for(int s = 0; s < kSlots; ++s)
                rank[s] += other > key[s] ? 1 : 0;
        }
    }
}

// warp_rank_desc over lanes [0, N); lanes past n_cand hold key 0 and never outrank.
template <int N>
__device__ __forceinline__ int warp_rank_desc_upto(uint64_t key)
{
    const uint32_t hi = uint32_t(key >> 32), lo = uint32_t(key);
    int rank = 0;
#pragma unroll
    for(int j = 0; j < N; ++j)
    {
        const uint64_t other = (uint64_t(uint32_t(__builtin_amdgcn_readlane(hi, j))) << 32) |
                               uint32_t(__builtin_amdgcn_readlane(lo, j));
        rank += other > key ? 1 : 0;
    }
    return rank;
}

// w[0] + w[1] + ... + w[N - 1] over lanes, left to right; unused lanes must hold +0.0f.
template <int N>
__device__ __forceinline__ float lane_serial_sum(float w)
{
    float total = 0.0f;
#pragma unroll
    for(int i = 0; i < N; ++i)
        total +=
            __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, w), i));
    return total;
}

// The caller admits this helper only when finite-only compaction found
// between topk and kTopKRegCandCap candidates; lane L holds slots
// L + s * WARP_SIZE.
template <bool UNROLLED>
__device__ __forceinline__ void emit_legacy_ordered_topk(float* cand_val,
                                                         int* cand_idx,
                                                         const float* sig_scores,
                                                         float* topk_weights,
                                                         int* topk_ids,
                                                         int n_cand,
                                                         int topk,
                                                         float routed_scaling_factor,
                                                         bool need_renorm)
{
    constexpr int kSlots = kTopKRegCandCap / WARP_SIZE;
    const int lane       = threadIdx.x;
    // A larger key is further ahead: the score, then the lower legacy tie rank.
    // Every lane reads its candidates before the slots are reused in order.
    if constexpr(kSlots == 1)
    {
        const bool live    = lane < n_cand;
        const int ci       = live ? cand_idx[lane] : -1;
        const uint64_t key = live ? (uint64_t(float_order_key(cand_val[lane])) << 32) |
                                        uint32_t(~legacy_topk_tie_rank(ci))
                                  : 0;
        const int rank     = UNROLLED && n_cand <= 8    ? warp_rank_desc_upto<8>(key)
                             : UNROLLED && n_cand <= 16 ? warp_rank_desc_upto<16>(key)
                                                        : warp_rank_desc(key, n_cand);
        __builtin_amdgcn_wave_barrier();
        if(live && rank < topk)
        {
            cand_val[rank] = sig_scores[ci];
            cand_idx[rank] = ci;
        }
    }
    else
    {
        int ci[kSlots];
        uint64_t key[kSlots];
#pragma unroll
        for(int s = 0; s < kSlots; ++s)
        {
            const int slot  = lane + s * WARP_SIZE;
            const bool live = slot < n_cand;
            ci[s]           = live ? cand_idx[slot] : -1;
            key[s]          = live ? (uint64_t(float_order_key(cand_val[slot])) << 32) |
                                uint32_t(~legacy_topk_tie_rank(ci[s]))
                                   : 0;
        }
        int rank[kSlots];
        // Not wave32_rank_desc_dpp: that ranks all 32 * kSlots slots, while this
        // stops at n_cand, so the common n_cand <= WARP_SIZE row takes one
        // warp_rank_desc.
        warp_rank_desc_slots(key, rank, n_cand);
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for(int s = 0; s < kSlots; ++s)
        {
            if(ci[s] >= 0 && rank[s] < topk)
            {
                cand_val[rank[s]] = sig_scores[ci[s]];
                cand_idx[rank[s]] = ci[s];
            }
        }
    }
    __builtin_amdgcn_wave_barrier();

    const int out_idx = lane < topk ? cand_idx[lane] : 0;
    float w           = lane < topk ? cand_val[lane] : 0.0f;
    float total       = 0.0f;
    if(need_renorm)
    {
        // Preserve the legacy serial renormalization order.
        if(UNROLLED && topk <= 8)
            total = lane_serial_sum<8>(w);
        else
            for(int i = 0; i < topk; ++i)
                total += __builtin_bit_cast(
                    float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, w), i));
        if(total > 0.0f)
            w *= routed_scaling_factor / total;
        else
            w = 0.0f;
    }
    else
    {
        w *= routed_scaling_factor;
    }
    if(lane < topk)
    {
        topk_weights[lane] = w;
        topk_ids[lane]     = out_idx;
    }
}

// Single-group top-k for one row per wave that keeps scores in VGPRs and
// preserves legacy ordering. sig_scores is the wave's private LDS: num_experts
// floats, then kTopKRegCandCap candidate scores and kTopKRegCandCap ids.
// For biased sigmoid the output weights are the pre-bias sigmoid (from LDS),
// not (score - bias).
template <typename DTYPE_I,
          int EXPERTS_PER_LANE,
          bool isBiased,
          bool isSoftmax,
          bool rowVec2,
          bool maskLastRound,
          typename DTYPE_B = DTYPE_I>
__device__ __forceinline__ void topk_reg_wave(DTYPE_I* __restrict__ gating_output,
                                              const DTYPE_B* __restrict__ correction_bias,
                                              float* __restrict__ topk_weights,
                                              int* __restrict__ topk_ids,
                                              const size_t stride_gating,
                                              const size_t stride_tk,
                                              const int num_experts,
                                              const int topk,
                                              const int num_tokens,
                                              const float routed_scaling_factor,
                                              const bool need_renorm,
                                              const int* __restrict__ num_valid_rows,
                                              const int token_idx,
                                              float* sig_scores)
{
    static constexpr int NVEC     = EXPERTS_PER_LANE / 2;
    static constexpr bool HAS_TAIL = (EXPERTS_PER_LANE % 2) != 0;
    static_assert(!(isBiased && isSoftmax), "biased path is sigmoid only");
    static_assert(EXPERTS_PER_LANE <= kTopKRegMaxExpertsPerLane,
                  "legacy tie-rank encoding reserves five local-position bits");

    using cktype_i = typename aiter::hip2opus<DTYPE_I>::type;
    using vec_i    = opus::vector_t<cktype_i, 2>;
    using vec_b    = opus::vector_t<typename aiter::hip2opus<DTYPE_B>::type, 2>;
    if constexpr(!isBiased)
        (void)correction_bias;

    const int lane      = threadIdx.x;
    if(is_pad_row(num_valid_rows, token_idx))
    {
        write_pad_row(topk_weights + token_idx * stride_tk,
                      topk_ids + token_idx * stride_tk,
                      topk,
                      lane,
                      blockDim.x);
        return;
    }

    auto const* input_ptr = gating_output + token_idx * stride_gating;

    // Lane-owned scores. Vec2 rounds first (coalesced pairs), then one scalar
    // tail when EXPERTS_PER_LANE is odd: lane L owns expert
    // 2 * NVEC * WARP_SIZE + L.
    float s[NVEC == 0 ? 1 : NVEC][2];
    float s_tail = -INFINITY;

    // Only the last round (the tail, else the last pair; num_experts is a
    // multiple of 4) can run past the row. Such a slot re-reads the row's end,
    // so loads stay unconditional and LDS writes repeat the owner's value; its
    // score turns -inf before selection.
    const int tail_raw  = 2 * NVEC * WARP_SIZE + lane;
    const bool past_end = maskLastRound &&
                          (HAS_TAIL ? tail_raw : 2 * (lane + (NVEC - 1) * WARP_SIZE)) >= num_experts;
    auto pair_of = [&](int j) {
        return !HAS_TAIL && j == NVEC - 1 && past_end ? num_experts / 2 - 1 : lane + j * WARP_SIZE;
    };
    const int tail_id = past_end ? num_experts - 1 : tail_raw;

    // Visits every score this lane owns as (score&, expert id). Fully unrolled
    // with compile-time indices so s[][] stays in registers -- a dynamic index
    // would push it to scratch -- and so the id arithmetic lives in one place.
    auto for_each_owned = [&](auto&& fn) {
        if constexpr(NVEC > 0)
        {
            opus::static_for<NVEC>([&](auto j) {
                opus::static_for<2>([&](auto i) {
                    fn(s[j.value][i.value], pair_of(j.value) * 2 + i.value);
                });
            });
        }
        if constexpr(HAS_TAIL)
        {
            fn(s_tail, tail_id);
        }
    };

    auto load_sigmoid = [&](auto g, int eid, float& dst, float bias) {
        float sig       = static_cast<float>(g);
        sig             = __builtin_amdgcn_rcpf(1.0f + exp2f(-C_LOG2E * sig));
        sig_scores[eid] = sig;
        dst             = sig + bias;
    };

    // Vec2 needs the row pointer 2-element aligned. Host picks rowVec2 from
    // stride_gating % 2 so the even path stays a pure vec2 load.
#pragma unroll
    for(int j = 0; j < NVEC; j++)
    {
        const int e2 = pair_of(j);
        if constexpr(rowVec2)
        {
            vec_i g = reinterpret_cast<vec_i const*>(input_ptr)[e2];
            if constexpr(isSoftmax)
            {
#pragma unroll
                for(int i = 0; i < 2; i++)
                    s[j][i] = static_cast<float>(g[i]);
            }
            else if constexpr(isBiased)
            {
                vec_b b = reinterpret_cast<vec_b const*>(correction_bias)[e2];
#pragma unroll
                for(int i = 0; i < 2; i++)
                    load_sigmoid(g[i], e2 * 2 + i, s[j][i], static_cast<float>(b[i]));
            }
            else
            {
#pragma unroll
                for(int i = 0; i < 2; i++)
                    load_sigmoid(g[i], e2 * 2 + i, s[j][i], 0.0f);
            }
        }
        else
        {
            auto consume = [&](auto g0, auto g1) {
                if constexpr(isSoftmax)
                {
                    s[j][0] = static_cast<float>(g0);
                    s[j][1] = static_cast<float>(g1);
                }
                else if constexpr(isBiased)
                {
                    vec_b b = reinterpret_cast<vec_b const*>(correction_bias)[e2];
                    load_sigmoid(g0, e2 * 2, s[j][0], static_cast<float>(b[0]));
                    load_sigmoid(g1, e2 * 2 + 1, s[j][1], static_cast<float>(b[1]));
                }
                else
                {
                    load_sigmoid(g0, e2 * 2, s[j][0], 0.0f);
                    load_sigmoid(g1, e2 * 2 + 1, s[j][1], 0.0f);
                }
            };
            consume(input_ptr[e2 * 2], input_ptr[e2 * 2 + 1]);
        }
    }
    if constexpr(HAS_TAIL)
    {
        const int eid = tail_id;
        if constexpr(isSoftmax)
            s_tail = static_cast<float>(input_ptr[eid]);
        else if constexpr(isBiased)
            load_sigmoid(
                input_ptr[eid], eid, s_tail, static_cast<float>(correction_bias[eid]));
        else
            load_sigmoid(input_ptr[eid], eid, s_tail, 0.0f);
    }
    if constexpr(isSoftmax)
    {
        float lmax = -INFINITY;
        for_each_owned([&](float& v, int) { lmax = dev_max_(lmax, v); });
        auto max_op = [](float a, float b) { return a > b ? a : b; };
        lmax = wave_reduce<float, decltype(max_op), WARP_SIZE, true>(lmax, max_op);
        for_each_owned([&](float& v, int id) {
            v = expf(v - lmax);
            sig_scores[id] = v;
        });
        __builtin_amdgcn_wave_barrier();

        // Match the legacy lane-strided softmax reduction.
        float tsum = 0.0f;
        for(int id = lane; id < num_experts; id += WARP_SIZE)
            tsum += sig_scores[id];
        auto add_op = [](float a, float b) { return a + b; };
        tsum = wave_reduce<float, decltype(add_op), WARP_SIZE, true>(tsum, add_op);
        // Complete every lane's strided reads before any lane overwrites the
        // same LDS words with normalized values.
        __builtin_amdgcn_wave_barrier();
        for_each_owned([&](float& v, int id) {
            v /= tsum;
            sig_scores[id] = v;
        });
    }
    if(past_end)
    {
        if constexpr(HAS_TAIL)
            s_tail = -INFINITY;
        else
            s[NVEC - 1][0] = s[NVEC - 1][1] = -INFINITY;
    }
    // One wave, so no s_barrier, but LDS stores to another lane's slot are
    // not visible to alias analysis. wave_barrier is a compiler fence only.
    __builtin_amdgcn_wave_barrier();
    // The lane-max pivot keeps every true winner before candidate sorting.
    float* cand_val = sig_scores + num_experts;
    int* cand_idx   = reinterpret_cast<int*>(cand_val + kTopKRegCandCap);

    // Emit ranks by key, so slot order is free; wider lanes keep the scans to save VGPRs.
    static constexpr bool BALLOT_SLOTS = EXPERTS_PER_LANE <= 8;

    float lmax = -INFINITY;
    for_each_owned([&](float& v, int) { lmax = dev_max_(lmax, v); });
    const float sorted_lmax = warp_bitonic_merge_sort_to_reg(lmax, opus::number<WARP_SIZE>{});
    const float pivot =
        BALLOT_SLOTS
            ? __builtin_bit_cast(
                  float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, sorted_lmax), topk - 1))
            : __shfl(sorted_lmax, topk - 1);
    int cand_slot[EXPERTS_PER_LANE];
    int gt_base = 0, eq_base = 0, n_cand = 0;
    if constexpr(BALLOT_SLOTS)
    {
        int q = 0;
        for_each_owned([&](float& v, int) {
            const uint64_t m = __ballot(v >= pivot);
            const int pos    = n_cand + int(__builtin_amdgcn_mbcnt_hi(
                                             uint32_t(m >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(m), 0u)));
            cand_slot[q++]   = v >= pivot ? pos : -1;
            n_cand += __builtin_popcountll(m);
        });
    }
    else
    {
        // Rank candidates: all elements above the pivot first, then the ties, so a
        // plateau at the pivot cannot hand out the same slot twice.
        int my_gt = 0;
        for_each_owned([&](float& v, int) { my_gt += v > pivot ? 1 : 0; });
        gt_base = my_gt;
        warp_cumsum(gt_base, opus::number<WARP_SIZE>{});
        const int n_gt = __builtin_amdgcn_readlane(gt_base, WARP_SIZE - 1);
        gt_base -= my_gt;

        int my_eq = 0;
        for_each_owned([&](float& v, int) { my_eq += v == pivot ? 1 : 0; });
        eq_base = my_eq;
        warp_cumsum(eq_base, opus::number<WARP_SIZE>{});
        n_cand = n_gt + __builtin_amdgcn_readlane(eq_base, WARP_SIZE - 1);
        eq_base += n_gt - my_eq;
    }

    constexpr int kCandSlots = kTopKRegCandCap / WARP_SIZE;
    if(pivot > -INFINITY && n_cand >= topk && n_cand <= kCandSlots * WARP_SIZE)
    {
        if constexpr(BALLOT_SLOTS)
        {
            int q = 0;
            for_each_owned([&](float& v, int id) {
                const int p = cand_slot[q++];
                if(p >= 0)
                {
                    cand_val[p] = v;
                    cand_idx[p] = id;
                }
            });
        }
        else
        {
            int slot_gt = gt_base;
            int slot_eq = eq_base;
            for_each_owned([&](float& v, int id) {
                if(v > pivot)
                {
                    cand_val[slot_gt] = v;
                    cand_idx[slot_gt] = id;
                    slot_gt++;
                }
                else if(v == pivot)
                {
                    cand_val[slot_eq] = v;
                    cand_idx[slot_eq] = id;
                    slot_eq++;
                }
            });
        }
        __builtin_amdgcn_wave_barrier();

        emit_legacy_ordered_topk<BALLOT_SLOTS>(cand_val,
                                               cand_idx,
                                               sig_scores,
                                               topk_weights + token_idx * stride_tk,
                                               topk_ids + token_idx * stride_tk,
                                               n_cand,
                                               topk,
                                               routed_scaling_factor,
                                               need_renorm);
        return;
    }

    // Fallback when the pivot is -inf (fewer than topk lanes hold a score above
    // -inf) or when more than kTopKRegCandCap candidates reach it; any other
    // pivot always has at least topk. Rare on random rows, but
    // correctness depends on it, so it stays. Still register resident; it
    // only gives up the pivot, not the VGPR-held scores.
    float sum                  = 0.0f;
    int topk_indice            = 0;
    float topk_value           = 0.0f;
    uint32_t selected_low_mask = 0;
    for(int k = 0; k < topk; ++k)
    {
        float max_val = -INFINITY;
        int max_idx   = -1;
        for_each_owned([&](float& v, int id) {
            if(v > -INFINITY && topk_candidate_better(v, id, max_val, max_idx))
            {
                max_val = v;
                max_idx = id;
            }
        });

        using kvp = aiter::KeyValuePair<int, float>;
        const kvp local{max_idx, max_val};
        auto arg_max = [](kvp a, kvp b) {
            return topk_candidate_better(a.value, a.key, b.value, b.key) ? a : b;
        };
        const kvp winner = wave_reduce<kvp, decltype(arg_max), WARP_SIZE, true>(local, arg_max);
        max_val          = winner.value;
        max_idx          = winner.key;
        const bool has_valid_candidate = max_idx >= 0;
        if(!has_valid_candidate)
        {
            // The launcher gate enforces topk <= wave size / 2 (32 at wave64,
            // 16 at wave32), so an unused ID in [0, 31] always exists before
            // each synthetic round.
            const uint32_t unused          = ~selected_low_mask;
            const uint32_t unused_from_k   = unused & (~0u << k);
            const uint32_t fallback_source = unused_from_k != 0 ? unused_from_k : unused;
            max_idx                        = __builtin_ctz(fallback_source);
        }
        if(max_idx >= 0 && max_idx < 32)
            selected_low_mask |= 1u << max_idx;

        // Scores only transition to -Inf and never become selectable again, so
        // retiring a synthetic filler cannot hide a later valid candidate.
        for_each_owned([&](float& v, int id) { v = id == max_idx ? -INFINITY : v; });

        max_val     = has_valid_candidate ? sig_scores[max_idx] : 0.0f;
        topk_indice = lane == k ? max_idx : topk_indice;
        topk_value  = lane == k ? max_val : topk_value;
        if(need_renorm)
        {
            sum += max_val;
        }
    }

    if(need_renorm)
    {
        sum = sum > 0.0f ? routed_scaling_factor / sum : 0.0f;
    }
    else
    {
        sum = routed_scaling_factor;
    }

    // One winner per lane: topk_indice/topk_value are single registers written
    // under `lane == k`, so lanes beyond topk-1 hold nothing. The gate's
    // topk <= lanes/2 keeps that in range; a strided loop here would just
    // re-write lane 0's winner and silently corrupt the tail.
    if(lane < topk)
    {
        topk_weights[token_idx * stride_tk + lane] = topk_value * sum;
        topk_ids[token_idx * stride_tk + lane]     = topk_indice;
    }
}

} // namespace aiter
