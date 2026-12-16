// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include <initializer_list>
#include "aiter_hip_common.h"
#include "aiter_opus_plus.h"
#include "aiter_stream.h"
#include "iq2r.h"
#include "custom_all_reduce.cuh"
#include "mx_quant_utils.h"
#include "quant_amax_floor.h"
#include "topk_reg_wave.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace aiter {
namespace {

constexpr int kThreads     = 256;
constexpr int kTaskColumns = 3;
constexpr int kQuantGroup  = 32;

// GLM-5.3 IQ2R-v2 packed MoE routing: 256 routed experts, top-8 ids and
// weights ([tokens, 8]). Routes keep nine slots per token (route token * 9 +
// k); slot 8 is the shared expert when it is fused (weight 1), else empty.
// Sorted, the shared routes follow the routed ones in token order.
constexpr int kGlm53Experts    = 256;
constexpr int kGlm53TopK       = 8;
constexpr int kGlm53RouteSlots = 9;
constexpr int kGlm53Hidden     = 6144;
constexpr int kGlm53Groups     = kGlm53Hidden / kQuantGroup;

// Expert id of ``route``; -1 for the empty slot and for ids outside 0..255.
__device__ __forceinline__ int glm53_route_id(const int32_t* ids,int route)
{
    const int k=route%kGlm53RouteSlots;
    const int id=k<kGlm53TopK?ids[route/kGlm53RouteSlots*kGlm53TopK+k]:-1;
    return id<kGlm53Experts?id:-1;
}

// Prefill route sort in three passes. Each 256-route chunk owns its histogram
// and ranks; the prefix passes assign disjoint expert ranges before the scatter.
// Invalid routes (the empty slot, ids outside 0..255) share bucket 256.
__global__ __launch_bounds__(256) void glm53_sort_histogram(
    const int32_t* ids, int32_t* local_ranks, int32_t* histogram, int routes)
{
#if defined(__gfx950__)
    __shared__ int counts[512];
    const int t=threadIdx.x;
    counts[t]=counts[t+256]=0;
    __syncthreads();
    const int route=blockIdx.x*256+t;
    if(route<routes)
    {
        const int id=glm53_route_id(ids,route);
        local_ranks[route]=atomicAdd(counts+(id>=0?id:kGlm53Experts),1);
    }
    __syncthreads();
    histogram[blockIdx.x*512+t]=counts[t];
    histogram[blockIdx.x*512+t+256]=counts[t+256];
#endif
}

// Inclusive block scan; waves holds one total per wave of the block.
__device__ __forceinline__ int glm53_block_scan(int x,int* waves)
{
    const int lane=threadIdx.x%64,wave=threadIdx.x/64;
#pragma unroll
    for(int delta=1;delta<64;delta*=2)
    {
        const int y=__shfl_up(x,delta);
        if(lane>=delta)x+=y;
    }
    if(lane==63)waves[wave]=x;
    __syncthreads();
    int prior=0;
    for(int w=0;w<wave;++w)prior+=waves[w];
    __syncthreads();
    return x+prior;
}

// At most 576 chunks for 16384 tokens and nine route slots. Scan adjacent
// pairs when one 512-thread block cannot cover every chunk independently.
template<bool Pairs>
__global__ __launch_bounds__(512) void glm53_sort_chunk_prefix(int32_t* histogram,int chunks)
{
#if defined(__gfx950__)
    __shared__ int waves[8];
    const int expert=blockIdx.x,chunk=threadIdx.x*(Pairs ? 2 : 1);
    const int n=chunk<chunks?histogram[chunk*512+expert]:0;
    const int next=Pairs && chunk+1<chunks ? histogram[(chunk+1)*512+expert] : 0;
    const int prefix=glm53_block_scan(n+next,waves);
    if(chunk<chunks)histogram[chunk*512+expert]=prefix-n-next;
    if(Pairs && chunk+1<chunks)histogram[(chunk+1)*512+expert]=prefix-next;
    if(threadIdx.x==511)histogram[chunks*512+expert]=prefix;
#endif
}

// Invalid routes get no tasks: they would be skipped anyway, and as the last
// tasks they would all fall to one XCD in the gate's per-XCD split.
__global__ __launch_bounds__(512) void glm53_sort_expert_prefix(
    int32_t* histogram,int32_t* tasks,int32_t* task_count,
    int chunks,int task_rows,int task_capacity)
{
#if defined(__gfx950__)
    __shared__ int waves[8];
    const int expert=threadIdx.x;
    const int count=expert<=kGlm53Experts?histogram[chunks*512+expert]:0;
    const int begin=glm53_block_scan(count,waves)-count;
    histogram[chunks*512+512+expert]=begin;
    const int nt=expert<kGlm53Experts?(count+task_rows-1)/task_rows:0;
    const int task_end=glm53_block_scan(nt,waves);
    if(expert==511)task_count[0]=task_end<=task_capacity?task_end:-1;
    for(int i=0;i<nt;++i)
    {
        const int task=task_end-nt+i;
        if(task<task_capacity)
        {
            tasks[task*3]=begin+i*task_rows;
            tasks[task*3+1]=min(task_rows,count-i*task_rows);
            tasks[task*3+2]=expert;
        }
    }
#endif
}

__global__ __launch_bounds__(256) void glm53_sort_scatter(
    const int32_t* ids,int32_t* gather,int32_t* scatter,
    const int32_t* histogram,int routes)
{
#if defined(__gfx950__)
    const int route=blockIdx.x*256+threadIdx.x;
    if(route<routes)
    {
        const int id=glm53_route_id(ids,route);
        const int bucket=id>=0?id:kGlm53Experts;
        const int rank=scatter[route]+histogram[blockIdx.x*512+bucket]+histogram[((routes+255)/256)*512+512+bucket];
        gather[rank]=route;
        // -1 tells the reducers that an invalid route contributes nothing.
        scatter[route]=id>=0?rank:-1;
    }
#endif
}

using glm53_fp8_group = opus::vector_t<opus::fp8_t, kQuantGroup>;

// Quantizes 32 BF16 values to FP8 with one E8M0 block scale; returns the scale.
__device__ __forceinline__ uint8_t glm53_quant32(const opus::bf16_t* __restrict__ input,
                                                 glm53_fp8_group& quantized)
{
    using input_vector        = opus::vector_t<opus::bf16_t, kQuantGroup>;
    const input_vector values = *reinterpret_cast<const input_vector*>(input);

    float abs_max = aiter::kAmaxFloor;
#pragma unroll
    for(int element = 0; element < kQuantGroup; ++element)
        abs_max = fmaxf(abs_max, fabsf(static_cast<float>(values[element])));

    const auto block_scale =
        fp_f32_to_e8m0_block_scale<kDefaultMxScaleRoundMode, MxDtype::FP8_E4M3>(abs_max);
    const float inverse_scale = 1.0f / block_scale.dq_scale;
    union { glm53_fp8_group quantized; uint32_t words[8]; } packed;
#pragma unroll
    for(int word=0;word<8;++word) {
        const float x0=static_cast<float>(values[word*4])*inverse_scale;
        const float x1=static_cast<float>(values[word*4+1])*inverse_scale;
        const float x2=static_cast<float>(values[word*4+2])*inverse_scale;
        const float x3=static_cast<float>(values[word*4+3])*inverse_scale;
        int bits=__builtin_amdgcn_cvt_pk_fp8_f32(x0,x1,0,0);
        bits=__builtin_amdgcn_cvt_pk_fp8_f32(x2,x3,bits,1);
        packed.words[word]=static_cast<uint32_t>(bits);
    }
    quantized = packed.quantized;
    return block_scale.byte;
}

// Quantizes one 32-column group of a token row (group_id = token * 192 + group).
__device__ __forceinline__ void glm53_quant_group(
    const opus::bf16_t* __restrict__ input,
    opus::fp8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    int tokens,
    int input_stride,
    int group_id)
{
    if(group_id >= tokens * kGlm53Groups)
        return;
    const int token = group_id / kGlm53Groups;
    const int group = group_id % kGlm53Groups;
    glm53_fp8_group quantized;
    const uint8_t scale =
        glm53_quant32(input + static_cast<int64_t>(token) * input_stride + group * kQuantGroup, quantized);
    *reinterpret_cast<glm53_fp8_group*>(output + static_cast<int64_t>(token) * kGlm53Hidden +
                                        group * kQuantGroup) = quantized;
    scales[static_cast<int64_t>(token) * kGlm53Groups + group] = scale;
}

__global__ __launch_bounds__(256) void glm53_quant_kernel(
    const opus::bf16_t* input,opus::fp8_t* output,uint8_t* scales,int tokens,int stride)
{
#if defined(__gfx950__)
    glm53_quant_group(input,output,scales,tokens,stride,
        static_cast<int>(blockIdx.x)*256+static_cast<int>(threadIdx.x));
#endif
}

// Pass one builds independent local histograms. Pass two combines the expert
// scan, 64-row task table and final scatter. No device-wide barrier inside
// either pass. Quantization groups run in separate workgroups.
template<int Items, bool First, int Unroll>
__global__ __launch_bounds__(256) void glm53_prefill_front_kernel(
    const int32_t* ids, int32_t* gather, int32_t* scatter,
    int32_t* histogram, int32_t* tasks, int32_t* task_count, int capacity,
    const opus::bf16_t* input, opus::fp8_t* output, uint8_t* scales,
    int tokens, int stride, int chunks, int quant_first)
{
#if defined(__gfx950__)
    const int t=threadIdx.x;
    const int chunk=blockIdx.x;
    if(chunk>=chunks)
    {
        glm53_quant_group(input,output,scales,tokens,stride,
                          (quant_first+chunk-chunks)*256+t);
        return;
    }
    constexpr int Step=256*Items;
    __shared__ int bases[257];
    const int routes=tokens*9;
    const int first=chunk*Step+t;
    if constexpr(First)
    {
        bases[t]=0;
        if(!t)bases[256]=0;
        __syncthreads();
#pragma unroll
        for(int j=0;j<Items;++j)
        {
            int r=first+256*j;
            if(r<routes)
            {
                const int id=glm53_route_id(ids,r);
                scatter[r]=atomicAdd(bases+(id>=0?id:256),1);
            }
        }
        __syncthreads();
        histogram[chunk*512+t]=bases[t];
        if(!t)histogram[chunk*512+256]=bases[256];
    }
    else
    {
        __shared__ int waves[4];
        int count=0,prior=0;
#pragma unroll Unroll
        for(int i=0;i<chunks;++i)
        {
            const int value=histogram[i*512+t];
            count+=value;
            prior+=i<chunk?value:0;
        }
        // 18 bits fit all route counts (<=131072). The number of tasks
        // fits 12 bits (<=2304). Sum both with the same inclusive scan.
        const int nt=(count+63)/64;
        int pair=glm53_block_scan(count+(nt<<18),waves);
        const int start=(pair&0x3ffff)-count;
        const int task_end=pair>>18;
        bases[t]=start+prior;
        if(t==255)
        {
            int rejected=0;
#pragma unroll Unroll
            for(int i=0;i<chunk;++i)
                rejected+=histogram[i*512+256];
            bases[256]=(pair&0x3ffff)+rejected;
            if(!chunk)task_count[0]=task_end<=capacity?task_end:-1;
        }
        __syncthreads();
        if(!chunk)
        {
            for(int i=0;i<nt;++i)
            {
                const int idx=task_end-nt+i;
                if(idx<capacity)
                {
                    tasks[idx*3]=start+i*64;
                    tasks[idx*3+1]=min(64,count-i*64);
                    tasks[idx*3+2]=t;
                }
            }
        }
#pragma unroll
        for(int j=0;j<Items;++j)
        {
            const int r=first+j*256;
            if(r<routes)
            {
                const int id=glm53_route_id(ids,r);
                const int rank=bases[id>=0?id:256]+scatter[r];
                gather[rank]=r;
                scatter[r]=id>=0?rank:-1;
            }
        }
    }
#endif
}

// M1 front end: the routes of one token become eight one-row tasks in route
// order (sorting them costs more than it saves). The token is quantized once
// and its row copied to every route; the empty slot 8 gets no task.
__global__ __launch_bounds__(256) void glm53_m1_route_quant_kernel(
    const opus::bf16_t* input,const int32_t* ids,int32_t* scatter,int32_t* tasks,
    int32_t* count,opus::fp8_t* output,uint8_t* scales,int shared)
{
#if defined(__gfx950__)
    const int t=threadIdx.x;
    if(t<kGlm53TopK)
    {
        const int id=glm53_route_id(ids,t);
        scatter[t]=id>=0?t:-1;
        tasks[t*kTaskColumns]=t;
        tasks[t*kTaskColumns+1]=1;
        tasks[t*kTaskColumns+2]=id;
        if(t==0)count[0]=kGlm53TopK;
    }
    else if(t<kGlm53RouteSlots)
        scatter[t]=shared?t:-1;
    if(t>=kGlm53Groups)return;
    glm53_fp8_group quantized;
    const uint8_t scale=glm53_quant32(input+t*kQuantGroup,quantized);
#pragma unroll
    for(int route=0;route<kGlm53TopK;++route)
    {
        *reinterpret_cast<glm53_fp8_group*>(output+route*kGlm53Hidden+t*kQuantGroup)=quantized;
        scales[route*kGlm53Groups+t]=scale;
    }
#endif
}

// Decode route sort in one CTA: one thread per routed expert, wave scans for
// offsets, and two task lists over the same sorted routes: M32 tasks for the
// down GEMM and M16 tasks for the gate GEMM. Invalid routes are appended after
// the routed experts with scatter -1 and get no tasks.
__device__ __forceinline__ void glm53_sort_routes(
    const int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ gather_indices,
    int32_t* __restrict__ scatter_indices,
    int32_t* __restrict__ tasks,
    int32_t* __restrict__ task_count,
    int routes,
    int task_capacity,
    int32_t* __restrict__ gate_tasks,
    int32_t* __restrict__ gate_count,
    int gate_capacity,
    int shared)
{
    constexpr int task_rows = 32;
    __shared__ int counts[kGlm53Experts + 1];
    __shared__ int offsets[kGlm53Experts + 1];
    __shared__ int cursors[kGlm53Experts + 1];
    __shared__ int wave_totals[4];
    __shared__ int valid_task_count;

    const int expert = static_cast<int>(threadIdx.x);
    counts[expert]   = 0;
    if(expert == 0)
        counts[kGlm53Experts] = 0;
    __syncthreads();

    for(int route = expert; route < routes; route += kThreads)
    {
        const int id = glm53_route_id(expert_ids, route);
        atomicAdd(counts + (id >= 0 ? id : kGlm53Experts), 1);
    }
    __syncthreads();

    const int count_prefix = glm53_block_scan(counts[expert], wave_totals);
    offsets[expert]        = count_prefix - counts[expert];
    cursors[expert]        = offsets[expert];
    // The shared routes (counted with the invalid ones) take the first
    // tokens rows after the routed ones; they get no tasks.
    const int shared_routes = shared ? routes / kGlm53RouteSlots : 0;
    if(expert == kGlm53Experts - 1)
    {
        offsets[kGlm53Experts] = count_prefix;
        cursors[kGlm53Experts] = count_prefix + shared_routes;
    }
    __syncthreads();

    for(int route = expert; route < routes; route += kThreads)
    {
        const int id = glm53_route_id(expert_ids, route);
        if(shared && route % kGlm53RouteSlots == kGlm53TopK)
        {
            const int sorted_route       = offsets[kGlm53Experts] + route / kGlm53RouteSlots;
            gather_indices[sorted_route] = route;
            scatter_indices[route]       = sorted_route;
            continue;
        }
        const int sorted_route       = atomicAdd(cursors + (id >= 0 ? id : kGlm53Experts), 1);
        gather_indices[sorted_route] = route;
        scatter_indices[route]       = id >= 0 ? sorted_route : -1;
    }
    __syncthreads();

    const int local_tasks = (counts[expert] + task_rows - 1) / task_rows;
    // Each task prefix fits in 16 bits: at most 1024*8/16 + 256 = 768 gate tasks. Summing the packed pair
    // cannot carry from the low field to the high.
    const int local_gate_tasks=(counts[expert]+15)/16;
    const int packed_prefix=glm53_block_scan(local_tasks+(local_gate_tasks<<16),wave_totals);
    const int task_prefix=packed_prefix&65535;
    const int gate_begin=(packed_prefix>>16)-local_gate_tasks;
    const int task_begin  = task_prefix - local_tasks;
    int task              = task_begin;
    for(int local = 0; local < counts[expert]; local += task_rows, ++task)
    {
        if(task < task_capacity)
        {
            tasks[task * kTaskColumns]     = offsets[expert] + local;
            tasks[task * kTaskColumns + 1] = min(task_rows, counts[expert] - local);
            tasks[task * kTaskColumns + 2] = expert;
        }
    }
    for(int local=0,t=gate_begin;local<counts[expert];local+=16,++t)
    {
        if(t<gate_capacity) {
            gate_tasks[t*3]=offsets[expert]+local;
            gate_tasks[t*3+1]=min(16,counts[expert]-local);
            gate_tasks[t*3+2]=expert;
        }
    }
    if(expert == kGlm53Experts - 1)
        valid_task_count=packed_prefix;
    __syncthreads();

    if(expert==0) {
        const int total=valid_task_count&65535;
        const int gate_total=valid_task_count>>16;
        task_count[0]=total<=task_capacity?total:-1;
        gate_count[0]=gate_total<=gate_capacity?gate_total:-1;
    }
}

// Single wave for 2..8 tokens. Each lane represents one of the eight
// routed slots. A mask for each ID bit yields the equal and smaller keys.
__device__ __forceinline__ void glm53_sort_one_wave(
    const int32_t* ids,int32_t* gather,int32_t* scatter,
    int32_t* tasks,int32_t* count,int32_t* gate_tasks,int32_t* gate_count,
    int tokens,int shared)
{
    const int lane=threadIdx.x;
    if(lane>=64)return;
    const int id=lane<tokens*8 ? ids[lane] : -1;
    const bool valid=static_cast<unsigned int>(id)<256;
    const uint64_t active=__ballot(valid);
    const uint64_t prior=(1ull<<lane)-1;
    uint64_t less=0,same=active;
#pragma unroll
    for(int bit=7;bit>=0;--bit)
    {
        const bool has=(id>>bit)&1;
        const uint64_t ones=__ballot(has);
        less|=has ? (same&~ones) : 0;
        same&=has ? ones : ~ones;
    }
    const int ordinal=__popcll(same&prior);
    const int first=__popcll(less);
    const int length=__popcll(same);
    const int total=__popcll(active);
    const uint64_t heads16=__ballot(valid && (ordinal&15)==0);
    const uint64_t heads32=__ballot(valid && (ordinal&31)==0);
    if(lane==0)
    {
        gate_count[0]=__popcll(heads16);
        count[0]=__popcll(heads32);
    }
    if(lane<tokens)
    {
        const int slot=lane*9+8;
        gather[total+lane]=slot;
        scatter[slot]=shared ? total+lane : -1;
    }
    if(lane>=tokens*8)return;
    const int slot=lane+lane/8;
    if(!valid)
    {
        gather[total+tokens+__popcll(prior&~active)]=slot;
        scatter[slot]=-1;
        return;
    }
    const int sorted=first+ordinal;
    gather[sorted]=slot;
    scatter[slot]=sorted;
    // Repeated IDs can produce more than 16 rows even at eight tokens.
    if((ordinal&15)==0)
    {
        const int offset=(__popcll(heads16&less)+ordinal/16)*3;
        gate_tasks[offset]=sorted;
        gate_tasks[offset+1]=min(16,length-ordinal);
        gate_tasks[offset+2]=id;
    }
    if((ordinal&31)==0)
    {
        const int offset=(__popcll(heads32&less)+ordinal/32)*3;
        tasks[offset]=sorted;
        tasks[offset+1]=min(32,length-ordinal);
        tasks[offset+2]=id;
    }
}

// One wave per token selects top-8. Wave 0 then sorts the chosen IDs
// directly from LDS. The other workgroups quantize the same input rows.
template <int Waves>
__global__ __launch_bounds__(64 * Waves) void glm53_topk_sort_quant_kernel(
    const opus::bf16_t* input, float* logits, const float* bias, float* weights, int* ids,
    int* gather, int* scatter, int* tasks, int* count, int* gate_tasks, int* gate_count,
    opus::fp8_t* output, uint8_t* scales, const int* valid, int tokens, float scale, int shared)
{
#if defined(__gfx950__)
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    if(blockIdx.x == 0)
    {
        __shared__ float work[Waves][kGlm53Experts + 2 * 64];
        __shared__ int routes[Waves * kGlm53TopK];
        if(wave < tokens)
            topk_reg_wave<float, 4, true, false, true, false>(
                logits, bias, weights, routes, kGlm53Experts, kGlm53TopK, kGlm53Experts,
                kGlm53TopK, tokens, scale, true, valid, wave, work[wave]);
        __syncthreads();
        if(wave == 0)
        {
            if(lane < tokens * kGlm53TopK)
                ids[lane] = routes[lane];
            glm53_sort_one_wave(routes, gather, scatter, tasks, count, gate_tasks,
                                gate_count, tokens, shared);
        }
    }
    else
    {
        const int group = (blockIdx.x - 1) * 64 * Waves + wave * 64 + lane;
        glm53_quant_group(input, output, scales, tokens, kGlm53Hidden, group);
    }
#endif
}

// In decode with up to 512 tokens, scan counts and both task sizes together.
// At most 4096 valid rows, 376 M32 and 496 M16 tasks. All three inclusive
// prefixes fit in 31 bits. Keep the first histogram rank to avoid a second
// atomic per route. Slot 8 is always appended in token order.
template<int MaxTokens>
__device__ __forceinline__ void glm53_sort_packed(
    const int32_t* ids,int32_t* gather,int32_t* scatter,int32_t* tasks,
    int32_t* count,int32_t* gate_tasks,int32_t* gate_count,int tokens,int shared)
{
    static_assert(MaxTokens<=512 && MaxTokens%32==0);
    constexpr int Rounds=MaxTokens/32;
    __shared__ int counters[257],offsets[257],waves[4];
    const int t=threadIdx.x;
    counters[t]=0;
    if(t==0)counters[256]=0;
    __syncthreads();
    int rank[Rounds],bucket[Rounds];
#pragma unroll
    for(int i=0;i<Rounds;++i)
    {
        const int j=t+i*256;
        if(j<tokens*8)
        {
            const unsigned id=ids[j];
            bucket[i]=id<256?id:256;
            rank[i]=atomicAdd(counters+bucket[i],1);
        }
    }
    __syncthreads();
    const int n=counters[t];
    const int nd=(n+31)/32,ng=(n+15)/16;
    const int word=n+(nd<<13)+(ng<<22);
    // The four wave totals are consumed once, so one barrier suffices.
    const int lane=t%64,wave=__builtin_amdgcn_readfirstlane(t/64);
    int inclusive=word;
#pragma unroll
    for(int delta=1;delta<64;delta*=2)
    {
        const int prior=__shfl_up(inclusive,delta);
        if(lane>=delta)inclusive+=prior;
    }
    if(lane==63)waves[wave]=inclusive;
    __syncthreads();
#pragma unroll
    for(int w=0;w<3;++w)
        if(wave>w)inclusive+=waves[w];
    const int base=(inclusive&8191)-n;
    offsets[t]=base;
    if(t==255)
    {
        count[0]=(inclusive>>13)&511;
        gate_count[0]=inclusive>>22;
        offsets[256]=inclusive&8191;
    }
    __syncthreads();
#pragma unroll
    for(int i=0;i<Rounds;++i)
    {
        const int j=t+i*256;
        if(j<tokens*8)
        {
            const int route=j+j/8;
            const int sorted=offsets[bucket[i]]+rank[i]+(bucket[i]==256?tokens:0);
            gather[sorted]=route;
            scatter[route]=bucket[i]==256?-1:sorted;
        }
    }
    for(int j=t;j<tokens;j+=256)
    {
        const int route=j*9+8,sorted=offsets[256]+j;
        gather[sorted]=route;
        scatter[route]=shared?sorted:-1;
    }
    for(int i=0;i<nd;++i)
    {
        const int p=(((inclusive>>13)&511)-nd+i)*3;
        tasks[p]=base+i*32;
        tasks[p+1]=min(n-i*32,32);
        tasks[p+2]=t;
    }
    for(int i=0;i<ng;++i)
    {
        const int p=((inclusive>>22)-ng+i)*3;
        gate_tasks[p]=base+i*16;
        gate_tasks[p+1]=min(n-i*16,16);
        gate_tasks[p+2]=t;
    }
}

// CTA 0 sorts the routes while the other CTAs quantize each token once; the
// gate GEMM gathers token rows through the sorted route order.
__global__ __launch_bounds__(256) void glm53_sort_quant_kernel(
    const opus::bf16_t* input,const int32_t* ids,
    int32_t* gather,int32_t* scatter,int32_t* tasks,int32_t* count,
    opus::fp8_t* output,uint8_t* scales,int tokens,int stride,int capacity,int32_t* gate_tasks,int32_t* gate_count,int gate_capacity,
    int shared)
{
#if defined(__gfx950__)
    if(blockIdx.x==0 && tokens<=8)
        glm53_sort_one_wave(ids,gather,scatter,tasks,count,gate_tasks,gate_count,tokens,shared);
    else if(blockIdx.x==0 && tokens<=256)
        glm53_sort_packed<256>(ids,gather,scatter,tasks,count,gate_tasks,gate_count,tokens,shared);
    else if(blockIdx.x==0)
        glm53_sort_routes(ids,gather,scatter,tasks,count,
            tokens*kGlm53RouteSlots,capacity,gate_tasks,gate_count,gate_capacity,shared);
    else
        glm53_quant_group(input,output,scales,tokens,stride,
            (static_cast<int>(blockIdx.x)-1)*256+static_cast<int>(threadIdx.x));
#endif
}

// Weighted top-8 sum: one wave owns 512 columns; one FP32 FMA per route in
// route order, then one BF16 rounding.
__global__ __launch_bounds__(64) void glm53_route_reduce_kernel(
    const __hip_bfloat16* __restrict__ route_output,
    const float* __restrict__ route_weights,const int32_t* __restrict__ scatter,
    __hip_bfloat16* __restrict__ output,int tokens)
{
#if defined(__gfx950__)
    constexpr int Items=8,Columns=64*Items,Tiles=kGlm53Hidden/Columns;
    const int token=blockIdx.x/Tiles,tile=blockIdx.x%Tiles,lane=threadIdx.x;
    if(token>=tokens)return;
    const int column=tile*Columns+lane*Items;
    // All lanes read the same scatter entries and weights. Slot 8
    // supplies the optional shared expert at unit weight.
    int rows[kGlm53RouteSlots];
    float weights[kGlm53RouteSlots];
#pragma unroll
    for(int i=0;i<kGlm53RouteSlots;++i)
    {
        rows[i]=scatter[token*kGlm53RouteSlots+i];
        weights[i]=i<kGlm53TopK ? route_weights[token*kGlm53TopK+i] : 1.0f;
    }
    using Vec=opus::vector_t<opus::bf16_t,Items>;
    Vec data[kGlm53RouteSlots]={};
#pragma unroll
    for(int q=0;q<kGlm53RouteSlots;++q)
        if(rows[q]>=0)
            data[q]=*reinterpret_cast<const Vec*>(route_output+static_cast<int64_t>(rows[q])*kGlm53Hidden+column);
    // Keep all nine independent loads ahead of the ordered FP32 accumulation.
    asm volatile("" : "+v"(data[0]), "+v"(data[1]), "+v"(data[2]),
                      "+v"(data[3]), "+v"(data[4]), "+v"(data[5]),
                      "+v"(data[6]), "+v"(data[7]), "+v"(data[8]));
    float sums[Items]={};
#pragma unroll
    for(int q=0;q<kGlm53RouteSlots;++q)
    {
        if(rows[q]<0)continue;
#pragma unroll
        for(int c=0;c<Items;++c)
            sums[c]=fmaf(static_cast<float>(data[q][c]),weights[q],sums[c]);
    }
    Vec packed;
#pragma unroll
    for(int i=0;i<Items;++i)packed[i]=__builtin_bit_cast(opus::bf16_t,__float2bfloat16(sums[i]));
    *reinterpret_cast<Vec*>(output+static_cast<int64_t>(token)*6144+column)=packed;
#endif
}

} // namespace

namespace {

void glm53_check_routes(std::initializer_list<const aiter_tensor_t*> tensors,
                        int device,
                        int64_t routes)
{
    for(const auto* tensor : tensors)
        AITER_CHECK(tensor->is_gpu() && tensor->device_id == device &&
                        tensor->dtype() == AITER_DTYPE_i32 && tensor->is_contiguous() &&
                        tensor->numel() == routes,
                    "GLM-5.3 IQ2R route arrays must be contiguous int32 on the input GPU");
}

void glm53_check_task_table(const aiter_tensor_t& tasks,
                            const aiter_tensor_t& task_count,
                            int device,
                            int64_t routes,
                            int64_t rows)
{
    AITER_CHECK(tasks.is_gpu() && tasks.device_id == device && tasks.is_contiguous() &&
                    tasks.dtype() == AITER_DTYPE_i32 && tasks.dim() == 2 && tasks.size(1) == 3 &&
                    tasks.size(0) >= (routes + rows - 1) / rows + std::min<int64_t>(routes, kGlm53Experts),
                "GLM-5.3 IQ2R task table is too small");
    AITER_CHECK(task_count.is_gpu() && task_count.device_id == device &&
                    task_count.dtype() == AITER_DTYPE_i32 && task_count.numel() == 1,
                "GLM-5.3 IQ2R task count must be one int32");
}

void glm53_check_input(const aiter_tensor_t& input, int64_t min_tokens, int64_t max_tokens)
{
    AITER_CHECK(input.is_gpu() && input.dtype() == AITER_DTYPE_bf16 && input.dim() == 2 &&
                    input.size(1) == kGlm53Hidden && input.is_contiguous() &&
                    input.size(0) >= min_tokens && input.size(0) <= max_tokens,
                "GLM-5.3 IQ2R input must be contiguous BF16 [tokens, 6144] with a supported "
                "token count");
}

void glm53_check_quant_output(const aiter_tensor_t& output,
                              const aiter_tensor_t& scales,
                              int device,
                              int64_t rows)
{
    AITER_CHECK(output.is_gpu() && output.device_id == device && output.is_contiguous() &&
                    output.dtype() == AITER_DTYPE_fp8 && output.dim() == 2 &&
                    output.size(0) == rows && output.size(1) == kGlm53Hidden,
                "GLM-5.3 IQ2R quantized input must be FP8 [rows, 6144]");
    AITER_CHECK(scales.is_gpu() && scales.device_id == device && scales.is_contiguous() &&
                    scales.dtype() == AITER_DTYPE_u8 && scales.dim() == 2 &&
                    scales.size(0) == rows && scales.size(1) == kGlm53Groups,
                "GLM-5.3 IQ2R input scales must be uint8 [rows, 192]");
}

} // namespace

// M1 front end: eight one-row tasks in route order; the quantized token row is
// written once per route.
void iq2r_glm53_m1_route_quant_out(const aiter_tensor_t& input,
                                   const aiter_tensor_t& topk_ids,
                                   aiter_tensor_t& scatter_indices,
                                   aiter_tensor_t& tasks,
                                   aiter_tensor_t& task_count,
                                   aiter_tensor_t& output,
                                   aiter_tensor_t& scales,
                                   int64_t shared)
{
    iq2r_check_gfx950();
    const int device = input.device_id;
    glm53_check_input(input, 1, 1);
    glm53_check_routes({&topk_ids}, device, kGlm53TopK);
    glm53_check_routes({&scatter_indices}, device, kGlm53RouteSlots);
    AITER_CHECK(tasks.is_gpu() && tasks.device_id == device && tasks.is_contiguous() &&
                    tasks.dtype() == AITER_DTYPE_i32 && tasks.dim() == 2 &&
                    tasks.size(0) >= kGlm53RouteSlots && tasks.size(1) == kTaskColumns &&
                    task_count.is_gpu() && task_count.device_id == device &&
                    task_count.dtype() == AITER_DTYPE_i32 && task_count.numel() == 1,
                "GLM-5.3 IQ2R M1 tasks must be int32 [>=9, 3] with one int32 count");
    glm53_check_quant_output(output, scales, device, kGlm53RouteSlots);

    HipDeviceGuard device_guard(device);
    hipLaunchKernelGGL(glm53_m1_route_quant_kernel,
                       dim3(1),
                       dim3(256),
                       0,
                       getCurrentHIPStream(),
                       static_cast<const opus::bf16_t*>(input.data_ptr()),
                       static_cast<const int32_t*>(topk_ids.data_ptr()),
                       static_cast<int32_t*>(scatter_indices.data_ptr()),
                       static_cast<int32_t*>(tasks.data_ptr()),
                       static_cast<int32_t*>(task_count.data_ptr()),
                       static_cast<opus::fp8_t*>(output.data_ptr()),
                       static_cast<uint8_t*>(scales.data_ptr()),
                       static_cast<int>(shared != 0));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void iq2r_glm53_topk_sort_quant_out(
    const aiter_tensor_t& input,
    const aiter_tensor_t& logits,
    const aiter_tensor_t& bias,
    aiter_tensor_t& topk_weights,
    aiter_tensor_t& topk_ids,
    aiter_tensor_t& gather_indices,
    aiter_tensor_t& scatter_indices,
    aiter_tensor_t& tasks,
    aiter_tensor_t& task_count,
    aiter_tensor_t& output,
    aiter_tensor_t& scales,
    aiter_tensor_t& gate_tasks,
    aiter_tensor_t& gate_task_count,
    int64_t shared,
    float routed_scaling_factor,
    std::optional<aiter_tensor_t> num_valid_rows)
{
    iq2r_check_gfx950();
    const int device = input.device_id;
    glm53_check_input(input, 2, 8);
    const int tokens = static_cast<int>(input.size(0));
    const int routes = tokens * kGlm53RouteSlots;
    const auto check_fp32 = [device](const aiter_tensor_t& t, int elements) {
        AITER_CHECK(t.is_gpu() && t.device_id == device && t.is_contiguous() &&
                        t.dtype() == AITER_DTYPE_fp32 && t.numel() == elements,
                    "IQ2R router expects contiguous FP32 buffers on the input device");
    };
    check_fp32(logits, tokens * kGlm53Experts);
    check_fp32(bias, kGlm53Experts);
    check_fp32(topk_weights, tokens * kGlm53TopK);
    AITER_CHECK(logits.dim() == 2 && logits.size(1) == kGlm53Experts &&
                    reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(bias.data_ptr()) % 8 == 0,
                "IQ2R router needs aligned [tokens, 256] logits and aligned bias");
    AITER_CHECK(!num_valid_rows || (num_valid_rows->is_gpu() &&
                                    num_valid_rows->device_id == device),
                "IQ2R routing count must be on the input device");
    const int* valid = num_valid_rows_ptr(num_valid_rows);
    glm53_check_routes({&topk_ids}, device, tokens * kGlm53TopK);
    glm53_check_routes({&gather_indices, &scatter_indices}, device, routes);
    glm53_check_task_table(tasks, task_count, device, routes, 32);
    glm53_check_task_table(gate_tasks, gate_task_count, device, routes, 16);
    glm53_check_quant_output(output, scales, device, tokens);

    HipDeviceGuard device_guard(device);
    auto launch = [&]<int Waves>() {
        constexpr int threads = 64 * Waves;
        hipLaunchKernelGGL(glm53_topk_sort_quant_kernel<Waves>,
                           dim3(1 + (tokens * kGlm53Groups + threads - 1) / threads),
                           dim3(64, Waves), 0, getCurrentHIPStream(),
                           static_cast<const opus::bf16_t*>(input.data_ptr()),
                           static_cast<float*>(logits.data_ptr()),
                           static_cast<const float*>(bias.data_ptr()),
                           static_cast<float*>(topk_weights.data_ptr()),
                           static_cast<int*>(topk_ids.data_ptr()),
                           static_cast<int*>(gather_indices.data_ptr()),
                           static_cast<int*>(scatter_indices.data_ptr()),
                           static_cast<int*>(tasks.data_ptr()),
                           static_cast<int*>(task_count.data_ptr()),
                           static_cast<int*>(gate_tasks.data_ptr()),
                           static_cast<int*>(gate_task_count.data_ptr()),
                           static_cast<opus::fp8_t*>(output.data_ptr()),
                           static_cast<uint8_t*>(scales.data_ptr()),
                           valid, tokens, routed_scaling_factor, static_cast<int>(shared != 0));
    };
    if(tokens <= 2)
        launch.template operator()<2>();
    else if(tokens <= 4)
        launch.template operator()<4>();
    else
        launch.template operator()<8>();
    HIP_CALL_LAUNCH(hipGetLastError());
}

// Decode front end for 2..1024 tokens: block 0 sorts the 9 route slots per token
// into M32 down tasks and M16 gate tasks, the remaining blocks quantize each
// token row once to MXFP8 in token order.
void iq2r_glm53_sort_quant_out(const aiter_tensor_t& input,
                               const aiter_tensor_t& topk_ids,
                               aiter_tensor_t& gather_indices,
                               aiter_tensor_t& scatter_indices,
                               aiter_tensor_t& tasks,
                               aiter_tensor_t& task_count,
                               aiter_tensor_t& output,
                               aiter_tensor_t& scales,
                               aiter_tensor_t& gate_tasks,
                               aiter_tensor_t& gate_task_count,
                               int64_t shared)
{
    iq2r_check_gfx950();
    const int device = input.device_id;
    glm53_check_input(input, 2, 1024);
    const int tokens     = static_cast<int>(input.size(0));
    const int64_t routes = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    glm53_check_routes({&topk_ids}, device, static_cast<int64_t>(tokens) * kGlm53TopK);
    glm53_check_routes({&gather_indices, &scatter_indices}, device, routes);
    glm53_check_task_table(tasks, task_count, device, routes, 32);
    glm53_check_task_table(gate_tasks, gate_task_count, device, routes, 16);
    glm53_check_quant_output(output, scales, device, tokens);

    HipDeviceGuard device_guard(device);
    hipLaunchKernelGGL(glm53_sort_quant_kernel,
                       dim3(1 + (tokens * kGlm53Groups + 255) / 256),
                       dim3(256),
                       0,
                       getCurrentHIPStream(),
                       static_cast<const opus::bf16_t*>(input.data_ptr()),
                       static_cast<const int32_t*>(topk_ids.data_ptr()),
                       static_cast<int32_t*>(gather_indices.data_ptr()),
                       static_cast<int32_t*>(scatter_indices.data_ptr()),
                       static_cast<int32_t*>(tasks.data_ptr()),
                       static_cast<int32_t*>(task_count.data_ptr()),
                       static_cast<opus::fp8_t*>(output.data_ptr()),
                       static_cast<uint8_t*>(scales.data_ptr()),
                       tokens,
                       static_cast<int>(input.stride(0)),
                       static_cast<int>(tasks.size(0)),
                       static_cast<int32_t*>(gate_tasks.data_ptr()),
                       static_cast<int32_t*>(gate_task_count.data_ptr()),
                       static_cast<int>(gate_tasks.size(0)),
                       static_cast<int>(shared != 0));
    HIP_CALL_LAUNCH(hipGetLastError());
}

// Prefill front end for 2..16384 tokens. Route sort: per-chunk expert
// histograms, a column-wise prefix over chunks, an expert prefix that emits
// M64 tasks, then a stable scatter. Each token row is quantized once.
void iq2r_glm53_prefill_sort_quant_out(const aiter_tensor_t& input,
                                       const aiter_tensor_t& topk_ids,
                                       aiter_tensor_t& gather_indices,
                                       aiter_tensor_t& scatter_indices,
                                       aiter_tensor_t& tasks,
                                       aiter_tensor_t& task_count,
                                       aiter_tensor_t& output,
                                       aiter_tensor_t& scales,
                                       aiter_tensor_t& scratch,
                                       bool compact)
{
    iq2r_check_gfx950();
    constexpr int kTaskRows = 64;
    const int device        = input.device_id;
    glm53_check_input(input, 2, 16384);
    const int tokens        = static_cast<int>(input.size(0));
    const int64_t routes    = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    glm53_check_routes({&topk_ids}, device, static_cast<int64_t>(tokens) * kGlm53TopK);
    glm53_check_routes({&gather_indices, &scatter_indices}, device, routes);
    glm53_check_task_table(tasks, task_count, device, routes, kTaskRows);
    glm53_check_quant_output(output, scales, device, tokens);
    const int chunks = static_cast<int>((routes + 255) / 256);
    AITER_CHECK(scratch.is_gpu() && scratch.device_id == device && scratch.is_contiguous() &&
                    scratch.dtype() == AITER_DTYPE_i32 &&
                    scratch.numel() >= static_cast<int64_t>(chunks) * 512 + 1024,
                "GLM-5.3 IQ2R sort scratch is too small");

    HipDeviceGuard device_guard(device);
    const auto stream = getCurrentHIPStream();
    const auto* ids   = static_cast<const int32_t*>(topk_ids.data_ptr());
    auto* gather      = static_cast<int32_t*>(gather_indices.data_ptr());
    auto* scatter     = static_cast<int32_t*>(scatter_indices.data_ptr());
    auto* histogram   = static_cast<int32_t*>(scratch.data_ptr());
    const int count   = static_cast<int>(routes);
    if(compact && tokens >= 512)
    {
        const auto launch=[&]<int Items,int Unroll>() {
            const int blocks=(count+Items*256-1)/(Items*256);
            const int groups=(tokens*kGlm53Groups+255)/256;
            const int split=groups/4;
            for(int pass=0;pass<2;++pass)
            {
                const auto kernel=pass==0 ? glm53_prefill_front_kernel<Items,true,1>
                                           : glm53_prefill_front_kernel<Items,false,Unroll>;
                const int extra=pass==0?split:groups-split;
                hipLaunchKernelGGL(kernel,dim3(blocks+extra),dim3(256),0,stream,
                    ids,gather,scatter,histogram,static_cast<int32_t*>(tasks.data_ptr()),
                    static_cast<int32_t*>(task_count.data_ptr()),static_cast<int>(tasks.size(0)),
                    static_cast<const opus::bf16_t*>(input.data_ptr()),
                    static_cast<opus::fp8_t*>(output.data_ptr()),static_cast<uint8_t*>(scales.data_ptr()),
                    tokens,static_cast<int>(input.stride(0)),blocks,pass==0?0:split);
            }
        };
        if(tokens <= 1024)
            launch.operator()<2, 4>();
        else if(tokens <= 6144)
            launch.operator()<4, 4>();
        else if(tokens <= 8192)
            launch.operator()<4, 16>();
        else
            launch.operator()<8, 16>();
        HIP_CALL_LAUNCH(hipGetLastError());
        return;
    }
    hipLaunchKernelGGL(glm53_sort_histogram, dim3(chunks), dim3(256), 0, stream, ids, scatter, histogram, count);
    // One block per bucket: 256 experts and the invalid routes.
    hipLaunchKernelGGL(
        (chunks > 512 ? glm53_sort_chunk_prefix<true> : glm53_sort_chunk_prefix<false>),
        dim3(kGlm53Experts + 1), dim3(512), 0, stream, histogram, chunks);
    hipLaunchKernelGGL(glm53_sort_expert_prefix,
                       dim3(1),
                       dim3(512),
                       0,
                       stream,
                       histogram,
                       static_cast<int32_t*>(tasks.data_ptr()),
                       static_cast<int32_t*>(task_count.data_ptr()),
                       chunks,
                       kTaskRows,
                       static_cast<int>(tasks.size(0)));
    hipLaunchKernelGGL(glm53_sort_scatter, dim3(chunks), dim3(256), 0, stream, ids, gather, scatter, histogram, count);
    hipLaunchKernelGGL(glm53_quant_kernel,
                       dim3((tokens * kGlm53Groups + 255) / 256),
                       dim3(256),
                       0,
                       stream,
                       static_cast<const opus::bf16_t*>(input.data_ptr()),
                       static_cast<opus::fp8_t*>(output.data_ptr()),
                       static_cast<uint8_t*>(scales.data_ptr()),
                       tokens,
                       static_cast<int>(input.stride(0)));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void iq2r_glm53_route_reduce_out(const aiter_tensor_t& route_output,
                                 const aiter_tensor_t& route_weights,
                                 const aiter_tensor_t& scatter_indices,
                                 aiter_tensor_t& output)
{
    iq2r_check_gfx950();
    const int device = output.device_id;
    AITER_CHECK(output.is_gpu() && output.dtype() == AITER_DTYPE_bf16 && output.dim() == 2 &&
                    output.size(1) == kGlm53Hidden && output.is_contiguous(),
                "GLM-5.3 IQ2R reduce output must be contiguous BF16 [tokens, 6144]");
    const int tokens     = static_cast<int>(output.size(0));
    const int64_t routes = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    AITER_CHECK(route_output.is_gpu() && route_output.device_id == device &&
                    route_output.dtype() == AITER_DTYPE_bf16 && route_output.is_contiguous() &&
                    route_output.dim() == 2 && route_output.size(0) == routes &&
                    route_output.size(1) == kGlm53Hidden,
                "GLM-5.3 IQ2R route output must be contiguous BF16 [tokens * 9, 6144]");
    AITER_CHECK(route_weights.is_gpu() && route_weights.device_id == device &&
                    route_weights.dtype() == AITER_DTYPE_fp32 && route_weights.is_contiguous() &&
                    route_weights.numel() == static_cast<int64_t>(tokens) * kGlm53TopK,
                "GLM-5.3 IQ2R route weights must be contiguous FP32 [tokens, 8]");
    glm53_check_routes({&scatter_indices}, device, routes);

    HipDeviceGuard device_guard(device);
    hipLaunchKernelGGL(glm53_route_reduce_kernel,
                       dim3(tokens * (kGlm53Hidden / 512)),
                       dim3(64),
                       0,
                       getCurrentHIPStream(),
                       static_cast<const __hip_bfloat16*>(route_output.data_ptr()),
                       static_cast<const float*>(route_weights.data_ptr()),
                       static_cast<const int32_t*>(scatter_indices.data_ptr()),
                       static_cast<__hip_bfloat16*>(output.data_ptr()),
                       tokens);
    HIP_CALL_LAUNCH(hipGetLastError());
}


namespace {

// The custom all-reduce path normalizes the unrounded FP32 residual sum.
// Keep its vector width, row reduction and final multiplication order,
// reading the two independently reduced 3072-column planes directly.
using HalfNormBf16 = opus::bf16_t;
__global__ void __launch_bounds__(512, 1) glm53_norm_halves_kernel(
    HalfNormBf16* __restrict__ out,
    HalfNormBf16* __restrict__ residual_out,
    const HalfNormBf16* __restrict__ input,
    const HalfNormBf16* __restrict__ residual,
    const HalfNormBf16* __restrict__ weight,
    float epsilon,
    int rows)
{
#if defined(__gfx950__)
    constexpr int Vec = 8, Threads = 512, Width = 6144 / Vec, Half = Width / 2;
    using Pack  = opus::vector_t<HalfNormBf16, Vec>;
    using Float = opus::vector_t<float, Vec>;
    __shared__ float smem[Threads];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    Float values[2];
    Pack weights[2];
    float sum = 0.0f;
#pragma unroll
    for(int part = 0; part < 2; ++part)
    {
        const int col = part * Threads + tid;
        if(col < Width)
        {
            const int pos = (col / Half * rows + row) * Half + col % Half;
            const auto x  = reinterpret_cast<const Pack*>(input)[pos];
            const auto r  = reinterpret_cast<const Pack*>(residual)[row * Width + col];
            weights[part] = reinterpret_cast<const Pack*>(weight)[col];
            Float squares;
#pragma unroll
            for(int i = 0; i < Vec; ++i)
            {
                float v = upcast_s(x[i]) + upcast_s(r[i]);
                values[part][i] = v;
                squares[i]      = v * v;
            }
            sum += packReduce<AddFunctor, float, Vec>(squares);
        }
    }
    smem[tid] = sum;
    __syncthreads();
    smemReduceSum<Threads>(&smem[0]);
    const float inv = rsqrtf(smem[0] / 6144 + epsilon);
#pragma unroll
    for(int part = 0; part < 2; ++part)
    {
        const int col = part * Threads + tid;
        if(col < Width)
        {
            Pack r, y;
#pragma unroll
            for(int i = 0; i < Vec; ++i)
            {
                const float v = values[part][i];
                r[i] = downcast_s<HalfNormBf16>(v);
                y[i] = downcast_s<HalfNormBf16>(v * upcast_s(weights[part][i]) * inv);
            }
            reinterpret_cast<Pack*>(out)[row * Width + col]          = y;
            reinterpret_cast<Pack*>(residual_out)[row * Width + col] = r;
        }
    }
#endif
}

} // namespace

void iq2r_glm53_norm_halves_out(aiter_tensor_t& output,
                                 aiter_tensor_t& residual_out,
                                 const aiter_tensor_t& input,
                                 const aiter_tensor_t& residual,
                                 const aiter_tensor_t& weight,
                                 double epsilon)
{
    aiter_detail::AiterThrowGuard throw_guard;
    AITER_CHECK(input.dim() == 2 && input.size(0) > 0 && input.size(0) <= 16384 &&
                    input.size(1) == 6144 && weight.dim() == 1 && weight.numel() == 6144,
                "Expected [M, 6144] input and [6144] RMSNorm weight");
    for(const aiter_tensor_t* t : {&input, &residual, &weight,
                                   static_cast<const aiter_tensor_t*>(&output),
                                   static_cast<const aiter_tensor_t*>(&residual_out)})
    {
        AITER_CHECK(t->is_gpu() && t->device_id == input.device_id && t->is_contiguous() &&
                        t->dtype() == AITER_DTYPE_bf16 &&
                        reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                    "Expected aligned contiguous BF16 tensors on a single GPU");
        AITER_CHECK(t == &weight || (t->dim() == 2 && t->size(0) == input.size(0) &&
                                      t->size(1) == input.size(1)),
                    "Expected matching inputs and outputs");
        AITER_CHECK((t == &output || t->data_ptr() != output.data_ptr()) &&
                        (t == &residual_out || t->data_ptr() != residual_out.data_ptr()),
                    "Expected distinct RMSNorm outputs");
    }
    HipDeviceGuard device_guard(input.device_id);
    const int rows = static_cast<int>(input.size(0));
    hipLaunchKernelGGL(glm53_norm_halves_kernel, dim3(rows), dim3(512), 0, getCurrentHIPStream(),
                       static_cast<HalfNormBf16*>(output.data_ptr()),
                       static_cast<HalfNormBf16*>(residual_out.data_ptr()),
                       static_cast<const HalfNormBf16*>(input.data_ptr()),
                       static_cast<const HalfNormBf16*>(residual.data_ptr()),
                       static_cast<const HalfNormBf16*>(weight.data_ptr()),
                       static_cast<float>(epsilon), rows);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
