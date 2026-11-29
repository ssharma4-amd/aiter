// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include <initializer_list>
#include "aiter_hip_common.h"
#include "aiter_opus_plus.h"
#include "aiter_stream.h"
#include "iq2r.h"
#include "iq2r_glm5_shape.h"
#include "mx_quant_utils.h"
#include "quant_amax_floor.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace aiter {
namespace {

constexpr int kThreads     = 256;
constexpr int kTaskColumns = 3;
constexpr int kQuantGroup  = 32;

// GLM-5 IQ2R-v2 packed MoE routing (Glm5MoeShape: GLM-5.3's 256 routed
// experts or GLM-5.3-Flash's 288), top-8 ids and weights ([tokens, 8]).
// Routes keep nine slots per token (route token * 9 + k); slot 8 is the shared
// expert when it is fused (weight 1), else empty. Sorted, the shared routes
// follow the routed ones in token order.
constexpr int kGlm53TopK       = 8;
constexpr int kGlm53RouteSlots = 9;

// Expert id of ``route``; -1 for the empty slot and for ids outside 0..Experts-1.
template<class Shape>
__device__ __forceinline__ int glm53_route_id(const int32_t* ids,int route)
{
    const int k=route%kGlm53RouteSlots;
    const int id=k<kGlm53TopK?ids[route/kGlm53RouteSlots*kGlm53TopK+k]:-1;
    return id<Shape::Experts?id:-1;
}

// Prefill route sort in three passes. Each 256-route chunk owns its histogram
// and ranks; the prefix passes assign disjoint expert ranges before the scatter.
// Invalid routes (the empty slot, ids outside the experts) share bucket Experts.
template<class Shape>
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
        const int id=glm53_route_id<Shape>(ids,route);
        local_ranks[route]=atomicAdd(counts+(id>=0?id:Shape::Experts),1);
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

__global__ __launch_bounds__(512) void glm53_sort_chunk_prefix(int32_t* histogram,int chunks)
{
#if defined(__gfx950__)
    __shared__ int waves[8];
    const int expert=blockIdx.x,chunk=threadIdx.x;
    const int n=chunk<chunks?histogram[chunk*512+expert]:0;
    const int prefix=glm53_block_scan(n,waves);
    if(chunk<chunks)histogram[chunk*512+expert]=prefix-n;
    if(chunk==511)histogram[chunks*512+expert]=prefix;
#endif
}

// Invalid routes get no tasks: they would be skipped anyway, and as the last
// tasks they would all fall to one XCD in the gate's per-XCD split.
template<class Shape>
__global__ __launch_bounds__(512) void glm53_sort_expert_prefix(
    int32_t* histogram,int32_t* tasks,int32_t* task_count,
    int chunks,int task_rows,int task_capacity)
{
#if defined(__gfx950__)
    __shared__ int waves[8];
    const int expert=threadIdx.x;
    const int count=expert<=Shape::Experts?histogram[chunks*512+expert]:0;
    const int begin=glm53_block_scan(count,waves)-count;
    histogram[chunks*512+512+expert]=begin;
    const int nt=expert<Shape::Experts?(count+task_rows-1)/task_rows:0;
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

template<class Shape>
__global__ __launch_bounds__(256) void glm53_sort_scatter(
    const int32_t* ids,int32_t* gather,int32_t* scatter,
    const int32_t* histogram,int routes)
{
#if defined(__gfx950__)
    const int route=blockIdx.x*256+threadIdx.x;
    if(route<routes)
    {
        const int id=glm53_route_id<Shape>(ids,route);
        const int bucket=id>=0?id:Shape::Experts;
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

// Quantizes one 32-column group of a token row (group_id = token * Groups + group).
template<class Shape>
__device__ __forceinline__ void glm53_quant_group(
    const opus::bf16_t* __restrict__ input,
    opus::fp8_t* __restrict__ output,
    uint8_t* __restrict__ scales,
    int tokens,
    int input_stride,
    int group_id)
{
    if(group_id >= tokens * Shape::Groups)
        return;
    const int token = group_id / Shape::Groups;
    const int group = group_id % Shape::Groups;
    glm53_fp8_group quantized;
    const uint8_t scale =
        glm53_quant32(input + static_cast<int64_t>(token) * input_stride + group * kQuantGroup, quantized);
    *reinterpret_cast<glm53_fp8_group*>(output + static_cast<int64_t>(token) * Shape::Hidden +
                                        group * kQuantGroup) = quantized;
    scales[static_cast<int64_t>(token) * Shape::Groups + group] = scale;
}

template<class Shape>
__global__ __launch_bounds__(256) void glm53_quant_kernel(
    const opus::bf16_t* input,opus::fp8_t* output,uint8_t* scales,int tokens,int stride)
{
#if defined(__gfx950__)
    glm53_quant_group<Shape>(input,output,scales,tokens,stride,
        static_cast<int>(blockIdx.x)*256+static_cast<int>(threadIdx.x));
#endif
}

// M1 front end: the routes of one token become eight one-row tasks in route
// order (sorting them costs more than it saves). The token is quantized once
// and its row copied to every route; the empty slot 8 gets no task.
template<class Shape>
__global__ __launch_bounds__(256) void glm53_m1_route_quant_kernel(
    const opus::bf16_t* input,const int32_t* ids,int32_t* scatter,int32_t* tasks,
    int32_t* count,opus::fp8_t* output,uint8_t* scales,int shared)
{
#if defined(__gfx950__)
    const int t=threadIdx.x;
    if(t<kGlm53TopK)
    {
        const int id=glm53_route_id<Shape>(ids,t);
        scatter[t]=id>=0?t:-1;
        tasks[t*kTaskColumns]=t;
        tasks[t*kTaskColumns+1]=1;
        tasks[t*kTaskColumns+2]=id;
        if(t==0)count[0]=kGlm53TopK;
    }
    else if(t<kGlm53RouteSlots)
        scatter[t]=shared?t:-1;
    if(t>=Shape::Groups)return;
    glm53_fp8_group quantized;
    const uint8_t scale=glm53_quant32(input+t*kQuantGroup,quantized);
#pragma unroll
    for(int route=0;route<kGlm53TopK;++route)
    {
        *reinterpret_cast<glm53_fp8_group*>(output+route*Shape::Hidden+t*kQuantGroup)=quantized;
        scales[route*Shape::Groups+t]=scale;
    }
#endif
}

// Threads of the decode sort CTA: one per routed expert (and the CTAs that
// quantize use the same block size).
template<class Shape>
constexpr int glm53_sort_threads() { return Shape::Experts <= 256 ? 256 : 512; }

// Decode route sort in one CTA: one thread per routed expert, wave scans for
// offsets, and two task lists over the same sorted routes: M32 tasks for the
// down GEMM and M16 tasks for the gate GEMM. Invalid routes are appended after
// the routed experts with scatter -1 and get no tasks.
template<class Shape>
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
    constexpr int Experts   = Shape::Experts;
    constexpr int Threads   = glm53_sort_threads<Shape>();
    // Threads past the experts own empty buckets; the invalid bucket is Experts.
    __shared__ int counts[Threads + 1];
    __shared__ int offsets[Threads + 1];
    __shared__ int cursors[Threads + 1];
    __shared__ int wave_totals[Threads / 64];
    __shared__ int valid_task_count;

    const int expert = static_cast<int>(threadIdx.x);
    counts[expert]   = 0;
    if(expert == 0)
        counts[Experts] = 0;
    __syncthreads();

    for(int route = expert; route < routes; route += Threads)
    {
        const int id = glm53_route_id<Shape>(expert_ids, route);
        atomicAdd(counts + (id >= 0 ? id : Experts), 1);
    }
    __syncthreads();

    // Experts == Threads - 1 never holds: the invalid bucket would collide.
    const int own_count    = expert < Experts ? counts[expert] : 0;
    const int count_prefix = glm53_block_scan(own_count, wave_totals);
    if(expert < Experts)
    {
        offsets[expert] = count_prefix - own_count;
        cursors[expert] = offsets[expert];
    }
    // The shared routes (counted with the invalid ones) take the first
    // tokens rows after the routed ones; they get no tasks.
    const int shared_routes = shared ? routes / kGlm53RouteSlots : 0;
    if(expert == Experts - 1)
    {
        offsets[Experts] = count_prefix;
        cursors[Experts] = count_prefix + shared_routes;
    }
    __syncthreads();

    for(int route = expert; route < routes; route += Threads)
    {
        const int id = glm53_route_id<Shape>(expert_ids, route);
        if(shared && route % kGlm53RouteSlots == kGlm53TopK)
        {
            const int sorted_route       = offsets[Experts] + route / kGlm53RouteSlots;
            gather_indices[sorted_route] = route;
            scatter_indices[route]       = sorted_route;
            continue;
        }
        const int sorted_route       = atomicAdd(cursors + (id >= 0 ? id : Experts), 1);
        gather_indices[sorted_route] = route;
        scatter_indices[route]       = id >= 0 ? sorted_route : -1;
    }
    __syncthreads();

    const int local_tasks = (own_count + task_rows - 1) / task_rows;
    // Each task prefix fits in 16 bits: at most 1024*8/16 + 288 = 800 gate tasks. Summing the packed pair
    // cannot carry from the low field to the high.
    const int local_gate_tasks=(own_count+15)/16;
    const int packed_prefix=glm53_block_scan(local_tasks+(local_gate_tasks<<16),wave_totals);
    const int task_prefix=packed_prefix&65535;
    const int gate_begin=(packed_prefix>>16)-local_gate_tasks;
    const int task_begin  = task_prefix - local_tasks;
    int task              = task_begin;
    for(int local = 0; local < own_count; local += task_rows, ++task)
    {
        if(task < task_capacity)
        {
            tasks[task * kTaskColumns]     = offsets[expert] + local;
            tasks[task * kTaskColumns + 1] = min(task_rows, own_count - local);
            tasks[task * kTaskColumns + 2] = expert;
        }
    }
    for(int local=0,t=gate_begin;local<own_count;local+=16,++t)
    {
        if(t<gate_capacity) {
            gate_tasks[t*3]=offsets[expert]+local;
            gate_tasks[t*3+1]=min(16,own_count-local);
            gate_tasks[t*3+2]=expert;
        }
    }
    if(expert == Experts - 1)
        valid_task_count=packed_prefix;
    __syncthreads();

    if(expert==0) {
        const int total=valid_task_count&65535;
        const int gate_total=valid_task_count>>16;
        task_count[0]=total<=task_capacity?total:-1;
        gate_count[0]=gate_total<=gate_capacity?gate_total:-1;
    }
}

// CTA 0 sorts the routes while the other CTAs quantize each token once; the
// gate GEMM gathers token rows through the sorted route order.
template<class Shape>
__global__ __launch_bounds__(glm53_sort_threads<Shape>()) void glm53_sort_quant_kernel(
    const opus::bf16_t* input,const int32_t* ids,
    int32_t* gather,int32_t* scatter,int32_t* tasks,int32_t* count,
    opus::fp8_t* output,uint8_t* scales,int tokens,int stride,int capacity,int32_t* gate_tasks,int32_t* gate_count,int gate_capacity,
    int shared)
{
#if defined(__gfx950__)
    if(blockIdx.x==0)
        glm53_sort_routes<Shape>(ids,gather,scatter,tasks,count,
            tokens*kGlm53RouteSlots,capacity,gate_tasks,gate_count,gate_capacity,shared);
    else
        glm53_quant_group<Shape>(input,output,scales,tokens,stride,
            (static_cast<int>(blockIdx.x)-1)*glm53_sort_threads<Shape>()+static_cast<int>(threadIdx.x));
#endif
}

// Weighted top-8 sum: one wave owns 512 columns; one FP32 FMA per route in
// route order, then one BF16 rounding. Route outputs are [shards][routes,
// DownRows]; the columns past Hidden are padding. Kernel shards (a rank wider
// than the kernels) each round their sum to BF16, and the shard sums add in
// FP32 in shard order before the output's BF16 rounding, as summing the
// shards' outputs does.
template<class Shape>
__global__ __launch_bounds__(64) void glm53_route_reduce_kernel(
    const __hip_bfloat16* __restrict__ route_output,
    const float* __restrict__ route_weights,const int32_t* __restrict__ scatter,
    __hip_bfloat16* __restrict__ output,int tokens,int shards)
{
#if defined(__gfx950__)
    constexpr int Items=8,Batch=3;
    constexpr int Columns=64*Items,Tiles=Shape::Hidden/Columns;
    const int token=blockIdx.x/Tiles,tile=blockIdx.x%Tiles,lane=threadIdx.x;
    if(token>=tokens)return;
    const int column=tile*Columns+lane*Items;
    const int r=lane<kGlm53RouteSlots?scatter[token*kGlm53RouteSlots+lane]:-1;
    // Slot 8 (the shared expert, when fused) has weight 1.
    const float w=lane<kGlm53TopK?route_weights[token*kGlm53TopK+lane]:1.0f;
    int rows[9];float weights[9];
#pragma unroll
    for(int i=0;i<9;++i){rows[i]=__shfl(r,i);weights[i]=__shfl(w,i);}
    float total[Items]={};
    for(int shard=0;shard<shards;++shard)
    {
    const __hip_bfloat16* shard_output=route_output+static_cast<int64_t>(shard)*tokens*kGlm53RouteSlots*Shape::DownRows;
    float acc[Items]={};
#pragma unroll
    for(int first=0;first<9;first+=Batch)
    {
        alignas(16) uint64_t packed[Batch][Items/4]={};
#pragma unroll
        for(int i=0;i<Batch;++i)
            if(rows[first+i]>=0)
                reinterpret_cast<uint4*>(packed[i])[0]=reinterpret_cast<const uint4*>(shard_output+static_cast<int64_t>(rows[first+i])*Shape::DownRows+column)[0];
        // Explicit register operands keep every independent load before conversion.
        asm volatile("" : "+v"(packed[0][0]),"+v"(packed[0][1]),"+v"(packed[1][0]),"+v"(packed[1][1]),"+v"(packed[2][0]),"+v"(packed[2][1]));
#pragma unroll
        for(int i=0;i<Batch;++i)
            if(rows[first+i]>=0)
            {
#pragma unroll
                for(int group=0;group<Items/4;++group)
                {
                    union {uint64_t bits;__hip_bfloat16 values[4];} loaded;
                    loaded.bits=packed[i][group];
#pragma unroll
                    for(int item=0;item<4;++item)
                        acc[group*4+item]=fmaf(__bfloat162float(loaded.values[item]),weights[first+i],acc[group*4+item]);
                }
            }
    }
#pragma unroll
    for(int i=0;i<Items;++i)total[i]+=__bfloat162float(__float2bfloat16(acc[i]));
    }
    opus::vector_t<opus::bf16_t,Items> result;
#pragma unroll
    for(int i=0;i<Items;++i)result[i]=__builtin_bit_cast(opus::bf16_t,__float2bfloat16(total[i]));
    reinterpret_cast<uint4*>(output+static_cast<int64_t>(token)*Shape::Hidden+column)[0]=reinterpret_cast<uint4*>(&result)[0];
#endif
}

// Sum of a rank's kernel shards' outputs [shards][tokens][hidden]: FP32 in
// shard order, one BF16 rounding. A wave sums 512 columns of a token row.
template<class Shape>
__global__ __launch_bounds__(64) void glm53_shard_sum_kernel(
    const __hip_bfloat16* __restrict__ shard_output,__hip_bfloat16* __restrict__ output,int tokens,int shards)
{
#if defined(__gfx950__)
    constexpr int Items=8;
    const int64_t element=(static_cast<int64_t>(blockIdx.x)*64+threadIdx.x)*Items;
    const int64_t stride=static_cast<int64_t>(tokens)*Shape::Hidden;
    float total[Items]={};
    for(int shard=0;shard<shards;++shard)
    {
        union {uint4 bits;__hip_bfloat16 values[Items];} loaded;
        loaded.bits=*reinterpret_cast<const uint4*>(shard_output+shard*stride+element);
#pragma unroll
        for(int i=0;i<Items;++i)total[i]+=__bfloat162float(loaded.values[i]);
    }
    union {uint4 bits;__hip_bfloat16 values[Items];} result;
#pragma unroll
    for(int i=0;i<Items;++i)result.values[i]=__float2bfloat16(total[i]);
    *reinterpret_cast<uint4*>(output+element)=result.bits;
#endif
}

} // namespace

namespace {

// Calls f(Shape{}) for the model whose hidden size is ``hidden``.
template<class F>
void glm5_with_shape(int64_t hidden, F&& f)
{
    if(hidden == Glm53Shape::Hidden)
        f(Glm53Shape{});
    else if(hidden == Glm5NextShape::Hidden)
        f(Glm5NextShape{});
    else
        AITER_CHECK(false, "GLM-5 IQ2R supports hidden 6144 (GLM-5.3) or 4096 (GLM-5.3-Flash), got ", hidden);
}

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
                            int64_t rows,
                            int64_t experts)
{
    AITER_CHECK(tasks.is_gpu() && tasks.device_id == device && tasks.is_contiguous() &&
                    tasks.dtype() == AITER_DTYPE_i32 && tasks.dim() == 2 && tasks.size(1) == 3 &&
                    tasks.size(0) >= (routes + rows - 1) / rows + std::min<int64_t>(routes, experts),
                "GLM-5.3 IQ2R task table is too small");
    AITER_CHECK(task_count.is_gpu() && task_count.device_id == device &&
                    task_count.dtype() == AITER_DTYPE_i32 && task_count.numel() == 1,
                "GLM-5.3 IQ2R task count must be one int32");
}

void glm53_check_input(const aiter_tensor_t& input, int64_t min_tokens, int64_t max_tokens)
{
    AITER_CHECK(input.is_gpu() && input.dtype() == AITER_DTYPE_bf16 && input.dim() == 2 &&
                    input.is_contiguous() && input.size(0) >= min_tokens &&
                    input.size(0) <= max_tokens,
                "GLM-5 IQ2R input must be contiguous BF16 [tokens, hidden] with a supported "
                "token count");
}

template<class Shape>
void glm53_check_quant_output(const aiter_tensor_t& output,
                              const aiter_tensor_t& scales,
                              int device,
                              int64_t rows)
{
    AITER_CHECK(output.is_gpu() && output.device_id == device && output.is_contiguous() &&
                    output.dtype() == AITER_DTYPE_fp8 && output.dim() == 2 &&
                    output.size(0) == rows && output.size(1) == Shape::Hidden,
                "GLM-5 IQ2R quantized input must be FP8 [rows, hidden]");
    AITER_CHECK(scales.is_gpu() && scales.device_id == device && scales.is_contiguous() &&
                    scales.dtype() == AITER_DTYPE_u8 && scales.dim() == 2 &&
                    scales.size(0) == rows && scales.size(1) == Shape::Groups,
                "GLM-5 IQ2R input scales must be uint8 [rows, hidden / 32]");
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
    glm5_with_shape(input.size(1), [&](auto shape) {
        using Shape = decltype(shape);
        glm53_check_quant_output<Shape>(output, scales, device, kGlm53RouteSlots);

        HipDeviceGuard device_guard(device);
        hipLaunchKernelGGL(glm53_m1_route_quant_kernel<Shape>,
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
    });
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
    glm53_check_input(input, 1, 1024);  // M1 too: the decode path's M1 choice
    const int tokens     = static_cast<int>(input.size(0));
    const int64_t routes = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    glm53_check_routes({&topk_ids}, device, static_cast<int64_t>(tokens) * kGlm53TopK);
    glm53_check_routes({&gather_indices, &scatter_indices}, device, routes);
    glm5_with_shape(input.size(1), [&](auto shape) {
        using Shape = decltype(shape);
        constexpr int threads = glm53_sort_threads<Shape>();
        glm53_check_task_table(tasks, task_count, device, routes, 32, Shape::Experts);
        glm53_check_task_table(gate_tasks, gate_task_count, device, routes, 16, Shape::Experts);
        glm53_check_quant_output<Shape>(output, scales, device, tokens);

        HipDeviceGuard device_guard(device);
        hipLaunchKernelGGL(glm53_sort_quant_kernel<Shape>,
                           dim3(1 + (tokens * Shape::Groups + threads - 1) / threads),
                           dim3(threads),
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
    });
}

// Prefill front end for 2..4096 tokens. Route sort: per-chunk expert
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
                                       aiter_tensor_t& scratch)
{
    iq2r_check_gfx950();
    constexpr int kTaskRows = 64;
    const int device        = input.device_id;
    glm53_check_input(input, 2, 4096);
    const int tokens        = static_cast<int>(input.size(0));
    const int64_t routes    = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    glm53_check_routes({&topk_ids}, device, static_cast<int64_t>(tokens) * kGlm53TopK);
    glm53_check_routes({&gather_indices, &scatter_indices}, device, routes);
    const int chunks = static_cast<int>((routes + 255) / 256);
    AITER_CHECK(scratch.is_gpu() && scratch.device_id == device && scratch.is_contiguous() &&
                    scratch.dtype() == AITER_DTYPE_i32 &&
                    scratch.numel() >= static_cast<int64_t>(chunks) * 512 + 1024,
                "GLM-5.3 IQ2R sort scratch is too small");

    glm5_with_shape(input.size(1), [&](auto shape) {
        using Shape = decltype(shape);
        glm53_check_task_table(tasks, task_count, device, routes, kTaskRows, Shape::Experts);
        glm53_check_quant_output<Shape>(output, scales, device, tokens);

        HipDeviceGuard device_guard(device);
        const auto stream = getCurrentHIPStream();
        const auto* ids   = static_cast<const int32_t*>(topk_ids.data_ptr());
        auto* gather      = static_cast<int32_t*>(gather_indices.data_ptr());
        auto* scatter     = static_cast<int32_t*>(scatter_indices.data_ptr());
        auto* histogram   = static_cast<int32_t*>(scratch.data_ptr());
        const int count   = static_cast<int>(routes);
        hipLaunchKernelGGL(
            glm53_sort_histogram<Shape>, dim3(chunks), dim3(256), 0, stream, ids, scatter, histogram, count);
        // One block per bucket: the experts and the invalid routes.
        hipLaunchKernelGGL(
            glm53_sort_chunk_prefix, dim3(Shape::Experts + 1), dim3(512), 0, stream, histogram, chunks);
        hipLaunchKernelGGL(glm53_sort_expert_prefix<Shape>,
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
        hipLaunchKernelGGL(
            glm53_sort_scatter<Shape>, dim3(chunks), dim3(256), 0, stream, ids, gather, scatter, histogram, count);
        hipLaunchKernelGGL(glm53_quant_kernel<Shape>,
                           dim3((tokens * Shape::Groups + 255) / 256),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const opus::bf16_t*>(input.data_ptr()),
                           static_cast<opus::fp8_t*>(output.data_ptr()),
                           static_cast<uint8_t*>(scales.data_ptr()),
                           tokens,
                           static_cast<int>(input.stride(0)));
        HIP_CALL_LAUNCH(hipGetLastError());
    });
}

void iq2r_glm53_route_reduce_out(const aiter_tensor_t& route_output,
                                 const aiter_tensor_t& route_weights,
                                 const aiter_tensor_t& scatter_indices,
                                 aiter_tensor_t& output)
{
    iq2r_check_gfx950();
    const int device = output.device_id;
    AITER_CHECK(output.is_gpu() && output.dtype() == AITER_DTYPE_bf16 && output.dim() == 2 &&
                    output.is_contiguous(),
                "GLM-5 IQ2R reduce output must be contiguous BF16 [tokens, hidden]");
    const int tokens     = static_cast<int>(output.size(0));
    const int64_t routes = static_cast<int64_t>(tokens) * kGlm53RouteSlots;
    // [shards, routes, down rows] for kernel shards, else [routes, down rows].
    const int shards = route_output.dim() == 3 ? static_cast<int>(route_output.size(0)) : 1;
    AITER_CHECK(route_output.is_gpu() && route_output.device_id == device &&
                    route_output.dtype() == AITER_DTYPE_bf16 && route_output.is_contiguous() &&
                    (route_output.dim() == 2 || (route_output.dim() == 3 && shards >= 1)) &&
                    route_output.size(route_output.dim() - 2) == routes,
                "GLM-5 IQ2R route output must be contiguous BF16 [shards, tokens * 9, down rows]");
    AITER_CHECK(route_weights.is_gpu() && route_weights.device_id == device &&
                    route_weights.dtype() == AITER_DTYPE_fp32 && route_weights.is_contiguous() &&
                    route_weights.numel() == static_cast<int64_t>(tokens) * kGlm53TopK,
                "GLM-5.3 IQ2R route weights must be contiguous FP32 [tokens, 8]");
    glm53_check_routes({&scatter_indices}, device, routes);

    glm5_with_shape(output.size(1), [&](auto shape) {
        using Shape = decltype(shape);
        AITER_CHECK(route_output.size(route_output.dim() - 1) == Shape::DownRows,
                    "GLM-5 IQ2R route output must be [shards, tokens * 9, down rows]");
        HipDeviceGuard device_guard(device);
        hipLaunchKernelGGL(glm53_route_reduce_kernel<Shape>,
                           dim3(tokens * (Shape::Hidden / 512)),
                           dim3(64),
                           0,
                           getCurrentHIPStream(),
                           static_cast<const __hip_bfloat16*>(route_output.data_ptr()),
                           static_cast<const float*>(route_weights.data_ptr()),
                           static_cast<const int32_t*>(scatter_indices.data_ptr()),
                           static_cast<__hip_bfloat16*>(output.data_ptr()),
                           tokens,
                           shards);
        HIP_CALL_LAUNCH(hipGetLastError());
    });
}

void iq2r_glm53_shard_sum_out(const aiter_tensor_t& shard_output, aiter_tensor_t& output)
{
    iq2r_check_gfx950();
    AITER_CHECK(output.is_gpu() && output.dtype() == AITER_DTYPE_bf16 && output.dim() == 2 &&
                    output.is_contiguous(),
                "GLM-5 IQ2R shard sum output must be contiguous BF16 [tokens, hidden]");
    AITER_CHECK(shard_output.is_gpu() && shard_output.device_id == output.device_id &&
                    shard_output.dtype() == AITER_DTYPE_bf16 && shard_output.is_contiguous() &&
                    shard_output.dim() == 3 && shard_output.size(1) == output.size(0) &&
                    shard_output.size(2) == output.size(1),
                "GLM-5 IQ2R shard outputs must be contiguous BF16 [shards, tokens, hidden]");
    const int tokens = static_cast<int>(output.size(0));
    glm5_with_shape(output.size(1), [&](auto shape) {
        using Shape = decltype(shape);
        HipDeviceGuard device_guard(output.device_id);
        hipLaunchKernelGGL(glm53_shard_sum_kernel<Shape>,
                           dim3(tokens * (Shape::Hidden / 512)),
                           dim3(64),
                           0,
                           getCurrentHIPStream(),
                           static_cast<const __hip_bfloat16*>(shard_output.data_ptr()),
                           static_cast<__hip_bfloat16*>(output.data_ptr()),
                           tokens,
                           static_cast<int>(shard_output.size(0)));
        HIP_CALL_LAUNCH(hipGetLastError());
    });
}

} // namespace aiter
