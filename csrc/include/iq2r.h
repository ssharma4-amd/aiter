// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "aiter_tensor.h"
#include <optional>

namespace aiter {

// Raises unless the current GPU is gfx950; the IQ2R kernels are built for gfx950 only.
void iq2r_check_gfx950();

// GLM-5.3 IQ2R-v2 packed MoE (6144 hidden, 256 routed experts, top-8). TP4
// and TP8 are selected by the packed weight shapes. The decode paths (M <= 1024)
// can run the MXFP8 shared expert as route slot 8; empty shared tensors leave
// it out.
enum Glm53GateKernel : int64_t
{
    kGlm53GateDecodeNoBarrier  = 1,
    kGlm53GatePrefill          = 2,
};

enum Glm53DownKernel : int64_t
{
    kGlm53DownOrdered = 1,
    kGlm53DownSingle  = 2,
    // TP4 single built for two workgroups per CU (more VGPRs per wave)
    kGlm53DownSingle2 = 3,
    // TP4 signed decode using the gate's M16 tasks and one block per output tile.
    kGlm53DownGateTasks = 4,
};

void iq2r_glm53_m1_route_quant_out(const aiter_tensor_t& input,
                                   const aiter_tensor_t& topk_ids,
                                   aiter_tensor_t& scatter_indices,
                                   aiter_tensor_t& tasks,
                                   aiter_tensor_t& task_count,
                                   aiter_tensor_t& output,
                                   aiter_tensor_t& scales,
                                   int64_t shared);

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
    std::optional<aiter_tensor_t> num_valid_rows);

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
                               int64_t shared);

void iq2r_glm53_prefill_sort_quant_out(const aiter_tensor_t& input,
                                       const aiter_tensor_t& topk_ids,
                                       aiter_tensor_t& gather_indices,
                                       aiter_tensor_t& scatter_indices,
                                       aiter_tensor_t& tasks,
                                       aiter_tensor_t& task_count,
                                       aiter_tensor_t& output,
                                       aiter_tensor_t& scales,
                                       aiter_tensor_t& scratch,
                                       bool compact = false);

void iq2r_glm53_route_reduce_out(const aiter_tensor_t& route_output,
                                 const aiter_tensor_t& route_weights,
                                 const aiter_tensor_t& scatter_indices,
                                 aiter_tensor_t& output);

void iq2r_glm53_gate_m1_out(const aiter_tensor_t& activations,
                            const aiter_tensor_t& scales,
                            const aiter_tensor_t& data,
                            const aiter_tensor_t& auxiliary,
                            const aiter_tensor_t& tasks,
                            const aiter_tensor_t& task_count,
                            aiter_tensor_t& output,
                            aiter_tensor_t& output_scales,
                            const aiter_tensor_t& shared_gate,
                            const aiter_tensor_t& shared_gate_scales,
                            aiter_tensor_t& shared_act);

void iq2r_glm53_gate_out(const aiter_tensor_t& activations,
                         const aiter_tensor_t& scales,
                         const aiter_tensor_t& data,
                         const aiter_tensor_t& auxiliary,
                         const aiter_tensor_t& tasks,
                         const aiter_tensor_t& task_count,
                         const aiter_tensor_t& gather,
                         aiter_tensor_t& output,
                         aiter_tensor_t& output_scales,
                         int64_t kernel,
                         int64_t grid_multiplier,
                         const aiter_tensor_t& shared_gate,
                         const aiter_tensor_t& shared_gate_scales,
                         aiter_tensor_t& shared_act);

void iq2r_glm53_down_out(const aiter_tensor_t& activations,
                         const aiter_tensor_t& scales,
                         const aiter_tensor_t& data,
                         const aiter_tensor_t& auxiliary,
                         const aiter_tensor_t& tasks,
                         const aiter_tensor_t& task_count,
                         aiter_tensor_t& output,
                         int64_t kernel,
                         int64_t grid_multiplier,
                         const aiter_tensor_t& scatter,
                         const aiter_tensor_t& shared_down,
                         const aiter_tensor_t& shared_down_scales,
                         const aiter_tensor_t& shared_act);

void iq2r_glm53_down_route9_out(const aiter_tensor_t& activations,
                                const aiter_tensor_t& scales,
                                const aiter_tensor_t& data,
                                const aiter_tensor_t& auxiliary,
                                const aiter_tensor_t& expert_ids,
                                const aiter_tensor_t& scatter,
                                const aiter_tensor_t& route_weights,
                                aiter_tensor_t& output,
                                const aiter_tensor_t& shared_down,
                                const aiter_tensor_t& shared_down_scales,
                                const aiter_tensor_t& shared_act);

void iq2r_glm53_down_reduce_out(const aiter_tensor_t& activations,
                                const aiter_tensor_t& scales,
                                const aiter_tensor_t& data,
                                const aiter_tensor_t& auxiliary,
                                const aiter_tensor_t& tasks,
                                const aiter_tensor_t& task_count,
                                aiter_tensor_t& route_output,
                                const aiter_tensor_t& scatter,
                                const aiter_tensor_t& route_weights,
                                aiter_tensor_t& output,
                                int64_t chunks);

void iq2r_glm53_down_reduce_add_out(const aiter_tensor_t& activations,
                                const aiter_tensor_t& scales,
                                const aiter_tensor_t& data,
                                const aiter_tensor_t& auxiliary,
                                const aiter_tensor_t& tasks,
                                const aiter_tensor_t& task_count,
                                aiter_tensor_t& route_output,
                                const aiter_tensor_t& scatter,
                                const aiter_tensor_t& route_weights,
                                aiter_tensor_t& output,
                                int64_t chunks,
                                const aiter_tensor_t& shared_add);

void iq2r_glm53_down_reduce_add_ordered_out(const aiter_tensor_t& activations,
                                const aiter_tensor_t& scales,
                                const aiter_tensor_t& data,
                                const aiter_tensor_t& auxiliary,
                                const aiter_tensor_t& tasks,
                                const aiter_tensor_t& task_count,
                                aiter_tensor_t& route_output,
                                const aiter_tensor_t& scatter,
                                const aiter_tensor_t& route_weights,
                                aiter_tensor_t& output,
                                int64_t chunks,
                                const aiter_tensor_t& shared_add,
                                const aiter_tensor_t& output_order);

void iq2r_glm53_down_reduce_columns_out(const aiter_tensor_t& activations,
                                const aiter_tensor_t& scales,
                                const aiter_tensor_t& data,
                                const aiter_tensor_t& auxiliary,
                                const aiter_tensor_t& tasks,
                                const aiter_tensor_t& task_count,
                                aiter_tensor_t& route_output,
                                const aiter_tensor_t& scatter,
                                const aiter_tensor_t& route_weights,
                                aiter_tensor_t& output,
                                int64_t chunks,
                                const aiter_tensor_t& shared_add,
                                const aiter_tensor_t& output_order,
                                int64_t first_chunk,
                                int64_t end_chunk);

void iq2r_glm53_norm_halves_out(aiter_tensor_t& output,
                                 aiter_tensor_t& residual_out,
                                 const aiter_tensor_t& input,
                                 const aiter_tensor_t& residual,
                                 const aiter_tensor_t& weight,
                                 double epsilon);

} // namespace aiter
