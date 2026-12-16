// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "rmsnorm_quant.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    RMSNORM_QUANT_PYBIND;
    m.def("add_rmsnorm_permuted_fp8",
          &aiter::add_rmsnorm_permuted_fp8,
          py::arg("q"), py::arg("scale"), py::arg("norm"), py::arg("input"),
          py::arg("residual_in"), py::arg("residual_out"), py::arg("weight"),
          py::arg("order"), py::arg("epsilon"));
    m.def("add_rmsnorm_permuted",
          &aiter::add_rmsnorm_permuted,
          py::arg("out"), py::arg("input"), py::arg("residual_in"), py::arg("residual_out"),
          py::arg("weight"), py::arg("order"), py::arg("epsilon"));
}
