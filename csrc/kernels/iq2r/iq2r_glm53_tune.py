# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tune GLM-5 IQ2R MoE launch choices per token count.

Covers each model shape of :data:`aiter.iq2r_glm53.SHAPES` (GLM-5.3: hidden
6144, 256 experts; GLM-5.3-Flash: hidden 4096, 288 experts, clamped SwiGLU),
picked by a row's ``model_dim``. Reads shapes from ``aiter/configs/iq2r_glm53_untuned.csv``, checks and times
every candidate (gate kernel and grid, down kernel and grid, prefill down
chunks) on synthetic packed weights on the current GPU, and writes the
winner to the tuned CSV read by :func:`aiter.iq2r_glm53.iq2r_glm53_config`.
``--select latency`` keeps the lowest ``us``. ``--select power`` keeps the
lowest ``us * package watts``.

    python3 csrc/kernels/iq2r/iq2r_glm53_tune.py               # untuned shapes
    python3 csrc/kernels/iq2r/iq2r_glm53_tune.py --all         # retune them all
    python3 csrc/kernels/iq2r/iq2r_glm53_tune.py --run_config aiter/configs/iq2r_glm53_tuned.csv

Candidates are timed by CUDA graph replay, as serving runs decode batches.
Each call in the graph reads its own copy of the layer with its own routing,
and one replay reads at least ``ROTATE_BYTES`` of expert weights, so every
call starts with its experts out of the 256 MB MALL, as in serving, where the
other layers run between two calls to one layer.
"""

from __future__ import annotations

import functools
import itertools
import math
import os
from types import SimpleNamespace
from typing import Any, ClassVar

import pandas as pd
import torch

import aiter.iq2r_glm53 as glm53
from aiter.iq2r_glm53 import (
    GLM53,
    MAX_DECODE_TOKENS,
    SHAPES,
    TOPK,
    IQ2RGlm5Shape,
    IQ2RGlm53Config,
    IQ2RGlm53Shared,
    IQ2RGlm53Workspace,
    _mxfp8_quantize,
    iq2r_glm5_shape,
    iq2r_glm53_dequantize_shared,
    iq2r_glm53_moe_out,
    iq2r_glm53_pack_shared,
    iq2r_glm53_pack_v2,
    iq2r_glm53_slice_layer,
)
from aiter.jit import core
from aiter.ops.iq2r_v2 import (
    IQ2R_V2_LEVELS_C4,
    iq2r_v2_encode,
    iq2r_v2_gains,
    iq2r_v2_materialize,
    iq2r_v2_seed_codebook,
    iq2r_v2_write_auxiliary,
    iq2r_v2_write_data,
)
from aiter.utility.base_tuner import TunerCommon

CONFIG_ENV = "AITER_CONFIG_IQ2R_GLM53"
KEYS = [
    "gfx",
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "codebook",
    "shared",
]
RESULTS = ["gate_kernel", "gate_grid", "down_kernel", "down_grid", "down_chunks", "us"]
ROTATE_BYTES = 1 << 30  # expert weights read per graph replay: 4x the MALL


def synthetic_weights(
    intermediate_size: int,
    device: str,
    entries: int = 512,
    shape: IQ2RGlm5Shape = GLM53,
):
    """Three encoded random experts tiled over all of ``shape``'s, with their
    dense weights, for a 512- or 1,024-entry codebook.

    Returns ``(packed, gate, down, pick)``: expert ``e`` uses ``gate[pick[e]]``.
    """
    levels = IQ2R_V2_LEVELS_C4
    codebook = iq2r_v2_seed_codebook(device, entries)

    def matrix(n: int, k: int, interleaved: bool):
        records, dense = [], []
        for _ in range(3):
            weight = torch.randn((n, k), device=device) * 0.02
            enc = iq2r_v2_encode(
                weight, torch.ones((k,), device=device), codebook, levels
            )
            gains = iq2r_v2_gains(
                weight, enc.reconstruction, 0.98, interleaved=interleaved
            )
            data = iq2r_v2_write_data(
                enc.indices, enc.negative, enc.levels, levels, entries
            )
            aux = iq2r_v2_write_auxiliary(codebook[None], enc.d, gains)
            records.append((data, aux))
            dense.append(
                iq2r_v2_materialize(data, aux, n, k, levels, codebook_entries=entries)
            )
        data, aux = (torch.stack(parts)[pick] for parts in zip(*records))
        return data, aux, dense

    pick = torch.arange(shape.experts, device=device) % 3
    gate, gate_aux, gate_dense = matrix(2 * intermediate_size, shape.hidden, True)
    down, down_aux, down_dense = matrix(shape.hidden, intermediate_size, False)
    packed = iq2r_glm53_pack_v2(
        gate, gate_aux, down, down_aux, intermediate_size=intermediate_size, shape=shape
    )
    return packed, gate_dense, down_dense, pick


def routing(tokens: int, device: str, experts: int = GLM53.experts):
    """Random top-8 routes over the ``experts`` routed experts.

    Every route weighs at least 0.5, so a dropped route fails the check.
    """
    ids = torch.rand((tokens, experts), device=device).topk(TOPK).indices
    weights = 0.5 + 0.5 * torch.rand((tokens, TOPK), device=device)
    return weights, ids.to(torch.int32).contiguous()


def mxfp8(values: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize to MXFP8 E4M3 with one E8M0 scale per 32 values."""
    blocks = values.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127))
    scale = torch.exp2(exponent)
    quantized = (blocks / scale).to(torch.float8_e4m3fn).float() * scale
    return quantized.flatten(-2)


def swiglu(gate, up, limit=None):
    """SiLU(gate) * up; GLM-5.3-Flash clamps gate at ``limit`` and up to +-``limit``."""
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return torch.nn.functional.silu(gate) * up


def dense_reference(hidden, topk_weights, topk_ids, gate, down, pick, limit=None):
    """MXFP8 activations, the SwiGLU in BF16, BF16 route outputs (FP32 sum)."""
    a1 = mxfp8(hidden)
    output = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    route_expert = pick[topk_ids.long()]
    for expert, (gate_weight, down_weight) in enumerate(zip(gate, down)):
        weight = (topk_weights * (route_expert == expert)).sum(dim=-1, keepdim=True)
        gate_up = a1 @ gate_weight.T
        act = swiglu(gate_up[:, 0::2], gate_up[:, 1::2], limit).to(torch.bfloat16)
        route = (mxfp8(act) @ down_weight.T).to(torch.bfloat16)
        output += weight * route.float()
    return output


def synthetic_shared(
    intermediate_size: int, device: str, shape: IQ2RGlm5Shape = GLM53
):
    """A random shared expert: (packed, exact FP32 gate, up, down)."""
    hidden = shape.hidden
    weights = [
        torch.randn(size, device=device) * 0.02
        for size in (
            (intermediate_size, hidden),
            (intermediate_size, hidden),
            (hidden, intermediate_size),
        )
    ]
    exact = [iq2r_glm53_dequantize_shared(*_mxfp8_quantize(w)) for w in weights]
    return iq2r_glm53_pack_shared(*weights, shape=shape), exact


def shared_reference(hidden, gate, up, down, limit=None):
    """The fused shared expert: MXFP8 activations, the SwiGLU in BF16."""
    a1 = mxfp8(hidden)
    act = swiglu(a1 @ gate.T, a1 @ up.T, limit).to(torch.bfloat16)
    return (mxfp8(act) @ down.T).to(torch.bfloat16).float()


def dense_mismatch(out: torch.Tensor, expected: torch.Tensor) -> str | None:
    """Why ``out`` fails the op_test's bounds against the dense reference, or None.

    The intermediate is requantized to FP8, so the bounds allow for neighbouring
    FP8 values; the element-wise check against other candidates is the tight one.
    """
    if not torch.isfinite(out).all():
        return "non-finite output"
    out = out.float()
    rmse = ((out - expected).square().mean() / expected.square().mean()).sqrt().item()
    cosine = torch.nn.functional.cosine_similarity(
        out.flatten(), expected.flatten(), dim=0
    ).item()
    if rmse < 3e-2 and cosine > 0.9995:
        return None
    return f"relative RMSE {rmse:.3g}, cosine {cosine:.5f} against the dense reference"


def poison(output, workspace) -> None:
    """NaN-fill every buffer a launch writes, so a candidate that skips part of
    one cannot pass with an earlier candidate's values."""
    output.fill_(float("nan"))
    workspace.route_output.fill_(float("nan"))
    workspace.shared_act.fill_(float("nan"))
    for values, scales in (
        (workspace.route_input_fp8, workspace.route_input_scales),
        (workspace.intermediate_fp8, workspace.intermediate_scales),
    ):
        values.view(torch.uint8).fill_(0x7F)  # E4M3 NaN
        scales.fill_(255)  # E8M0 NaN


def candidates(tokens: int, intermediate_size: int, shared: bool = False):
    tp8 = intermediate_size == 256
    down_kernels = ("ordered", "single") if tp8 else ("single", "single2")
    if intermediate_size > glm53.SHARD_INTERMEDIATE:
        # Several kernel shards: the fused downs too.
        down_kernels += ("single_fused", "single2_fused")
    if tokens == 1:
        # The M1 kernels, or M1 through the decode path (gate "decode_m1").
        yield IQ2RGlm53Config("nobarrier", 2, "route9", 4, 1)
        downs = [("route9", 4)] + list(itertools.product(down_kernels, (2, 4, 8)))
        for grid, (down, down_grid) in itertools.product((1, 2, 4), downs):
            yield IQ2RGlm53Config("decode_m1", grid, down, down_grid, 1)
        return
    if tokens <= MAX_DECODE_TOKENS:
        downs = [("route9", 4)] if tokens in (2, 4) else []
        downs += list(itertools.product(down_kernels, (2, 4, 8)))
        for gate, grid in itertools.product(("nobarrier",), (1, 2, 4)):
            for down, down_grid in downs:
                yield IQ2RGlm53Config(gate, grid, down, down_grid, 1)
    if tokens > 16 and not shared:
        for grid, chunks in itertools.product((1, 2, 4), (1, 2)):
            yield IQ2RGlm53Config("prefill", grid, "prefill", 0, chunks)


def _label(
    tokens: int,
    intermediate_size: int,
    entries: int,
    shared: int = 0,
    model: IQ2RGlm5Shape = GLM53,
) -> str:
    label = f"M={tokens} I={intermediate_size}"
    label = label if model == GLM53 else f"{model.name} {label}"
    label = label if entries == 512 else f"{label} C={entries}"
    return f"{label} +shared" if shared else label


def capture_graph(calls):
    """A CUDA graph that runs ``calls`` in turn.

    Serving captures decode batches, so timing and power both replay this
    graph and exclude host launch overhead (several launches on the prefill
    path).
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls:
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    return graph


def time_us(calls, warmup: int, iters: int) -> float:
    """Time per call of a CUDA graph that runs ``calls`` in turn."""
    return time_graph(capture_graph(calls), len(calls), warmup, iters)


def time_graph(graph, calls_per_replay: int, warmup: int, iters: int) -> float:
    """Time per call; the graph is replayed until at least ``iters`` calls ran."""
    for _ in range(-(-warmup // calls_per_replay)):
        graph.replay()
    replays = -(-iters // calls_per_replay)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (replays * calls_per_replay)


class IQ2RGlm53Tuner(TunerCommon):
    SUPPORTS_POWER_SELECT = True

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **TunerCommon.ARG_DEFAULTS,
        "untune_file": f"{core.AITER_ROOT_DIR}/aiter/configs/iq2r_glm53_untuned.csv",
        "tune_file": f"{core.AITER_CONFIG_IQ2R_GLM53}",
        "config_env_name": CONFIG_ENV,
        "warmup": 50,  # calls
        "iters": 500,  # calls
    }

    def __init__(self):
        super().__init__("iq2r_glm53_tuned", KEYS, RESULTS, __doc__.splitlines()[0])
        self._layer_key = None  # (shape, intermediate, entries) of self._layers
        self._layers = []  # copies of one synthetic packed layer
        self._dense = None  # (gate, down, pick) of the layer
        self._weight_bytes = (
            {}
        )  # (shape, tokens, intermediate, entries) -> expert bytes per call
        self._shared = (
            {}
        )  # (shape, intermediate) -> (copies of the packed shared expert, exact weights)

    def _setup_specific_arguments(self):
        pass

    def pre_process(self, args):
        if args.all:
            self.get_retune_gemm_list(args)
        else:
            shapes = self.get_untuned_gemm_list(args.untune_file)
            shapes = shapes[
                (shapes.gfx == self.get_gfx()) & (shapes.cu_num == self.get_cu_num())
            ]
            self.tunedf = self.get_tuned_gemm_list(self.get_out_file(args.tune_file))
            tuned = set(self.tunedf[self.keys].itertuples(index=False, name=None))
            new = [
                key not in tuned
                for key in shapes[self.keys].itertuples(index=False, name=None)
            ]
            self.untunedf = shapes.loc[new, self.keys].reset_index(drop=True)
        supported = {(shape.hidden, shape.experts) for shape in SHAPES}
        unsupported = (
            ~pd.Series(
                list(zip(self.untunedf.model_dim, self.untunedf.expert)),
                index=self.untunedf.index,
                dtype=object,
            ).isin(supported)
            | (self.untunedf.topk != TOPK)
            | ~self.untunedf.inter_dim.isin(glm53.RANK_INTERMEDIATE_SIZES)
            | ~self.untunedf.codebook.isin([512, 1024])
            | ~self.untunedf.shared.isin([0, 1])
            | ((self.untunedf.shared == 1) & (self.untunedf.token > MAX_DECODE_TOKENS))
        )
        if unsupported.any():
            raise ValueError(
                "the GLM-5 IQ2R tuner covers (model_dim, expert) "
                f"{sorted(supported)}, top-8, "
                f"inter_dim {glm53.RANK_INTERMEDIATE_SIZES}, codebooks of 512 or 1024 "
                f"and the shared expert (0/1) up to {MAX_DECODE_TOKENS} tokens"
            )

    def _layer(
        self,
        intermediate_size: int,
        entries: int,
        copies: int = 1,
        model: IQ2RGlm5Shape = GLM53,
    ):
        """The first ``copies`` copies of the synthetic layer for one model
        shape, width and codebook."""
        if (model, intermediate_size, entries) != self._layer_key:
            self._layers, self._dense = [], None
            torch.cuda.empty_cache()
            torch.manual_seed(0)
            packed, gate, down, pick = synthetic_weights(
                intermediate_size, "cuda", entries, model
            )
            if intermediate_size > glm53.SHARD_INTERMEDIATE:
                # A wide rank (TP1, TP2) runs stacked 512-wide kernel shards.
                packed = tuple(
                    iq2r_glm53_slice_layer(
                        name, t, 0, intermediate_size, intermediate_size, entries, model
                    )
                    for name, t in zip(("gate", "gate_aux", "down", "down_aux"), packed)
                )
            self._layer_key = (model, intermediate_size, entries)
            self._layers, self._dense = [packed], (gate, down, pick)
        while len(self._layers) < copies:
            self._layers.append(tuple(t.clone() for t in self._layers[0]))
        return self._layers[:copies]

    def _shared_copies(
        self, intermediate_size: int, copies: int, model: IQ2RGlm5Shape = GLM53
    ):
        """``copies`` copies of one packed shared expert (rotated like the layers)."""
        key = (model, intermediate_size)
        if key not in self._shared:
            packed, exact = synthetic_shared(intermediate_size, "cuda", model)
            self._shared = {key: ([packed], exact)}  # one width at a time
        pool, exact = self._shared[key]
        while len(pool) < copies:
            pool.append(
                IQ2RGlm53Shared(
                    *(
                        t.clone()
                        for t in (
                            pool[0].gate,
                            pool[0].gate_scales,
                            pool[0].down,
                            pool[0].down_scales,
                        )
                    ),
                    shape=model,
                )
            )
        return pool[:copies], exact

    def _shape(
        self,
        tokens: int,
        intermediate_size: int,
        entries: int = 512,
        shared: int = 0,
        model: IQ2RGlm5Shape = GLM53,
    ):
        """Inputs, dense reference and rotated calls for one shape."""
        (packed,) = self._layer(intermediate_size, entries, model=model)
        hidden = torch.randn(
            (tokens, model.hidden), dtype=torch.bfloat16, device="cuda"
        )
        routes = [routing(tokens, "cuda", model.experts)]
        expert_bytes = sum(t.nbytes for t in packed) // model.experts
        read = [routes[0][1].unique().numel() * expert_bytes]
        while sum(read) < ROTATE_BYTES:
            routes.append(routing(tokens, "cuda", model.experts))
            read.append(routes[-1][1].unique().numel() * expert_bytes)
        self._weight_bytes[(model, tokens, intermediate_size, entries)] = sum(
            read
        ) / len(read)
        layers = self._layer(intermediate_size, entries, len(routes), model)
        weights, ids = routes[0]
        limit = model.swiglu_limit
        expected = dense_reference(hidden, weights, ids, *self._dense, limit)
        shareds = [None] * len(routes)
        if shared:
            shareds, exact = self._shared_copies(intermediate_size, len(routes), model)
            expected = expected + shared_reference(hidden, *exact, limit)
        return SimpleNamespace(
            hidden=hidden,
            weights=weights,
            ids=ids,
            packed=packed,
            shared=shareds[0],
            output=torch.empty_like(hidden),
            workspace=IQ2RGlm53Workspace.allocate(
                tokens, intermediate_size, device="cuda", shape=model
            ),
            expected=expected,
            calls=[
                (layer, *route, s) for layer, route, s in zip(layers, routes, shareds)
            ],
        )

    @staticmethod
    def _run(shape, config, layer, weights, ids, shared=None):
        iq2r_glm53_moe_out(
            shape.hidden,
            *layer,
            weights,
            ids,
            shape.output,
            shape.workspace,
            config,
            shared=shared,
        )

    def _time(self, shape, config, args) -> float:
        calls = [functools.partial(self._run, shape, config, *c) for c in shape.calls]
        return time_us(calls, args.warmup, args.iters)

    def tune(self, untunedf, tunedf, args):
        results = []
        for key in untunedf[self.keys].itertuples(index=False, name=None):
            tokens, intermediate_size, entries = int(key[2]), int(key[4]), int(key[7])
            shared, model = int(key[8]), iq2r_glm5_shape(int(key[3]))
            shape = self._shape(tokens, intermediate_size, entries, shared, model)
            label = _label(tokens, intermediate_size, entries, shared, model)
            # Every candidate must match the dense reference, and match
            # element-wise the first candidate that did (down variants may sum
            # the eight routes in a different order).
            reference = None
            tolerance = 0.0
            for config in candidates(tokens, intermediate_size, bool(shared)):
                info = (key, *(getattr(config, f) for f in RESULTS[:-1]))
                poison(shape.output, shape.workspace)
                try:
                    self._run(
                        shape,
                        config,
                        shape.packed,
                        shape.weights,
                        shape.ids,
                        shape.shared,
                    )
                    torch.cuda.synchronize()
                    problem = dense_mismatch(shape.output, shape.expected)
                except (RuntimeError, ValueError) as error:
                    problem = str(error)
                if (
                    problem is None
                    and reference is not None
                    and not torch.allclose(
                        shape.output, reference, rtol=1e-2, atol=tolerance
                    )
                ):
                    problem = "differs from the first matching candidate"
                if problem is not None:
                    print(f"{label} {self.getKernelName(config)}: skipped, {problem}")
                    results.append((info, self.INVALID_TIME, self.INVLAID_ERR_RATIO))
                    continue
                if reference is None:
                    reference = shape.output.clone()
                    tolerance = 1e-2 * reference.float().abs().max().item()
                calls = [
                    functools.partial(self._run, shape, config, *call)
                    for call in shape.calls
                ]
                graph = capture_graph(calls)
                us = time_graph(graph, len(calls), args.warmup, args.iters)
                tflops, tbps = self.calculate((info, us, 0.0))
                from aiter.utility.tune_result import TuneResult

                watts = self.policy_for(args).measure(
                    graph.replay, kernel_us=us * len(calls)
                )
                del graph
                watt_text = (
                    f", {watts:.1f} W" if math.isfinite(watts) and watts > 0 else ""
                )
                print(
                    f"{label} {self.getKernelName(config)}: {us:.2f} us, "
                    f"{tflops:.1f} TFLOPS, {tbps:.2f} TB/s{watt_text}"
                )
                results.append(TuneResult(info, us, 0.0, watts))
            del shape
        return results

    def getKernelName(self, kernel_id):
        """Readable name of an :class:`IQ2RGlm53Config`."""
        config = kernel_id
        if config.gate_kernel == "prefill":
            return f"prefill gate/{config.gate_grid}, {config.down_chunks} chunk(s)"
        return (
            f"{config.gate_kernel} gate/{config.gate_grid}, "
            f"{config.down_kernel} down/{config.down_grid}"
        )

    def calculate(self, results, inbpe=2, outbpe=2):
        """TFLOPS and TB/s; bytes are the experts' weights each call reads
        (averaged over the rotation) plus the BF16 input and output."""
        info, us, _ = results
        tokens, intermediate_size = int(info[0][2]), int(info[0][4])
        entries, model = int(info[0][7]), iq2r_glm5_shape(int(info[0][3]))
        if us <= 0:
            return 0.0, 0.0
        flops = 6 * tokens * TOPK * model.hidden * intermediate_size
        nbytes = self._weight_bytes.get(
            (model, tokens, intermediate_size, entries), 0
        ) + (tokens * model.hidden * (inbpe + outbpe))
        return flops / us / 1e6, nbytes / us / 1e6

    def result_to_df(self, rets):
        rows = [(*key, *choice, round(us, 2)) for (key, *choice), us, _ in rets]
        return pd.DataFrame(rows, columns=self.columns)

    def result_to_csv(self, results, file, concat=False):
        failed = results.us == self.INVALID_TIME
        self.failed = pd.concat([self.failed, results[failed]], ignore_index=True)
        self.success = pd.concat([self.success, results[~failed]], ignore_index=True)
        tuned = self.update_tunedf(self.get_tuned_gemm_list(file), results[~failed])
        tuned.to_csv(file, index=False)

    def _run_lookup(
        self,
        tokens: int,
        intermediate_size: int,
        entries: int,
        shared: int,
        args,
        model: IQ2RGlm5Shape = GLM53,
    ):
        """Check and time the launch choice the CSV lookup makes."""
        try:
            shape = self._shape(tokens, intermediate_size, entries, shared, model)
            poison(shape.output, shape.workspace)
            self._run(shape, None, shape.packed, shape.weights, shape.ids, shape.shared)
            problem = dense_mismatch(shape.output, shape.expected)
            us = self._time(shape, None, args)
        except (RuntimeError, ValueError) as error:
            return self.INVALID_TIME, f"error: {error}"
        return us, "ok" if problem is None else f"mismatch: {problem}"

    def run_config(self, args):
        results = []
        for key in self.untunedf[self.keys].itertuples(index=False, name=None):
            tokens, intermediate_size, entries = int(key[2]), int(key[4]), int(key[7])
            shared, model = int(key[8]), iq2r_glm5_shape(int(key[3]))
            label = _label(tokens, intermediate_size, entries, shared, model)
            us, status = self._run_lookup(
                tokens, intermediate_size, entries, shared, args, model
            )
            config = glm53.iq2r_glm53_config(
                tokens, intermediate_size, entries, bool(shared), model
            )
            print(f"{label} {self.getKernelName(config)}: {us:.2f} us, {status}")
            results.append({"shape": label, "e2e_us": us, "status": status})
        return results

    def _clear_op_caches(self):
        core.AITER_CONFIGS.get_config_file.cache_clear()
        glm53.iq2r_glm53_config.cache_clear()
        glm53._TUNED.clear()

    def _set_config_env_for_run_config(self, args, config_file=None):
        """Point the lookup at ``config_file``. The CSV is read in Python, so
        unlike the base class this rebuilds no JIT module."""
        old_val = os.environ.get(CONFIG_ENV)
        os.environ[CONFIG_ENV] = config_file or self.get_out_file(args.tune_file)
        self._clear_op_caches()
        return old_val, core.AITER_REBUILD

    def _restore_config_env(self, env_name, old_val, old_rebuild=0):
        super()._restore_config_env(env_name, old_val, old_rebuild)
        self._clear_op_caches()


if __name__ == "__main__":
    tuner = IQ2RGlm53Tuner()
    tuner.run(tuner.parse_args())
