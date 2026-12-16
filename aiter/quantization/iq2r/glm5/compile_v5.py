# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the GLM-5.3 IQ2R-v5 checkpoint (Split 4-D 6-bit + 7-bit parity signs, 2.53 b/w).

Inputs:
  --model-dir        GLM-5.3 block-FP8 checkpoint (the source weights).
  --base-dir         A glm53-packed-v3 (1,024-entry IQ2R-v2) checkpoint whose
                     ``d`` and group levels seed the encode (the shipped v5 used
                     GLM-5.3-IQ2Rv4-down: v4 recipe on gate/up and down).
  --hessian-dir      Layer Hessians for gate/up (``calibrate --hessian-dir``:
                     hessian-layer-LLLL.pt with "all" and "decision"),
                     H = H_all / tr + H_decision / tr.
  --down-hessian-dir Per-expert down-input Hessians: hdown-L{L}.pt with
                     "H" [256, 2048, 2048] (router-weighted, mean diagonal 1).

Steps (each process encodes on its first visible GPU; select it with
HIP_VISIBLE_DEVICES and split the layers with --worker/--num-workers):

    python3 -m aiter.quantization.iq2r.glm5.compile_v5 encode --model-dir $FP8 \\
        --base-dir $V4 --hessian-dir $H --down-hessian-dir $HD --encode-dir $ENC \\
        --worker $i --num-workers 8
    python3 -m aiter.quantization.iq2r.glm5.compile_v5 pack --encode-dir $ENC \\
        --output-dir $OUT --worker $i --num-workers 8
    python3 -m aiter.quantization.iq2r.glm5.compile_v5 setup --base-dir $V4 --output-dir $OUT

``encode`` writes one compact file per layer, ENC/layer-LLLL.safetensors:
{gu,dn}_book [256, 64, 4] u8 (E4M3), _idx [256, N, K/4] u8, _sgn [256, N, K/8]
u8 (even parity per byte), _lev [256, N, K/32] u8, _d [256, N, K/256] u8
(E8M0), _g [256, 2] f32. ``pack`` turns each into the packed v5 layer files;
``setup`` links (or copies across filesystems) the base's non-expert files,
writes config.json with the v5 layout, and recomputes ``total_size`` in
``model.safetensors.index.json`` when all shards are present (run ``setup``
after ``pack``). ``verify`` re-encodes a few experts of one layer and compares
them with an existing encode file, tensor by tensor.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from aiter.iq2r_glm53 import iq2r_glm53_unpack_v2
from aiter.ops import iq2r_v2 as V
from aiter.ops.iq2r_v5 import iq2r_v5_pack_matrix
from aiter.quantization.iq2r.glm5 import compile as CP
from aiter.quantization.iq2r.glm5.split4d import (
    LEVELS,
    check_parity,
    encode_split4d,
    ldlq_factor_4,
    pack_signs,
)

LAYOUT = "glm53-packed-v5"
FORMAT = "iq2r-64x4-parity7-c4e4q-e8m0d256-native-v5"
EXPERTS = 256
INTERMEDIATE = 2048
HIDDEN = 6144
BASE_ENTRIES = 1024
TARGET_GAIN = 0.98
MOE_LAYERS = range(3, 78)
_KEYS = ("book", "idx", "sgn", "lev", "d", "g")


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class _Source:
    """Block-FP8 expert weights of the source checkpoint, dequantized on ``device``."""

    def __init__(self, model_dir: Path, device: str):
        self.dir = model_dir
        with open(model_dir / "model.safetensors.index.json") as f:
            self.map = json.load(f)["weight_map"]
        self.files: dict[str, object] = {}
        self.device = device

    def get(self, layer: int, expert: int, proj: str) -> torch.Tensor:
        out = []
        for suffix in ("weight", "weight_scale_inv"):
            key = f"model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.{suffix}"
            name = self.map[key]
            if name not in self.files:
                if len(self.files) > 8:
                    self.files.clear()
                self.files[name] = safe_open(self.dir / name, "pt", device="cpu")
            out.append(self.files[name].get_tensor(key))
        return CP.dequantize_block_fp8(
            out[0], out[1], block_n=128, block_k=128, device=self.device
        ).float()


def _gate_up_factor(hessian_dir: Path, layer: int, device: str):
    p = torch.load(
        hessian_dir / f"hessian-layer-{layer:04d}.pt",
        map_location=device,
        weights_only=True,
    )
    h = (
        p["all"].double() / p["all"].double().trace()
        + p["decision"].double() / p["decision"].double().trace()
    ).float()
    return ldlq_factor_4(h)


def _base_records(base_dir: Path, layer: int, device: str):
    """Canonical IQ2R-v2 records (gate_up data/aux, down data/aux) of the base layer."""
    tensors = []
    for projection, part in (("gate_up", "gate-up"), ("down", "down")):
        with safe_open(
            base_dir / f"iq2r-layer-{layer:04d}-{part}.safetensors", "pt", device="cpu"
        ) as f:
            keys = CP.iq2r_compiled_tensor_keys(layer, projection)
            tensors += [
                f.get_tensor(keys["data"]).to(device),
                f.get_tensor(keys["auxiliary"]).to(device),
            ]
    return iq2r_glm53_unpack_v2(*tensors, intermediate_size=INTERMEDIATE, levels=LEVELS)


def _encode_expert(src, base, u_gu, inv_gu, hdown, layer, expert, device):
    """Returns {"gu_*": ..., "dn_*": ...} for one expert (CPU tensors)."""
    c_gu_d, c_gu_a, c_dn_d, c_dn_a = base
    out = {}
    w_gu = CP.interleave_gate_up(
        src.get(layer, expert, "gate"), src.get(layer, expert, "up")
    ).float()
    _, _, lev0, _, d0, _ = V.iq2r_v2_read(
        c_gu_d[expert],
        c_gu_a[expert],
        2 * INTERMEDIATE,
        HIDDEN,
        LEVELS,
        codebook_entries=BASE_ENTRIES,
    )
    book, (idx, neg, lev, rec) = encode_split4d(
        w_gu, d0, lev0, u_gu, inv_gu, seed=layer * 1000 + expert
    )
    g0, g1 = V.iq2r_v2_gains(w_gu, rec, target_gain=TARGET_GAIN, interleaved=True)
    out.update(
        gu_book=book.to(torch.float8_e4m3fn).view(torch.uint8).cpu(),
        gu_idx=idx.cpu(),
        gu_sgn=pack_signs(neg).cpu(),
        gu_lev=lev.cpu(),
        gu_d=d0.cpu(),
        gu_g=torch.tensor([g0, g1], dtype=torch.float32),
    )

    w_dn = src.get(layer, expert, "down").float()
    _, _, lev0_d, _, d0_d, _ = V.iq2r_v2_read(
        c_dn_d[expert],
        c_dn_a[expert],
        HIDDEN,
        INTERMEDIATE,
        LEVELS,
        codebook_entries=BASE_ENTRIES,
    )
    h_dn = hdown[expert].to(device).float()
    if float(h_dn.diagonal().mean()) <= 0:
        h_dn = torch.eye(INTERMEDIATE, device=device, dtype=torch.float32)
    u_dn, inv_dn = ldlq_factor_4(h_dn)
    book_d, (idx_d, neg_d, lev_d, rec_d) = encode_split4d(
        w_dn, d0_d, lev0_d, u_dn, inv_dn, seed=layer * 1000 + expert + 500
    )
    gd0, gd1 = V.iq2r_v2_gains(w_dn, rec_d, target_gain=TARGET_GAIN, interleaved=False)
    out.update(
        dn_book=book_d.to(torch.float8_e4m3fn).view(torch.uint8).cpu(),
        dn_idx=idx_d.cpu(),
        dn_sgn=pack_signs(neg_d).cpu(),
        dn_lev=lev_d.cpu(),
        dn_d=d0_d.cpu(),
        dn_g=torch.tensor([gd0, gd1], dtype=torch.float32),
    )
    for p in ("gu", "dn"):
        if not check_parity(out[f"{p}_sgn"]):
            raise RuntimeError(
                f"layer {layer} expert {expert} {p}: sign parity violated"
            )
    return out


def _my_layers(args) -> list[int]:
    layers = (
        list(MOE_LAYERS)
        if not args.layers
        else [L for L in CP._parse_layers(args.layers) if L in MOE_LAYERS]
    )
    return [L for i, L in enumerate(layers) if i % args.num_workers == args.worker]


def encode(args) -> None:
    device = "cuda:0"
    args.encode_dir.mkdir(parents=True, exist_ok=True)
    src = _Source(args.model_dir, device)
    layers = _my_layers(args)
    _log(
        f"worker {args.worker}/{args.num_workers}: {len(layers)} layers -> {args.encode_dir}"
    )
    for layer in layers:
        path = args.encode_dir / f"layer-{layer:04d}.safetensors"
        if path.exists():
            continue
        t0 = time.time()
        u_gu, inv_gu = _gate_up_factor(args.hessian_dir, layer, device)
        hdown = torch.load(
            args.down_hessian_dir / f"hdown-L{layer}.pt",
            map_location="cpu",
            weights_only=True,
        )["H"]
        base = _base_records(args.base_dir, layer, device)
        rows = [
            _encode_expert(src, base, u_gu, inv_gu, hdown, layer, e, device)
            for e in range(EXPERTS)
        ]
        tensors = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        tmp = path.with_suffix(".safetensors.tmp")
        save_file(
            tensors, tmp, metadata={"iq2r_format": FORMAT, "iq2r_layer": str(layer)}
        )
        os.replace(tmp, path)
        del rows, tensors, base, hdown
        _log(f"L{layer} encoded in {time.time() - t0:.0f}s")


def verify(args) -> None:
    device = "cuda:0"
    src = _Source(args.model_dir, device)
    layer = args.layer
    u_gu, inv_gu = _gate_up_factor(args.hessian_dir, layer, device)
    hdown = torch.load(
        args.down_hessian_dir / f"hdown-L{layer}.pt",
        map_location="cpu",
        weights_only=True,
    )["H"]
    base = _base_records(args.base_dir, layer, device)
    bad = 0
    with safe_open(args.reference, "pt", device="cpu") as f:
        for e in (int(x) for x in args.experts.split(",")):
            got = _encode_expert(src, base, u_gu, inv_gu, hdown, layer, e, device)
            for k, v in got.items():
                same = torch.equal(v, f.get_slice(k)[e])
                bad += not same
                if not same:
                    _log(f"L{layer} E{e} {k}: differs")
            _log(f"L{layer} E{e}: checked {len(got)} tensors")
    print(
        json.dumps({"layer": layer, "experts": args.experts, "mismatched_tensors": bad})
    )
    if bad:
        raise SystemExit(1)


def setup(args) -> None:
    """Link (or copy) the base checkpoint's non-expert files and write the v5 config.json."""
    base = args.base_dir.resolve()
    out = args.output_dir.resolve()
    if out == base or base in out.parents or out in base.parents:
        raise ValueError(
            f"output_dir {out} and base_dir {base} must not be the same or nested"
        )
    out.mkdir(parents=True, exist_ok=True)
    for path in base.iterdir():
        if path.name.startswith("iq2r-layer-") or not path.is_file():
            continue
        dst = out / path.name
        if path.name == "config.json":
            with open(path) as f:
                cfg = json.load(f)
            cfg["quantization_config"]["iq2r_layout"] = LAYOUT
            cfg["quantization_config"]["iq2r_format"] = FORMAT
            CP._atomic_write_json(dst, cfg)
        elif path.name == "model.safetensors.index.json":
            with open(path) as f:
                index = json.load(f)
            shards = set(index.get("weight_map", {}).values())
            # Recompute total_size once every packed v5 layer file is in output_dir
            # (other shards may still be read from base_dir).
            if shards and all(
                (out / s).is_file()
                or (not s.startswith("iq2r-layer-") and (base / s).is_file())
                for s in shards
            ):
                total = sum(
                    sum(
                        CP._tensor_bytes(
                            out / s if (out / s).is_file() else base / s
                        ).values()
                    )
                    for s in shards
                )
                index.setdefault("metadata", {})["total_size"] = total
            CP._atomic_write_json(dst, index)
        else:
            if dst.exists():
                dst.unlink()
            if path.suffix == ".safetensors":
                try:
                    os.link(path, dst)
                except OSError:
                    shutil.copy2(path, dst)
            else:
                shutil.copy2(path, dst)


def pack(args) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tile_n = torch.tensor([128], dtype=torch.int32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for layer in _my_layers(args):
        with safe_open(
            args.encode_dir / f"layer-{layer:04d}.safetensors",
            framework="pt",
            device="cpu",
        ) as f:
            for prefix, projection, part, gate in (
                ("gu", "gate_up", "gate-up", True),
                ("dn", "down", "down", False),
            ):
                data, aux = iq2r_v5_pack_matrix(
                    *(f.get_tensor(f"{prefix}_{k}").to(device) for k in _KEYS),
                    gate=gate,
                    check_parity=True,
                )
                keys = CP.iq2r_compiled_tensor_keys(layer, projection)
                dst = args.output_dir / f"iq2r-layer-{layer:04d}-{part}.safetensors"
                tmp = dst.with_suffix(".safetensors.tmp")
                save_file(
                    {
                        keys["data"]: data.cpu(),
                        keys["auxiliary"]: aux.cpu(),
                        keys["tile_n"]: tile_n,
                    },
                    tmp,
                    metadata={
                        "format": "pt",
                        "iq2r_format": FORMAT,
                        "iq2r_layout": LAYOUT,
                        "iq2r_layer": str(layer),
                        "iq2r_projection": projection,
                    },
                )
                os.replace(tmp, dst)
        _log(f"L{layer} packed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    v = sub.add_parser("verify")
    for p in (e, v):
        p.add_argument("--model-dir", type=Path, required=True)
        p.add_argument("--base-dir", type=Path, required=True)
        p.add_argument("--hessian-dir", type=Path, required=True)
        p.add_argument("--down-hessian-dir", type=Path, required=True)
    e.add_argument("--encode-dir", type=Path, required=True)
    v.add_argument("--layer", type=int, required=True)
    v.add_argument("--experts", default="0,77,200")
    v.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="existing encode file layer-LLLL.safetensors",
    )
    pk = sub.add_parser("pack")
    pk.add_argument("--encode-dir", type=Path, required=True)
    pk.add_argument("--output-dir", type=Path, required=True)
    for p in (e, pk):
        p.add_argument(
            "--layers",
            default="",
            help="subset, e.g. 3-20,40 (default: all MoE layers)",
        )
        p.add_argument("--worker", type=int, default=0)
        p.add_argument("--num-workers", type=int, default=1)
    s = sub.add_parser("setup")
    s.add_argument("--base-dir", type=Path, required=True)
    s.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    {"encode": encode, "verify": verify, "pack": pack, "setup": setup}[args.cmd](args)
    return 0


__all__ = [
    "FORMAT",
    "LAYOUT",
    "encode",
    "main",
    "pack",
    "setup",
    "verify",
]


if __name__ == "__main__":
    raise SystemExit(main())
