# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Phase 2 tests for IQ2R v5 native format: bit-exact decode vs materialize_split4d,
parity reconstruction, and TP4/TP8 slicing commutativity across all 75 layers."""

import os
import sys

import pytest
import torch
from safetensors import safe_open

from aiter.ops.iq2r_v5 import (
    iq2r_v5_aux_bytes,
    iq2r_v5_down_bytes,
    iq2r_v5_gate_bytes,
    iq2r_v5_materialize,
    iq2r_v5_pack_matrix,
    iq2r_v5_slice_down,
    iq2r_v5_slice_gate,
    iq2r_v5_unpack_matrix,
)

S4_DIR = "/dev/shm/p1_distill/s4_6bit_par"
P1_DIR = "/home/ssharma4/2-bit-Upstream/GLM5.3_Integration/experiments/iq2r-v4-20261130/p1_distill"


def _load_ref_materialize():
    if P1_DIR not in sys.path:
        sys.path.insert(0, P1_DIR)
    import s4_split4d_encode as S4
    return S4.materialize_split4d


def test_v5_sizes_and_bpw():
    gu_d = iq2r_v5_gate_bytes(4096, 6144)
    gu_a = iq2r_v5_aux_bytes(4096, 6144, gate=True)
    dn_d = iq2r_v5_down_bytes(6144, 2048)
    dn_a = iq2r_v5_aux_bytes(6144, 2048, gate=False)
    total_per_expert = gu_d + gu_a + dn_d + dn_a
    params_per_expert = 4096 * 6144 + 6144 * 2048
    bpw = total_per_expert * 8 / params_per_expert
    assert abs(bpw - 2.5352) < 0.002, f"unexpected bpw={bpw}"
    total_model_gb = total_per_expert * 256 * 75 / 1e9
    assert 228.0 < total_model_gb < 231.0, f"unexpected model size={total_model_gb:.2f} GB"


def test_v5_parity_rejection():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    book = torch.full((1, 64, 4), 0x38, dtype=torch.uint8, device=dev)
    idx = torch.zeros((1, 64, 6144 // 4), dtype=torch.uint8, device=dev)
    sgn = torch.zeros((1, 64, 6144 // 8), dtype=torch.uint8, device=dev)
    sgn[0, 0, 0] = 1  # odd parity -> invalid!
    lev = torch.zeros((1, 64, 6144 // 32), dtype=torch.uint8, device=dev)
    d = torch.full((1, 64, 6144 // 256), 127, dtype=torch.uint8, device=dev)
    g = torch.ones((1, 2), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="parity"):
        iq2r_v5_pack_matrix(book, idx, sgn, lev, d, g, gate=True)


@pytest.mark.skipif(not os.path.isdir(S4_DIR), reason="v5 encoded weights not present")
def test_v5_bit_exact_all_75_layers():
    """Verify bit-exact decode vs materialize_split4d on sampled experts of all 75 layers."""
    ref_materialize = _load_ref_materialize()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for layer in range(3, 78):
        path = os.path.join(S4_DIR, f"layer-{layer:04d}.safetensors")
        # Sample 2 experts per layer (different experts across layers)
        exps = [layer % 256, (layer * 37 + 13) % 256]
        with safe_open(path, framework="pt", device="cpu") as f:
            for prefix, gate, n, k in [("gu", True, 4096, 6144), ("dn", False, 6144, 2048)]:
                book = f.get_tensor(f"{prefix}_book")[exps].to(dev)
                idx = f.get_tensor(f"{prefix}_idx")[exps].to(dev)
                sgn = f.get_tensor(f"{prefix}_sgn")[exps].to(dev)
                lev = f.get_tensor(f"{prefix}_lev")[exps].to(dev)
                d = f.get_tensor(f"{prefix}_d")[exps].to(dev)
                g = f.get_tensor(f"{prefix}_g")[exps].to(dev)

                p_data, p_aux = iq2r_v5_pack_matrix(book, idx, sgn, lev, d, g, gate=gate)
                assert p_data.shape == (len(exps), iq2r_v5_gate_bytes(n, k) if gate else iq2r_v5_down_bytes(n, k))
                assert p_aux.shape == (len(exps), iq2r_v5_aux_bytes(n, k, gate=gate))

                # Unpack round-trip
                _, u_idx, u_sgn, u_lev, u_d, u_g = iq2r_v5_unpack_matrix(p_data, p_aux, n, k, gate=gate)
                assert torch.equal(u_idx, idx)
                assert torch.equal(u_sgn, sgn)
                assert torch.equal(u_lev, lev)
                assert torch.equal(u_d, d)
                assert torch.equal(u_g, g)

                # Bit-exact materialize vs reference
                got = iq2r_v5_materialize(p_data, p_aux, n, k, gate=gate)
                for i in range(len(exps)):
                    ref = ref_materialize(book[i], idx[i], sgn[i], lev[i], d[i], g[i], interleaved=gate)
                    assert torch.equal(got[i], ref), f"mismatch on L{layer} {prefix} exp {exps[i]}"


@pytest.mark.skipif(not os.path.isdir(S4_DIR), reason="v5 encoded weights not present")
@pytest.mark.parametrize("tp", [4, 8])
def test_v5_tp_slicing_commutes(tp):
    """Verify slice(pack(full)) == pack(slice(full)) for TP4 and TP8."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(S4_DIR, "layer-0040.safetensors")
    exps = [0, 77]
    with safe_open(path, framework="pt", device="cpu") as f:
        # gate_up
        book = f.get_tensor("gu_book")[exps].to(dev)
        idx = f.get_tensor("gu_idx")[exps].to(dev)
        sgn = f.get_tensor("gu_sgn")[exps].to(dev)
        lev = f.get_tensor("gu_lev")[exps].to(dev)
        d = f.get_tensor("gu_d")[exps].to(dev)
        g = f.get_tensor("gu_g")[exps].to(dev)
        full_data, full_aux = iq2r_v5_pack_matrix(book, idx, sgn, lev, d, g, gate=True)
        n_shard = 4096 // tp
        for r in range(tp):
            s_data, s_aux = iq2r_v5_slice_gate(full_data, full_aux, r, tp)
            r0, r1 = r * n_shard, (r + 1) * n_shard
            p_data, p_aux = iq2r_v5_pack_matrix(
                book, idx[:, r0:r1], sgn[:, r0:r1], lev[:, r0:r1], d[:, r0:r1], g, gate=True
            )
            assert torch.equal(s_data, p_data)
            assert torch.equal(s_aux, p_aux)

        # down
        book = f.get_tensor("dn_book")[exps].to(dev)
        idx = f.get_tensor("dn_idx")[exps].to(dev)
        sgn = f.get_tensor("dn_sgn")[exps].to(dev)
        lev = f.get_tensor("dn_lev")[exps].to(dev)
        d = f.get_tensor("dn_d")[exps].to(dev)
        g = f.get_tensor("dn_g")[exps].to(dev)
        full_data, full_aux = iq2r_v5_pack_matrix(book, idx, sgn, lev, d, g, gate=False)
        k_shard = 2048 // tp
        for r in range(tp):
            s_data, s_aux = iq2r_v5_slice_down(full_data, full_aux, r, tp)
            c0, c1 = r * k_shard, (r + 1) * k_shard
            p_data, p_aux = iq2r_v5_pack_matrix(
                book,
                idx[:, :, c0 // 4 : c1 // 4],
                sgn[:, :, c0 // 8 : c1 // 8],
                lev[:, :, c0 // 32 : c1 // 32],
                d[:, :, c0 // 256 : c1 // 256],
                g,
                gate=False,
            )
            assert torch.equal(s_data, p_data)
            assert torch.equal(s_aux, p_aux)
