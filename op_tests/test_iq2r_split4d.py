# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IQ2R-v5 Split 4-D encoder: parity holds, the 7 stored sign bits rebuild the
byte, the compact records decode to the encoder's reconstruction, and the
parity constraint costs little LDLQ error."""

import torch

from aiter.quantization.iq2r.glm5.split4d import (
    check_parity,
    decode_bit7,
    encode_split4d,
    ldlq_factor_4,
    ldlq_level_sweep_4d,
    ldlq_level_sweep_4d_parity,
    materialize_split4d,
    pack_signs,
    seed_codebook_4d,
)


def _problem(n=32, k=512):
    torch.manual_seed(0)
    w = torch.randn(n, k) * 0.02
    x = torch.randn(4096, k) * (torch.rand(k) * 2 + 0.2)
    h = x.T @ x / x.shape[0]
    exp = torch.log2(w.abs().reshape(n, k // 256, 256).amax(-1) / 8).floor() + 127
    d_u8 = exp.clamp(0, 254).to(torch.uint8)
    lev = torch.full((n, k // 32), 6, dtype=torch.uint8)
    return w, h, d_u8, lev


def test_parity_sweep_records_decode_to_reconstruction():
    w, h, d_u8, lev = _problem()
    u4, inv4 = ldlq_factor_4(h)
    book = seed_codebook_4d(w, d_u8, lev, 64, rounds=5)
    ref = ldlq_level_sweep_4d(w, d_u8, book, u4, inv4)
    par = ldlq_level_sweep_4d_parity(w, d_u8, book, u4, inv4)
    signs = pack_signs(par[1])
    assert check_parity(signs)
    assert torch.equal(decode_bit7(signs & 0x7F), signs)
    dec = materialize_split4d(
        book.to(torch.float8_e4m3fn).view(torch.uint8),
        par[0],
        decode_bit7(signs & 0x7F),
        par[2],
        d_u8,
        torch.tensor([1.0, 1.0]),
    )
    assert torch.allclose(dec, par[3], rtol=1e-5, atol=1e-8)
    # The constraint removes one sign bit per 8 weights; LDLQ absorbs most of it.
    assert ref[4] <= par[4] < 1.5 * ref[4]


def test_encode_split4d_parity():
    w, h, d_u8, lev = _problem()
    u4, inv4 = ldlq_factor_4(h)
    book, (idx, neg, levels, rec) = encode_split4d(w, d_u8, lev, u4, inv4, seed=1)
    assert book.shape == (64, 4) and idx.dtype == torch.uint8 and int(idx.max()) < 64
    assert check_parity(pack_signs(neg))
    assert levels.shape == (w.shape[0], w.shape[1] // 32) and int(levels.max()) < 16
    assert torch.isfinite(rec).all()


def test_compile_v5_setup_and_pack(tmp_path):
    """compile_v5 setup guards same-dir, rewrites config.json & index total_size; pack writes metadata atomically."""
    import json
    from types import SimpleNamespace

    import pytest
    from safetensors import safe_open
    from safetensors.torch import save_file

    from aiter.quantization.iq2r.glm5 import compile_v5 as C5

    # _my_layers sharding
    args = SimpleNamespace(layers="3-6,10", worker=1, num_workers=2)
    assert C5._my_layers(args) == [4, 6]

    # setup same-dir guard
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(ValueError, match="same or nested"):
        C5.setup(SimpleNamespace(base_dir=base, output_dir=base))

    # pack one small layer on CPU, then setup
    enc = tmp_path / "enc"
    out = tmp_path / "out"
    enc.mkdir()
    gen = torch.Generator().manual_seed(3)

    def fake_proj(n, k):
        book = (
            (torch.rand((1, 64, 4), generator=gen) * 2 + 0.2)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        idx = torch.randint(0, 64, (1, n, k // 4), generator=gen, dtype=torch.uint8)
        sgn = decode_bit7(
            torch.randint(0, 128, (1, n, k // 8), generator=gen, dtype=torch.uint8)
        )
        lev = torch.randint(0, 16, (1, n, k // 32), generator=gen, dtype=torch.uint8)
        d = torch.full((1, n, k // 256), 127, dtype=torch.uint8)
        g = torch.ones((1, 2), dtype=torch.float32)
        return book, idx, sgn, lev, d, g

    gu = fake_proj(128, 256)
    dn = fake_proj(96, 256)
    save_file(
        {
            **{f"gu_{k}": t for k, t in zip(C5._KEYS, gu)},
            **{f"dn_{k}": t for k, t in zip(C5._KEYS, dn)},
        },
        enc / "layer-0003.safetensors",
    )
    C5.pack(
        SimpleNamespace(
            encode_dir=enc, output_dir=out, layers="3", worker=0, num_workers=1
        )
    )
    gu_path = out / "iq2r-layer-0003-gate-up.safetensors"
    dn_path = out / "iq2r-layer-0003-down.safetensors"
    assert gu_path.is_file() and dn_path.is_file()
    with safe_open(gu_path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta["iq2r_layout"] == C5.LAYOUT
        assert meta["iq2r_format"] == C5.FORMAT
        assert meta["iq2r_layer"] == "3"
        assert meta["iq2r_projection"] == "gate_up"

    # Base files for setup
    save_file(
        {"embed": torch.zeros(4, dtype=torch.float32)},
        base / "model-00001-of-00001.safetensors",
    )
    (base / "config.json").write_text(
        json.dumps({"quantization_config": {"iq2r_layout": "glm53-packed-v3"}})
    )
    (base / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "embed": "model-00001-of-00001.safetensors",
                    "model.layers.3.mlp.up_gate_proj.0.iq2r_data": "iq2r-layer-0003-gate-up.safetensors",
                    "model.layers.3.mlp.down_proj.0.iq2r_data": "iq2r-layer-0003-down.safetensors",
                },
            }
        )
    )
    C5.setup(SimpleNamespace(base_dir=base, output_dir=out))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization_config"]["iq2r_layout"] == C5.LAYOUT
    assert cfg["quantization_config"]["iq2r_format"] == C5.FORMAT
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] > 1
