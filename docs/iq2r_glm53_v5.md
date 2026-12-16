# GLM-5.3 IQ2R-v5: Split 4-D 6-bit codebook with 7-bit parity signs

IQ2R-v5 encodes the 256 routed experts of MoE layers 3-77 at 2.53 bits per
weight, against 2.41 for IQ2R-v3. Each matrix has a 64-entry codebook of
4-weight vectors, 512 bytes per matrix. The scales stay IQ2R-v2's c4e4q:
an E8M0 `d` per 256 weights, a 4-bit level per 32, four pre-scaled codebook
copies, and FP32 gains. The shared expert, attention and the MTP layer keep
their block-FP8 weights.

## Format

Per weight:

| field | bits per weight |
|---|---|
| index: 6 bits per 4-weight vector | 1.5 |
| signs: 7 stored bits per 8 weights | 0.875 |
| level: 4 bits per 32 weights | 0.125 |
| `d`: 8 bits per 256 weights | 0.031 |
| total | 2.53 |

The codebook and the gains add a constant per matrix.

Every sign byte (8 consecutive weights along K) holds an even number of
negative weights. Bit 7 is therefore the parity of bits 0-6, and only bits
0-6 are stored. The decoder rebuilds bit 7 and is otherwise the IQ2R-v2
decode:

```
copies[c] = E4M3(book * 2^(c/4))                        c = level % 4
w = copies[level % 4][index] * 2^(d - 127 + level // 4) * sign * gain
```

gate_up is the interleaved matrix (gate row, up row, ...), with one gain for
the gate rows and one for the up rows. Layout `glm53-packed-v5`, format
`iq2r-64x4-parity7-c4e4q-e8m0d256-native-v5`. `aiter/ops/iq2r_v5.py` packs and
slices the records for TP4 and TP8. `aiter/ops/iq2r_v5_lookup.py` is the
size-preserving signed gate layout that ATOM applies after slicing.

## Recipe (R3)

`aiter/quantization/iq2r/glm5/split4d.py`, per matrix:

1. **Seed.** k-means on the 4-vectors, normalised by the base encoding's
   scales. The base is a 1,024-entry IQ2R-v2 encoding built with the v4 steps
   on gate/up and on down.
2. **LDLQ sweep.** Uses the exact 4 x 4 block inverses of the damped
   (1.0 x mean diagonal) inverse Hessian. Each 32-weight group takes the
   cheapest of its 16 levels.
3. **Parity.** Each pair of 4-vectors (one sign byte) takes the cheaper of two
   paths:
   - half 0 natural, half 1 forced to half 0's parity;
   - both halves forced to the other parity.

   "Forced" flips one of the 2 smallest-|target| coordinates and re-picks the
   codeword.
4. **Codebook refit.** Up to 3 re-fits of the codebook on the moved LDLQ
   targets, weighted by the local metric. A round is kept only if the total
   LDLQ cost drops.
5. **Gains.** Fitted with `<W, g * Wq> / <W, W> = 0.98`.

The Hessians:
- gate/up uses the layer Hessian from `calibrate --hessian-dir`:
  `H_all / tr + H_decision / tr`;
- down uses each expert's router-weighted down-input Hessian, normalised to
  mean diagonal 1.

Without the parity step (`ldlq_level_sweep_4d`) the same recipe gives the
2.66 b/w variant (R1).

## Building the checkpoint

```
# one process per GPU; select it with HIP_VISIBLE_DEVICES
python3 -m aiter.quantization.iq2r.glm5.compile_v5 encode --model-dir $FP8 \
    --base-dir $V4 --hessian-dir $H --down-hessian-dir $HD --encode-dir $ENC \
    --worker $i --num-workers 8
python3 -m aiter.quantization.iq2r.glm5.compile_v5 pack --encode-dir $ENC \
    --output-dir $OUT --worker $i --num-workers 8
python3 -m aiter.quantization.iq2r.glm5.compile_v5 setup --base-dir $V4 --output-dir $OUT
```

`compile_v5 verify --layer L --experts ... --reference ENC/layer-LLLL.safetensors`
re-encodes experts and compares every tensor. Checked on layer 40, experts
0/77/200: the shipped v5 encode is reproduced bit for bit (12/12 tensors).

The base checkpoint (`--base-dir`) comes from
`compile --ldlq --ldlq-recipe v4 --codebook-entries 1024 --hessian-dir H --down-hessian-dir HD`.
The down Hessians come from `calibrate --down-hessian-dir`.

The base cannot be rebuilt bit for bit: the IQ2R-v2 codebook learner
(`iq2r_v2_learn_codebook`) gives a slightly different codebook and `d` on each
GPU run. On layer 40, about 10% of the `d` values differ between two runs, and
the gains agree to about 1e-4. So `compile_v5` is exact given a base, but a
rebuilt base is equivalent rather than identical.

## Serving (ATOM)

The checkpoint's `iq2r_layout: glm53-packed-v5` selects the v5 path. The
shared expert runs inside the IQ2R decode launches as route slot 8, from its
original 128 x 128 block-FP8 weights. This is `ATOM_IQ2R_SHARED_BLOCK_FP8=1`,
the default; 0 selects the earlier MXFP8 re-quantization.
`ATOM_IQ2R_FUSE_SHARED=0` runs the shared expert as a separate block-FP8 MLP
instead.

Opt-in layouts and schedules:

| variable | what it does | applies to |
|---|---|---|
| `ATOM_IQ2R_V5_SIGNED_GATE=1` | signed gate layout | TP4 and TP8 |
| `ATOM_IQ2R_V5_SIGNED_DOWN=1` | signed down layout | TP4 |
| `ATOM_IQ2R_V5_PREFILL_SHARED_ADD=1` | shared output added in the final reduction (BF16) | TP4 prefill |
| `ATOM_IQ2R_V5_PREFILL_OVERLAP=1` | shared MLP overlaps the routed gate in long prefill | TP4 prefill |

The two signed layouts are bit-exact against the default. Prefill shared-add
changes where the BF16 rounding happens.

`ATOM_IQ2R_V5_COMM_OVERLAP=1` (TP4 prefill: overlaps the reductions with router
slices and a permuted RMSNorm) is not bit-exact against the default on this
branch. The overlap slices the shared expert's gate_up, and at 8K and 16K
tokens the full GEMM dispatches to FlyDSL while the slices dispatch to ASM/CK.
Leave it off until that is fixed.

ATOM's torch.compile cache key does not include environment variables, while
these switches are read in traced model code. When comparing settings, use a
fresh compile cache (`/root/.cache`) for each set of switches.

## Correctness

- `op_tests/test_iq2r_v5_format.py`: pack/unpack round trip, parity rejection,
  decode equal to `split4d.materialize_split4d`, TP4/TP8 slicing.
- `op_tests/test_iq2r_v5_lookup.py`, `op_tests/test_iq2r_v5_shared.py`: signed
  layouts and the block-FP8 shared expert.
- `op_tests/test_iq2r_split4d.py`: parity, 7-bit reconstruction, records decode
  to the encoder's output.
- Complete MoE outputs (layers 10/40/70, TP4/TP8, M = 1-512) are bit-identical
  to the first v5 kernel build with the block-FP8 shared expert.

## Results (MI350X, TP4 unless noted)

Memory, with `--gpu-memory-utilization 0.9`, same build:

| | v5 | MXFP4 A4W4 |
|---|---|---|
| KV cache available per GPU | 176.45 GB | 139.70 GB |

That is 1.26x MXFP4's capacity.

Mean TPOT relative to native MXFP4 A4W4, same session, 1,024/1,024 tokens:

| concurrency | TP4 v5 vs MXFP4 TPOT | TP8 v5 vs MXFP4 TPOT |
|---|---|---|
| 1-4 | 3-7% faster | 1-7% faster |
| 8-64 | -4% to +4% | -2% to +1% |
| 128 | +0.4% | +1.7% |
| 256 | +4.9% | +2.1% |

Single-request prefill at 8K and 32K tokens is 13-17% slower than MXFP4. v5
runs FP8 x FP8 MFMA where MXFP4 runs FP4 x FP4.

Accuracy against native MXFP4 A4W4 is within run-to-run noise:

| benchmark | v5 | MXFP4 A4W4 | paired test |
|---|---|---|---|
| Terminal-Bench 2, 89 tasks, 1 attempt | 58 | 61 | McNemar p = 0.58 |
| SWE-bench Verified Mini, 50 tasks x 2 runs | 75 | 77 | p = 0.69 |
| AIME 2024+2025, 60 problems x 2 passes x 2 runs (first native build) | 226/240 | 224/240 | |

The SWE-bench and AIME MXFP4 runs are weight-only MXFP4.
