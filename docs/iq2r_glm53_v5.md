# GLM-5.3 IQ2R-v5: Split 4-D 6-bit codebook with 7-bit parity signs

IQ2R-v5 is the latest 2-bit format for GLM-5.3's routed MoE experts (layers
3-77, 256 experts, top-8, hidden 6144, intermediate 2048). It encodes the
routed experts at **2.53 bits per weight** (against 2.28 for IQ2R-v2 in
`docs/iq2r_glm53.md`, 2.41 with its 1,024-entry codebook). Each expert matrix has a 64-entry codebook of 4-weight vectors (256 bytes per
matrix; 1 KiB with four pre-scaled copies). The scales keep IQ2R-v2's `c4e4q` layout: an E8M0 `d` per 256 weights,
a 4-bit level per 32, four pre-scaled codebook copies, and FP32 output gains.
The shared expert, attention, dense layers and MTP layer keep their original
128 x 128 block-FP8 weights.

## What this branch contains

aiter, on ROCm main:

1. `[HIP] topk`: main's register-resident top-k (`topk_reg_kernel`) moves into
   `csrc/include/topk_reg_wave.h` as the device function `topk_reg_wave()`, so the IQ2R fused router reuses it.
   Main's top-k outputs are unchanged.
2. `[HIP] RMSNorm`: `add_rmsnorm_permuted` and `add_rmsnorm_permuted_fp8`, residual RMSNorm over an input stored as
   permuted 64 KiB or 1 KiB slabs (row widths 4096, 6144, 8192), with `op_tests/test_rmsnorm_permuted.py`.
3. `[HIP] [IQ2R]`: the v5 format (`aiter/ops/iq2r_v5.py`, `iq2r_v5_lookup.py`) and the gfx950 MoE kernels for TP4
   and TP8 (`csrc/kernels/iq2r/`, `aiter/iq2r_glm53.py`); IQ2R v1 is removed.
4. `[IQ2R]` checkpoint tools in `aiter/quantization/iq2r/glm5/`: `calibrate` (importance, gate/up layer Hessians,
   decision bucket, per-expert down Hessians), `compile` (the 1,024-entry v4 base) and `split4d` / `compile_v5`
   (the v5 encoder, packer and checker).
5. Docs: this file, and `docs/iq2r_glm53.md` for IQ2R-v2, its kernels and the two corpora v5 reuses.

ATOM: `Iq2rMoEMethod` loads `glm53-packed-v2`, `-v3` and `-v5` and slices them for TP4/TP8. `DeepseekV2MoE` runs the
block-FP8 shared expert inside the IQ2R launches and adds the opt-in v5 paths. The 11 `ATOM_IQ2R_*` switches are
registered in `atom/utils/envs.py` and listed in `docs/environment_variables.md`.

## What changes from IQ2R-v2

| | IQ2R-v2 (`docs/iq2r_glm53.md`) | IQ2R-v5 (this document) |
|---|---|---|
| Codebook | 512 or 1,024 entries of 8 weights per matrix | 64 entries of 4 weights per matrix (256 B) |
| Index | 9 or 10 bits per 8 weights | 6 bits per 4 weights |
| Signs | 8 bits per 8 weights | 7 stored bits per 8 weights (even parity) |
| Level, `d`, gains | 4-bit level per 32, E8M0 `d` per 256, FP32 gains | unchanged |
| Bits per weight | 2.28 (512), 2.41 (1,024) | 2.53 |
| Encoder | LDLQ on gate/up with layer Hessians | LDLQ on gate/up and down (per-expert down Hessians), level chosen in the sweep, parity paths, codebook refits |
| Shared expert in the IQ2R launches | MXFP8 copy | the checkpoint's 128 x 128 block-FP8 weights |
| Layout / format | `glm53-packed-v2`, `-v3` | `glm53-packed-v5`, `iq2r-64x4-parity7-c4e4q-e8m0d256-native-v5` |

## Precision of the compared configurations

Non-expert layers are PTPC FP8 in every arm.

| Configuration | Expert weights | Expert activations | Expert MFMA (gfx950) |
|---|---|---|---|
| **IQ2R-v5** | 2.53 bits per weight, decoded in registers to E4M3 | MXFP8 (E4M3, E8M0 scale per 32), quantized on the fly | scaled FP8 x FP8, FP32 accumulate, BF16 out |
| **MXFP4 A4W4** (baseline) | MXFP4, 4.25 bits | MXFP4, quantized on the fly | scaled FP4 x FP4, FP32 accumulate, BF16 out |

The shared expert stays block FP8 in both IQ2R paths (fused for batches up to 256 rows, a separate MLP above).
Prefill is compute-bound, so FP8 x FP8 against FP4 x FP4 sets the remaining prefill gap (see Results).

## Quick start

Checkpoint: a `glm53-packed-v5` directory, for example the published `GLM-5.3-IQ2Rv5` (see "Recipe of the
published checkpoint"). ATOM picks the v5 path from `config.json`. Defaults are the exact path; the opt-in switches
and their recommended set are under "Serving (ATOM)".

```bash
ATOM_MONO_ENABLE=0 python3 -m atom.entrypoints.openai_server \
    --model "$OUT_V5" --served-model-name zai-org/GLM-5.3 --tensor-parallel-size 4 \
    --kv_cache_dtype fp8 --max-model-len 262144 --max-num-seqs 256 --max-num-batched-tokens 16384 \
    --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","*.mlp.experts","*.mlp.shared_experts*"]}'
```

`ATOM_MONO_ENABLE=0`: ATOM's GLM MonoKernel supports only MXFP4 experts. The GLM-5.3 chat template always opens a
`<think>` block (`enable_thinking` is not read; `reasoning_effort` is `low`, `high` or the default `max`), so give
short prompts enough `max_tokens` for the reasoning.

## Status and known limitations

- **Speed** (3 independent server starts per arm and TP width, see "Results"). With the recommended opt-ins,
  time per output token and output throughput beat MXFP4's in all three pairs at 17 of 18 points (TP4 and TP8,
  concurrency 1-256; TP4 at 256 is a tie). First-token latency under load is higher at 9 of 18 points, mostly at
  TP8, and TP8 single-request prefill at 8K/32K is 5-9% slower (FP8 x FP8 against FP4 x FP4 MFMA).
- **Opt-in exactness.** TP8 opt-ins and all defaults gave byte-identical first requests at 8K/16K/32K in every
  check. One of 13 TP4 opt-in server starts (it started while other GPUs ran heavy tests) gave a slightly
  different 8K first request (first-token logprob -0.04316 against -0.04318); every other start matched, so the
  cause is not identified. Start with the defaults when exact reproduction matters.
- **Quality numbers** come from earlier builds whose MoE outputs are bit-identical to these kernels' reference
  (`torch.equal` on real layers); a rerun on this exact build is pending.
- **Calibration overlap.** The calibration and decision corpora (shared with IQ2R-v2/v3) contain the text of one
  Terminal-Bench 2.0 task (`sqlite-db-truncate`) and two documents that share text with SWE-bench Lite instances.
  The down-Hessian corpus excludes them.
- **Reproducibility.** The v4 base is not bit-reproducible, and the down-Hessian source texts were not kept; see
  "Recipe of the published checkpoint".

## Format

Per weight:

| field | bits per weight |
|---|---:|
| index: 6 bits per 4-weight vector | 1.500 |
| signs: 7 stored bits per 8 weights | 0.875 |
| level: 4 bits per 32 weights | 0.125 |
| `d`: 8 bits per 256 weights | 0.031 |
| **total** | **2.531** |

The 64 x 4 E4M3 codebook (256 B; 1 KiB across 4 pre-scaled copies) and FP32 gains (8 B) add a negligible constant
per matrix (~2.535 b/w overall, ~229 GB for all 75 MoE layers' routed experts).

Every sign byte (8 consecutive weights along K, i.e. two 4-weight vectors) must
hold an even number of negative weights. Bit 7 is therefore the XOR parity of
bits 0-6, and only bits 0-6 are stored. The decoder rebuilds bit 7 from parity
and is otherwise the IQ2R-v2 decode:

```
copies[c] = E4M3(book * 2^(c/4))                        c = level % 4
w = copies[level % 4][index] * 2^(d - 127 + level // 4) * sign * gain
```

`gate_up` is the interleaved matrix `(gate0, up0, gate1, up1, ...)`, with one
gain for even (gate) rows and one for odd (up) rows. Layout `glm53-packed-v5`,
format `iq2r-64x4-parity7-c4e4q-e8m0d256-native-v5`. `aiter/ops/iq2r_v5.py`
packs, unpacks, materializes and slices records for TP4 and TP8.
`aiter/ops/iq2r_v5_lookup.py` is the size-preserving signed gate/down lookup
layout that ATOM can apply after TP slicing.

## Recipe (R3)

Implemented in `aiter/quantization/iq2r/glm5/split4d.py`, per expert matrix:

1. **Seed.** 5 rounds of k-means on 4-weight magnitude vectors (up to 131,072
   sampled vectors), normalized by the base encoding's scales (`d` and initial
   group levels from a 1,024-entry IQ2R-v2 checkpoint compiled with the v4 LDLQ
   steps on both gate/up and down).
2. **LDLQ sweep with level choice.** Uses the upper Cholesky factor `U` of
   `(H + 1.0 * mean(diag(H)) * I)^-1` and the exact 4 x 4 diagonal block
   inverses of `U`. Each 32-weight group evaluates all 16 levels and picks the
   one with lowest local LDLQ cost.
3. **7-bit parity constraint.** Within each 32-weight group, each pair of
   4-vectors (one sign byte) takes the lower-cost of two paths:
   - path A: half 0 keeps its natural signs (parity `p`), half 1 is forced to
     parity `p`;
   - path B: both halves are forced to parity `1 - p`.

   "Forced" keeps natural signs if their parity already matches, otherwise
   tries flipping one of the `FLIP_K = 2` smallest-`|target|` coordinates and
   re-picks the codeword for each candidate. Half 1 always sees the LDLQ error
   feedback from half 0.
4. **Codebook refit.** Up to 3 rounds of float64-accumulated, local-metric-
   weighted codebook refits on the moved LDLQ targets (flipped coordinates
   contribute `-|target|`). A round is kept only if total LDLQ cost drops.
5. **Output gains.** Fitted with `<W, g * Wq> / <W, W> = 0.98` (separately for
   gate and up rows on `gate_up`; one gain on `down`).

Hessians:
- `gate_up`: per-layer MoE input Hessian from `calibrate --hessian-dir`:
  `H = H_all / tr(H_all) + H_decision / tr(H_decision)`.
- `down`: per-expert router-weighted down-input Hessian from
  `calibrate --down-hessian-dir`:
  `H_e = sum_t r_t^2 a_t a_t^T / sum_t r_t^2` where `a_t = SiLU(W_g x_t) * (W_u x_t)`,
  normalized to mean diagonal 1 (identity fallback if an expert has zero hits).

Running `encode_split4d(..., parity=False)` uses the same recipe without step 3
(unconstrained 8-bit signs, 2.66 b/w, variant R1).

## Building the corpora

`calibrate.py` takes UTF-8 JSONL files (one JSON object per line with `"text"`,
plus `"kind"` and `"id"` where noted; plain lines also work). It does **not**
apply a chat template and adds no special tokens. Every conversational row must
already be rendered with the model's serving `chat_template.jinja` (role tags
and `<think>...</think>` included), with replies generated by the **FP8
source checkpoint** (temperature 1.0, top_p 0.95) so captured activations match
serving. Each row is fed as its own sequence, truncated to 16,384 tokens.

**Evaluation hygiene:** exclude every prompt, repository instance or problem
from any benchmark you will evaluate on (SWE-bench Verified Mini / Lite,
Terminal-Bench 2, AIME, GPQA).

### 1. Calibration corpus (`calib.jsonl` -> importance + `H_all`)

A general mix of ~160 conversations (~250-300K tokens), large enough that most
of the 19,200 routed experts receive at least 256 routed tokens (experts below
256 fall back to column weight energy). `docs/iq2r_glm53.md` ("Building a
comparable corpus") gives the full prompt sources and per-turn token budgets:

| kind | share | rows | source (non-eval) |
|---|---:|---:|---|
| agent | ~25% | ~10 | mini-swe-agent SWE trajectories + terminal-agent sessions (first 8,192 tokens each) |
| chat | ~20% | ~48 | 24 topics x 2 turns, half thinking on / half thinking off |
| reasoning | ~19% | ~16 | MATH-500 level 4-5 + SuperGPQA hard (`train`), thinking on |
| code | ~12% | ~32 | Python stdlib explain / review / test / refactor + multi-language coding |
| multilingual | ~10% | ~40 | 5 tasks each across 8-10 languages (zh, es, fr, de, ja, ko, hi, ar, ...) |
| long context | ~9% | ~2 | long WikiText-2 train document and full stdlib module Q&A |
| prose | ~6% | ~16 | WikiText-2 train windows (1,024 tokens each, no chat template) |

### 2. Decision corpus (`decision.jsonl` -> `H_decision`)

Used with `calibrate --hessian-dir --decision-text-file`. It captures `H_decision`
at scored positions where FP8's top-1 next token is a decision token: end-of-turn
(`<|endoftext|>`, `<|user|>`, `<|observation|>`), `</think>` or `<tool_call>`.
A single-workload decision corpus does not protect other workloads, so the
corpus must span all conversational kinds.

Build rules:
- **Match the calibration corpus's category shares** across 8 kinds (prose is
  omitted because it has no replies and therefore no decision moments),
  targeting **1.0-1.5M tokens** (~250-300 windows).
- **Complete replies only:** give a large enough `max_tokens` budget (12,000-
  16,000) for full thinking + answer, and **drop any reply cut off by
  `max_tokens`** so every kept row contains genuine `</think>` and end-of-turn
  transitions.
- **Template rendering:** keep `<think>...</think>` on the final assistant turn
  (earlier turns omit reasoning as in serving) and append the trailing
  `<|user|>` role token after the final reply so end-of-turn is scored.
- **JSONL schema:** `{"kind": "<kind>", "id": "<unique-id>", "text": "<rendered>"}`.
  `calibrate.py` groups rows by `"kind"`, computes one trace-normalized Hessian
  per kind, and averages them weighted by each kind's token share in the corpus.

| `kind` | target share | prompt source (non-eval) | budget |
|---|---:|---|---:|
| `chat` | ~21% | UltraChat-200k (`train_sft`) first turn + follow-up turn | 12,000 |
| `swe_agent` | ~13% | FP8 mini-swe-agent trajectories on SWE instances outside eval | agent harness |
| `terminal_agent` | ~13% | FP8 terminus-2 sessions on non-TB2 coding/terminal tasks | agent harness |
| `code` | ~13% | Python stdlib functions + Magicoder-OSS-Instruct (`train`) | 12,000 |
| `science_reasoning` | ~10% | SuperGPQA (`train`, `difficulty == "hard"`) | 16,000 |
| `multilingual` | ~10% | Aya dataset (`train`) across 10 languages (`zho, spa, fra, deu, jpn, kor, hin, arb, por, rus`) | 12,000 |
| `math_reasoning` | ~10% | FP8 reasoning traces on MATH-500 level 4-5 | 16,000 |
| `long_context` | ~10% | WikiText-2 train passages (~45K chars) and large stdlib modules with Q&A | 12,000 |

### 3. Down-Hessian corpus (`down_calib.jsonl` -> per-expert `hdown-L{L}.pt`)

Concatenate `calib.jsonl` and `decision.jsonl` after filtering out any document
that overlaps evaluation benchmarks. Because each of the 256 experts receives
only ~8/256 (~3%) of tokens, `calibrate --down-hessian-dir` accumulates over
**every token** of every row (up to 16,384 tokens per row, no 1M token cap by
default), giving well-conditioned 2,048 x 2,048 down-input Hessians per expert.

## Building the checkpoint end to end

All stages run from `aiter.quantization.iq2r.glm5`. Select GPUs with
`HIP_VISIBLE_DEVICES`.

```bash
# 1-3. Calibration importance, gate/up layer Hessians, and per-expert down Hessians
#      (runs prefill-only in Transformers across all visible GPUs, ~4.3 GB/layer
#      for down Hessians; pass --down-hessian-layers 3-39 / 40-77 on smaller hosts)
python3 -m aiter.quantization.iq2r.glm5.calibrate \
    --model-dir "$FP8" \
    --text-file calib.jsonl \
    --output calibration.pt \
    --decision-text-file decision.jsonl \
    --hessian-dir "$H_GU" \
    --down-hessian-dir "$H_DOWN" \
    --down-hessian-text-file down_calib.jsonl

# 4. Build the 1,024-entry v4 base checkpoint (supplies initial d and seed levels;
#    run layer slices in parallel across GPUs, then one final pass without --layers)
HIP_VISIBLE_DEVICES=$i python3 -m aiter.quantization.iq2r.glm5.compile \
    --model-dir "$FP8" --output-dir "$V4_BASE" \
    --calibration-cache calibration.pt --codebook-entries 1024 \
    --ldlq --ldlq-recipe v4 --hessian-dir "$H_GU" --down-hessian-dir "$H_DOWN" \
    --layers "$LAYER_SLICE"
python3 -m aiter.quantization.iq2r.glm5.compile \
    --model-dir "$FP8" --output-dir "$V4_BASE" \
    --calibration-cache calibration.pt --codebook-entries 1024 \
    --ldlq --ldlq-recipe v4 --hessian-dir "$H_GU" --down-hessian-dir "$H_DOWN"

# 5. Encode all 75 MoE layers with Split 4-D 6-bit + 7-bit parity (one process/GPU)
HIP_VISIBLE_DEVICES=$i python3 -m aiter.quantization.iq2r.glm5.compile_v5 encode \
    --model-dir "$FP8" --base-dir "$V4_BASE" \
    --hessian-dir "$H_GU" --down-hessian-dir "$H_DOWN" \
    --encode-dir "$ENC" --worker "$i" --num-workers 8

# 6. Pack into glm53-packed-v5 layer files and write checkpoint metadata
HIP_VISIBLE_DEVICES=$i python3 -m aiter.quantization.iq2r.glm5.compile_v5 pack \
    --encode-dir "$ENC" --output-dir "$OUT_V5" --worker "$i" --num-workers 8
python3 -m aiter.quantization.iq2r.glm5.compile_v5 setup \
    --base-dir "$V4_BASE" --output-dir "$OUT_V5"
```

Verify an encode against a reference layer file:

```bash
HIP_VISIBLE_DEVICES=0 python3 -m aiter.quantization.iq2r.glm5.compile_v5 verify \
    --model-dir "$FP8" --base-dir "$V4_BASE" \
    --hessian-dir "$H_GU" --down-hessian-dir "$H_DOWN" \
    --layer 40 --experts 0,77,200 --reference "$ENC/layer-0040.safetensors"
```

Checked on layer 40, experts 0/77/200: `compile_v5` reproduces the shipped R3
encode bit for bit (12/12 tensors).

**Reproducibility note on stage 4 (`$V4_BASE`).** `iq2r_v2_learn_codebook` is
not deterministic run to run on GPU: two runs on the same inputs differ on ~10%
of `d` entries while output gains agree to ~1e-4. Thus `compile_v5` is bit-exact
given a base checkpoint, while a freshly rebuilt base is equivalent rather than
byte-identical.

## Recipe of the published checkpoint

The published checkpoint is `GLM-5.3-IQ2Rv5`, the one evaluated under "Results". `$FP8` is the GLM-5.3 block-FP8
checkpoint, Hugging Face `zai-org/GLM-5.3` at revision `ba32f8c19c8738e2c57c71798c601d477a7bf844`
(`model_config_sha256` `81d66e3cc5d9abd08d64c4bf236fb9acbbaa984915a06492dcbec904d01ab5c1` as `calibrate` hashes
its config). Directory digests below are the sha256 of the directory's sorted `sha256sum` list (one line per
file, `<sha256>  <relative path>`, sorted by path).

1. **Importance and gate/up layer Hessians**: exactly steps 1-4 of "Recipe of the published checkpoint" in
   `docs/iq2r_glm53.md`, with the calibration corpus v2 (`corpus.jsonl`, sha256 `1aab8c26...891bc8`) and the decision
   corpus v2 (`decisions.jsonl`, sha256 `f1c60e0f...21ecd7`). The layer files record
   `iq2r_calibration_sha256 = f41cf225f3ceaa2253378c84f44ba9b02c9a8071243f55ab2870e1a406e2f9b8` and the Hessian digest
   `03658f3387c4d4591f6e1b828b71856555ba53573f03bb11a9e7fb5f4f14bfdd`. The Hessian directory (76 files,
   22,649,421,518 bytes) has directory digest `3ca42aaa34185a364f5263f2028157bdbd4ab52109a5c74aac7a50055e3c91ee`.
2. **Per-expert down Hessians.** Corpus: the calibration and decision corpora above (432 rows, 1.50M tokens) minus
   26 rows that share a non-boilerplate n-gram with a test set (24-grams: SWE-bench Lite test problem statements,
   the 89 Terminal-Bench 2.0 instructions, AIME 2024-2025) or with development data (64-grams); 406 rows, 1.29M
   tokens, every token fed. `H_e` as in "Recipe (R3)", stored FP16 with mean diagonal 1. Routed tokens per expert:
   per-layer medians 36.0K-40.5K; 7 of 19,200 experts received fewer than 2,048 tokens (minimum 239). The current
   equivalent is

       python3 -m aiter.quantization.iq2r.glm5.calibrate --model-dir $FP8 \
           --text-file corpus.jsonl --output calibration.pt \
           --down-hessian-dir hdown --down-hessian-text-file down_calib.jsonl

   with `down_calib.jsonl` the 406 kept rows. The capture ran with an earlier tool that `calibrate
   --down-hessian-dir` reimplements, and the kept rows' rendered texts were not retained, so this step can be
   repeated but not byte-matched. The directory (76 files, 161,061,850,878 bytes) has directory digest
   `5d6edf2e9dc1131d1123b0c080477db2c12fdf14b630c702b59ccc8f6bcd8d34`.
3. **v4 base** (`d`, group levels and the 1,024-entry gate/up/down encode that seeds v5), damping 1.0, 3 codebook
   rounds, gain 0.98, one worker per GPU over the layers and then one run without `--layers`:

       HIP_VISIBLE_DEVICES=$i python3 -m aiter.quantization.iq2r.glm5.compile --model-dir $FP8 \
           --output-dir v4-base --calibration-cache calibration.pt --codebook-entries 1024 \
           --ldlq --ldlq-recipe v4 --hessian-dir hessians --down-hessian-dir hdown --layers $LAYER

   Its layer files record `iq2r_v4_recipe` `H3H2:r3` (gate/up) and `iq2r_v4_down_recipe` (down). The
   directory (163 files, 250,257,846,641 bytes) has directory digest
   `a711a865cd79b200a7fa96524053b2f6aae0bcd48319794238cf052a599e0c76`. `iq2r_v2_learn_codebook` is not deterministic
   on GPU, so a rebuilt base is equivalent, not identical.
4. **R3 encode**, 8 GPUs, about 7.3 hours:

       HIP_VISIBLE_DEVICES=$i python3 -m aiter.quantization.iq2r.glm5.compile_v5 encode --model-dir $FP8 \
           --base-dir v4-base --hessian-dir hessians --down-hessian-dir hdown --encode-dir enc \
           --worker $i --num-workers 8

   The published encode ran with the earlier experiment encoder; `compile_v5 verify` reproduces it bit for bit
   (layer 40, experts 0/77/200, 12 of 12 tensors). The encode directory (83 files, 297,281,517,763 bytes) has
   directory digest `059d0b58347878eec084085848e1fb7006f73eeebc1bb255e0c8ae1ad38b5092`.
5. **Pack and set up**:

       python3 -m aiter.quantization.iq2r.glm5.compile_v5 pack --encode-dir enc --output-dir $OUT_V5
       python3 -m aiter.quantization.iq2r.glm5.compile_v5 setup --base-dir v4-base --output-dir $OUT_V5

   The first published copy was packed with an earlier script: its layer files carry no metadata and its index's
   `total_size` was left at the base's value. Repacking the same encode with `compile_v5 pack` and `setup` gives
   the release copy: all 150 layer files have identical tensors (dtype, shape, offsets and bytes), and the six
   non-expert shards, tokenizer, chat template and generation config are byte-identical. Its layer files carry the
   metadata below and its `total_size` is recomputed (260,342,235,416). The release directory (163 files,
   260,363,362,240 bytes) has directory digest
   `39de52cfe18f33354dc824a0abe23f33b9779ba7907af5bf0b588765d0221fab`.

Fixed in the code (no flags):

| Setting | Value |
|---|---|
| codebook | 64 entries x 4 weights, E4M3 in [2^-6, 16], one per matrix (interleaved gate/up share one) |
| codebook seed | 5 k-means rounds on up to 131,072 sampled magnitude vectors normalized by the base `d` and levels; seed `1000 * layer + expert` (`+ 500` for down) |
| LDLQ | damping `1.0 * mean(diag(H))`, 4 x 4 diagonal block inverses, 16 levels tried per 32-weight group |
| parity | paths A/B per sign byte, `FLIP_K = 2` |
| codebook refits | up to 3 rounds, kept only if the LDLQ cost drops |
| gain | `<W, g Wq> / <W, W> = 0.98`, gate and up rows separately |
| Hessians | gate/up `H_all / tr + H_decision / tr`; down per expert |
| shared expert, attention, dense and MTP layers | copied as block FP8 |

Metadata in every layer file of the release copy (`iq2r-layer-NNNN-{gate-up,down}.safetensors`):

| Key | Value |
|---|---|
| `format` | `pt` |
| `iq2r_format` | `iq2r-64x4-parity7-c4e4q-e8m0d256-native-v5` |
| `iq2r_layout` | `glm53-packed-v5` |
| `iq2r_layer` | `3` ... `77` |
| `iq2r_projection` | `gate_up` or `down` |

Reproducing it. Neither corpus nor the Hessians are published, the down-Hessian texts were not kept, and the v4
base is not bit-reproducible. A rebuild from public data with these steps gives a comparable checkpoint, not the
same bytes. From the kept inputs (steps 1-3), steps 4-5 reproduce the release copy exactly.

## Serving (ATOM)

ATOM selects the v5 path automatically from `config.json` (`"iq2r_layout": "glm53-packed-v5"`):

```bash
ATOM_MONO_ENABLE=0 python3 -m atom.entrypoints.openai_server \
    --model "$OUT_V5" --served-model-name zai-org/GLM-5.3 \
    --chat-template "$OUT_V5/chat_template.jinja" \
    --tensor-parallel-size 4 --max-model-len 262144 --kv_cache_dtype fp8 \
    --online_quant_config '{"global_quant_config":"ptpc_fp8","exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate","*.mlp.experts","*.mlp.shared_experts*"]}' \
    --max-num-seqs 256 --max-num-batched-tokens 16384 \
    --cudagraph-capture-sizes "[1,2,4,8,16,32,64,128,256]" \
    --gpu-memory-utilization 0.9
```

Environment switches, registered in ATOM's `atom/utils/envs.py` and listed in its
`docs/environment_variables.md`. All but `ATOM_IQ2R_VALIDATE_OVERLAP` are part of
ATOM's compile cache key, so different flag sets never share a cached graph:

| variable | default | what it does | scope |
|---|---:|---|---|
| `ATOM_IQ2R_FUSE_SHARED` | `1` | fuse the shared expert into IQ2R decode launches (`0` = separate block-FP8 MLP) | TP4, TP8 |
| `ATOM_IQ2R_SHARED_BLOCK_FP8` | `1` | keep original 128 x 128 block-FP8 shared weights in fused slot 8 (`0` = legacy MXFP8 re-quant) | TP4, TP8 |
| `ATOM_IQ2R_V5_SIGNED_GATE` | `0` | size-preserving signed gate lookup after TP slicing | TP4, TP8 |
| `ATOM_IQ2R_V5_SIGNED_DOWN` | `0` | size-preserving signed down lookup after TP slicing | TP4 |
| `ATOM_IQ2R_V5_FUSED_ROUTER` | `0` | fused biased top-8 routing + decode route prep for small decode batches | pure TP |
| `ATOM_IQ2R_V5_DECODE_ROUTER` | `0` | BF16 decode gate GEMM in the gfx950 FP32 reduction order (FP32 router, probed against the reference gate per layer) | TP4, TP8 decode |
| `ATOM_IQ2R_V5_PREFILL_SHARED_ADD` | `0` | add shared-expert output in the final prefill reduction (BF16) | TP4 prefill |
| `ATOM_IQ2R_V5_PREFILL_OVERLAP` | `0` | overlap separate shared MLP with routed gate in long prefill | TP4 prefill |
| `ATOM_IQ2R_V5_COMM_OVERLAP` | `0` | overlap TP4 prefill reductions with router slices and permuted RMSNorm | TP4 prefill |
| `ATOM_IQ2R_V5_PREFILL_GRAPHS` | unset | comma list of prefill lengths (multiples of 1024 up to 7168) whose post-attention block replays from a HIP graph; the first replay is checked byte-for-byte against eager | TP4, TP8 prefill |
| `ATOM_IQ2R_VALIDATE_OVERLAP` | `0` | debugging: check every overlapped prefill and graph replay against eager (slow) | TP4 prefill |

Each opt-in is designed to give the default path's bits; the MoE kernels are
checked with `torch.equal`, and the router, decode gate, overlap slices and
graphs are probed against the default path at startup or first use. With the
recommended set below, first requests at 8K/16K/32K matched the defaults byte
for byte at TP8 in every check, and at TP4 in all but one server start (see
"Status and known limitations").

Recommended opt-in set (measured on TP4 and TP8; the first two are defaults):

```bash
export ATOM_IQ2R_FUSE_SHARED=1 ATOM_IQ2R_SHARED_BLOCK_FP8=1
export ATOM_IQ2R_V5_SIGNED_GATE=1 ATOM_IQ2R_V5_FUSED_ROUTER=1 ATOM_IQ2R_V5_DECODE_ROUTER=1
export ATOM_IQ2R_V5_PREFILL_SHARED_ADD=1 ATOM_IQ2R_V5_PREFILL_OVERLAP=1 ATOM_IQ2R_V5_COMM_OVERLAP=1
export ATOM_IQ2R_V5_PREFILL_GRAPHS=1024
export ATOM_IQ2R_V5_SIGNED_DOWN=1   # TP4; use 0 on TP8 (original down layout)
```

## Correctness

- `op_tests/test_iq2r_v5_format.py`: sizes/bpw, parity rejection, unconditional
  synthetic pack/unpack round-trip, bit-exact materialize vs
  `split4d.materialize_split4d`, and TP4/TP8 slicing commutativity (plus
  optional full 75-layer checks when `IQ2R_V5_ENCODE_DIR` is set).
- `op_tests/test_iq2r_split4d.py`: parity sweep, 7-bit reconstruction,
  `encode_split4d`, and `compile_v5` `pack`/`setup` unit tests.
- `op_tests/test_iq2r_v5_lookup.py`, `op_tests/test_iq2r_v5_shared.py`: signed
  lookup layouts and in-kernel block-FP8 shared expert.
- `op_tests/test_iq2r_glm5_calibrate.py`, `op_tests/test_iq2r_glm5_compile.py`,
  `op_tests/test_iq2r_ldlq.py`, `op_tests/test_iq2r_glm53.py`: calibration
  (including down Hessians), v4/v5 compilation, LDLQ and gfx950 MoE kernels.
- Complete MoE outputs on real layers 10/40/70 (TP4 and TP8, `M = 1..512`, both
  routed-only and fused block-FP8 shared expert) are bit-identical across
  optimizations.

Test plan run on this branch (MI350X, gfx950, fresh JIT build):

- [x] IQ2R op tests under `python3 -m pytest`: 381 passed, 33 skipped (launch choices that do not cover a shape).
- [x] MoE outputs on real layers 10/40/70, TP4 and TP8 rank slices, M = 1..512: 36/36 `torch.equal` against the
  reference build, twice, and identical between two processes.
- [x] `op_tests/test_rmsnorm_permuted.py`: every width, slab size and output type; bit-identical to the identity order.
- [x] Main's top-k tests (`test_moeTopkSoftmax`, `test_moe_topk_gating`, `test_fused_moe_router`,
  `test_topk_softmax`, `test_topk_softmax_shared_gate`) and `test_rmsnorm2dFusedAddQuant`. `biased_grouped_topk` and
  `grouped_topk` outputs are bit-identical to the build before the top-k move on 180 cases; timing within noise.
  The existing RMSNorm kernels compile to identical ISA.
- [x] `op_tests.tuning_tests.test_config_shape_collision`; the IQ2R config family merges cleanly.
- [x] ruff 0.16.0 and black clean on the changed files (aiter and ATOM).
- [x] ATOM `tests/test_envs.py`, `tests/test_iq2r_cache_hash.py`, `tests/test_quant_config.py`,
  `tests/gpu/test_iq2r_moe_method.py`.
- [x] Served at TP4 and TP8, defaults and opt-ins: first requests at 8K/16K/32K byte-identical across builds and
  flag sets (one TP4 opt-in exception, see "Status and known limitations"); a chat smoke test of 36 replies
  (factual, arithmetic, code, translation, reasoning, poetry; greedy and sampled) with no empty, looping or
  script-switching output.

## Results (MI350X)

### Speed and memory against MXFP4 A4W4

Build `glm-5.3-iq2r-v5-rc2` (this code), checkpoint as in "Recipe of the published checkpoint", recommended
opt-ins (`ATOM_IQ2R_V5_SIGNED_DOWN=1` at TP4, `0` at TP8), against native MXFP4 A4W4: the FP8 checkpoint with
`--online_quant_config '{"global_quant_config":"ptpc_fp8","layer_quant_config":{"*expert*":"mxfp4"},"exclude_layer":["lm_head","model.embed_tokens","*.mlp.gate"]}'`.
Both arms: `ATOM_MONO_ENABLE=0`, FP8 KV cache, `--max-model-len 262144 --max-num-seqs 256
--max-num-batched-tokens 16384 --cudagraph-capture-sizes "[1,2,4,8,16,32,64,128,256]"
--gpu-memory-utilization 0.9 --no-enable_prefix_caching`. Each arm had 3 independent server starts per TP width,
each with an empty compile cache; TP4 pairs ran at the same time on disjoint GPU sets, swapped every start, and
TP8 ran one arm at a time on all 8 GPUs. Every point is ATOM's benchmark client, plain completions with random
tokens:

```bash
python3 -m atom.benchmarks.benchmark_serving --backend openai --base-url http://127.0.0.1:$PORT \
    --model $FP8 --served-model-name zai-org/GLM-5.3 --dataset-name random \
    --random-input-len 1024 --random-output-len 1024 --random-range-ratio 1.0 --ignore-eos \
    --max-concurrency $C --num-prompts $((2 * C > 4 ? 2 * C : 4)) --num-warmups 2 --seed 0
# single-request prefill: --random-input-len 1024|8192|32768 --random-output-len 1 --max-concurrency 1 --num-prompts 12
```

Medians over the 3 starts (ms; v5 / MXFP4 ratios, lower latency and higher throughput are better). The last column
says whether v5 was better in all 3 paired starts (win), in none (loss) or in some (mixed), for TPOT, output
tokens/s and TTFT:

| TP | c | MXFP4 TPOT | v5 TPOT | ratio | MXFP4 TTFT | v5 TTFT | ratio | tok/s ratio | TPOT / tok/s / TTFT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1 | 10.954 | 10.612 | 0.969 | 93.9 | 78.4 | 0.835 | 1.034 | win / win / win |
| 4 | 2 | 10.678 | 10.392 | 0.973 | 111.3 | 126.1 | 1.133 | 1.031 | win / win / mixed |
| 4 | 4 | 11.520 | 11.064 | 0.960 | 255.7 | 252.9 | 0.989 | 1.040 | win / win / mixed |
| 4 | 8 | 12.902 | 12.753 | 0.988 | 366.5 | 389.4 | 1.063 | 1.010 | win / win / loss |
| 4 | 16 | 15.398 | 15.238 | 0.990 | 609.8 | 685.6 | 1.124 | 1.006 | win / win / loss |
| 4 | 32 | 19.225 | 18.342 | 0.954 | 959.1 | 1,001.3 | 1.044 | 1.045 | win / win / mixed |
| 4 | 64 | 24.638 | 23.257 | 0.944 | 1,587.3 | 1,638.0 | 1.032 | 1.053 | win / win / loss |
| 4 | 128 | 32.205 | 31.163 | 0.968 | 2,822.0 | 2,894.9 | 1.026 | 1.029 | win / win / loss |
| 4 | 256 | 42.368 | 42.447 | 1.002 | 5,243.0 | 5,413.2 | 1.032 | 0.996 | mixed / mixed / mixed |
| 8 | 1 | 11.082 | 10.479 | 0.946 | 96.9 | 65.2 | 0.673 | 1.060 | win / win / win |
| 8 | 2 | 11.382 | 10.344 | 0.909 | 101.8 | 121.3 | 1.191 | 1.098 | win / win / mixed |
| 8 | 4 | 11.044 | 10.666 | 0.966 | 190.7 | 166.6 | 0.874 | 1.037 | win / win / win |
| 8 | 8 | 11.989 | 11.303 | 0.943 | 307.3 | 296.4 | 0.964 | 1.060 | win / win / mixed |
| 8 | 16 | 13.115 | 12.831 | 0.978 | 401.0 | 435.0 | 1.085 | 1.021 | win / win / loss |
| 8 | 32 | 15.061 | 14.482 | 0.962 | 651.2 | 668.4 | 1.026 | 1.038 | win / win / loss |
| 8 | 64 | 19.320 | 18.119 | 0.938 | 1,040.2 | 1,101.7 | 1.059 | 1.060 | win / win / loss |
| 8 | 128 | 23.816 | 22.979 | 0.965 | 1,808.5 | 1,950.4 | 1.078 | 1.027 | win / win / loss |
| 8 | 256 | 31.209 | 30.819 | 0.987 | 3,341.2 | 3,649.5 | 1.092 | 1.003 | win / win / loss |

Single-request prefill TTFT (ms), median [min-max] over the 3 starts:

| TP | input tokens | MXFP4 | v5 | ratio | result |
|---:|---:|---:|---:|---:|---|
| 4 | 1,024 | 87.7 [86.3-88.9] | 75.9 [75.1-76.2] | 0.866 | win (3/3) |
| 4 | 8,192 | 418.4 [416.6-419.0] | 411.5 [408.4-412.2] | 0.983 | win (3/3) |
| 4 | 32,768 | 1,692.1 [1,678.0-1,695.2] | 1,601.2 [1,598.7-1,605.7] | 0.946 | win (3/3) |
| 8 | 1,024 | 90.4 [89.2-91.1] | 58.8 [58.6-59.9] | 0.650 | win (3/3) |
| 8 | 8,192 | 306.6 [305.3-306.9] | 332.8 [332.4-333.1] | 1.085 | loss (0/3) |
| 8 | 32,768 | 1,265.6 [1,265.4-1,266.5] | 1,334.4 [1,332.1-1,337.6] | 1.054 | loss (0/3) |

KV cache per GPU at `--gpu-memory-utilization 0.9` (ATOM's `sub-pool kv` line, GiB): **TP4 171.5 vs 137.5
(1.25x)**, TP8 198.0 vs 181.7 (1.09x). All 18 v5 starts gave first requests at 8K/16K/32K byte-identical to the
default path.

### Quality against MXFP4

Accuracy against MXFP4 is within run-to-run noise. These ran on earlier builds of the same checkpoint whose MoE
outputs are bit-identical (`torch.equal`, real layers, TP4/TP8, M = 1-512) to these kernels' reference:

| benchmark | v5 | MXFP4 | paired test |
|---|---:|---:|---|
| Terminal-Bench 2.0 (89 tasks, 1 attempt, terminus-2, T 0.95, thinking capped at 16K + 4K; native MXFP4 A4W4, side by side) | 58/89 | 61/89 | exact McNemar p = 0.58 (5 vs 8 discordant) |
| SWE-bench Verified Mini (50 tasks x 2 runs, mini-swe-agent, T 0.95; weight-only MXFP4: MXFP4-rounded experts on the block-FP8 path) | 75/100 | 77/100 | exact McNemar p = 0.69 |
| AIME 2024+2025 (60 problems x 2 passes x 2 runs, T 1.0, 24K thinking + 8K answer; first native build with the MXFP8 shared-expert copy; weight-only MXFP4) | 226/240 | 224/240 | - |
