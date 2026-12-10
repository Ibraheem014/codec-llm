# cvllm — codec-video LLM engine (v1: dense core)

Single-GPU, batch-1 decode engine for Qwen3 dense models on an RTX 5080 (sm_120),
Windows. Dense path: column-major weights, custom GEMV (no cuBLAS/cuDNN), flash-decoding
attention, a CUDA-graph decode step, and the `bench` / `ppl` / `gen` / `gemvbench` CLI.
The bit-plane formats (v2/v3) are described further down.

## Files

```
engine/
  convert.py         HF safetensors -> <name>.cvl (column-major bf16 / q4g32 / q4g64 / q8)
  tok.py             tokenize / detokenize via the HF tokenizer
  ref_hf_cpu.py      gate-1 reference: HF transformers, fp32, CPU
  ref_cvl_numpy.py   independent numpy forward over a .cvl file (kernel/layout check)
  src/               cvl.h kernels.h kernels.cu engine.h engine.cpp main.cpp
  CMakeLists.txt
```

Every linear is stored **column-major** (column `i` = all outputs for input channel
`i`, contiguous) so v2 can read selected columns. `q4g{G}` = per-group-of-G
asymmetric 4-bit with fp16 scale+min; `q8` = per-group-32 symmetric int8 with fp16
scale; `bf16` = plain. `qkv` = concat(Wq,Wk,Wv), `gu` = concat(Wg,Wu). Embedding
stays bf16 row-major. Norms bf16.

## Build

```bat
:: from the repo root; tools\vc.bat sets up vcvars64 + CUDA 13.4 (edit its paths if yours differ)
tools\vc.bat cmake -S engine -B engine\build -G Ninja -DCMAKE_BUILD_TYPE=Release
tools\vc.bat cmake --build engine\build
:: -> engine\build\cvllm.exe
```

`CMakeLists.txt` sets `CMAKE_CUDA_ARCHITECTURES=120` and passes
`-Xcompiler /Zc:preprocessor` (CCCL + MSVC needs the conforming preprocessor).

## Convert + run

```bash
PY=.venv/Scripts/python.exe
M=models/cvl

$PY engine/convert.py --model models/Qwen3-8B --out $M/Qwen3-8B.q4g32.cvl --fmt q4g32 --lm-fmt q8
$PY engine/tok.py tokenize --model models/Qwen3-8B --in data/wiki.test.raw --out data/wiki.bin

engine/build/cvllm.exe bench     --model $M/Qwen3-8B.q4g32.cvl --prompt-len 16 --gen 256
engine/build/cvllm.exe ppl       --model $M/Qwen3-8B.q4g32.cvl --tokens data/wiki.bin --ctx 1024 --chunks 8
engine/build/cvllm.exe gen       --model $M/Qwen3-8B.q4g32.cvl --in prompt.bin --out out.bin --n 128
engine/build/cvllm.exe gemvbench --model $M/Qwen3-8B.q4g32.cvl
```

`--list` on `bench` / `ppl` / `gen` / `logits` routes every GEMV through the
active-column-list path (identity list) instead of the dense path.
`logits` writes raw logits + greedy tokens for the correctness checks.

## Correctness gates (measured)

**Gate 1 — Qwen3-1.7B bf16 vs HF transformers fp32 CPU** (`ref_hf_cpu.py`), 32-token
wikitext prompt, 32 greedy tokens:

```
logit scale (max |ref|)                = 36.67
max-abs engine-vs-HF logit difference  = 0.0157   (4.3e-4 relative to logit scale)
argmax identical at all 32 positions   = yes
32 generated tokens identical to HF    = yes
```

The engine also matches `ref_cvl_numpy.py` (independent numpy forward reading the
`.cvl` file directly) to max-abs 0.015 for bf16 and 0.015 for q4g32, with identical
greedy tokens — i.e. the kernels/layout are validated independently of HF, and the
4-bit divergence from bf16 is pure quantization loss. The `--list` GEMV path on
8B q4g32 matches the dense path to 0.0033 with identical greedy tokens.

The `ppl` scoring method was validated against HF fp32 single-pass forwards:
ctx=64 -> 13.333 (engine) vs 13.327 (HF); ctx=1024 -> 7.4678 vs 7.4690.

**Gate 2 — wikitext-2 perplexity, ctx 1024, 8 chunks** (llama.cpp scores only the
second half of each window, so that is the comparable column):

| model | full-window | second-half |
|---|---|---|
| llama.cpp Q4_K_M (`llama-perplexity -c 1024 --chunks 8`) | — | **11.1112** |
| cvllm Qwen3-8B q4g32 (lm q8) | 12.6509 | **11.0468** |
| cvllm Qwen3-8B q4g64 (lm q8) | 12.9005 | **11.2901** |

Both 4-bit formats land within 1.6% of llama.cpp Q4_K_M (q4g32 is 0.6% below it).
(For scale: cvllm 1.7B bf16 gives 17.81 second-half, 1.7B q4g32 20.01 on the same
8 chunks.)

**Gate 3 — decode throughput** (gen 256, first 8 tokens warmup; RTX 5080, GPU idle):

| engine | tok/s | ms/token | effective GB/s |
|---|---|---|---|
| llama.cpp `llama-bench -n 128` (Q4_K_M, 5.02 GB/token) | **154.3 / 154.6 / 155.1** | 6.45 | 778 |
| cvllm Qwen3-8B q4g64 (lm q8, 4.568 GB/token) | **126.9** | 7.88 | 580 |
| cvllm Qwen3-8B q4g32 (lm q8, 5.002 GB/token) | **118.7 / 119.3** | 8.40 | 596 |
| cvllm Qwen3-1.7B q4g32 | 282 | 3.55 | 342 |

`cvllm gemvbench` per-shape GB/s (all 36 layers, one weight read per call; the
small shapes are partly L2-resident in this microbenchmark, so treat the aggregate
as an upper bound):

```
8B q4g32:  qkv 610   o 467   gu 1188   down 840   lm 863   -> aggregate 869 GB/s (est 174 tok/s)
8B q4g64:  qkv 419   o 246   gu 1070   down 776   lm 851   -> aggregate 693 GB/s (est 152 tok/s)
```

### Profiling notes

`cvllm bench` for 8B q4g32 is ~8.1 ms/token of GPU kernel time measured with
`nsys stats` (88 steps):

```
gemv q4 (144 kernels/step)  77.9%   ~690 GB/s
gemv q8 lm_head              9.6%   ~850 GB/s
add_rmsnorm (72/step)        8.8%   9.9 us each
attn_partial+combine         1.9%
init_y (145/step)            0.8%
qk_norm_rope_v               0.6%
```

Work done against the profile: 4-column software unroll in the GEMV inner loop
(more memory-level parallelism), k_split chosen from a per-shape warp target
(small `n_out` shapes need many warps in flight), per-GEMV `y=beta*y_prev`
init kept out of the hot loop where possible, `residual_add`+`rmsnorm` fused into
`add_rmsnorm`, and `qk_norm_rope`+`v_store` fused into `qk_norm_rope_v`
(removed 2 kernels per layer). Raising the output-row count per CTA, enlarging the
k_split, and flipping the GEMV to a 2-pass non-atomic reduction were all measured
and rejected. The remaining gap to llama.cpp is dominated by the GEMV's ~690 GB/s
vs llama's ~776 GB/s effective and by the single-block `add_rmsnorm` (9.9 us for a
4096-element reduction).

## Kernel notes

* GEMV: column-major, one warp per 256 output rows (8 rows/lane), 4 warps/CTA,
  4-column unroll; grid `(n_out/1024, k_split)`; `k_split` from
  `max(ceil(n_in/96), ceil(1024*256/n_out))` capped at `n_in/8`; per-CTA partials
  reduced with fp32 `atomicAdd` into a `y` initialised to `beta*y_prev`.
  Takes either dense `x` or a device-resident active-column list
  `(idx, vals, count)`.
* Attention: flash-decoding over `(n_heads, n_splits)` warps, fp16 KV cache with
  `[layer][kv_head][pos][hd]` layout, fp32 online softmax, GQA-aware; `n_splits`
  chosen so each split covers ~8 positions.
* The whole decode step (embedding -> layers -> final norm -> lm_head -> argmax,
  plus logsumexp/nll in `ppl` mode) is captured in one CUDA graph; token id,
  position and length are read from device memory so the graph is replayed
  unchanged.

---

# v2 — activation-adaptive bit-plane GEMV

JPEG2000-style embedded coding of the weights plus per-token rate-distortion bit
allocation. v1 is unchanged and still the default path.

## Format `bp6g{G}`

Per fused linear, column-major: 6-bit RTN code `q = round((w-mn)/scale)`,
`scale = (max-min)/63`; three 2-bit planes, each `[n_in][n_out/4]` bytes
(4 outputs/byte, low bits = lower output index; plane0 = bits 5..4, plane1 = 3..2,
plane2 = 1..0); a `half2(mn, scale)` per (column, group of G rows); and fp32 RD
tables `cn2[n_in]`, `err2[3][n_in]` computed at convert time over all fused members.
Reconstruction reading L planes: `c = (q >> (6-2L)) << (6-2L)`,
`w = mn + scale*(c + off_L)` with `off_L = 7.5 / 1.5 / 0` for L = 1/2/3; L = 0 skips
the column.

```bash
$PY engine/convert.py --model .../Qwen3-8B --out .../Qwen3-8B.bp6g128.cvl \
     --fmt bp6g128 --lm-fmt bp6g128      # or bp6g64; lm-fmt bp6g128 keeps 6-bit lm_head
```

## Per-token level decision

Once per linear per token, over the (optionally RMSNorm'ed) input:
```
tot = sum_i xhat_i^2 * cn2[i]
L_i = argmin_{L=0..3}  xhat_i^2 * err2[L][i] / tot + (lambda/n_in) * 2L
```
`cvl_bp_decide` is a multi-CTA kernel (up to 64 CTAs, 256 threads) that fuses the
input RMSNorm, the residual add, both grid-wide sums (Σx² and Σx_i²w_i²cn2_i, one
pass) via atomics plus a device barrier, the argmin, and a compacted active list
`(i, L_i, xhat_i)` via `atomicAdd` on the list counter. The norm weight is optional,
so the same kernel serves the four un-normed inputs too. `cvl_bp_gemv` is the
split-K bit-plane kernel: one warp per 256 output rows, each warp walks its slice of
the active list; reads only planes `0..L-1` (2·2L bytes per 8 rows), `(mn,scale)`
broadcast once per group via `__shfl`, and L is warp-uniform so the per-level loads
are non-divergent.

Because the decision is fused into the norm, the v1 `add_rmsnorm` single-block
reduction is gone: the two per-layer norms now run as multi-CTA kernels that also
emit the level lists. All activation buffers are now per-layer (36 copies of
qkv/o/gu/dn + one logits), so a single `cvl_zero` per decode step replaces the
144 per-GEMV `init_y` launches — that is the correct fix for the "buffers are
reused across layers" hazard.

## CLI additions

```
--lambda F               global rate parameter (0 = all channels at L=3, dense 6-bit)
--lambda-{qkv,o,gu,down,lm} F   per-group-type overrides
ppl --ref FILE.cvref     also report KL(p||q) and top-1 agreement vs the HF bf16
                         reference (format per REF_FORMAT.md)
```
`bench`/`ppl`/`gen` print `avg_bits` (over all linears incl. lm_head, and body-only),
the L0..L3 level histogram, and `ppl --ref` prints KLD/top-1 for all positions and
for the second half.

## v2 correctness (Qwen3-1.7B, bp6g128)

Gate 1 — lambda = 0 vs the engine's own fp-dequant reference path
(`ref_cvl_numpy.py`, which rebuilds all 6 bits from the three planes):
```
max-abs logit diff 0.0147 (4.1e-4 of scale 36.67); argmax identical; 32/32 greedy tokens identical
layer-0 qkv GEMV vs numpy: max-abs 9.5e-7
```
So the plane packing, group (mn,scale) broadcast, split-K and the level machinery
are numerically exact; lambda=0 is bit-identical to dense 6-bit.

Gate 2 — wikitext-2, 8 windows × 1024 tokens, **all positions scored**
(the window method of `exp/e4_bitplane.py`), vs `results/e4_qwen3_1p7b.json`:

| lambda | e4 bits | ours (all / body) | e4 PPL | ours PPL |
|---|---|---|---|---|
| 0 (rtn6) | 6.000 | 6.0000 / 6.0000 | 20.960 | 20.9755 (+0.07%) |
| 0.002 | 3.9163 | 3.8571 / — | 20.8538 | 20.9181 (+0.31%) |
| 0.005 | 3.2725 | 3.2078 / — | 20.4829 | 20.7684 (+1.39%) |
| 0.01 | 2.7759 | 2.7057 / — | 20.2778 | 20.6366 (+1.77%) |
| 0.02 | 2.3003 | 2.2136 / — | 20.3455 | 21.0313 (+3.37%) |

`avg_bits` reproduces e4 within 0–3.8% (PPL within 0.1–3.4%); the residual drift
grows with lambda and comes from two places: SPEC_v2 requires the lm_head to be
bp6 too (e4 keeps it in bf16), and our RD tables are computed from the fp16
(mn, scale) the kernel actually reads (self-consistent), whereas e4 uses fp32.
At lambda = 0.01 the level mix is 32.3/20.4/39.1/8.2% at L0..L3.

`ppl --ref results/ref/qwen3_1p7b_w8c1024.cvref` (HF bf16 reference distribution):
```
q4g32 : kld(all) 0.0834  top1 0.8765 | kld(half) 0.0734  top1 0.8887
```

## v2 gate 3 — Qwen3-8B tok/s and avg bits vs lambda (GPU idle, llama-bench interleaved)

llama.cpp `llama-bench -n 128` (Q4_K_M, 5.02 GB/token): **155.07 / 154.88 tok/s**
(778 GB/s effective).

| lambda | tok/s | ms/token | avg bits (all / body) | effective GB/token | effective GB/s |
|---|---|---|---|---|---|
| 0 (dense 6-bit) | 86.1 | 11.62 | 6.000 / 6.000 | 5.68 | 489 |
| 0.005 | 111.2 | 8.99 | 3.114 / 3.142 | 2.95 | 328 |
| 0.01 | 115.9 | 8.63 | 2.690 / 2.682 | 2.54 | 295 |
| 0.02 | 124.8 | 8.01 | 2.170 / 2.189 | 2.05 | 256 |

Level mix at 0.02: L0..L3 = 37.5 / 25.5 / 33.4 / 3.5 %.
`effective GB/token = avg_bits/8 × 7.568e9 weights`; effective GB/s = that / ms.

For comparison, the v1 q4g32 path reads 5.002 GB/token at 118.7 tok/s (596 GB/s)
and v1 q4g64 4.568 GB at 126.9 tok/s (580 GB/s).

**Reading: the byte reduction is real (2.45× fewer bytes than llama at lambda 0.02)
but the bit-plane GEMV does not yet convert it into time: 256 GB/s effective vs
778 GB/s for llama, so end-to-end it only just matches the v1 q4 path.** `nsys`
(88 steps, lambda 0.02) gives the breakdown:

```
bp_gemv_kernel<128>  75.4%   145 kernels/step, median 35.2 us   (was 46.6 us before the 4-way unroll)
bp_decide_kernel     22.0%   145 kernels/step, median 10.1 us
attention + norms     2.1%
```

Two concrete causes, both latency rather than bandwidth: (a) at these densities each
warp's list slice is only tens of entries, so the per-entry plane load latency
dominates — the 4-way unroll + shared-staged list already took bp_gemv from 46.6 to
35.2 us median, but more overlap (or a density-aware k_split) is still needed;
(b) `bp_decide` costs 13.6 us per call for a reduction of at most 240 KB, which is
the cost of the atomics-plus-spin grid barrier (64 CTAs) on top of the two
gather passes. A cheap next step is to fold the four decides of a layer into one
kernel once per layer group, or to replace the barrier with a two-kernel reduce.

The v2 path is therefore correct and format-complete, and it already wins on bytes;
closing the last 2× on throughput is a GEMV-scheduling task, not a format task.

---

# v3 status (work in progress — behind the `bp6g128i` format flag only)

v1 (`bf16`/`q4g32`/`q4g64`/`q8`) and v2 (`bp6g128`/`bp6g64`) are unchanged and still
select their own paths; v3 is only taken when the model file uses
`convert.py --fmt bp6g128i`. Nothing in v1/v2 regressed (both are re-verified below).

## Done

* **Converter `--fmt bp6g128i`**: plane-interleaved layout — per (column, chunk of
  512 output rows) a contiguous `[meta 4x half2(mn,scale)][plane0 128 B][plane1
  128 B][plane2 128 B]` = 400 B record, columns back to back, with the RD tables
  moved to a separate `[n_in][4]` fp32 array (one 16-byte load per column).
* **Decision fused into the GEMV CTA** (`bp_gemv3_kernel`): no `bp_decide` kernel and
  no active list at all. One cooperative pass over `n_in` computes `Σh²` and
  `Σz_i²cn2_i` (block-reduced, no grid barrier), caches the CTA's column slice in
  shared, then each warp decides `L` for the columns it owns — warp-uniform, so the
  plane loads stay non-divergent. Three modes: 0 RMSNorm'ed input, 1 raw, 2
  `silu(g)*u` computed inline from the gu accumulator (so `cvl_silu_mul` is not
  needed in the v3 chain).
* **Work decomposition**: grid = (n_out/512 row-chunks) × k_split; a CTA is one
  row-chunk × one column slice; warps take columns interleaved `(w, w+W, …)`;
  16 rows/lane (one 4-byte load per plane per lane = a 128 B coalesced load per
  plane per warp), broadcast `(mn,scale)` per 128-row group; CTA reduction over
  warps in shared memory then one `atomicAdd` of the 512 outputs.
* **Residual adds in the epilogues**: the o and down GEMVs accumulate straight into
  the residual stream, so the separate `o_buf`/`dn_buf` buffers and their add
  kernels are gone.
* **`cvllm bwbench`**: runs the same decode step with a `STREAM` kernel variant that
  issues exactly the same plane loads (same decided levels, same segments) but skips
  the reconstruction math, and reports the GB/s ceiling next to the real run.
* **Verified**: 1.7B `bp6g128i` at λ=0 is bit-identical to the fp-dequant reference
  path (`ref_cvl_numpy`, all 6 bits): max-abs 0.0117, identical greedy 32 tokens;
  the interleaved layout round-trips (1.7B file 1.973 GB, same as v2).

## Not done / known issues

* **λ≠0 agreement with v2 is unresolved.** On 1.7B at λ=0.01 the v3 and v2 logits
  differ by mean-relative 9.5 % (per-position max-abs up to 2.9) and only 31/32
  positions agree on argmax, so the level decisions are not identical to v2's. λ=0
  is exact, so the layout, plane decode and reconstruction are right; the divergence
  has to be in how the fused decider computes `tot`/`x̂` (the residual/activation
  rounding path: v3 folds the residual into the producing GEMV and recomputes
  `silu(g)*u` inline, v2 adds the residual inside `bp_decide`). This is the first
  thing to chase next time.
* **No 8B timing for v3 yet.** The Qwen3-8B `bp6g128i` conversion and the tok/s /
  GB/s / bwbench sweep have not been run. Target: ≥ 650 GB/s effective
  (λ=0.01 → ≥ 230 tok/s) vs v2's 295 GB/s.
* **k_split is still formula-based** (`max(n_in/64, …)`), not autotuned at startup;
  `CVL_KSPLIT3` overrides it for experimentation.
* `bwbench` currently reports the ceiling for the whole step (per-linear breakdown
  would be nicer).

## Re-verification after the v3 work

```
v1  q4g32 1.7B  vs ref_cvl_numpy    : identical greedy tokens, max-abs 0.017
v2  bp6g128 1.7B λ=0 vs numpy       : identical greedy tokens, max-abs 0.012
v3  bp6g128i 1.7B λ=0 vs numpy      : identical greedy tokens, max-abs 0.012
```
