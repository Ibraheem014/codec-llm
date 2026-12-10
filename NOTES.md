# codec-llm lab notebook

Goal: measurable decode tok/s speedup for a full LLM on this RTX 5080 using video-codec ideas and/or codec hardware.

## Machine
- RTX 5080 16 GB (sm_120), driver CUDA 13.4, ~960 GB/s VRAM, PCIe 5.0 x16
- Ryzen 7 9800X3D, 64 GB DDR5-6000
- ~3.7 GB VRAM already used by desktop apps

## Layout
- `.venv/` torch 2.14.1+cu130, transformers (load with `use_kernels=False`; hub kernels need triton)
- `models/` Qwen3-1.7B, Qwen3-4B, Qwen3-8B (bf16), `gguf/Qwen3-8B-Q4_K_M.gguf`
- `llamacpp/` llama.cpp b13034 win-cuda-13.5 prebuilt (baseline)
- `exp/` experiment scripts, `results/` outputs

## Bandwidth model
Decode tok/s ≈ bandwidth / bytes read per token. The levers are fewer bytes (compression, skipping), more tokens per read (speculation), and higher bandwidth utilization.

## Experiments
| id | idea (codec analog) | status |
|---|---|---|
| E1 | NVDEC/NVENC as tensor decompressor (hardware codec) | **dead for per-token use**: 2 NVDEC engines give ~1.0 GB/s (HEVC) / 0.7 GB/s (AV1) of decoded tensor bytes at ~4 bpw, i.e. 0.13 tok/s ceiling for an 8B model. Compression quality is good (AV1 4.0 bpw relRMSE 0.086 vs per-row RTN4 0.15-0.18). Only useful at load time. `results/e1_nvdec.md` |
| E2 | Texture block compression BC4/BC5 via TMUs (BTC image codec in silicon) | parked: cannot beat ~4 bpw bandwidth floor; llama.cpp already ~80% of BW |
| E3 | Inter-frame coding of activations: closed-loop DPCM + skip + intra/inter mode decision (P-frames, weighted prediction, RDO) | **weak**: consecutive-token cosine (column-norm weighted) only 0.32-0.64. Qwen3-1.7B, all 4 linear groups at density 0.5: intra 23.04, inter 25.41, inter+WP 22.96, mode decision 22.83 (dense 20.87). Prediction cuts output distortion 5-30% but PPL gains only ~1% and needs per-token sequential state. Intra at 0.35 collapses (72.2). `results/e3_qwen3_1p7b.json` |
| E4 | Activation-adaptive bit-plane GEMV: per-token RDO bit allocation over embedded 2-bit weight planes (JPEG2000 embedded coding + adaptive quantization) | **strong**. Qwen3-1.7B, 6-bit RTN (G=128 along outputs) split into 3 planes; per token each input channel reads 0/2/4/6 bits chosen by min D+λR with D in output space. At equal KLD vs bf16 it reads ~1.6-1.75x fewer bits than dense RTN: 2.30 bits → KLD 0.192 vs dense RTN4 (4 bits) 0.216; 3.27 bits → 0.064 vs RTN5 (5 bits) 0.055; 3.92 bits → 0.036. Multi-level beats skip-only {0,6} (3.91 bits → 0.098) and no-skip {2,4,6} (3.27 bits → 0.086). Caveat: PPL dips below bf16 at some λ (20.28 at 2.78 bits) while KLD rises, so it's noise in the metric; trust KLD. Plain truncation of 6-bit codes to 4 bits (dense) is far worse than RTN4 (PPL 60.8 vs 25.5) at similar per-weight relRMSE (0.104 vs 0.107), likely because truncation shrinks extreme or "super" weights that RTN keeps exact. `results/e4_qwen3_1p7b.json`, design in `engine/README.md` (v2) |
| E4r | E4 + block-Hadamard rotation of each 128-row output group before quantization (incoherence processing) | helps dense RTN a lot (KLD RTN4 0.216→0.176, RTN5 0.055→0.046; truncated-4 0.169, which fixes the super-weight truncation problem), but adaptive barely moves (~3% fewer bits at equal KLD: 3.83 bits → 0.034, 3.18 → 0.061, 2.69 → 0.103, 2.23 → 0.194). Not worth an output FWHT in v2. `results/e4_qwen3_1p7b_rot.json` |
| E4s | E4 + per-layer rate control: distortion weighted by each group's measured KLD sensitivity to 10% relative output noise (like x264 mbtree/psy QP offsets) | **no gain**: sensitivities span 100x (layer-2 down 13.3, early gate-up 1-3, late attention 0.07), yet at equal bits KLD is equal or worse (3.71 bits → 0.044, 3.08 → 0.085, 2.59 → 0.159, vs unweighted interpolation 0.045 / 0.082 / 0.142). Isotropic-noise sensitivity doesn't predict quantization-error impact; per-token output-space RDO already protects the big channels. `results/sens_qwen3_1p7b.json`, `results/e4_qwen3_1p7b_sens.json` |

## Baselines
- llama.cpp b13034 Qwen3-8B Q4_K_M (4.68 GiB): tg128 153.3 tok/s, pp512 8346 tok/s
- Qwen3-1.7B bf16 wikitext-2 PPL (8 x 1024 windows, all tokens scored): 20.87
- Qwen3-8B quality ladder (8×1024 windows, second-half positions, KLD vs HF bf16 `results/ref/qwen3_8b_w8c1024.cvref`; `results/quality_llamacpp.md`):

  | quant | GiB | bpw | PPL | KLD | top-1 |
  |---|---:|---:|---:|---:|---:|
  | Q2_K | 3.06 | 3.21 | 16.909 | 0.697 | 66.8% |
  | Q3_K_M | 3.84 | 4.03 | 11.588 | 0.143 | 84.5% |
  | Q4_K_M (official) | 4.68 | 4.91 | 11.117 | 0.0304 | 92.9% |
  | Q5_K_M | 5.45 | 5.71 | 10.745 | 0.0135 | 95.3% |
  | Q6_K | 6.26 | 6.57 | 10.730 | 0.0052 | 96.5% |
  | Q8_0 | 8.11 | 8.51 | 10.671 | 0.0012 | 98.3% |

## Engine (cvllm, `engine/`)
- v1 dense (column-major q4g32/q4g64): correct (matches HF on 1.7B). 8B: q4g32 119 tok/s (KLD half 0.038, PPL half 11.05), q4g64 127 tok/s; llama.cpp 155 tok/s.
- v2 bit-plane (bp6g128, per-token level decision): correct, reproduces E4 sim. 8B tok/s: λ=0 86, λ=0.005 111 (3.11 bits), λ=0.01 116 (2.69 bits), λ=0.02 125 (2.17 bits). Reads up to 2.45x fewer bytes than llama.cpp but only reaches ~256-330 GB/s effective. Separate decide kernels take 22% of the time; GEMV is at ~500 GB/s.
- **Quality-ceiling problem found:** 8B bp6g128 at λ=0 (all 6 bits, lm_head bp6 too) has KLD(half) **0.020**. That's worse than Q5_K_M (0.0135) and leaves little headroom under Q4_K_M (0.030). The base quantizer (6-bit min/max RTN, groups of 128 along outputs) is too weak.
- 8B λ sweep (`results/v2_8b_kld.txt`; KLD/PPL on second-half positions; bits exclude ~0.2 bpw of scale overhead):

  | λ | avg bits | KLD | PPL | top-1 | llama.cpp bpw at same KLD (interp.) |
  |---|---:|---:|---:|---:|---:|
  | 0 | 6.00 | 0.020 | 10.91 | 95.0% | ~5.3 |
  | 0.002 | 3.78 | 0.045 | 11.00 | 91.3% | ~4.8 |
  | 0.005 | 3.14 | 0.091 | 11.36 | 87.7% | ~4.4 |
  | 0.01 | 2.65 | 0.177 | 11.96 | 83.7% | ~3.9 |
  | 0.02 | 2.17 | 0.333 | 13.00 | 76.8% | ~3.6 |

  At matched quality on 8B that's ~1.2-1.4x fewer bytes than llama.cpp k-quants, below the 1.7x seen on 1.7B against weak RTN. A better base quantizer should widen it.
- v3 (described in `engine/README.md`): fuse the decision into the GEMV CTAs, plane-interleaved layout, ≥4-column unroll, residual adds in the epilogues, bandwidth-ceiling bench. Partially implemented; see the README "v3 status".

## Open items from the dense-engine phase
(Item 1 was later addressed by the E-NF6 + Hadamard formats used in Codec-MoE below.)
1. Fix the base quantizer before chasing speed: smaller groups (32-64 rows), MSE-searched scales (as v1 q4 does), Hadamard rotation (E4r showed it helps dense 6-bit and truncation), lm_head at higher precision. Target λ=0 KLD ≈ Q6_K's (~0.005).
2. Re-run the 8B λ sweep (`ppl --ref`) and pick the λ whose KLD matches Q4_K_M (0.030); that λ's bytes/token is the honest speedup budget.
3. Finish v3 kernels; goal ≥650 GB/s effective → ~230 tok/s at ~2.5 GB/token.
4. Later: batched prefill path; speculative decoding (motion search) on top.

## Machine quirk
If cuBLAS/cuDNN or llama.cpp's Zen 4 CPU backend crash with `0xC000001D` on an AVX-512 CPU, check `bcdedit /enum {current}` for `xsaveremovefeature`: it disables the OS AVX-512 register state while CPUID still advertises AVX-512. Removing it (and rebooting) fixed it here.

## Codec-MoE CUDA v4.0 -> v5.4 (Tiered E-NF6 + RHT + Output-Space RDO + Speculative MTP/DSpark)
Implemented in `llamacpp-src/ggml/src/ggml-cuda/codec_moe_cuda.cu` & `.cuh`. All 10 kernels verified with `check_syncthreads.py --all-kernels` (0 errors, 30 barriers), `nvcc -Xptxas=-v` (`sm_120a`, 0 warnings, 0 spills across all instantiations), and `tests/run_test_codec_moe_cuda.ps1` (`rel_l2 = 3.53e-7 .. 5.36e-6`). Full raw interleaved results saved in `results/v5_final_eval.txt`.

### Key Architectural Breakthroughs (v4.0 -> v5.4)
1. **3-Bucket Monotonic SMEM-Compacted 256-Row GEMM/GEMV (`__launch_bounds__(128, 6)`, 80 regs, 0 spills):** Separates `L0/L1/L2/L3` columns per chunk with `__ballot_sync`: `L0` dropped completely (0 traffic), `L1` pure 2-bit `sh_C2_h2[16][32]` (2 weights/LDS, `UNROLL=4`), `L2` pure 4-bit `sh_C4_nb[16][32]` (`UNROLL=4`, `594–627 GB/s`), `L3` pipelined `UNROLL=4/2` + odd-symmetric warp-shuffle `cmoe_shfl_c6` (zero `sh_C6` SMEM, zero `L3` poisoning of `L1/L2`).
2. **Branchless `safe_lane` Load Pipelining:** Removing a single `if (vl)` guard inside the `UNROLL=4` loop recovered `+37%` real GDDR7 DRAM bandwidth (`433 → 594 GB/s` cold-L2 on RTX 5080).
3. **Graphed Speculative Cache Fixes & Zero-Scatter Promotion:** Fixed frozen `gpu_epoch` on graphed `T >= 2` (MTP/DSpark), moved 4-byte `d_slot_map` updates to dedicated `map_stream`, de-duplicated `need_p1` miss pushes (`cmoe_rdo_part2_k_kernel<1>` `15.1 → 1.95 us`), and added Zero-Scatter Promotion + one-time priority P1 cache pre-warming (100% of Inkling looped core `[6..17]` and Qwen4 MTP layer 40 resident from Token #1).
4. **On-the-fly 4-bit `sub_scales` Packing (`CODEC_MOE_SUB4=1`):** Halves `sub_scales` VRAM without re-converting `.cmoe` files (`-492 MiB` / `+656` P1 slots on Qwen4; `-364 MiB` on Inkling -> **`100.00%` P1 hit rate (`3,072/3,072` experts resident) in `llama-bench`, `99.0%` with DSpark loaded!**).
5. **Hardware Bandwidth Physics:** Measured RTX 5080 VRAM `780.7 GB/s`, pinned DMA `26.84 GB/s`, pipelined zero-copy `23.98 GB/s` (`89.3%` of DMA -> bulk bounce buffers unnecessary). Also found that RDO-guided `1.5–3%` `L3` refinement boosts DSpark speculative acceptance enough to beat zero-PCIe `L3=0%` in wall-clock speed (`I-VR2` `123.0` vs `I-VR3` `100.3 tok/s`).
6. **Negative finding (Looped Transformer RDO):** Relaxing RDO on passes 0/1 of Inkling's 3-pass core (`CODEC_MOE_LOOP_LAM_MULT="2.2,1.4,0.8"`) gave worse KLD than uniform RDO at equal bits (`0.0133` vs `0.0117`) because early-pass quantization noise compounds through the recurrent residual stream.

### Final Quality & Interleaved A-B-B-A Throughput Results (`results/v5_final_eval.txt`)
Hardware: RTX 5080 16 GB, `-c 2048 -b 512 -ub 256 -n 256 --temp 0 --reasoning-budget 0` (2 symmetric interleaved rounds per prompt across C++ Code, OpenAPI JSON, Technical Prose).

- **Qwen4-35B-A3B** (`56.38B` total params w/ 20.5B Engram PLE, Q8_0 ref PPL `6.9458`, Stock `UD-Q4_K_M` KLD `0.04965`, Top-1 `91.47%`):
  - Stock AR (`-ncmoe 16`): `81.0` Code / `79.7` JSON / `78.2` Tech (**`79.6 tok/s`** mean)
  - Stock + MTP (`-ncmoe 16, n_max=3`): `29.1` Code / `37.0` JSON / `21.5` Tech (**`29.2 tok/s`** mean — UNSTABLE baseline: an earlier session measured ~71 tok/s for the same config, so treat the 'x Stock+MTP' ratios below as unreliable; compare against Stock AR instead)
  - **Codec-MoE v5.4 `Q-HQ` + MTP** (`KLD 0.04606 ± 0.0029 vs stock 0.04965 ± 0.0035 = statistically indistinguishable; 8 chunks / ~4k tokens only`, Top-1 `91.47%`): `101.6` Code / `106.0` JSON / `75.2` Tech (**`94.3 tok/s`** mean; `1.18×` AR, **`3.23×`** Stock+MTP; `tg128 = 89.2`)
  - **Codec-MoE v5.4 `Q-BAL-S4` + MTP** (`sub4=1`, `KLD 0.0667`, `9.4×` PCIe red): **`145.7`** Code / **`135.2`** JSON / **`97.8`** Tech (**`126.2 tok/s`** mean; **`1.59×`** AR, **`1.80×`** Code, **`4.32×`** Stock+MTP; `tg128 = 112.3`)
  - **Codec-MoE v5.4 `Q-TURBO` + MTP** (`sub4=1`, zero-PCIe `1,800×` red; **NOT quality-matched: top-1 agreement ~79% vs 91.5% stock in the equivalent KLD run, KLD not recorded for this exact config**): **`200.8`** Code / **`199.5`** JSON / **`136.0`** Tech (**`178.8 tok/s`** mean; **`2.25×`** AR, **`2.50×`** Code/JSON, **`6.12×`** Stock+MTP; `tg128 = 128.4`, `pp64 = 1,499.8`)

- **Inkling-2-Mini** (`26.07B` 3×-looped MoE + DSpark, Q8_0 ref PPL `7.8183`, Stock `UD-Q4_K_M` KLD `0.01091`, Top-1 `95.15%`):
  - Stock AR (`-ncmoe 3`): `86.9` Code / `90.7` JSON / `87.5` Tech (**`88.4 tok/s`** mean; `tg128 = 91.5`)
  - Stock + DSpark (`-ncmoe 5, n_max=4`): `100.5` Code / `93.1` JSON / `65.1` Tech (**`86.2 tok/s`** mean; `96.8` Code+JSON)
  - **Codec-MoE v5.4 `I-HQ-S4` + DSp (`n4`)** (`sub4=1`, `KLD 0.01087 ± 0.00046 vs stock 0.01091 ± 0.00046 = indistinguishable`, Top-1 `95.59%`, `99.0%` hit): `113.6` Code / `88.8` JSON / `67.3` Tech (`101.2` Code+JSON)
  - **Codec-MoE v5.4 `I-BAL` + DSp (`n4`)** (`KLD 0.01171`, Top-1 `95.20% > Stock`, `48×` PCIe red): **`121.6`** Code / **`135.4`** JSON / `78.2` Tech (**`128.5`** Code+JSON = **`1.45×`** AR / **`1.33×`** Stock+DSp; **`111.7 tok/s`** 3-prompt mean = **`1.26×`** AR / **`1.30×`** Stock+DSp)
  - **Codec-MoE v5.4 `I-FAST-S4` + DSp (`n4`)** (`sub4=1`, `KLD 0.01430`, `99.0%` hit, `103×` PCIe red): **`133.9`** Code / **`120.3`** JSON / `79.2` Tech (**`127.1`** Code+JSON; `llama-bench`: `pp4 = 238.0`, `pp8 = 312.4`, `tg128 = 97.4`, **`100.00%` P1 hit rate**)
  - **Codec-MoE v5.4 `I-TURBO` + DSp (`n4`)** (`sub4=1`, `KLD 0.02244`, `16,000×` PCIe red): **`135.3`** Code / **`148.9`** JSON / `85.2` Tech (**`142.1`** Code+JSON = **`1.60×`** AR / **`1.47×`** Stock+DSp; `llama-bench`: `pp8 = 344.4`, `tg128 = 101.3`, **`100.00%` P1 hit rate**)
