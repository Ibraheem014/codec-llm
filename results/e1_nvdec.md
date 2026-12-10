# E1: NVDEC/NVENC as an LLM weight decompressor

Run 2026-12-06 15:41:55 on NVIDIA GeForce RTX 5080 (sm_120, 16275 MiB). torch 2.14.1+cu130 (CUDA 13.0), PyNvVideoCodec 2.2.4. NVDEC engines: AV1 2, HEVC 2.

**GPU was shared.** nvidia-smi at run start: `10555 MiB, 16303 MiB, 34 %, 2865 MHz, 14801 MHz, 40`; at end: `15007 MiB, 16303 MiB, 39 %, 2865 MHz, 14801 MHz, 41`. So another workload was using the GPU while these numbers were taken; the memory figure includes desktop apps and other experiments. Throughput counts luma bytes only (chroma is constant 128, not tensor data); the rates may be slightly conservative because of that contention.

Weights are bf16 from Qwen3-1.7B layer 10, quantized per output row to uint8 (min/max affine RTN), packed row-major into NV12 frames, encoded by NVENC and decoded by NVDEC. All-intra is gop=1 (every frame IDR); the P-GOP variant is gop=250 with bf=0 (first frame IDR, rest P). Reconstruction error is after dequantization, vs the original bf16 tensor.

## 1. Plain RTN reference (no codec)
| tensor | weights | RMS | 8-bit relRMSE | 8-bit absRMSE | 4-bit relRMSE | 4-bit absRMSE |
|---|---|---|---|---|---|---|
| down_proj | 12582912 | 0.03236 | 0.0108 | 3.51e-04 | 0.1837 | 5.94e-03 |
| q_proj | 4194304 | 0.03417 | 0.0086 | 2.93e-04 | 0.1456 | 4.98e-03 |
| gate_proj | 12582912 | 0.03768 | 0.0085 | 3.21e-04 | 0.1447 | 5.45e-03 |

## 2. Encode sweep, 2048x2048 all-intra (aggregate over 3 tensors)
| codec | QP | bits/weight | relRMSE | absRMSE | index MAE (LSB) | encode ms/frame |
|---|---|---|---|---|---|---|
| av1 | 4 | 7.62 | 0.0223 | 0.0008 | 0.369 | 14.7 |
| av1 | 12 | 6.21 | 0.0290 | 0.0010 | 0.583 | 12.4 |
| av1 | 20 | 5.50 | 0.0369 | 0.0013 | 0.807 | 10.2 |
| av1 | 28 | 5.07 | 0.0453 | 0.0016 | 1.030 | 10.0 |
| av1 | 36 | 4.75 | 0.0540 | 0.0019 | 1.257 | 10.2 |
| av1 | 64 | 4.00 | 0.0861 | 0.0030 | 2.063 | 8.9 |
| av1 | 96 | 3.44 | 0.1249 | 0.0044 | 3.021 | 8.0 |
| av1 | 128 | 2.67 | 0.2100 | 0.0073 | 5.123 | 8.0 |
| av1 | 160 | 1.88 | 0.3620 | 0.0127 | 8.873 | 7.4 |
| av1 | 192 | 1.06 | 0.6359 | 0.0222 | 15.761 | 7.7 |
| hevc | 0 | 9.09 | 0.0146 | 0.0005 | 0.122 | 16.8 |
| hevc | 4 | 7.95 | 0.0171 | 0.0006 | 0.195 | 15.6 |
| hevc | 12 | 6.25 | 0.0297 | 0.0010 | 0.610 | 14.5 |
| hevc | 20 | 4.69 | 0.0681 | 0.0024 | 1.622 | 10.6 |
| hevc | 24 | 3.95 | 0.1056 | 0.0037 | 2.562 | 10.1 |
| hevc | 28 | 3.21 | 0.1674 | 0.0059 | 4.088 | 8.8 |
| hevc | 36 | 1.72 | 0.4101 | 0.0143 | 10.101 | 6.8 |
| hevc | 44 | 0.35 | 0.9014 | 0.0315 | 22.814 | 5.6 |
| hevc | 48 | 0.04 | 1.0190 | 0.0357 | 25.892 | 5.3 |

AV1's QP scale is 0-255; HEVC's is 0-51. The requested QP 4/12/20/28/36 points are shown, plus points near 4 bits/weight (HEVC QP24, AV1 QP64). The 8-bit RTN baseline is not a codec result; codec error adds to it.

## 3. Tile size and GOP structure at the ~4 bit/weight operating points (aggregate)
| codec | tile | GOP | QP | bits/weight | relRMSE |
|---|---|---|---|---|---|
| av1 | 2048x2048 | intra | 36 | 4.75 | 0.0540 |
| av1 | 2048x2048 | intra | 64 | 4.00 | 0.0861 |
| av1 | 2048x2048 | pgop | 36 | 4.75 | 0.0540 |
| av1 | 2048x2048 | pgop | 64 | 4.01 | 0.0860 |
| av1 | 4096x2048 | intra | 36 | 4.76 | 0.0540 |
| av1 | 4096x2048 | intra | 64 | 4.01 | 0.0861 |
| av1 | 4096x2048 | pgop | 36 | 4.76 | 0.0540 |
| av1 | 4096x2048 | pgop | 64 | 4.01 | 0.0860 |
| hevc | 2048x2048 | intra | 20 | 4.69 | 0.0681 |
| hevc | 2048x2048 | intra | 24 | 3.95 | 0.1056 |
| hevc | 2048x2048 | pgop | 20 | 4.82 | 0.0770 |
| hevc | 2048x2048 | pgop | 24 | 4.06 | 0.1192 |
| hevc | 4096x2048 | intra | 20 | 4.70 | 0.0680 |
| hevc | 4096x2048 | intra | 24 | 3.96 | 0.1056 |
| hevc | 4096x2048 | pgop | 20 | 4.77 | 0.0728 |
| hevc | 4096x2048 | pgop | 24 | 4.02 | 0.1128 |

Per-tensor detail at QP 20, 2048x2048 intra:

| codec | tensor | bits/weight | relRMSE | index MAE | frames |
|---|---|---|---|---|---|
| hevc | down_proj | 4.51 | 0.0779 | 1.620 | 3 |
| hevc | q_proj | 4.80 | 0.0620 | 1.623 | 1 |
| hevc | gate_proj | 4.84 | 0.0615 | 1.623 | 3 |
| av1 | down_proj | 5.31 | 0.0423 | 0.806 | 3 |
| av1 | q_proj | 5.61 | 0.0335 | 0.807 | 1 |
| av1 | gate_proj | 5.65 | 0.0333 | 0.807 | 3 |

## 4. NVDEC decode throughput into GPU memory

Each session is a separate `PyNvDecoder` created with `usedevicememory=True`; it loops the 2-4 packet stream for 240 frames per thread, drops the returned frames immediately and calls `SyncOnCUStream()` before stopping the timer. Three thread counts share the two NVDEC engines. relRMSE is the reconstruction error of the same encode setting (all three tensors). HEVC QP 20 and AV1 QP 128 are the mid-range points on their respective 0-51 and 0-255 scales; AV1 QP 36 and HEVC QP 24 bracket 4 bits/weight.

| codec | tile | GOP | QP | bits/weight | relRMSE | sessions | frames/s | out GB/s | in GB/s | ms/frame/session |
|---|---|---|---|---|---|---|---|---|---|---|
| hevc | 2048x2048 | intra | 4 | 8.12 | 0.017 | 4 | 192.6 | 0.808 | 0.820 | 20.70 |
| hevc | 2048x2048 | intra | 20 | 4.83 | 0.068 | 4 | 217.9 | 0.914 | 0.552 | 18.29 |
| hevc | 2048x2048 | intra | 24 | 4.09 | 0.106 | 4 | 241.9 | 1.014 | 0.518 | 16.45 |
| hevc | 2048x2048 | intra | 36 | 1.84 | 0.410 | 4 | 545.0 | 2.286 | 0.526 | 7.28 |
| hevc | 2048x2048 | intra | 48 | 0.06 | 1.019 | 4 | 2097.5 | 8.798 | 0.061 | 1.85 |
| hevc | 2048x2048 | pgop | 48 | 0.02 | 1.029 | 4 | 2196.1 | 9.211 | 0.025 | 1.76 |
| av1 | 2048x2048 | intra | 4 | 7.85 | 0.022 | 4 | 50.8 | 0.213 | 0.209 | 78.71 |
| av1 | 2048x2048 | intra | 36 | 4.87 | 0.054 | 4 | 114.1 | 0.479 | 0.291 | 34.98 |
| av1 | 2048x2048 | intra | 64 | 4.12 | 0.086 | 4 | 163.1 | 0.684 | 0.352 | 24.46 |
| av1 | 2048x2048 | intra | 128 | 2.79 | 0.210 | 4 | 270.5 | 1.135 | 0.396 | 14.72 |
| av1 | 2048x2048 | intra | 180 | 1.49 | - | 4 | 328.9 | 1.379 | 0.257 | 12.09 |
| av1 | 2048x2048 | pgop | 180 | 1.53 | - | 4 | 307.7 | 1.290 | 0.248 | 12.92 |
| hevc | 4096x2048 | intra | 4 | 8.12 | 0.017 | 4 | 97.4 | 0.817 | 0.829 | 40.99 |
| hevc | 4096x2048 | intra | 20 | 4.83 | 0.068 | 4 | 109.2 | 0.916 | 0.553 | 36.50 |
| hevc | 4096x2048 | intra | 24 | 4.09 | 0.106 | 4 | 121.1 | 1.015 | 0.519 | 32.92 |
| hevc | 4096x2048 | intra | 36 | 1.84 | 0.410 | 4 | 270.8 | 2.272 | 0.523 | 14.70 |
| hevc | 4096x2048 | intra | 48 | 0.06 | 1.023 | 4 | 1098.9 | 9.218 | 0.064 | 3.57 |
| hevc | 4096x2048 | pgop | 48 | 0.03 | 1.029 | 4 | 1126.3 | 9.448 | 0.040 | 3.49 |
| av1 | 4096x2048 | intra | 4 | 7.85 | 0.022 | 4 | 25.4 | 0.213 | 0.209 | 157.45 |
| av1 | 4096x2048 | intra | 36 | 4.87 | 0.054 | 4 | 57.4 | 0.481 | 0.293 | 69.64 |
| av1 | 4096x2048 | intra | 64 | 4.12 | 0.086 | 4 | 81.5 | 0.684 | 0.352 | 48.90 |
| av1 | 4096x2048 | intra | 128 | 2.79 | 0.210 | 4 | 136.5 | 1.145 | 0.399 | 29.21 |
| av1 | 4096x2048 | intra | 180 | 1.49 | - | 4 | 166.3 | 1.395 | 0.260 | 23.94 |
| av1 | 4096x2048 | pgop | 180 | 1.52 | - | 4 | 157.8 | 1.324 | 0.252 | 25.24 |

AV1 QP 180 is a throughput-only probe (the encode sweep brackets it at QP 160 and 192), so its relRMSE column is '-'.

Thread scaling detail (relRMSE is the reconstruction error at that setting):

| codec | tile | QP | GOP | sessions | frames/s | MP/s | out GB/s |
|---|---|---|---|---|---|---|---|
| hevc | 2048x2048 | 4 | intra | 1 | 97.6 | 409 | 0.409 |
| hevc | 2048x2048 | 4 | intra | 2 | 187.7 | 787 | 0.787 |
| hevc | 2048x2048 | 4 | intra | 4 | 192.6 | 808 | 0.808 |
| hevc | 2048x2048 | 20 | intra | 1 | 108.8 | 456 | 0.456 |
| hevc | 2048x2048 | 20 | intra | 2 | 215.3 | 903 | 0.903 |
| hevc | 2048x2048 | 20 | intra | 4 | 217.9 | 914 | 0.914 |
| hevc | 2048x2048 | 24 | intra | 1 | 115.9 | 486 | 0.486 |
| hevc | 2048x2048 | 24 | intra | 2 | 240.4 | 1008 | 1.008 |
| hevc | 2048x2048 | 24 | intra | 4 | 241.9 | 1014 | 1.014 |
| hevc | 2048x2048 | 36 | intra | 1 | 271.2 | 1137 | 1.137 |
| hevc | 2048x2048 | 36 | intra | 2 | 513.1 | 2152 | 2.152 |
| hevc | 2048x2048 | 36 | intra | 4 | 545.0 | 2286 | 2.286 |
| hevc | 2048x2048 | 48 | intra | 1 | 890.7 | 3736 | 3.736 |
| hevc | 2048x2048 | 48 | intra | 2 | 1650.7 | 6923 | 6.923 |
| hevc | 2048x2048 | 48 | intra | 4 | 2097.5 | 8798 | 8.798 |
| hevc | 2048x2048 | 48 | pgop | 1 | 918.8 | 3854 | 3.854 |
| hevc | 2048x2048 | 48 | pgop | 2 | 1695.8 | 7113 | 7.113 |
| hevc | 2048x2048 | 48 | pgop | 4 | 2196.1 | 9211 | 9.211 |
| av1 | 2048x2048 | 4 | intra | 1 | 25.4 | 106 | 0.106 |
| av1 | 2048x2048 | 4 | intra | 2 | 50.8 | 213 | 0.213 |
| av1 | 2048x2048 | 4 | intra | 4 | 50.8 | 213 | 0.213 |
| av1 | 2048x2048 | 36 | intra | 1 | 57.4 | 241 | 0.241 |
| av1 | 2048x2048 | 36 | intra | 2 | 114.1 | 479 | 0.479 |
| av1 | 2048x2048 | 36 | intra | 4 | 114.1 | 479 | 0.479 |
| av1 | 2048x2048 | 64 | intra | 1 | 80.4 | 337 | 0.337 |
| av1 | 2048x2048 | 64 | intra | 2 | 161.5 | 678 | 0.678 |
| av1 | 2048x2048 | 64 | intra | 4 | 163.1 | 684 | 0.684 |
| av1 | 2048x2048 | 128 | intra | 1 | 131.4 | 551 | 0.551 |
| av1 | 2048x2048 | 128 | intra | 2 | 264.8 | 1111 | 1.111 |
| av1 | 2048x2048 | 128 | intra | 4 | 270.5 | 1135 | 1.135 |
| av1 | 2048x2048 | 180 | intra | 1 | 162.7 | 682 | 0.682 |
| av1 | 2048x2048 | 180 | intra | 2 | 324.0 | 1359 | 1.359 |
| av1 | 2048x2048 | 180 | intra | 4 | 328.9 | 1379 | 1.379 |
| av1 | 2048x2048 | 180 | pgop | 1 | 155.5 | 652 | 0.652 |
| av1 | 2048x2048 | 180 | pgop | 2 | 305.0 | 1279 | 1.279 |
| av1 | 2048x2048 | 180 | pgop | 4 | 307.7 | 1290 | 1.290 |
| hevc | 4096x2048 | 4 | intra | 1 | 49.4 | 414 | 0.414 |
| hevc | 4096x2048 | 4 | intra | 2 | 97.9 | 821 | 0.821 |
| hevc | 4096x2048 | 4 | intra | 4 | 97.4 | 817 | 0.817 |
| hevc | 4096x2048 | 20 | intra | 1 | 54.9 | 461 | 0.461 |
| hevc | 4096x2048 | 20 | intra | 2 | 109.5 | 919 | 0.919 |
| hevc | 4096x2048 | 20 | intra | 4 | 109.2 | 916 | 0.916 |
| hevc | 4096x2048 | 24 | intra | 1 | 61.0 | 511 | 0.511 |
| hevc | 4096x2048 | 24 | intra | 2 | 120.5 | 1011 | 1.011 |
| hevc | 4096x2048 | 24 | intra | 4 | 121.1 | 1015 | 1.015 |
| hevc | 4096x2048 | 36 | intra | 1 | 136.4 | 1144 | 1.144 |
| hevc | 4096x2048 | 36 | intra | 2 | 271.7 | 2279 | 2.279 |
| hevc | 4096x2048 | 36 | intra | 4 | 270.8 | 2272 | 2.272 |
| hevc | 4096x2048 | 48 | intra | 1 | 540.3 | 4533 | 4.533 |
| hevc | 4096x2048 | 48 | intra | 2 | 717.5 | 6019 | 6.019 |
| hevc | 4096x2048 | 48 | intra | 4 | 1098.9 | 9218 | 9.218 |
| hevc | 4096x2048 | 48 | pgop | 1 | 381.8 | 3202 | 3.202 |
| hevc | 4096x2048 | 48 | pgop | 2 | 1106.5 | 9282 | 9.282 |
| hevc | 4096x2048 | 48 | pgop | 4 | 1126.3 | 9448 | 9.448 |
| av1 | 4096x2048 | 4 | intra | 1 | 12.7 | 107 | 0.107 |
| av1 | 4096x2048 | 4 | intra | 2 | 25.4 | 213 | 0.213 |
| av1 | 4096x2048 | 4 | intra | 4 | 25.4 | 213 | 0.213 |
| av1 | 4096x2048 | 36 | intra | 1 | 28.8 | 241 | 0.241 |
| av1 | 4096x2048 | 36 | intra | 2 | 57.4 | 482 | 0.482 |
| av1 | 4096x2048 | 36 | intra | 4 | 57.4 | 481 | 0.481 |
| av1 | 4096x2048 | 64 | intra | 1 | 40.7 | 341 | 0.341 |
| av1 | 4096x2048 | 64 | intra | 2 | 81.7 | 685 | 0.685 |
| av1 | 4096x2048 | 64 | intra | 4 | 81.5 | 684 | 0.684 |
| av1 | 4096x2048 | 128 | intra | 1 | 68.7 | 576 | 0.576 |
| av1 | 4096x2048 | 128 | intra | 2 | 134.4 | 1127 | 1.127 |
| av1 | 4096x2048 | 128 | intra | 4 | 136.5 | 1145 | 1.145 |
| av1 | 4096x2048 | 180 | intra | 1 | 83.5 | 700 | 0.700 |
| av1 | 4096x2048 | 180 | intra | 2 | 164.2 | 1377 | 1.377 |
| av1 | 4096x2048 | 180 | intra | 4 | 166.3 | 1395 | 1.395 |
| av1 | 4096x2048 | 180 | pgop | 1 | 79.6 | 668 | 0.668 |
| av1 | 4096x2048 | 180 | pgop | 2 | 157.4 | 1320 | 1.320 |
| av1 | 4096x2048 | 180 | pgop | 4 | 157.8 | 1324 | 1.324 |

## 5. Pinned host->device copy (256 MiB)

| transfer | GB/s |
|---|---|
| pinned (cudaMemcpyAsync) | 28.47 |
| pageable | 16.59 |

## 6. Derived ceiling for an 8B model at 4 bits/weight

If every weight is decoded by NVDEC each token, the compressed stream is 8e9 x 4 bit = 4 GB and the uint8 output is 8 GB per token. At the measured ~4 bit/weight operating points:

| codec | QP | GOP | tile | sessions | bits/weight | relRMSE | out GB/s | in GB/s | tok/s ceiling |
|---|---|---|---|---|---|---|---|---|---|
| hevc | 24 | intra | 4096x2048 | 4 | 4.09 | 0.106 | 1.015 | 0.519 | 0.127 |
| av1 | 64 | intra | 2048x2048 | 4 | 4.12 | 0.086 | 0.684 | 0.352 | 0.086 |

The absolute pixel-rate bound is **9.448 GB/s** (hevc, [4096, 2048], QP 48, 4 sessions, 0.03 bits/weight), i.e. 1.18 tok/s, but at that bitrate the reconstruction is destroyed (relRMSE 1.03); it is not a usable operating point. For reference, 960 GB/s of VRAM bandwidth gives 120.0 tok/s and PCIe 5.0 x16 at 50 GB/s gives 6.2 tok/s for the same 8 GB/token output volume.

**Verdict.** The answer is no for per-token decompression. Video coding is actually rate-distortion competitive at this task: AV1 at QP 64 reaches 4.00 bits/weight with relRMSE 0.086, versus plain per-row 4-bit RTN at 4.00 bits/weight with relRMSE 0.145-0.184, and HEVC QP 24 gives 3.95 bits/weight with relRMSE 0.106. But NVDEC is an entropy decoder: at the measured ~4 bit/weight operating points its aggregate output is only 1.02 GB/s over both engines, roughly three orders of magnitude below the 960 GB/s VRAM read path. Decoding an 8B model's 8 GB of uint8 weights every token therefore caps generation at roughly 0.13 tok/s even before the dequantize/transpose kernels, so it cannot compete with memory-bandwidth-bound weight reads. It is better suited to storage or load-time offload (a 4 GB 4-bit model decodes in 7.7 s at the measured compressed rate, versus 0.14 s for a pinned PCIe copy), but even there pinned copies are far faster per byte and CPUs decode 4-bit formats without the video-codec distortion. Codec distortion also stacks on top of 8-bit quantization error, so the near-lossless modes are only around half as accurate as plain 8-bit RTN at a similar bitrate.

## Lossless / unsupported-mode probes

- `av1_constqp0`: `NvEncoder::CreateEncoder : Error code : 8 Error Type : m_nvenc.nvEncInitializeEncoder(m_hEncoder, &m_initializeParams) returned error 8 at G:\build\sw\devrel\PyNvVideoCodec\rel_2_1\src\VideoCodecSDKUtils\helper_classes\NvCodec\NvEncoder\NvEncoder_130.cpp:460`
- `hevc_rc_lossless`: created and encoded (1 packets); for `hevc_rc_lossless` this is the CBR fallback, not a lossless mode.
- `hevc_preset_lossless`: `PyNvEncoder::PyNvEncoder : Error code : 20 Error Type : PyNvEncoder constructor failed: Failed to get preset configuration. Error code 12 at G:\build\sw\devrel\PyNvVideoCodec\rel_2_1\src\PyNvVideoCodec\src\PyNvEncoder.cpp:329`

AV1 `constqp=0` is rejected by NVENC at `nvEncInitializeEncoder` (error 8); the lowest AV1 QP accepted in this sweep was 4. `preset='lossless'` is not a known preset, so HEVC QP 0 is the closest available point (still not bit-exact: index MAE 0.122 in the sweep).
