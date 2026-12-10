# codec-llm

Video-codec ideas applied to LLM decoding on one consumer GPU (RTX 5080 16 GB, Windows).

Batch-1 decode is memory-bandwidth bound: tokens/s ≈ bandwidth / bytes read per token. This project treats weight reads as a rate-distortion problem, borrowing three ideas from video and image coding:

- **Embedded bit-planes (JPEG 2000-style).** Each weight column is quantized once to 6 bits and stored as three 2-bit planes, most significant first.
- **Per-token rate-distortion optimization.** For every token, each input channel reads 0, 2, 4 or 6 bits of its column. The choice minimizes `D + λR`, with distortion `D` measured in the layer's output space.
- **Tiered caching and speculation.** For MoE models (*Codec-MoE*, a llama.cpp fork), hot expert planes stay in VRAM, the rest stream over PCIe from pinned host memory, and speculative decoding (MTP / DSpark) runs on top.

## Results

Codec-MoE vs stock llama.cpp, RTX 5080 16 GB. Both models are larger than VRAM.

| Model | Config | KLD vs Q8_0 ↓ | Decode tok/s | Speedup |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B | llama.cpp UD-Q4_K_M (baseline) | 0.0497 | 79.6 | 1.00× |
| | Codec-MoE `Q-HQ` + MTP | 0.0461 | 94.3 | 1.18× |
| | Codec-MoE `Q-BAL-S4` + MTP | 0.0667 | 126.2 | 1.59× |
| Inkling-2-Mini | llama.cpp UD-Q4_K_M (baseline) | 0.0109 | 88.4 | 1.00× |
| | Codec-MoE `I-HQ-S4` + DSpark | 0.0109 | 89.9 | 1.02× |
| | Codec-MoE `I-BAL` + DSpark | 0.0117 | 111.7 | 1.26× |
| | Codec-MoE `I-TURBO` + DSpark | 0.0224 | 123.1 | 1.39× |

How these were measured:
- **Throughput:** mean of three prompts (C++ code, OpenAPI JSON, technical prose), 256 greedy tokens each, interleaved A-B-B-A rounds.
- **KLD:** only 8 windows (about 4k scored tokens), so treat small differences as noise.
- **Baselines:** plain autoregressive decoding with llama.cpp's `-ncmoe` CPU expert offload.
  - Inkling stock + DSpark ran at 86.2 tok/s, so the gains don't come from speculation alone.
  - Qwen4 stock + MTP varied between sessions (29–71 tok/s) and is left out.
- Raw logs are in `results/v5_final_eval.txt`, and the full lab notebook is in [`NOTES.md`](NOTES.md).

Other findings (details in `NOTES.md`):
- **NVDEC/NVENC as a weight decompressor:** compresses well, but both decode engines together produce only about 1 GB/s. That caps an 8B model at roughly 0.13 tok/s, so it's useful for load time only.
- **P-frame coding of activations** (each token coded against the previous one): consecutive tokens have a cosine similarity of only 0.3–0.6, and perplexity improves by about 1%.
- **Bit-planes plus per-token RDO** (simulated on Qwen3-1.7B): about 1.7× fewer bits read than dense rounding at equal KLD. On Qwen3-8B it was about 1.2–1.4× fewer bytes than llama.cpp k-quants at equal quality.
- **Dense-model engine (`engine/`, Qwen3-8B):** matches HuggingFace output, but runs at 127 tok/s against llama.cpp's 155.

## Layout

```
exp/              PyTorch experiments (E1 NVDEC, E3 inter-frame activations, E4 bit-plane RDO,
                  quantizer ablations) + quality.py (KLD / PPL / top-1 harness)
engine/           cvllm: standalone C++/CUDA decode engine for dense Qwen3 (bit-plane formats v1–v3.1)
llama.cpp-patch/  Codec-MoE as a patch against llama.cpp 04a0341
tools/            .cmoe converter, wikitext fetcher, __syncthreads divergence checker, MSVC+CUDA env wrapper
tests/            converter tests and the codec_moe_cuda CUDA test
results/          measured results (JSON / text)
```

## Setup (Windows 11, CUDA 13.x, VS 2022 Build Tools, Python 3.12, RTX 50-series)

```bat
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python tools\fetch_wikitext.py
hf download Qwen/Qwen3-1.7B --local-dir models\Qwen3-1.7B
```

`tools\vc.bat <command>` runs a command inside the MSVC x64 + CUDA environment. Edit its two paths if your Visual Studio or CUDA install differs.

### Codec-MoE (llama.cpp fork)

```bat
git clone https://github.com/ggml-org/llama.cpp llamacpp-src
cd llamacpp-src
git checkout 04a0341
git apply ..\llama.cpp-patch\codec-moe.patch
..\tools\vc.bat cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release
..\tools\vc.bat cmake --build build --config Release -j
cd ..

:: convert the MoE experts to the .cmoe bit-plane sidecar (HF safetensors dir or GGUF)
.venv\Scripts\python tools\convert_cmoe.py --input <model dir or gguf> --output models\<name>.cmoe
:: run with the model's GGUF plus the sidecar
llamacpp-src\build\bin\llama-cli -m <model.gguf> --cmoe models\<name>.cmoe --cmoe-lambda 0.0016
```

- **Flags:** `--cmoe`, `--cmoe-lambda` (0 = dense 6-bit) and `--cmoe-cache-mb` (VRAM budget for the hot-expert cache).
- **Tuning knobs:** the `CODEC_MOE_*` environment variables, read in `ggml/src/ggml-cuda/codec_moe_cuda.cu`.
- **Tests:** `tests\run_test_codec_moe_cuda.ps1` and `python tests\test_convert_cmoe.py`.

### Dense engine and experiments

See [`engine/README.md`](engine/README.md) for building `cvllm` and its CLI. Experiments run directly, e.g. `.venv\Scripts\python exp\e4_bitplane.py`; outputs go to `results/`.

## Notes

- llama.cpp is MIT-licensed (© ggml authors). The patch modifies and extends it.
- Scripts assume Windows paths and an sm_120 GPU. Nothing has been tested on Linux.
