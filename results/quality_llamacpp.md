# llama.cpp quantisation ladder — Qwen3-8B

Reference: `results/ref/qwen3_8b_w8c1024.cvref` — Qwen3-8B bf16 through HF transformers
in fp32 on CPU, 8 windows x 1024 tokens of `data/wiki.test.raw`, HF tokenizer, no BOS.
Candidates: llama.cpp b13034, GGUFs converted from `models/Qwen3-8B` by
`convert_hf_to_gguf.py --outtype bf16`, then `llama-quantize` (Q4_K_M re-made from that
bf16 file as well). Scored with
`llama-perplexity -m <gguf> -f data/wiki.test.raw -c 1024 --chunks 8`.

Scored positions: second half of every window, t = 512..1022 (511 per window, 4088 in
total) — exactly the rows llama.cpp logs and scores. `KLD = KL(bf16 || quant)` with the
`.cvref` top-128 decomposition, `top-1` = fraction of positions where the quant's argmax
equals the bf16 reference's, `PPL` = llama.cpp's own final estimate on the same positions.
tok/s is left empty; it has to be measured on an idle GPU.

| quant | file size (GiB) | bits/weight | PPL (2nd half) | KLD vs bf16 | top-1 | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Q2_K | 3.06 | 3.21 | 16.909 | 0.69655 | 66.8% | — |
| Q3_K_M | 3.84 | 4.03 | 11.588 | 0.14342 | 84.5% | — |
| Q4_K_M | 4.68 | 4.91 | 11.022 | 0.04183 | 91.9% | — |
| Q5_K_M | 5.45 | 5.71 | 10.745 | 0.01345 | 95.3% | — |
| Q6_K | 6.26 | 6.57 | 10.730 | 0.00524 | 96.5% | — |
| Q8_0 | 8.11 | 8.51 | 10.671 | 0.00115 | 98.3% | — |
| Q4_K_M (official Qwen GGUF) | 4.68 | 4.91 | 11.117 | 0.03043 | 92.9% | — |
| bf16 HF (reference) | 16.4 | 16.00 | 10.646 | 0 | 100.0% | — |

## Validation

* Adapter (two llama.cpp dumps vs llama.cpp's own `--kl-divergence`), 4088 positions:

| base | cand | llama.cpp KLD | quality.py KLD | rel. err | same top-1 (llama / quality.py) |
|---|---|---|---:|---:|---|
| Q8_0 | Q6_K | 0.006074 | 0.006074 | 0.00% | 96.135% / 96.135% |
| Q8_0 | Q4_K_M | 0.044010 | 0.044004 | 0.01% | 91.610% / 91.610% |
| Q8_0 | Q2_K | 0.714672 | 0.714067 | 0.08% | 66.756% / 66.756% |

* `.cvref` self-check (KLD of the reference against itself, and the file-derived PPL of
  window 0 vs an independent HF fp32 forward of the same window):

| reference | KLD(ref,ref) max abs | PPL(file) | PPL(HF, independent) | rel. err | max abs NLL diff |
|---|---:|---:|---:|---:|---:|
| qwen3_1p7b_w8c1024 | 3.65e-13 | 10.68109 | 10.68110 | 2.08e-05% | 8.9e-07 nats |
| qwen3_8b_w8c1024 | 3.68e-13 | 6.99331 | 6.99332 | 6.49e-06% | 8.9e-07 nats |

* Token stream: llama.cpp and HF tokenizers agree on all 8192 tokens of the 8 windows
  (`add_bos_token = false` in the GGUF, so no BOS is inserted).
* Full-window PPL of the bf16 reference: 12.2557 (all 1023
  positions/window), 10.6456 (second half).

## Notes

1. llama.cpp's logits dump stores log-probs quantised to uint16 over [max-16, max] nats.
   KLD computed from two dumps reproduces llama.cpp's own `--kl-divergence` to <0.1%
   (table above), but a PPL recomputed from a dump reads ~0.006 nats/position low
   (e.g. 10.600 vs 10.671 for Q8_0), so the PPL column uses llama.cpp's reported value.
2. `Q4_K_M (official Qwen GGUF)` is the pre-existing `models/gguf/Qwen3-8B-Q4_K_M.gguf`
   (general.name "Qwen3 8B Awq Compatible Instruct"); the ladder row is re-quantised here
   from the bf16 GGUF. The two are the same size to 224 bytes but differ measurably: the
   official file has the higher PPL and the lower KLD against the bf16 reference.
3. 438 of 8184 reference positions (5.4%) have a true next token below the model's top-128;
   `engine/ref_logits.py` keeps it inside the stored top-k (replacing the lowest-probability
   entry, row stays sorted, `log_rest` still covers exactly the rest) so NLL/PPL is exact.
4. The bf16 GGUF itself was not included in the ladder: a `llama-perplexity` run on it
   (16.4 GiB, CPU) aborted after the first batch. Q8_0 (KLD 0.00115, top-1 98.3%) serves
   as the near-lossless anchor instead.
