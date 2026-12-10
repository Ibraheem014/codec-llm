# Reference log-prob file (`.cvref`) — shared contract

Written by `engine/ref_logits.py` (HF model, bf16 weights upcast to fp32, CPU). Read by `cvllm ppl --ref` and by `exp/quality.py`.

Little-endian:
```
char[8]  magic = "CVREF1\0\0"
int32    n_windows
int32    ctx            (tokens per window; window w = tokens[w*ctx : (w+1)*ctx] of the tokenized data/wiki.test.raw, no BOS)
int32    topk           (128)
int32    vocab
int32    tokens[n_windows*ctx]
for w in windows, for t in 0..ctx-2   (distribution predicting tokens[w*ctx + t + 1] given window prefix 0..t):
    int32   ids[topk]       (sorted by descending prob)
    float32 logp[topk]      (natural-log probabilities, full-vocab softmax)
    float32 log_rest        (log of 1 - sum(exp(logp)); -inf if 0)
```

Metrics computed against it (per scored position, then averaged):
- `nll` = -log q(next token) → PPL = exp(mean nll)
- `kld` ≈ Σ_topk p_i (log p_i − log q_i) + p_rest (log p_rest − log q_rest), q_rest = 1 − Σ_{ids} q_i (clamped ≥ 1e-12)
- `top1` = [argmax q == ids[0]]
Report both over **all** positions (t = 0..ctx-2) and over the **second half** (t ≥ ctx/2 − 1, i.e. predicted tokens ctx/2..ctx-1), the latter matching llama-perplexity's scoring.
Standard eval set: 8 windows × 1024 tokens.
