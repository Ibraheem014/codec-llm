#!/usr/bin/env python
"""Write `.cvref` reference log-prob files (format: engine/REF_FORMAT.md).

Runs the HF checkpoint in float32 on CPU (bf16 weights are upcast losslessly),
over `--windows` windows of `--ctx` tokens taken from the head of a raw-text
file, tokenized with the model's own HF tokenizer and no BOS.  For every prefix
position t in 0..ctx-2 (the distribution predicting token t+1) it stores the
top-k next-token log-probabilities of the full-vocab softmax, plus the log of
the remaining probability mass.  Rows are sorted by descending probability and
sum(exp(logp)) + exp(log_rest) == 1.

The true next token is always kept inside the stored top-k: when it would
otherwise rank below k it replaces the lowest-probability entry (the row is
re-sorted, so the ids stay in descending-probability order and log_rest still
covers exactly the remaining vocabulary mass).  Without that, NLL/PPL - which
REF_FORMAT.md defines as -log q(next token) - would not be computable from the
file for the ~8% of wikitext positions where a 1.7B model puts the true token
outside its top-128 (that tail carries ~28% of the total NLL mass).

  python engine/ref_logits.py --model models/Qwen3-8B \
      --out results/ref/qwen3_8b_w8c1024.cvref

Also writes <out>.json with run stats (exact full-vocab NLL/PPL per window,
number of forced target entries, timings).
"""
import argparse
import json
import struct
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAGIC = b"CVREF1\0\0"


def build_tokens(model_dir, data, n_windows, ctx):
    tok = AutoTokenizer.from_pretrained(model_dir)
    with open(data, encoding="utf-8") as f:
        text = f.read()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    need = n_windows * ctx
    if len(ids) < need:
        raise SystemExit(f"{data}: {len(ids)} tokens < {need} required")
    return np.asarray(ids[:need], dtype=np.int32)


def window_topk(logits, targets, topk, block=64):
    """logits: [ctx, vocab] float32 tensor, rows 0..ctx-2 predict targets[0..].

    Returns (ids, logp, log_rest, target_logp, n_forced); target_logp is the
    exact full-vocab log p of the next token.
    """
    n = logits.shape[0] - 1
    ids = np.empty((n, topk), dtype=np.int32)
    logp = np.empty((n, topk), dtype=np.float32)
    log_rest = np.empty(n, dtype=np.float32)
    tgt_logp = np.empty(n, dtype=np.float64)
    forced = 0
    for b in range(0, n, block):
        e = min(b + block, n)
        rows = logits[b:e].to(torch.float64)
        log_z = torch.logsumexp(rows, dim=-1, keepdim=True)
        vals, idx = torch.topk(rows, topk, dim=-1)
        lp = vals - log_z
        ar = torch.arange(e - b)
        tgt = torch.from_numpy(targets[b:e].astype(np.int64))
        tlp = rows[ar, tgt] - log_z[:, 0]
        tgt_logp[b:e] = tlp.numpy()
        miss = (idx != tgt[:, None]).all(dim=1).nonzero(as_tuple=False).squeeze(1)
        if miss.numel():
            forced += int(miss.numel())
            lp[miss, -1] = tlp[miss]
            idx[miss, -1] = tgt[miss]
            lp_s, order = torch.sort(lp[miss], dim=-1, descending=True)
            idx[miss] = torch.gather(idx[miss], 1, order)
            lp[miss] = lp_s
        tail = (1.0 - torch.exp(lp).sum(dim=-1)).clamp(min=0.0).numpy()
        ids[b:e] = idx.numpy().astype(np.int32)
        logp[b:e] = lp.numpy().astype(np.float32)
        log_rest[b:e] = np.where(tail > 0.0, np.log(np.maximum(tail, 1e-45)),
                                 -np.inf).astype(np.float32)
    return ids, logp, log_rest, tgt_logp, forced


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model directory")
    ap.add_argument("--data", default="data/wiki.test.raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    ctx, topk = args.ctx, args.topk
    tokens = build_tokens(args.model, args.data, args.windows, ctx)
    print(f"[ref] {args.data}: {args.windows} windows x {ctx} tokens "
          f"(tokenized with {args.model})", flush=True)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, use_kernels=False, low_cpu_mem_usage=True)
    model.eval()
    vocab = int(model.get_output_embeddings().weight.shape[0])
    print(f"[ref] loaded {args.model} fp32 ({time.time()-t0:.1f}s), vocab={vocab}",
          flush=True)

    f = open(args.out, "wb")
    f.write(MAGIC)
    f.write(struct.pack("<4i", args.windows, ctx, topk, vocab))
    f.write(tokens.tobytes())

    stats = []
    all_nll, all_forced = [], 0
    for w in range(args.windows):
        tw = time.time()
        inp = torch.from_numpy(tokens[w * ctx:(w + 1) * ctx].astype(np.int64)).unsqueeze(0)
        with torch.inference_mode():
            logits = model(inp).logits[0].float()
        ids, logp, log_rest, tgt_logp, forced = window_topk(
            logits, tokens[w * ctx + 1:(w + 1) * ctx], topk)
        del logits

        buf = bytearray()
        for t in range(ctx - 1):
            buf += ids[t].tobytes()
            buf += logp[t].tobytes()
            buf += struct.pack("<f", float(log_rest[t]))
        f.write(buf)
        f.flush()

        nll = -tgt_logp
        all_nll.append(nll)
        all_forced += forced
        st = {"window": w, "seconds": round(time.time() - tw, 1),
              "nll_all": float(nll.mean()),
              "ppl_all": float(np.exp(nll.mean())),
              "nll_second_half": float(nll[ctx // 2 - 1:].mean()),
              "ppl_second_half": float(np.exp(nll[ctx // 2 - 1:].mean())),
              "forced_target_entries": forced,
              "mean_log_rest": float(log_rest[np.isfinite(log_rest)].mean()),
              "n_log_rest_inf": int((~np.isfinite(log_rest)).sum())}
        stats.append(st)
        print(f"[ref] window {w+1}/{args.windows} {st['seconds']:>6.1f}s "
              f"ppl(all)={st['ppl_all']:.4f} ppl(2nd)={st['ppl_second_half']:.4f} "
              f"forced={forced}", flush=True)
    f.close()

    nll = np.concatenate(all_nll)
    meta = {"model": args.model, "data": args.data, "out": args.out,
            "n_windows": args.windows, "ctx": ctx, "topk": topk, "vocab": vocab,
            "threads": args.threads, "dtype": "float32-cpu",
            "total_seconds": round(time.time() - t0, 1),
            "ppl_all": float(np.exp(nll.mean())),
            "ppl_second_half": float(np.exp(nll.reshape(args.windows, ctx - 1)[
                :, ctx // 2 - 1:].mean())),
            "forced_target_entries": all_forced,
            "windows": stats}
    with open(args.out + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[ref] wrote {args.out} in {meta['total_seconds']}s; "
          f"ppl(all)={meta['ppl_all']:.4f} ppl(2nd)={meta['ppl_second_half']:.4f} "
          f"forced={all_forced}", flush=True)


if __name__ == "__main__":
    main()
