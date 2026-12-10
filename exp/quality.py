#!/usr/bin/env python
"""Quality metrics (NLL/PPL, KL divergence, top-1 agreement) of a candidate model
against a `.cvref` reference (engine/REF_FORMAT.md).

Candidate sources
-----------------
* another `.cvref` file  (`--cand-ref`)
* a llama.cpp logits dump produced by
  `llama-perplexity -m M.gguf -f data/wiki.test.raw -c 1024 --chunks 8 \
                    --kl-divergence-base out.bin`
  (`--llama`).  Format (tools/perplexity/perplexity.cpp): "_logits_", int32
  n_ctx, int32 n_vocab, int32 n_chunk, int32 tokens[n_chunk*n_ctx], then for each
  chunk `n_ctx-1-n_ctx/2` rows of `nv = 2*((n_vocab+1)/2)+4` uint16: two float32
  (scale, min_log_prob) followed by n_vocab uint16 codes, log p = scale*code+min.
  A row is the full-vocab log-softmax at position t = n_ctx/2 + i (predicting the
  token at t+1); llama.cpp therefore scores the tokens n_ctx/2+1 .. n_ctx-1 of
  every chunk, i.e. t = n_ctx/2 .. n_ctx-2 (511 positions at n_ctx=1024).

Metrics (per scored position, then averaged; see engine/REF_FORMAT.md)
  nll   = -log q(next token)
  kld   = sum_topk p (log p - log q) + p_rest (log p_rest - log q_rest)
  top1  = [argmax q == ref argmax]

CLI
  quality.py info      --ref FILE
  quality.py selfcheck --ref FILE --model HF_DIR [--window 0]
  quality.py eval      --ref FILE (--cand-ref FILE2 | --llama FILE) [--out JSON]
  quality.py kld       --base LLAMA_FILE --cand LLAMA_FILE     # llama.cpp KLD formula
"""
import argparse
import json
import math
import os
import struct

import numpy as np

CVREF_MAGIC = b"CVREF1\0\0"
LLAMA_MAGIC = b"_logits_"


# --------------------------------------------------------------------------- ref
class CvRef:
    """Reader for .cvref files (engine/REF_FORMAT.md)."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != CVREF_MAGIC:
                raise SystemExit(f"{path}: bad magic {magic!r}")
            self.n_windows, self.ctx, self.topk, self.vocab = struct.unpack("<4i", f.read(16))
            self.tokens = np.frombuffer(
                f.read(4 * self.n_windows * self.ctx), dtype="<i4").reshape(
                    self.n_windows, self.ctx).copy()
            n, k, v = self.n_windows, self.ctx - 1, self.topk
            self.ids = np.empty((n, k, v), dtype="<i4")
            self.logp = np.empty((n, k, v), dtype="<f4")
            self.log_rest = np.empty((n, k), dtype="<f4")
            for w in range(n):
                raw = f.read(k * (8 * v + 4))
                a = np.frombuffer(raw, dtype=np.uint8).reshape(k, 8 * v + 4)
                self.ids[w] = a[:, :4 * v].copy().view("<i4").reshape(k, v)
                self.logp[w] = a[:, 4 * v:8 * v].copy().view("<f4").reshape(k, v)
                self.log_rest[w] = a[:, 8 * v:].copy().view("<f4").reshape(k)

    @property
    def n_pos(self):
        """stored positions per window (t = 0 .. ctx-2)"""
        return self.ctx - 1

    def target_logp(self):
        """(W, T) log p(next token) inside the stored top-k; nan where absent."""
        tgt = self.tokens[:, 1:]
        hit = (self.ids == tgt[:, :, None])
        idx = hit.argmax(axis=2)
        val = np.take_along_axis(self.logp, idx[:, :, None], axis=2)[:, :, 0]
        return np.where(hit.any(axis=2), val, np.nan)

    def argmax(self):
        return self.ids[:, :, 0]


# ------------------------------------------------------------------- llama dump
class LlamaLogits:
    """Reader for llama.cpp `--save-all-logits` files (full-vocab log-probs)."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != LLAMA_MAGIC:
                raise SystemExit(f"{path}: not a llama.cpp logits file ({magic!r})")
            self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<3i", f.read(12))
            self.tokens = np.frombuffer(
                f.read(4 * self.n_ctx * self.n_chunk), dtype="<i4").reshape(
                    self.n_chunk, self.n_ctx).copy()
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.first = self.n_ctx // 2
        self.n_pos = self.n_ctx - 1 - self.first      # rows stored per chunk
        self.offset = 8 + 12 + 4 * self.n_ctx * self.n_chunk
        self._mm = np.memmap(path, dtype=np.uint16, mode="r", offset=self.offset,
                             shape=(self.n_chunk, self.n_pos, self.nv))

    def block(self, chunk, i0, i1):
        """log-probs (B, n_vocab) float32 for rows [i0, i1) of `chunk`."""
        rows = np.array(self._mm[chunk, i0:i1, :])
        hdr = rows[:, :4].copy().view("<f4")
        scale = hdr[:, 0:1]
        min_logp = hdr[:, 1:2]
        codes = rows[:, 4:4 + self.n_vocab].astype(np.float32)
        return codes * scale + min_logp

    def row(self, chunk, i):
        return self.block(chunk, i, i + 1)[0]


# ----------------------------------------------------------------------- helpers
def _q_at(ref_ids2d, cand):
    """Candidate log-probs at the reference's top-k ids.

    Returns (values (R,K) float64, n_missing).  Ids absent from the candidate's
    own top-k are marked nan and counted (a .cvref candidate has no full-vocab
    view; use a llama.cpp dump for exact values).
    """
    R, K = ref_ids2d.shape
    V = int(cand.vocab)
    C = cand.ids.reshape(-1, K)
    L = cand.logp.reshape(-1, K).astype(np.float64)
    order = np.argsort(C, axis=1)
    srt = np.take_along_axis(C, order, axis=1).astype(np.int64)
    off = (np.arange(R, dtype=np.int64) * V)[:, None]
    hay = (srt + off).ravel()                       # sorted: ids < V, rows ascending
    want = (ref_ids2d.astype(np.int64) + off).ravel()
    pos = np.clip(np.searchsorted(hay, want), 0, hay.size - 1)
    found = (hay[pos] == want).reshape(R, K)
    src = (pos // K) * K + order.ravel()[pos]        # original (row, col) of the hit
    vals = L.ravel()[src].reshape(R, K)
    return np.where(found, vals, np.nan), int((~found).sum())


def _summ(nll, kld, top1):
    m = len(nll)
    return {"n": int(m),
            "nll": float(np.mean(nll)),
            "ppl": float(math.exp(float(np.mean(nll)))),
            "kld": float(np.mean(kld)),
            "top1": float(np.mean(top1))}


def _kld_contract(p_logp, p_log_rest, q_logp, q_log_rest):
    """Contract KLD: sum_topk p (logp - logq) + p_rest (log p_rest - log q_rest)."""
    p = np.exp(p_logp.astype(np.float64))
    kld = np.sum(p * (p_logp.astype(np.float64) - q_logp.astype(np.float64)), axis=1)
    pr = np.exp(p_log_rest.astype(np.float64))
    rest = np.zeros_like(pr)
    nz = pr > 0                      # p_rest == 0 -> log_rest is -inf, term is 0
    rest[nz] = pr[nz] * (p_log_rest.astype(np.float64)[nz]
                         - np.log(np.maximum(np.exp(q_log_rest.astype(np.float64)[nz]), 1e-12)))
    return kld + rest


def compare_refs(ref, cand):
    """Reference vs another .cvref.

    A .cvref candidate only knows its own top-k, so a reference id outside it has no
    exact q; those entries fall back to the candidate's log_rest (the whole tail as one
    bucket) and are counted in `missing_q_ids`.  Use a llama.cpp dump (full vocab) when
    exact values are needed.
    """
    if (cand.ctx, cand.n_windows, cand.topk, cand.vocab) != (ref.ctx, ref.n_windows,
                                                             ref.topk, ref.vocab):
        raise SystemExit("cvref shape mismatch")
    q_at, missing = _q_at(ref.ids.reshape(-1, ref.topk), cand)
    q_at = q_at.reshape(ref.n_windows, ref.n_pos, ref.topk)
    q_rest = cand.log_rest.astype(np.float64)
    if missing:
        q_at = np.where(np.isnan(q_at), q_rest[:, :, None], q_at)
    kld = _kld_contract(ref.logp.reshape(-1, ref.topk), ref.log_rest.reshape(-1),
                        q_at.reshape(-1, ref.topk), q_rest.reshape(-1)).reshape(
                            ref.n_windows, ref.n_pos)
    tgt = ref.tokens[:, 1:]
    hit = (cand.ids == tgt[:, :, None])
    idx = hit.argmax(axis=2)
    q_tgt = np.take_along_axis(cand.logp, idx[:, :, None], axis=2)[:, :, 0]
    nll = -np.where(hit.any(axis=2), q_tgt, np.nan).astype(np.float64)
    t = np.tile(np.arange(ref.n_pos, dtype=np.int32), ref.n_windows)
    return {"t": t, "kld": kld.ravel(), "nll": nll.ravel(),
            "top1": (cand.argmax() == ref.argmax()).ravel(),
            "missing_q_ids": missing}


def compare_llama(ref, lf, block=64):
    """Reference vs a llama.cpp logits dump (full-vocab q, exact)."""
    if lf.n_vocab != ref.vocab:
        raise SystemExit(f"vocab mismatch {lf.n_vocab} vs {ref.vocab}")
    n_chunk = min(lf.n_chunk, ref.n_windows)
    if not np.array_equal(lf.tokens[:n_chunk], ref.tokens[:n_chunk]):
        bad = np.argwhere(lf.tokens[:n_chunk] != ref.tokens[:n_chunk])[:5].tolist()
        raise SystemExit(f"token stream mismatch (first: {bad})")
    t0 = lf.first
    kld, nll, top1, ts = [], [], [], []
    for w in range(n_chunk):
        ids_w = ref.ids[w, t0:t0 + lf.n_pos]
        tgt = ref.tokens[w, t0 + 1:t0 + 1 + lf.n_pos].astype(np.int64)
        for i0 in range(0, lf.n_pos, block):
            i1 = min(i0 + block, lf.n_pos)
            ar = np.arange(i1 - i0)
            lp = lf.block(w, i0, i1)
            sel = lp[ar[:, None], ids_w[i0:i1]].astype(np.float64)
            q_rest = np.log(np.maximum(1.0 - np.exp(sel).sum(1), 1e-12))
            p_logp = ref.logp[w, t0 + i0:t0 + i1].astype(np.float64)
            p_rest = ref.log_rest[w, t0 + i0:t0 + i1].astype(np.float64)
            kld.append(_kld_contract(p_logp, p_rest, sel, q_rest))
            nll.append(-lp[ar, tgt[i0:i1]].astype(np.float64))
            top1.append(lp.argmax(axis=1) == ids_w[i0:i1, 0])
            ts.append(np.arange(t0 + i0, t0 + i1, dtype=np.int32))
    return {"t": np.concatenate(ts), "kld": np.concatenate(kld),
            "nll": np.concatenate(nll), "top1": np.concatenate(top1),
            "missing_q_ids": 0}


def summarize(res, ctx, extra_second_half_only=False):
    t = res["t"]
    masks = {"all": np.ones(len(t), bool),
             "second_half": t >= ctx // 2 - 1}
    if extra_second_half_only:
        masks["second_half_llama_positions"] = t >= ctx // 2
    out = {}
    for name, m in masks.items():
        out[name] = _summ(res["nll"][m], res["kld"][m], res["top1"][m])
    return out


# ------------------------------------------------------------------------ llama
def llama_kld(base, cand, block=32):
    """Full-vocab KL(base||cand) the way llama.cpp computes it (for sanity checks)."""
    if (base.n_ctx, base.n_vocab, base.n_chunk) != (cand.n_ctx, cand.n_vocab, cand.n_chunk):
        raise SystemExit("llama dump shape mismatch")
    if not np.array_equal(base.tokens, cand.tokens):
        raise SystemExit("llama dump token mismatch")
    klds, nb, nc, top = [], [], [], []
    for w in range(base.n_chunk):
        for i0 in range(0, base.n_pos, block):
            i1 = min(i0 + block, base.n_pos)
            lb = base.block(w, i0, i1)
            lc = cand.block(w, i0, i1)
            ar = np.arange(i1 - i0)
            pb = np.exp(lb.astype(np.float64))
            klds.append(np.where(lb > -16.0, pb * (lb - lc), 0.0).sum(1))
            tgt = base.tokens[w, base.first + i0 + 1:base.first + i1 + 1].astype(np.int64)
            nb.append(-lb[ar, tgt]); nc.append(-lc[ar, tgt])
            top.append(lb.argmax(1) == lc.argmax(1))
    kld = np.concatenate(klds)
    return {"n": int(len(kld)), "kld": float(kld.mean()),
            "ppl_base": float(math.exp(float(np.concatenate(nb).mean()))),
            "ppl_cand": float(math.exp(float(np.concatenate(nc).mean()))),
            "top1": float(np.concatenate(top).mean())}


# --------------------------------------------------------------------- selfcheck
def selfcheck(ref, model_dir, window=0):
    """KLD(ref,ref)==0 and file-derived PPL vs an independent HF CPU forward."""
    import torch
    from transformers import AutoModelForCausalLM

    self_kld = _kld_contract(ref.logp[window], ref.log_rest[window],
                             ref.logp[window], ref.log_rest[window])

    torch.set_num_threads(16)
    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, use_kernels=False, low_cpu_mem_usage=True).eval()
    ids = ref.tokens[window].astype(np.int64)
    with torch.inference_mode():
        logits = model(torch.from_numpy(ids).unsqueeze(0)).logits[0].float()
    rows = logits[:-1].to(torch.float64)
    log_z = torch.logsumexp(rows, dim=-1)
    # log p(true next token), same convention as CvRef.target_logp()
    hf_logp = (rows.gather(1, torch.from_numpy(ids[1:])[:, None]).squeeze(1) - log_z).numpy()
    del logits, rows

    f = ref.target_logp()[window]
    cov = ~np.isnan(f)
    second = np.arange(ref.n_pos) >= ref.ctx // 2 - 1
    out = {
        "window": window,
        "kld_self_mean": float(self_kld.mean()),
        "kld_self_max_abs": float(np.abs(self_kld).max()),
        "coverage": int(cov.sum()), "n_pos": int(ref.n_pos),
        "file_ppl_all": float(math.exp(-np.nanmean(f))),
        "hf_ppl_all": float(math.exp(-hf_logp.mean())),
        "file_ppl_second_half": float(math.exp(-np.nanmean(f[second]))),
        "hf_ppl_second_half": float(math.exp(-hf_logp[second].mean())),
        "file_ppl_covered_only": float(math.exp(-np.nanmean(f[cov]))),
        "hf_ppl_covered_only": float(math.exp(-hf_logp[cov].mean())),
        "max_abs_nll_diff": float(np.nanmax(np.abs(f[cov] - hf_logp[cov]))),
        "max_abs_nll_diff_second_half": float(
            np.nanmax(np.abs(f[second & cov] - hf_logp[second & cov]))),
    }
    out["rel_err_all"] = abs(out["file_ppl_all"] / out["hf_ppl_all"] - 1.0)
    out["rel_err_second_half"] = abs(out["file_ppl_second_half"]
                                     / out["hf_ppl_second_half"] - 1.0)
    out["rel_err_covered_only"] = abs(out["file_ppl_covered_only"]
                                      / out["hf_ppl_covered_only"] - 1.0)
    return out


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "selfcheck", "eval", "kld"])
    ap.add_argument("--ref")
    ap.add_argument("--cand-ref")
    ap.add_argument("--llama")
    ap.add_argument("--base")
    ap.add_argument("--cand")
    ap.add_argument("--model")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.cmd == "info":
        r = CvRef(args.ref)
        print(json.dumps({"n_windows": r.n_windows, "ctx": r.ctx, "topk": r.topk,
                          "vocab": r.vocab, "tokens": int(r.tokens.size),
                          "size_mb": round(os.path.getsize(args.ref) / 2**20, 2)}, indent=2))
        return

    if args.cmd == "selfcheck":
        txt = json.dumps(selfcheck(CvRef(args.ref), args.model, args.window), indent=2)
        if args.out:
            open(args.out, "w").write(txt + "\n")
        print(txt)
        return

    if args.cmd == "kld":
        print(json.dumps(llama_kld(LlamaLogits(args.base), LlamaLogits(args.cand)), indent=2))
        return

    ref = CvRef(args.ref)
    if args.cand_ref:
        res = compare_refs(ref, CvRef(args.cand_ref))
        out = {"ref": args.ref, "cand": args.cand_ref,
               "positions": "cvref positions t=0..ctx-2",
               "result": summarize(res, ref.ctx),
               "missing_q_ids": res["missing_q_ids"]}
    elif args.llama:
        lf = LlamaLogits(args.llama)
        res = compare_llama(ref, lf)
        out = {"ref": args.ref, "cand": args.llama,
               "positions": f"llama dump rows t={lf.first}..{ref.ctx - 2} "
                            f"({lf.n_pos}/window, {lf.n_chunk} windows)",
               "result": summarize(res, ref.ctx, extra_second_half_only=True),
               "missing_q_ids": 0}
    else:
        raise SystemExit("need --cand-ref or --llama")
    txt = json.dumps(out, indent=2)
    if args.out:
        open(args.out, "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
