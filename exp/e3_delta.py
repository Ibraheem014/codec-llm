"""E3: inter-frame (temporal) coding of linear-layer inputs vs intra sparsification.

Codec analogy:
  intra    = code x_t directly, keep top-k channels           (TEAL-style "skip" of small activations)
  inter    = closed-loop DPCM: r = x_t - xhat_{t-1}, keep top-k of r, xhat_t = xhat_{t-1} + r_kept
  inter_wp = weighted prediction: r = x_t - a*xhat_{t-1}, a = least-squares gain
  mode     = per-token RDO mode decision between a in {0 (intra), 1, a*} by least dropped distortion

In every mode only k columns of W are read per token: y_t = a*y_{t-1} + W[:, kept] r_kept.
Distortion is measured in output space by weighting channel i with ||W[:, i]||.
Prefill with modified inputs equals decode with the same modifications (causal), so PPL is exact.
"""
import argparse, json, math, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3-1.7B"))
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--nseq", type=int, default=8)
ap.add_argument("--densities", default="0.5,0.35,0.25")
ap.add_argument("--modes", default="intra,inter,inter_wp,mode")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "e3.json"))
args = ap.parse_args()

torch.manual_seed(0)
dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=dev, use_kernels=False).eval()

text = open(os.path.join(ROOT, "data", "wiki.test.raw"), encoding="utf-8").read()
ids = tok(text, return_tensors="pt").input_ids[0]
ids = ids[: args.seqlen * args.nseq].view(args.nseq, args.seqlen).to(dev)

CFG = {"mode": "dense", "density": 1.0}
STATS = {}


def colnorm(*ws):
    return torch.sqrt(sum((w.float() ** 2).sum(0) for w in ws))


@torch.no_grad()
def code(X, c, kind):
    mode, density = CFG["mode"], CFG["density"]
    B, T, d = X.shape
    Xf = X.float()
    st = STATS.setdefault(kind, {"err": 0.0, "n": 0, "cos": 0.0, "ncos": 0, "choice": [0, 0, 0]})
    if mode == "diag":
        xc = Xf * c
        cos = torch.nn.functional.cosine_similarity(xc[:, 1:], xc[:, :-1], dim=-1)
        st["cos"] += cos.sum().item(); st["ncos"] += cos.numel()
        return X
    k = max(1, int(round(density * d)))
    if mode == "intra":
        S = Xf.abs() * c
        idx = S.topk(k, dim=-1).indices
        out = torch.zeros_like(Xf).scatter_(-1, idx, Xf.gather(-1, idx))
    else:
        out = torch.empty_like(Xf)
        ref = torch.zeros(B, d, device=X.device)
        c2 = c * c
        for t in range(T):
            x = Xf[:, t]
            astar = (x * ref * c2).sum(-1) / ((ref * ref * c2).sum(-1) + 1e-12)
            one = torch.ones_like(astar)
            if mode == "inter":
                A = one[:, None]
            elif mode == "inter_wp":
                A = astar[:, None]
            else:  # mode decision
                A = torch.stack([torch.zeros_like(astar), one, astar], -1)
            R = x[:, None, :] - A[..., None] * ref[:, None, :]          # [B,C,d]
            S = R.abs() * c
            vals, idx = S.topk(k, dim=-1)
            dropped = (S * S).sum(-1) - (vals * vals).sum(-1)            # [B,C]
            best = dropped.argmin(-1)                                    # [B]
            if mode == "mode":
                for j in range(3):
                    st["choice"][j] += (best == j).sum().item()
            ar = torch.arange(B, device=X.device)
            Rb, ib, ab = R[ar, best], idx[ar, best], A[ar, best]
            ref = ab[:, None] * ref + torch.zeros_like(x).scatter_(-1, ib, Rb.gather(-1, ib))
            out[:, t] = ref
    e = ((Xf - out) * c).norm(dim=-1) / ((Xf * c).norm(dim=-1) + 1e-12)
    st["err"] += e.sum().item(); st["n"] += e.numel()
    return out.to(X.dtype)


def hook_for(c, kind):
    def hook(mod, a, kw):
        if CFG["mode"] == "dense":
            return None
        if "hidden_states" in kw:
            kw["hidden_states"] = code(kw["hidden_states"], c, kind)
        else:
            a = (code(a[0], c, kind),) + tuple(a[1:])
        return a, kw
    return hook


for L in model.model.layers:
    at, m = L.self_attn, L.mlp
    at.register_forward_pre_hook(hook_for(colnorm(at.q_proj.weight, at.k_proj.weight, at.v_proj.weight), "qkv"), with_kwargs=True)
    at.o_proj.register_forward_pre_hook(hook_for(colnorm(at.o_proj.weight), "o"), with_kwargs=True)
    m.register_forward_pre_hook(hook_for(colnorm(m.gate_proj.weight, m.up_proj.weight), "gu"), with_kwargs=True)
    m.down_proj.register_forward_pre_hook(hook_for(colnorm(m.down_proj.weight), "down"), with_kwargs=True)


@torch.no_grad()
def ppl():
    tot, n = 0.0, 0
    for b in range(args.nseq):
        x = ids[b : b + 1]
        h = model.model(input_ids=x).last_hidden_state[0]
        for s in range(0, h.shape[0] - 1, 256):
            hs = h[s : min(s + 256, h.shape[0] - 1)]
            logits = model.lm_head(hs).float()
            tgt = x[0, s + 1 : s + 1 + hs.shape[0]]
            tot += torch.nn.functional.cross_entropy(logits, tgt, reduction="sum").item()
            n += tgt.numel()
    return math.exp(tot / n)


results = []
def run(mode, density):
    CFG["mode"], CFG["density"] = mode, density
    STATS.clear()
    t0 = time.time()
    p = ppl()
    r = {"mode": mode, "density": density, "ppl": p, "sec": round(time.time() - t0, 1),
         "err": {k: v["err"] / max(v["n"], 1) for k, v in STATS.items()},
         "choice": {k: v["choice"] for k, v in STATS.items() if sum(v["choice"])},
         "cos": {k: v["cos"] / v["ncos"] for k, v in STATS.items() if v["ncos"]}}
    results.append(r)
    print(json.dumps(r), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"model": args.model, "tokens": args.seqlen * args.nseq, "results": results}, open(args.out, "w"), indent=1)


run("dense", 1.0)
run("diag", 1.0)
for d in [float(x) for x in args.densities.split(",")]:
    for mo in args.modes.split(","):
        run(mo, d)
