"""E4: activation-adaptive bit-plane GEMV (embedded / quality-scalable weight coding).

Codec analogy: JPEG2000/EBCOT-style embedded bit-planes + per-token RDO bit allocation (adaptive quantization).
Each weight column W[:, i] is quantized once to B=6 bits (groups of G output rows, asymmetric RTN) and stored as
bit-planes of 2 bits. For every token, each input channel i gets a level p_i in LEVELS (bits read for column i):
  0 = skip column, 2 = MSB plane only, 4 = two planes, 6 = all planes.
Choice per channel minimises  D_i(p) + (lam/d) * p, with D_i(p) = x_i^2 ||W[:,i] - W_p[:,i]||^2 / sum_j x_j^2 ||W[:,j]||^2
(relative output-error energy). Channels sharing an input (q/k/v, gate/up) share one decision.
Rate = average bits per weight actually read. Compare (rate, PPL) with dense RTN at fixed bit-widths.
"""
import argparse, json, math, os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3-1.7B"))
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--nseq", type=int, default=8)
ap.add_argument("--G", type=int, default=128)
ap.add_argument("--lams", default="0.002,0.005,0.01,0.02,0.05,0.1")
ap.add_argument("--levelsets", default="6,4,0246,06,246")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "e4.json"))
ap.add_argument("--rotate", action="store_true", help="block-Hadamard rotate each group of G output rows")
ap.add_argument("--sens-calib", action="store_true", help="measure per-group KLD sensitivity to output noise, write --sensfile, exit")
ap.add_argument("--sensfile", default="", help="per-group sensitivity json; weights the distortion term in the level decision")
args = ap.parse_args()
B, G = 6, args.G
dev = "cuda"

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=dev, use_kernels=False).eval()
ids = tok(open(os.path.join(ROOT, "data", "wiki.test.raw"), encoding="utf-8").read(), return_tensors="pt").input_ids[0]
ids = ids[: args.seqlen * args.nseq].view(args.nseq, args.seqlen).to(dev)


def fwht(x):
    """orthonormal Walsh-Hadamard transform along the last dim (size G, power of 2); self-inverse.
    Elementwise butterflies only (no cuBLAS)."""
    n = x.shape[-1]
    y, h = x, 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def rtn(W, bits):
    """column-major groups: W [out,in] -> codes [in, out/G, G] uint8, mn, scale [in, out/G, 1].
    With --rotate, each group of G output rows is Hadamard-rotated before quantization (incoherence)."""
    out, inn = W.shape
    Wg = W.float().t().reshape(inn, out // G, G)
    if args.rotate:
        Wg = fwht(Wg)
    mn = Wg.amin(-1, keepdim=True); mx = Wg.amax(-1, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-10)
    q = ((Wg - mn) / scale).round().clamp(0, 2 ** bits - 1).to(torch.uint8)
    return q, mn, scale


def deq(q, mn, scale, keep_bits, bits):
    s = bits - keep_bits
    v = q.float() if s == 0 else ((q >> s) << s).float() + (2 ** s - 1) / 2
    Wg = mn + scale * v
    if args.rotate:
        Wg = fwht(Wg)
    inn, ng, _ = Wg.shape
    return Wg.reshape(inn, ng * G).t()  # [out, in]


CFG = {"mode": "dense"}
STAT = {"bits": 0.0, "weights": 0.0}


class QLinear(torch.nn.Module):
    def __init__(self, lin, grp):
        super().__init__()
        W = lin.weight.data
        self.out, self.inn = W.shape
        self.q, self.mn, self.scale = rtn(W, B)
        self.grp = grp  # shared decision state for modules with the same input
        cn2 = (W.float() ** 2).sum(0)
        err2 = {0: cn2}
        for p in (2, 4, 5, 6):
            if p <= B:
                err2[p] = ((W.float() - deq(self.q, self.mn, self.scale, p, B)) ** 2).sum(0)
        grp["members"].append((cn2, err2))
        self.W = W  # original, for bf16 and dense RTN baselines

    def forward(self, x):
        mode = CFG["mode"]
        if mode == "bf16":
            return F.linear(x, self.W)
        if mode == "noise":  # sensitivity calibration: relative Gaussian noise on this group's outputs
            y = F.linear(x, self.W)
            if self.grp["tag"] == CFG["target"]:
                yf = y.float()
                gen = torch.Generator(device=y.device).manual_seed(1234)
                nz = torch.randn(yf.shape, device=y.device, generator=gen)
                y = (yf + CFG["eps"] * yf.norm(dim=-1, keepdim=True) / math.sqrt(self.out) * nz).to(y.dtype)
            return y
        if mode.startswith("rtn"):
            bits = int(mode[3:])
            q, mn, sc = rtn(self.W, bits)
            STAT["bits"] += bits * self.out * self.inn * x.shape[:-1].numel(); STAT["weights"] += self.out * self.inn * x.shape[:-1].numel()
            return F.linear(x, deq(q, mn, sc, bits, bits).to(torch.bfloat16))
        # adaptive: decision shared within group, computed once per forward by the first member
        levels, lam = CFG["levels"], CFG["lam"]
        g = self.grp
        key = (CFG.get("step"), id(x), tuple(levels), lam)
        if g.get("key") != key:
            xf = x.float()
            cn2 = sum(m[0] for m in g["members"])
            tot = (xf * xf * cn2).sum(-1, keepdim=True) + 1e-12
            cost = torch.stack([g["sens"] * (xf * xf * sum(m[1][p] for m in g["members"])) / tot + lam / x.shape[-1] * p
                                for p in levels], -1)
            g["choice"] = cost.argmin(-1)
            g["key"] = key
        choice = g["choice"]
        y = None
        for j, p in enumerate(levels):
            m = (choice == j)
            n = m.sum().item()
            STAT["bits"] += p * self.out * n
            if p == 0 or n == 0:
                continue
            Wp = deq(self.q, self.mn, self.scale, p, B).to(torch.bfloat16)
            yp = F.linear(x * m.to(x.dtype), Wp)
            y = yp if y is None else y + yp
        STAT["weights"] += self.out * self.inn * x.shape[:-1].numel()
        return y if y is not None else torch.zeros(*x.shape[:-1], self.out, device=x.device, dtype=x.dtype)


GROUPS = []
for i, L in enumerate(model.model.layers):
    a, m = L.self_attn, L.mlp
    gq, go, gg, gd = ({"members": [], "tag": f"{i}.{n}", "sens": 1.0} for n in ("qkv", "o", "gu", "down"))
    GROUPS += [gq, go, gg, gd]
    a.q_proj, a.k_proj, a.v_proj = QLinear(a.q_proj, gq), QLinear(a.k_proj, gq), QLinear(a.v_proj, gq)
    a.o_proj = QLinear(a.o_proj, go)
    m.gate_proj, m.up_proj = QLinear(m.gate_proj, gg), QLinear(m.up_proj, gg)
    m.down_proj = QLinear(m.down_proj, gd)
torch.cuda.empty_cache()
if args.sensfile and not args.sens_calib:
    sens = json.load(open(args.sensfile))["sens"]
    mean = sum(sens.values()) / len(sens)
    for g in GROUPS:
        g["sens"] = sens[g["tag"]] / mean


@torch.no_grad()
def ppl():
    """returns (ppl, mean KL(bf16 || current) in nats/token, top-1 agreement with bf16)"""
    tot, n, kl, agree = 0.0, 0, 0.0, 0
    for b in range(args.nseq):
        CFG["step"] = CFG.get("step", 0) + 1
        x = ids[b : b + 1]
        mode = CFG["mode"]
        CFG["mode"] = "bf16"
        href = model.model(input_ids=x).last_hidden_state[0]
        CFG["mode"] = mode
        h = href if mode == "bf16" else model.model(input_ids=x).last_hidden_state[0]
        for s in range(0, h.shape[0] - 1, 256):
            e = min(s + 256, h.shape[0] - 1)
            lp = F.log_softmax(model.lm_head(h[s:e]).float(), -1)
            lr = F.log_softmax(model.lm_head(href[s:e]).float(), -1)
            tgt = x[0, s + 1 : e + 1]
            tot += F.nll_loss(lp, tgt, reduction="sum").item(); n += tgt.numel()
            kl += (lr.exp() * (lr - lp)).sum().item()
            agree += (lp.argmax(-1) == lr.argmax(-1)).sum().item()
    return math.exp(tot / n), kl / n, agree / n


results = []
def run(**cfg):
    CFG.clear(); CFG.update(cfg); STAT["bits"] = 0.0; STAT["weights"] = 0.0
    p, kl, ag = ppl()
    r = dict(cfg, ppl=p, kld=kl, top1=ag, avg_bits=STAT["bits"] / max(STAT["weights"], 1))
    results.append(r); print(json.dumps(r), flush=True)
    json.dump({"model": args.model, "G": G, "results": results}, open(args.out, "w"), indent=1)


os.makedirs(os.path.dirname(args.out), exist_ok=True)
if args.sens_calib:
    eps, full = 0.1, args.nseq
    args.nseq = 2
    sens = {}
    for g in GROUPS:
        CFG.clear(); CFG.update(mode="noise", target=g["tag"], eps=eps)
        _, kl, _ = ppl()
        sens[g["tag"]] = kl / eps ** 2
        print(g["tag"], round(sens[g["tag"]], 4), flush=True)
    json.dump({"model": args.model, "eps": eps, "nseq": 2, "sens": sens}, open(args.sensfile, "w"), indent=1)
    raise SystemExit
run(mode="bf16")
if not args.sensfile:
    for b in (3, 4, 5, 6):
        run(mode=f"rtn{b}")
for ls in args.levelsets.split(","):
    lams = [0.0] if ls in ("6", "4") else [float(v) for v in args.lams.split(",")]
    for lam in lams:
        run(mode="adaptive", levels=[int(c) for c in ls], lam=lam, sensfile=args.sensfile)
