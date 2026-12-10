"""Ablate embedded bit-plane quantizers on Qwen3-1.7B (and 8B) with exact KLD/PPL/top-1
and HONEST total effective bpw (data bits + metadata bits on active columns).

Tests:
  - bp6g128_rtn     : v2 baseline (G=128 asymmetric min/max RTN, 0.25 bpw meta)
  - sym6_g64_had    : G=64 output-Hadamard + uniform symmetric MSE-scale (0.25 bpw meta)
  - enf6_g64_nohad  : G=64 Nested Gaussian Lloyd-Max (E-NF6), no rotation (0.25 bpw meta)
  - enf6_g128_had   : G=128 output-Hadamard + E-NF6, fp16 scale (0.125 bpw meta)
  - enf6_g64_had    : G=64 output-Hadamard + E-NF6, fp16 scale (0.25 bpw meta)
  - enf6_g64_rht    : G=64 output-RHT (sign+Hadamard) + E-NF6, fp16 scale (0.25 bpw meta)
  - enf6_g32_had_sb : G=32 output-Hadamard + E-NF6, super-block fp16/512 + uint8 (0.281 bpw meta)
  - enf6_g32_had    : G=32 output-Hadamard + E-NF6, fp16 scale (0.50 bpw meta)
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def solve_enf6():
    """Solve for optimal symmetric nested 2/4/6-bit Gaussian Lloyd-Max codebook."""
    x = np.linspace(-6.0, 6.0, 200001, dtype=np.float64)
    dx = x[1] - x[0]
    w = np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) * dx
    w /= w.sum()
    cdf = np.cumsum(w)

    # Start from 64 Gaussian quantiles
    qs = (np.arange(64) + 0.5) / 64.0
    c = np.interp(qs, cdf, x)
    t = 0.5 * (c[:-1] + c[1:])

    def eval_t(tb):
        i6 = np.searchsorted(tb, x)
        i4 = i6 >> 2
        i2 = i6 >> 4
        def cent(idx, n):
            return np.bincount(idx, weights=w * x, minlength=n) / np.maximum(
                np.bincount(idx, weights=w, minlength=n), 1e-30)
        C6, C4, C2 = cent(i6, 64), cent(i4, 16), cent(i2, 4)
        return C2, C4, C6

    # Relative MSE weights (approx inverse unconstrained MSEs: 0.1175, 0.0095, 0.00066)
    w2_wt, w4_wt, w6_wt = 1.0 / 0.1175, 2.0 / 0.0095, 3.0 / 0.00066
    for _ in range(300):
        C2, C4, C6 = eval_t(t)
        tnew = np.empty_like(t)
        for k in range(63):
            num = w6_wt * 0.5 * (C6[k + 1] ** 2 - C6[k] ** 2)
            den = w6_wt * (C6[k + 1] - C6[k])
            if (k + 1) % 4 == 0:
                j = (k + 1) // 4 - 1
                num += w4_wt * 0.5 * (C4[j + 1] ** 2 - C4[j] ** 2)
                den += w4_wt * (C4[j + 1] - C4[j])
            if (k + 1) % 16 == 0:
                j = (k + 1) // 16 - 1
                num += w2_wt * 0.5 * (C2[j + 1] ** 2 - C2[j] ** 2)
                den += w2_wt * (C2[j + 1] - C2[j])
            tnew[k] = num / den
        t = 0.5 * (tnew - tnew[::-1])
        t[31] = 0.0
    C2, C4, C6 = eval_t(t)
    # enforce exact symmetry
    C2 = 0.5 * (C2 - C2[::-1])
    C4 = 0.5 * (C4 - C4[::-1])
    C6 = 0.5 * (C6 - C6[::-1])
    return (torch.tensor(C2, dtype=torch.float32),
            torch.tensor(C4, dtype=torch.float32),
            torch.tensor(C6, dtype=torch.float32),
            torch.tensor(t, dtype=torch.float32))


def fwht(x):
    """Orthonormal Walsh-Hadamard transform along last dim (power of 2)."""
    n = x.shape[-1]
    y, h = x, 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def rht_signs(G, device):
    rng = np.random.RandomState(42 + G)
    s = rng.choice([-1.0, 1.0], size=G).astype(np.float32)
    return torch.tensor(s, device=device)


def quantize_weight(W, scheme, enf_tables):
    """Quantize W [out, in] into embedded levels L=1,2,3 (2,4,6 bits).
    Returns: (W_levels dict {2,4,6} in bf16 [out,in], cn2 [in], err2 dict {0,2,4,6} [in], meta_bpw).
    """
    out, inn = W.shape
    Wf = W.float()
    dev = W.device
    cn2 = (Wf * Wf).sum(0)

    if scheme == "bp6g128_rtn":
        G = 128
        Wg = Wf.t().reshape(inn, out // G, G)
        mn = Wg.amin(-1, keepdim=True)
        mx = Wg.amax(-1, keepdim=True)
        sc = ((mx - mn) / 63.0).clamp_min(1e-6)
        mn = mn.half().float()
        sc = sc.half().float().clamp_min(1e-6)
        q = ((Wg - mn) / sc).round().clamp(0, 63).to(torch.uint8)
        Ws, err2 = {}, {0: cn2}
        for p in (2, 4, 6):
            s = 6 - p
            v = q.float() if s == 0 else ((q >> s) << s).float() + (2 ** s - 1) / 2.0
            rec = (mn + sc * v).reshape(inn, out).t()
            err2[p] = ((Wf - rec) ** 2).sum(0)
            Ws[p] = rec.to(torch.bfloat16)
        return Ws, cn2, err2, 32.0 / G  # 2x fp16 = 32 bits / 128 = 0.25 bpw

    # Parse scheme
    use_had = ("_had" in scheme) or ("_rht" in scheme)
    use_rht = "_rht" in scheme
    use_sb = "_sb" in scheme
    use_sym = scheme.startswith("sym6")
    if "g128" in scheme:
        G = 128
    elif "g64" in scheme:
        G = 64
    elif "g32" in scheme:
        G = 32
    else:
        raise ValueError(scheme)

    Wg = Wf.t().reshape(inn, out // G, G)  # [in, ng, G]
    signs = rht_signs(G, dev) if use_rht else None
    if use_had:
        if use_rht:
            Wg = fwht(Wg * signs)
        else:
            Wg = fwht(Wg)

    if use_sym:
        # Uniform symmetric mid-riser 6-bit: levels (2*q - 63)/63 in [-1, 1]
        C6 = (2.0 * torch.arange(64, device=dev, dtype=torch.float32) - 63.0) / 63.0
        C4 = C6.reshape(16, 4).mean(-1)
        C2 = C6.reshape(4, 16).mean(-1)
        # MSE-optimal scale search
        amax = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best_err = torch.full_like(amax, float("inf"))
        best_sc = amax.clone()
        best_q = torch.zeros_like(Wg, dtype=torch.uint8)
        for shrink in (1.0, 0.94, 0.88, 0.82, 0.76):
            sc = (amax * shrink).clamp_min(1e-6)
            for _ in range(3):
                q = ((Wg / sc * 63.0 + 63.0) * 0.5).round().clamp(0, 63)
                c = (2.0 * q - 63.0) / 63.0
                denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                sc = ((Wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)
            sc_h = sc.half().float().clamp_min(1e-6)
            q = ((Wg / sc_h * 63.0 + 63.0) * 0.5).round().clamp(0, 63).to(torch.uint8)
            rec = sc_h * C6[q.long()]
            err = ((Wg - rec) ** 2).sum(-1, keepdim=True)
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_sc = torch.where(upd, sc_h, best_sc)
            best_q = torch.where(upd, q, best_q)
        sc_final, q_final = best_sc, best_q
        meta_bpw = 16.0 / G
    else:
        # Nested Gaussian Lloyd-Max E-NF6
        C2, C4, C6, tb = [t.to(dev) for t in enf_tables]
        # Scale = group std, refined via LSQ on 6-bit (or joint 4+6-bit!)
        std = Wg.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        # Try 3 initial scale multipliers around std and refine via 3 LSQ steps
        best_err = torch.full_like(std, float("inf"))
        best_sc = std.clone()
        best_q = torch.zeros_like(Wg, dtype=torch.uint8)
        for mult in (0.90, 1.00, 1.12):
            sc = (std * mult).clamp_min(1e-6)
            for _ in range(3):
                # quantize to nearest C6 via searchsorted on boundaries tb
                q = torch.bucketize(Wg / sc, tb)
                c = C6[q]
                denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                sc = ((Wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)
            if use_sb:
                # super-block of 512 rows (= 512/G groups): 1 fp16 super-scale + uint8 sub-scales (1..255)
                ng_sb = 512 // G
                ng_tot = out // G
                pad = (ng_sb - ng_tot % ng_sb) % ng_sb
                sc_flat = sc.squeeze(-1)  # [in, ng_tot]
                if pad:
                    sc_pad = F.pad(sc_flat, (0, pad))
                else:
                    sc_pad = sc_flat
                sc_sb = sc_pad.reshape(inn, -1, ng_sb)
                smax = sc_sb.amax(-1, keepdim=True).clamp_min(1e-6).half().float().clamp_min(1e-6)
                u8 = (sc_sb / smax * 255.0).round().clamp(1, 255)
                sc_q = (smax * (u8 / 255.0)).reshape(inn, -1)[:, :ng_tot].unsqueeze(-1)
                meta_bpw = (16.0 + 8.0 * ng_sb) / 512.0  # 0.28125 bpw for G=32
            else:
                sc_q = sc.half().float().clamp_min(1e-6)
                meta_bpw = 16.0 / G
            q = torch.bucketize(Wg / sc_q, tb).to(torch.uint8)
            rec = sc_q * C6[q.long()]
            err = ((Wg - rec) ** 2).sum(-1, keepdim=True)
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_sc = torch.where(upd, sc_q, best_sc)
            best_q = torch.where(upd, q, best_q)
        sc_final, q_final = best_sc, best_q

    # Reconstruct W for L = 1 (2b), 2 (4b), 3 (6b)
    Ws, err2 = {}, {0: cn2}
    for p, C, sh in ((2, C2, 4), (4, C4, 2), (6, C6, 0)):
        idx = (q_final >> sh).long()
        rec_g = sc_final * C[idx]
        # Note: orthonormal H preserves L2 error! Compute error in rotated space (exact!)
        err2[p] = ((Wg - rec_g) ** 2).sum(dim=(1, 2))
        if use_had:
            rec_g = fwht(rec_g)
            if use_rht:
                rec_g = rec_g * signs
        rec = rec_g.reshape(inn, out).t()
        Ws[p] = rec.to(torch.bfloat16)
    return Ws, cn2, err2, meta_bpw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3-1.7B"))
    ap.add_argument("--schemes", default="bp6g128_rtn,sym6_g64_had,enf6_g64_nohad,enf6_g128_had,enf6_g64_had,enf6_g64_rht,enf6_g32_had_sb,enf6_g32_had")
    ap.add_argument("--lams", default="0,0.002,0.005,0.01,0.02")
    ap.add_argument("--nseq", type=int, default=4)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ablate_quant_1p7b.json"))
    args = ap.parse_args()

    dev = "cuda"
    enf_tables = solve_enf6()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=dev, use_kernels=False).eval()
    ids = tok(open(os.path.join(ROOT, "data", "wiki.test.raw"), encoding="utf-8").read(),
              add_special_tokens=False, return_tensors="pt").input_ids[0]
    ids = ids[: args.seqlen * args.nseq].view(args.nseq, args.seqlen).to(dev)

    # Precompute exact bf16 reference logprobs once!
    t0 = time.time()
    ref_lps = []
    with torch.no_grad():
        for b in range(args.nseq):
            h = model.model(input_ids=ids[b : b + 1]).last_hidden_state[0]
            lps = []
            for s in range(0, args.seqlen - 1, 256):
                e = min(s + 256, args.seqlen - 1)
                lps.append(F.log_softmax(model.lm_head(h[s:e]).float(), -1).cpu())
            ref_lps.append(torch.cat(lps, 0))
    print(f"Precomputed bf16 ref ({args.nseq}x{args.seqlen}) in {time.time()-t0:.1f}s", flush=True)

    # Save original bf16 weights on CPU to swap schemes cleanly
    orig_w = {}
    for i, L in enumerate(model.model.layers):
        for name, mod in [
            ("q", L.self_attn.q_proj), ("k", L.self_attn.k_proj), ("v", L.self_attn.v_proj),
            ("o", L.self_attn.o_proj), ("g", L.mlp.gate_proj), ("u", L.mlp.up_proj),
            ("d", L.mlp.down_proj),
        ]:
            orig_w[(i, name)] = mod.weight.data.clone()

    CFG = {"lam": 0.0}
    STAT = {"data_bits": 0.0, "meta_bits": 0.0, "weights": 0.0}

    class ALin(torch.nn.Module):
        def __init__(self, W_orig, grp):
            super().__init__()
            self.out, self.inn = W_orig.shape
            self.grp = grp
            self.Ws = None
            self.meta_bpw = 0.0

        def set_quant(self, Ws, cn2, err2, meta_bpw):
            self.Ws = Ws
            self.meta_bpw = meta_bpw
            self.grp["members"].append((cn2, err2))

        def forward(self, x):
            lam = CFG["lam"]
            g = self.grp
            key = (CFG["step"], id(x), lam)
            if g.get("key") != key:
                if lam == 0.0:
                    g["choice"] = torch.full(x.shape, 3, device=x.device, dtype=torch.int64)
                else:
                    xf = x.float()
                    cn2 = sum(m[0] for m in g["members"])
                    tot = (xf * xf * cn2).sum(-1, keepdim=True) + 1e-12
                    x2t = (xf * xf) / tot
                    rate = lam / x.shape[-1]
                    costs = [
                        x2t * cn2,
                        x2t * sum(m[1][2] for m in g["members"]) + rate * 2.0,
                        x2t * sum(m[1][4] for m in g["members"]) + rate * 4.0,
                        x2t * sum(m[1][6] for m in g["members"]) + rate * 6.0,
                    ]
                    g["choice"] = torch.stack(costs, -1).argmin(-1)
                g["key"] = key
            ch = g["choice"]
            y = None
            ntok = x.shape[:-1].numel()
            active = 0
            for lv, p in ((1, 2), (2, 4), (3, 6)):
                m = (ch == lv)
                n = m.sum().item()
                if n == 0:
                    continue
                active += n
                STAT["data_bits"] += p * self.out * n
                yp = F.linear(x * m.to(x.dtype), self.Ws[p])
                y = yp if y is None else y + yp
            STAT["meta_bits"] += self.meta_bpw * self.out * active
            STAT["weights"] += self.out * self.inn * ntok
            return y if y is not None else torch.zeros(*x.shape[:-1], self.out, device=x.device, dtype=x.dtype)

    GROUPS = []
    MODS = {}
    for i, L in enumerate(model.model.layers):
        gq, go, gg, gd = ({"members": [], "tag": f"{i}.{n}"} for n in ("qkv", "o", "gu", "down"))
        GROUPS += [gq, go, gg, gd]
        a, m = L.self_attn, L.mlp
        a.q_proj = ALin(orig_w[(i, "q")], gq); MODS[(i, "q")] = a.q_proj
        a.k_proj = ALin(orig_w[(i, "k")], gq); MODS[(i, "k")] = a.k_proj
        a.v_proj = ALin(orig_w[(i, "v")], gq); MODS[(i, "v")] = a.v_proj
        a.o_proj = ALin(orig_w[(i, "o")], go); MODS[(i, "o")] = a.o_proj
        m.gate_proj = ALin(orig_w[(i, "g")], gg); MODS[(i, "g")] = m.gate_proj
        m.up_proj = ALin(orig_w[(i, "u")], gg); MODS[(i, "u")] = m.up_proj
        m.down_proj = ALin(orig_w[(i, "d")], gd); MODS[(i, "d")] = m.down_proj

    all_results = []
    lams = [float(v) for v in args.lams.split(",")]
    for scheme in args.schemes.split(","):
        ts = time.time()
        for g in GROUPS:
            g["members"].clear()
            g.pop("key", None)
        for key, mod in MODS.items():
            Ws, cn2, err2, mb = quantize_weight(orig_w[key], scheme, enf_tables)
            mod.set_quant(Ws, cn2, err2, mb)
        q_sec = time.time() - ts
        print(f"\n=== SCHEME: {scheme} (quantized in {q_sec:.1f}s) ===", flush=True)
        for lam in lams:
            CFG["lam"] = lam
            STAT["data_bits"] = STAT["meta_bits"] = STAT["weights"] = 0.0
            nll_all = nll_half = kld_all = kld_half = 0.0
            n_all = n_half = t1_all = t1_half = 0
            half_start = args.seqlen // 2 - 1
            with torch.no_grad():
                for b in range(args.nseq):
                    CFG["step"] = CFG.get("step", 0) + 1
                    x = ids[b : b + 1]
                    h = model.model(input_ids=x).last_hidden_state[0]
                    lr_full = ref_lps[b]
                    for s in range(0, args.seqlen - 1, 256):
                        e = min(s + 256, args.seqlen - 1)
                        lp = F.log_softmax(model.lm_head(h[s:e]).float(), -1)
                        lr = lr_full[s:e].to(dev)
                        tgt = x[0, s + 1 : e + 1]
                        nll_v = F.nll_loss(lp, tgt, reduction="none")
                        kl_v = (lr.exp() * (lr - lp)).sum(-1)
                        ag_v = (lp.argmax(-1) == lr.argmax(-1)).float()
                        nll_all += nll_v.sum().item(); kld_all += kl_v.sum().item()
                        t1_all += ag_v.sum().item(); n_all += (e - s)
                        pos = torch.arange(s, e, device=dev)
                        hm = pos >= half_start
                        if hm.any():
                            nll_half += nll_v[hm].sum().item(); kld_half += kl_v[hm].sum().item()
                            t1_half += ag_v[hm].sum().item(); n_half += int(hm.sum().item())
            db = STAT["data_bits"] / STAT["weights"]
            mb = STAT["meta_bits"] / STAT["weights"]
            rec = {
                "scheme": scheme, "lam": lam,
                "data_bpw": round(db, 4), "meta_bpw": round(mb, 4), "total_bpw": round(db + mb, 4),
                "kld_all": round(kld_all / n_all, 5), "kld_half": round(kld_half / n_half, 5),
                "ppl_all": round(math.exp(nll_all / n_all), 3), "ppl_half": round(math.exp(nll_half / n_half), 3),
                "top1_half": round(t1_half / n_half, 4),
            }
            all_results.append(rec)
            print(f"  lam={lam:<6} data={rec['data_bpw']:.3f} + meta={rec['meta_bpw']:.3f} = {rec['total_bpw']:.3f} bpw | "
                  f"KLD(half)={rec['kld_half']:.5f} (all {rec['kld_all']:.5f}) | "
                  f"PPL(half)={rec['ppl_half']:.3f} | top1={100*rec['top1_half']:.2f}%", flush=True)
        # free GPU tensors before next scheme
        for mod in MODS.values():
            mod.Ws = None
        torch.cuda.empty_cache()
        json.dump(all_results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
