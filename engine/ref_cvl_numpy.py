#!/usr/bin/env python
"""Independent numpy fp32 reference that reads a .cvl file directly (dequantizes
column-major weights) and runs the Qwen3 forward. Used to validate the CUDA
engine kernel/layout independently of quantization loss.

  python ref_cvl_numpy.py --model F.cvl --tokens prompt.bin --out ref.bin --gen 32
"""
import argparse, json, struct
import numpy as np

DT_BF16, DT_Q4G32, DT_Q4G64, DT_Q8, DT_BP6, DT_BP6I, DT_BP6V31 = 0, 1, 2, 3, 4, 5, 6
BP_R = 512

# Exact IEEE-754 fp32 constants from solve_enf6() (shared identically with convert.py & kernels.cu)
_ENF6_C2_U32 = np.array([0xbfbfc49e, 0xbee4c63c, 0x3ee4c63c, 0x3fbfc49e], dtype=np.uint32)
_ENF6_C4_U32 = np.array([
    0xc02b68f2, 0xbffc54c4, 0xbfbec800, 0xbf8fbab4, 0xbf51f4ca, 0xbf0f1337, 0xbea65abe, 0xbdda4a76,
    0x3dda4a76, 0x3ea65abe, 0x3f0f1337, 0x3f51f4ca, 0x3f8fbab4, 0x3fbec800, 0x3ffc54c4, 0x402b68f2,
], dtype=np.uint32)
_ENF6_C6_U32 = np.array([
    0xc0642ff9, 0xc04294bf, 0xc02cf6f4, 0xc01c8f9b, 0xc00f7d88, 0xc0049188, 0xbff5ecf0, 0xbfe4bc73,
    0xbfd4f03e, 0xbfc64d47, 0xbfb8d478, 0xbfac5aa8, 0xbfa079ea, 0xbf95227e, 0xbf8a7fbf, 0xbf807c67,
    0xbf6d8b31, 0xbf5aa3bd, 0xbf48af43, 0xbf379a2c, 0xbf26e562, 0xbf168466, 0xbf06ce04, 0xbeef595a,
    0xbed1870e, 0xbeb41028, 0xbe97693c, 0xbe76ce38, 0xbe3f46f4, 0xbe0806b9, 0xbda2c71a, 0xbcd8d521,
    0x3cd8d521, 0x3da2c71a, 0x3e0806b9, 0x3e3f46f4, 0x3e76ce38, 0x3e97693c, 0x3eb41028, 0x3ed1870e,
    0x3eef595a, 0x3f06ce04, 0x3f168466, 0x3f26e562, 0x3f379a2c, 0x3f48af43, 0x3f5aa3bd, 0x3f6d8b31,
    0x3f807c67, 0x3f8a7fbf, 0x3f95227e, 0x3fa079ea, 0x3fac5aa8, 0x3fb8d478, 0x3fc64d47, 0x3fd4f03e,
    0x3fe4bc73, 0x3ff5ecf0, 0x40049188, 0x400f7d88, 0x401c8f9b, 0x402cf6f4, 0x404294bf, 0x40642ff9,
], dtype=np.uint32)

ENF6_C2 = _ENF6_C2_U32.view(np.float32)
ENF6_C4 = _ENF6_C4_U32.view(np.float32)
ENF6_C6 = _ENF6_C6_U32.view(np.float32)
SYM6_C6 = ((2.0 * np.arange(64, dtype=np.float32) - 63.0) / 63.0).astype(np.float32)
SYM6_C4 = SYM6_C6.reshape(16, 4).mean(-1).astype(np.float32)
SYM6_C2 = SYM6_C6.reshape(4, 16).mean(-1).astype(np.float32)


def fwht_np(x):
    n = x.shape[-1]
    y = x.astype(np.float32, copy=False)
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2)
        h *= 2
    return (y.reshape(x.shape) / np.float32(np.sqrt(n))).astype(np.float32)


def bf16(u):
    return ((u.astype(np.uint32) << 16).view(np.float32))


class CVL:
    def __init__(self, path):
        self.f = open(path, "rb")
        assert self.f.read(4) == b"CVLM"
        jl = struct.unpack("<I", self.f.read(4))[0]
        h = json.loads(self.f.read(jl))
        self.header = h
        self.cfg = h["config"]
        self.t = h["tensors"]

    def dequant(self, name):
        t = self.t[name]
        self.f.seek(t["offset"])
        blob = self.f.read(t["bytes"])
        n_in, n_out = t["n_in"], t["n_out"]
        dt = t["dtype"]
        if t.get("rm"):
            if t["n_out"] == 1:
                return bf16(np.frombuffer(blob, dtype=np.uint16))
            return bf16(np.frombuffer(blob, dtype=np.uint16).reshape(t["n_out"], t["n_in"]).copy())
        G = t["group"]
        codes = np.frombuffer(blob[: t["n_codes"]], dtype=np.uint8)
        sc = np.frombuffer(blob[t["n_codes"]: t["n_codes"] + t["n_scales"]], dtype=np.float16)
        mn = np.frombuffer(blob[t["n_codes"] + t["n_scales"]:], dtype=np.float16)
        if dt == DT_BP6V31:
            chunks = (n_out + BP_R - 1) // BP_R
            ng_c = BP_R // G
            rot = t.get("rot", self.header.get("rot", "none"))
            sb = int(t.get("sb", self.header.get("sb", 0)))
            cb = t.get("cb", self.header.get("cb", "enf6"))
            c_arr = codes.reshape(chunks, n_in, 3, BP_R // 4)
            q = np.zeros((chunks, n_in, BP_R), dtype=np.int32)
            for p in range(3):
                pl = c_arr[:, :, p, :]
                for k in range(4):
                    q[:, :, k::4] |= (((pl >> (2 * k)) & 3).astype(np.int32)) << (4 - 2 * p)
            q = q.transpose(1, 0, 2).reshape(n_in, chunks, ng_c, G)
            sc_blob = blob[t["n_codes"]: t["n_codes"] + t["n_scales"]]
            if sb == 1:
                sub_bytes = chunks * n_in * ng_c
                sup_bytes = chunks * n_in * 2
                sub = (np.frombuffer(sc_blob[:sub_bytes], dtype=np.uint8)
                       .reshape(chunks, n_in, ng_c).transpose(1, 0, 2).astype(np.float32))
                sup = (np.frombuffer(sc_blob[sub_bytes:sub_bytes + sup_bytes], dtype=np.float16)
                       .reshape(chunks, n_in).transpose(1, 0).astype(np.float32))
                scale = sup[:, :, None] * (sub / np.float32(255.0))
            else:
                sc_bytes = chunks * n_in * ng_c * 2
                scale = (np.frombuffer(sc_blob[:sc_bytes], dtype=np.float16)
                         .reshape(chunks, n_in, ng_c).transpose(1, 0, 2).astype(np.float32))
            C6 = ENF6_C6 if cb == "enf6" else SYM6_C6
            Wg_hat = scale[..., None] * C6[q]
            if rot in ("had", "rht"):
                Wg_hat = fwht_np(Wg_hat)
                if rot == "rht":
                    signs = np.asarray(t["rht_signs"], dtype=np.float32)
                    Wg_hat = Wg_hat * signs
            col = Wg_hat.reshape(n_in, chunks * BP_R)[:, :n_out]
            return col.T.copy()
        elif dt == DT_BP6:
            G = t["group"]
            q = np.zeros((n_in, n_out), np.int32)
            for p in range(3):
                pl = codes[p * n_in * (n_out // 4):(p + 1) * n_in * (n_out // 4)]
                pl = pl.reshape(n_in, n_out // 4)
                for k in range(4):
                    q[:, k::4] |= (((pl >> (2 * k)) & 3).astype(np.int32)) << (4 - 2 * p)
            ms = np.frombuffer(blob[t["n_codes"]:t["n_codes"] + t["n_scales"]],
                               dtype=np.float16).reshape(n_in, n_out // G, 2)
            mn = ms[:, :, 0].astype(np.float32).repeat(G, 1)
            sc = ms[:, :, 1].astype(np.float32).repeat(G, 1)
            col = mn + sc * q.astype(np.float32)
        elif dt in (DT_Q4G32, DT_Q4G64):
            c = codes.reshape(n_in, n_out // G, G // 2)
            q = np.empty((n_in, n_out // G, G), dtype=np.float32)
            q[:, :, 0::2] = c & 0xF
            q[:, :, 1::2] = c >> 4
            sc = sc.reshape(n_in, n_out // G).astype(np.float32)
            mn = mn.reshape(n_in, n_out // G).astype(np.float32)
            col = mn[:, :, None] + sc[:, :, None] * q
        elif dt == DT_Q8:
            q = codes.view(np.int8).reshape(n_in, n_out // 32, 32).astype(np.float32)
            sc = sc.reshape(n_in, n_out // 32).astype(np.float32)
            col = sc[:, :, None] * q
        else:
            col = bf16(codes.view(np.uint16)).reshape(n_in, n_out)
        return col.reshape(n_in, n_out).T.copy()  # -> [n_out, n_in]


def rmsnorm(x, w, eps):
    r = 1.0 / np.sqrt((x * x).mean() + eps)
    return x * r * w


def rope(x, pos, half, theta):
    inv = np.exp(-2.0 * np.arange(half) / (2 * half) * np.log(theta))
    a = pos * inv
    c, s = np.cos(a), np.sin(a)
    x1, x2 = x[:half], x[half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=32)
    args = ap.parse_args()

    cv = CVL(args.model)
    c = cv.cfg
    H, L, NH, NKV, HD, F, V = (c["hidden"], c["layers"], c["heads"], c["kv_heads"],
                               c["hd"], c["ffn"], c["vocab"])
    eps, theta = c["eps"], c["theta"]
    ids = np.fromfile(args.tokens, dtype=np.int32)[: args.prompt_len]

    W = {}
    pools = {}
    W["embed"] = cv.dequant("embed")
    W["norm"] = cv.dequant("norm")
    W["lm"] = cv.dequant("lm")
    for l in range(L):
        p = f"l{l}."
        for nm in ("qkv", "o", "gu", "down", "input_ln", "post_ln", "q_norm", "k_norm"):
            W[p + nm] = cv.dequant(p + nm)

    scale = 1.0 / np.sqrt(HD)

    def step(tok, pos, kc, vc):
        x = W["embed"][tok].astype(np.float32).copy()
        for l in range(L):
            p = f"l{l}."
            h = rmsnorm(x, W[p + "input_ln"], eps)
            qkv = W[p + "qkv"] @ h
            q = qkv[: NH * HD].reshape(NH, HD)
            k = qkv[NH * HD: (NH + NKV) * HD].reshape(NKV, HD)
            v = qkv[(NH + NKV) * HD:].reshape(NKV, HD)
            q = np.stack([rmsnorm(q[i], W[p + "q_norm"], eps) for i in range(NH)])
            q = np.stack([rope(q[i], pos, HD // 2, theta) for i in range(NH)])
            k = np.stack([rmsnorm(k[i], W[p + "k_norm"], eps) for i in range(NKV)])
            k = np.stack([rope(k[i], pos, HD // 2, theta) for i in range(NKV)])
            kc[l] = np.concatenate([kc[l], k[None]], 0)
            vc[l] = np.concatenate([vc[l], v[None]], 0)
            grp = NH // NKV
            attn = np.zeros((NH, HD), dtype=np.float32)
            Lc = kc[l].shape[0]
            for qh in range(NH):
                kh = qh // grp
                sc = (kc[l][:Lc, kh] * q[qh]).sum(1) * scale
                sc = sc - sc.max()
                e = np.exp(sc)
                e /= e.sum()
                attn[qh] = (e[:, None] * vc[l][:Lc, kh]).sum(0)
            o = W[p + "o"] @ attn.reshape(-1)
            x = x + o
            h = rmsnorm(x, W[p + "post_ln"], eps)
            gu = W[p + "gu"] @ h
            g, u = gu[:F], gu[F:]
            act = (g / (1 + np.exp(-g))) * u
            x = x + W[p + "down"] @ act
        h = rmsnorm(x, W["norm"], eps)
        return W["lm"] @ h

    kc = [np.zeros((0, NKV, HD), np.float32) for _ in range(L)]
    vc = [np.zeros((0, NKV, HD), np.float32) for _ in range(L)]
    logits = []
    for i, tok in enumerate(ids):
        logits.append(step(int(tok), i, kc, vc))
    logits = np.stack(logits)
    gen = []
    cur = logits[-1].copy()
    for _ in range(args.gen):
        t = int(cur.argmax())
        gen.append(t)
        cur = step(t, len(ids) + len(gen) - 1, kc, vc)

    P, Vv = logits.shape
    with open(args.out, "wb") as f:
        f.write(np.int32(P).tobytes())
        f.write(np.int32(Vv).tobytes())
        f.write(logits.astype(np.float32).tobytes())
        f.write(np.int32(len(gen)).tobytes())
        f.write(np.asarray(gen, dtype=np.int32).tobytes())
    print(f"ref_cvl_numpy: {P}x{Vv} logits + {len(gen)} gen -> {args.out}")
    print("gen:", gen)


if __name__ == "__main__":
    main()
