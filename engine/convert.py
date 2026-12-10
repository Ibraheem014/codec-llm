#!/usr/bin/env python
"""HF safetensors dir -> <name>.cvl single binary (header JSON + aligned blobs).

Weight formats (column-major, input-channel-major), see README.md:
  bf16    : plain bf16, column i contiguous.  element (o,i) at (i*n_out+o)*2
  q4gG    : per group of G consecutive output rows / column: fp16 scale, fp16 min,
            G 4-bit codes (low nibble = even row) stored contiguously per column;
            scales/mins in separate [n_in][n_out/G] fp16 arrays.
  q8      : per-group-32 symmetric int8, fp16 scale.
  bp6g128 / bp6g64 / bp6g128i: v2/v3 bit-plane formats
  enf6_g32_had_sb (etc.): v3.1 E-NF6 bit-plane format (DT_BP6V31 = 6)
Fused tensors: qkv = concat(Wq,Wk,Wv) along outputs; gu = concat(Wg,Wu).
Embedding table stored bf16 row-major. Norms bf16 row-major.

Usage:
  convert.py --model DIR --out FILE --fmt enf6_g32_had_sb|q4g32|q4g64|q8|bf16 --lm-fmt q8|enf6_g32_had_sb|bf16
"""
import argparse, json, math, os, struct, sys
import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256

DT_BF16, DT_Q4G32, DT_Q4G64, DT_Q8, DT_BP6, DT_BP6I, DT_BP6V31 = 0, 1, 2, 3, 4, 5, 6
DT_NAMES = {DT_BF16: "bf16", DT_Q4G32: "q4g32", DT_Q4G64: "q4g64", DT_Q8: "q8",
            DT_BP6: "bp6", DT_BP6I: "bp6i", DT_BP6V31: "bp6v31"}

V31_SCHEMES = {
    "enf6_g32_had_sb": {"group": 32,  "rot": "had",  "sb": 1, "cb": "enf6"},
    "enf6_g32_had":    {"group": 32,  "rot": "had",  "sb": 0, "cb": "enf6"},
    "enf6_g64_had":    {"group": 64,  "rot": "had",  "sb": 0, "cb": "enf6"},
    "enf6_g64_rht":    {"group": 64,  "rot": "rht",  "sb": 0, "cb": "enf6"},
    "enf6_g64_nohad":  {"group": 64,  "rot": "none", "sb": 0, "cb": "enf6"},
    "enf6_g128_had":   {"group": 128, "rot": "had",  "sb": 0, "cb": "enf6"},
    "sym6_g64_had":    {"group": 64,  "rot": "had",  "sb": 0, "cb": "sym6"},
}

# Exact IEEE-754 fp32 constants from solve_enf6()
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
_ENF6_TB_U32 = np.array([
    0xc05358e7, 0xc037bbd0, 0xc024b8b5, 0xc015d00b, 0xc009fc79, 0xbfff70e3, 0xbfed3d23, 0xbfdcdb1f,
    0xbfcd8731, 0xbfbf794d, 0xbfb28080, 0xbfa675c5, 0xbf9ab897, 0xbf8fbc03, 0xbf856a74, 0xbf775f0f,
    0xbf63f220, 0xbf51862a, 0xbf40034f, 0xbf2f5220, 0xbf1e9770, 0xbf0e8db1, 0xbefe45a4, 0xbee08a05,
    0xbec2a453, 0xbea59b4b, 0xbe894ab2, 0xbe5b240f, 0xbe237f8b, 0xbdd93b23, 0xbd58cd38, 0x00000000,
    0x3d58cd38, 0x3dd93b23, 0x3e237f8b, 0x3e5b240f, 0x3e894ab2, 0x3ea59b4b, 0x3ec2a453, 0x3ee08a05,
    0x3efe45a4, 0x3f0e8db1, 0x3f1e9770, 0x3f2f5220, 0x3f40034f, 0x3f51862a, 0x3f63f220, 0x3f775f0f,
    0x3f856a74, 0x3f8fbc03, 0x3f9ab897, 0x3fa675c5, 0x3fb28080, 0x3fbf794d, 0x3fcd8731, 0x3fdcdb1f,
    0x3fed3d23, 0x3fff70e3, 0x4009fc79, 0x4015d00b, 0x4024b8b5, 0x4037bbd0, 0x405358e7,
], dtype=np.uint32)

ENF6_C2 = _ENF6_C2_U32.view(np.float32)
ENF6_C4 = _ENF6_C4_U32.view(np.float32)
ENF6_C6 = _ENF6_C6_U32.view(np.float32)
ENF6_TB = _ENF6_TB_U32.view(np.float32)


def fmt_dtype(name):
    if name in V31_SCHEMES:
        return DT_BP6V31
    return {"bf16": DT_BF16, "q4g32": DT_Q4G32, "q4g64": DT_Q4G64, "q8": DT_Q8,
            "bp6g128": DT_BP6, "bp6g64": DT_BP6, "bp6g128i": DT_BP6I}[name]


def fmt_group(name):
    if name in V31_SCHEMES:
        return V31_SCHEMES[name]["group"]
    return {DT_BF16: 0, DT_Q4G32: 32, DT_Q4G64: 64, DT_Q8: 32, DT_BP6: 128,
            DT_BP6I: 128}[fmt_dtype(name)]


# ---------------------------------------------------------------- quantization
def _lsq_refine(M, lo, sc, G, iters=5):
    """Iteratively refine (lo, sc) with least-squares given fixed integer codes."""
    n = float(G)
    for _ in range(iters):
        t = (M - lo[:, None]) / sc[:, None]
        q = np.clip(np.rint(t), 0.0, 15.0)
        sq = q.sum(1)
        sqq = (q * q).sum(1)
        sw = M.sum(1)
        swq = (M * q).sum(1)
        det = n * sqq - sq * sq
        sc_new = np.where(det > 1e-6, (n * swq - sq * sw) / (det + 1e-12), sc)
        lo_new = (sw - sc_new * sq) / n
        sc = np.maximum(sc_new, 1e-12)
        lo = lo_new
    t = (M - lo[:, None]) / sc[:, None]
    q = np.clip(np.rint(t), 0.0, 15.0)
    return lo, sc, q


def quant_q4_groups(M):
    """M: [N, G] fp32 -> (lo[N] f32, scale[N] f32, codes[N,G] uint8)."""
    G = M.shape[1]
    vmin = M.min(1).astype(np.float32)
    vmax = M.max(1).astype(np.float32)
    rng = np.maximum(vmax - vmin, 1e-12)
    best_err = np.full(M.shape[0], np.inf, np.float32)
    best_lo = np.zeros(M.shape[0], np.float32)
    best_sc = np.zeros(M.shape[0], np.float32)
    best_q = np.zeros(M.shape, np.uint8)
    for shrink in np.linspace(0.0, 0.45, 5):
        lo = (vmin + shrink * rng).astype(np.float32)
        hi = (vmax - shrink * rng).astype(np.float32)
        sc = np.maximum((hi - lo) / 15.0, 1e-12).astype(np.float32)
        lo, sc, q = _lsq_refine(M, lo, sc, G, iters=3)
        err = ((M - (lo[:, None] + sc[:, None] * q)) ** 2).sum(1)
        upd = err < best_err
        best_err = np.where(upd, err, best_err)
        best_lo = np.where(upd, lo, best_lo)
        best_sc = np.where(upd, sc, best_sc)
        best_q[upd] = q[upd].astype(np.uint8)
    return best_lo, best_sc, best_q


def quant_q8_groups(M):
    """symmetric int8, group 32. M: [N,32] -> (scale[N] f32, codes[N,32] int8)."""
    amax = np.abs(M).max(1)
    sc = np.maximum(amax / 127.0, 1e-12).astype(np.float32)
    for _ in range(3):
        q = np.clip(np.rint(M / sc[:, None]), -128.0, 127.0)
        denom = (q * q).sum(1)
        sc_new = np.where(denom > 1e-6, (M * q).sum(1) / (denom + 1e-12), sc)
        sc = np.maximum(sc_new, 1e-12).astype(np.float32)
    q = np.clip(np.rint(M / sc[:, None]), -128.0, 127.0)
    return sc, q.astype(np.int8)


def quantize_bp6(W, G, budget=32 << 20):
    """6-bit RTN codes -> 3 bit-planes + half2 (mn,scale) + RD tables.

    W: [n_out, n_in] fp32. Column-major groups: [n_in, n_out//G, G].
    Plane p (p=0..2) holds code bits (5-2p, 4-2p), 4 outputs per byte
    (low bits = lower output index). Returns (planes, mns, rd).
    Processed in column chunks to bound memory."""
    out, inn = W.shape
    if out % G or G % 4 or out % 4:
        raise ValueError(f"bp6 needs n_out divisible by max(G,4), got n_out={out} G={G}")
    Wt = W.T.astype(np.float32)  # [inn, out]
    nc = max(1, budget // max(1, out * 4))
    planes = [bytearray() for _ in range(3)]
    mns = bytearray()
    rd = [bytearray() for _ in range(4)]
    for c0 in range(0, inn, nc):
        c1 = min(c0 + nc, inn)
        Wc = Wt[c0:c1]
        nci = c1 - c0
        Wg = Wc.reshape(nci, out // G, G)
        mn = Wg.min(-1)
        mx = Wg.max(-1)
        scale = np.maximum((mx - mn) / 63.0, 1e-6).astype(np.float32)
        # kernel reads fp16 (mn, scale): make codes and RD tables consistent with that
        mn = mn.astype(np.float16).astype(np.float32)
        scale = np.maximum(scale.astype(np.float16).astype(np.float32), 1e-6)
        q = np.clip(np.rint((Wg - mn[..., None]) / scale[..., None]), 0, 63)
        q = q.astype(np.uint8).reshape(nci, out)
        for p in range(3):
            f = (q >> (4 - 2 * p)) & 3
            f = f.reshape(nci, -1, 4)
            planes[p] += (f[:, :, 0] | (f[:, :, 1] << 2) | (f[:, :, 2] << 4) |
                          (f[:, :, 3] << 6)).astype(np.uint8).tobytes()
        mns += np.stack([mn, scale], -1).astype(np.float16).tobytes()
        rd[0] += (Wc * Wc).sum(1).astype(np.float32).tobytes()
        for li, L in enumerate((1, 2, 3), start=1):
            s = 6 - 2 * L
            c = ((q >> s) << s).astype(np.float32)
            off = float((2 ** s - 1) / 2.0)
            rec = (mn[..., None] +
                   scale[..., None] * (c.reshape(nci, out // G, G) + off)).reshape(nci, out)
            rd[li] += ((Wc - rec) ** 2).sum(1).astype(np.float32).tobytes()
    return {"dtype": DT_BP6, "group": G, "codes": b"".join(planes),
            "scales": bytes(mns), "mins": b"".join(rd)}


# ---- v3: plane-interleaved layout -------------------------------------------
BP_R = 512   # output rows per interleaved chunk


def quantize_bp6i(W, G=128):
    """6-bit RTN, plane-interleaved per (column, chunk of BP_R rows):
    [meta: 4 x half2 (mn,scale)][plane0: R/4 B][plane1: R/4 B][plane2: R/4 B].
    RD tables are stored [n_in][4] f32 (cn2, err2_L1..L3)."""
    out, inn = W.shape
    if G != 128 or out % G:
        raise ValueError(f"bp6g128i needs G=128 and n_out % 128, got {G}/{out}")
    chunks = (out + BP_R - 1) // BP_R
    padded = chunks * BP_R
    Wg = W.T.reshape(inn, out // G, G).astype(np.float32)
    mn = Wg.min(-1)
    mx = Wg.max(-1)
    sc = np.maximum((mx - mn) / 63.0, 1e-6).astype(np.float32)
    mn = mn.astype(np.float16).astype(np.float32)
    sc = np.maximum(sc.astype(np.float16).astype(np.float32), 1e-6)
    q = np.clip(np.rint((Wg - mn[..., None]) / sc[..., None]), 0, 63).astype(np.uint8)
    q = q.reshape(inn, out)
    qp = np.zeros((inn, padded), np.uint8)
    qp[:, :out] = q
    mnp = np.zeros((inn, chunks * 4), np.float32)
    scp = np.zeros((inn, chunks * 4), np.float32)
    ng = out // G
    mnp[:, :ng] = mn
    scp[:, :ng] = sc
    meta = np.stack([mnp.reshape(inn, chunks, 4), scp.reshape(inn, chunks, 4)], -1)
    meta_u8 = meta.astype(np.float16).view(np.uint8).reshape(inn, chunks, 16)
    planes = []
    for pl in range(3):
        f = (qp >> (4 - 2 * pl)) & 3
        f = f.reshape(inn, chunks, BP_R // 4, 4)
        planes.append((f[:, :, :, 0] | (f[:, :, :, 1] << 2) | (f[:, :, :, 2] << 4) |
                       (f[:, :, :, 3] << 6)).astype(np.uint8))
    blob = np.concatenate([meta_u8] + planes, axis=2)  # [inn, chunks, 16+3*128]
    assert blob.shape[2] == 16 + 3 * (BP_R // 4)
    Wt = W.T.astype(np.float32)
    rd = [(Wt * Wt).sum(1)]
    for L in (1, 2, 3):
        sh = 6 - 2 * L
        c = ((q >> sh) << sh).astype(np.float32)
        off = float((2 ** sh - 1) / 2.0)
        rec = (mn[..., None] + sc[..., None] * (c.reshape(inn, ng, G) + off)).reshape(inn, out)
        rd.append(((Wt - rec) ** 2).sum(1))
    rd4 = np.stack(rd, axis=1).astype(np.float32)  # [n_in][4]
    return {"dtype": DT_BP6I, "group": G, "codes": blob.tobytes(), "scales": b"",
            "mins": rd4.tobytes()}


# ---- v3.1: [chunks][n_in] aligned planes + sequential scales + SOA RD ----
def _fwht_torch(x):
    n = x.shape[-1]
    y = x
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def quantize_bp6v31(W, G=32, rot="had", sb=1, cb="enf6", budget=32 << 20):
    """v3.1 6-bit embedded quantizer & packer (DT_BP6V31 = 6).

    Layout:
      codes : [chunks][n_in][3][128 B] (BP_R = 512 rows/chunk, padded tail rows zeroed)
      scales: sequential metadata in [chunks][n_in] order, padded to 16 B:
              sb==0 -> [chunks][n_in][ng_c] fp16
              sb==1 -> [chunks][n_in][16] uint8 (1..255) || [chunks][n_in] fp16
      mins  : SOA [4][n_in] fp32 RD tables (cn2, err2_1, err2_2, err2_3) over valid rows 0..n_out-1.
    """
    out, inn = W.shape
    if G not in (32, 64, 128) or BP_R % G != 0:
        raise ValueError(f"bp6v31 unsupported group {G}")
    if sb == 1 and G != 32:
        raise ValueError(f"bp6v31 sb=1 requires G=32, got G={G}")
    if out % G != 0:
        raise ValueError(f"bp6v31 requires n_out ({out}) divisible by G ({G})")
    chunks = (out + BP_R - 1) // BP_R
    padded = chunks * BP_R
    ng_c = BP_R // G
    ng_valid = out // G

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    signs_np = None
    if rot == "rht":
        rng = np.random.RandomState(42 + G)
        signs_np = rng.choice([-1, 1], size=G).astype(np.int32)
        signs_t = torch.tensor(signs_np, device=dev, dtype=torch.float32)
    else:
        signs_t = None

    if cb == "enf6":
        C2_t = torch.from_numpy(ENF6_C2.copy()).to(dev)
        C4_t = torch.from_numpy(ENF6_C4.copy()).to(dev)
        C6_t = torch.from_numpy(ENF6_C6.copy()).to(dev)
        TB_t = torch.from_numpy(ENF6_TB.copy()).to(dev)
    elif cb == "sym6":
        C6_t = (2.0 * torch.arange(64, device=dev, dtype=torch.float32) - 63.0) / 63.0
        C4_t = C6_t.reshape(16, 4).mean(-1)
        C2_t = C6_t.reshape(4, 16).mean(-1)
        TB_t = None
    else:
        raise ValueError(f"unknown cb: {cb}")

    codes_out = np.empty((chunks, inn, 3, BP_R // 4), dtype=np.uint8)
    if sb == 1:
        sub_out = np.empty((chunks, inn, ng_c), dtype=np.uint8)
        sup_out = np.empty((chunks, inn), dtype=np.float16)
    else:
        sc_out = np.empty((chunks, inn, ng_c), dtype=np.float16)
    rd_out = np.empty((4, inn), dtype=np.float32)

    Wt = W.T  # [inn, out]
    nc = max(1, budget // max(1, padded * 4))
    for c0 in range(0, inn, nc):
        c1 = min(c0 + nc, inn)
        nci = c1 - c0
        Wc = torch.from_numpy(np.ascontiguousarray(Wt[c0:c1], dtype=np.float32)).to(dev)  # [nci, out]
        Wg = Wc.reshape(nci, ng_valid, G)
        if rot == "rht":
            Wg = _fwht_torch(Wg * signs_t)
        elif rot == "had":
            Wg = _fwht_torch(Wg)

        cn2 = (Wg * Wg).sum(dim=(1, 2))
        rd_out[0, c0:c1] = cn2.cpu().numpy()

        if cb == "sym6":
            amax = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-6)
            best_err = torch.full((nci, ng_valid, 1), float("inf"), device=dev, dtype=torch.float32)
            best_sc_f16 = torch.empty((nci, ng_valid), device=dev, dtype=torch.float16)
            best_q = torch.empty_like(Wg, dtype=torch.uint8)
            for shrink in (1.0, 0.94, 0.88, 0.82, 0.76):
                sc = (amax * shrink).clamp_min(1e-6)
                for _ in range(3):
                    q = ((Wg / sc * 63.0 + 63.0) * 0.5).round().clamp(0, 63)
                    c = (2.0 * q - 63.0) / 63.0
                    denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                    sc = ((Wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)
                sc_h16 = sc.clamp_min(1e-6).half()
                sc_h = sc_h16.float().clamp_min(1e-6)
                q = ((Wg / sc_h * 63.0 + 63.0) * 0.5).round().clamp(0, 63).to(torch.uint8)
                rec = sc_h * C6_t[q.long()]
                err = ((Wg - rec) ** 2).sum(-1, keepdim=True)
                upd = err < best_err
                best_err = torch.where(upd, err, best_err)
                best_sc_f16 = torch.where(upd.squeeze(-1), sc_h16.squeeze(-1), best_sc_f16)
                best_q = torch.where(upd, q, best_q)
            sc_final_valid = best_sc_f16.float().clamp_min(1e-6).unsqueeze(-1)
            q_valid = best_q
            if sb == 0:
                sc_pad = torch.zeros((nci, chunks * ng_c), device=dev, dtype=torch.float16)
                sc_pad[:, :ng_valid] = best_sc_f16
                sc_out[:, c0:c1, :] = sc_pad.reshape(nci, chunks, ng_c).permute(1, 0, 2).cpu().numpy()
        else:
            std = Wg.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            if sb == 1:
                pad_g = chunks * ng_c - ng_valid
                best_cerr = torch.full((nci, chunks), float("inf"), device=dev, dtype=torch.float32)
                best_sup = torch.empty((nci, chunks), device=dev, dtype=torch.float16)
                best_sub = torch.empty((nci, chunks, ng_c), device=dev, dtype=torch.uint8)
                best_sc_v = torch.empty((nci, ng_valid, 1), device=dev, dtype=torch.float32)
                best_q = torch.empty_like(Wg, dtype=torch.uint8)
                for mult in (0.90, 1.00, 1.12):
                    sc = (std * mult).clamp_min(1e-6)
                    for _ in range(3):
                        q = torch.bucketize(Wg / sc, TB_t)
                        c = C6_t[q]
                        denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                        sc = ((Wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)
                    sc_flat = sc.squeeze(-1)  # [nci, ng_valid]
                    if pad_g:
                        sc_pad = torch.cat([sc_flat, torch.zeros((nci, pad_g), device=dev, dtype=torch.float32)], dim=1)
                    else:
                        sc_pad = sc_flat
                    sc_sb = sc_pad.reshape(nci, chunks, ng_c)
                    smax_16 = sc_sb.amax(-1, keepdim=True).clamp_min(1e-6).half()
                    smax = smax_16.float().clamp_min(1e-6)
                    u8 = (sc_sb / smax * 255.0).round().clamp(1, 255).to(torch.uint8)
                    sc_q_sb = smax * (u8.float() / 255.0)
                    sc_q_v = sc_q_sb.reshape(nci, chunks * ng_c)[:, :ng_valid].unsqueeze(-1)
                    q = torch.bucketize(Wg / sc_q_v, TB_t).to(torch.uint8)
                    rec = sc_q_v * C6_t[q.long()]
                    gerr = ((Wg - rec) ** 2).sum(-1)  # [nci, ng_valid]
                    if pad_g:
                        gerr_pad = torch.cat([gerr, torch.zeros((nci, pad_g), device=dev, dtype=torch.float32)], dim=1)
                    else:
                        gerr_pad = gerr
                    cerr = gerr_pad.reshape(nci, chunks, ng_c).sum(-1)  # [nci, chunks]
                    upd_c = cerr < best_cerr
                    best_cerr = torch.where(upd_c, cerr, best_cerr)
                    best_sup = torch.where(upd_c, smax_16.squeeze(-1), best_sup)
                    best_sub = torch.where(upd_c.unsqueeze(-1), u8, best_sub)
                    # Map chunk selection back to valid groups and valid weights
                    upd_g = upd_c.unsqueeze(-1).expand(nci, chunks, ng_c).reshape(nci, chunks * ng_c)[:, :ng_valid].unsqueeze(-1)
                    best_sc_v = torch.where(upd_g, sc_q_v, best_sc_v)
                    best_q = torch.where(upd_g, q, best_q)
                sc_final_valid = best_sc_v
                q_valid = best_q
                sub_out[:, c0:c1, :] = best_sub.permute(1, 0, 2).cpu().numpy()
                sup_out[:, c0:c1] = best_sup.permute(1, 0).cpu().numpy()
            else:
                best_err = torch.full((nci, ng_valid, 1), float("inf"), device=dev, dtype=torch.float32)
                best_sc_f16 = torch.empty((nci, ng_valid), device=dev, dtype=torch.float16)
                best_q = torch.empty_like(Wg, dtype=torch.uint8)
                for mult in (0.90, 1.00, 1.12):
                    sc = (std * mult).clamp_min(1e-6)
                    for _ in range(3):
                        q = torch.bucketize(Wg / sc, TB_t)
                        c = C6_t[q]
                        denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                        sc = ((Wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)
                    sc_h16 = sc.clamp_min(1e-6).half()
                    sc_h = sc_h16.float().clamp_min(1e-6)
                    q = torch.bucketize(Wg / sc_h, TB_t).to(torch.uint8)
                    rec = sc_h * C6_t[q.long()]
                    err = ((Wg - rec) ** 2).sum(-1, keepdim=True)
                    upd = err < best_err
                    best_err = torch.where(upd, err, best_err)
                    best_sc_f16 = torch.where(upd.squeeze(-1), sc_h16.squeeze(-1), best_sc_f16)
                    best_q = torch.where(upd, q, best_q)
                sc_final_valid = best_sc_f16.float().clamp_min(1e-6).unsqueeze(-1)
                q_valid = best_q
                sc_pad = torch.zeros((nci, chunks * ng_c), device=dev, dtype=torch.float16)
                sc_pad[:, :ng_valid] = best_sc_f16
                sc_out[:, c0:c1, :] = sc_pad.reshape(nci, chunks, ng_c).permute(1, 0, 2).cpu().numpy()

        # RD err2 tables strictly over valid rows 0..n_out-1
        for li, (C_t, sh) in enumerate(((C2_t, 4), (C4_t, 2), (C6_t, 0)), start=1):
            idx = (q_valid >> sh).long()
            rec_g = sc_final_valid * C_t[idx]
            err2 = ((Wg - rec_g) ** 2).sum(dim=(1, 2))
            rd_out[li, c0:c1] = err2.cpu().numpy()

        # Pack [chunks][nci][3][128 B] bit-planes with padded tail rows zeroed
        qp = torch.zeros((nci, padded), device=dev, dtype=torch.uint8)
        qp[:, :out] = q_valid.reshape(nci, out)
        qp = qp.reshape(nci, chunks, BP_R // 4, 4)
        planes_c = []
        for pl in range(3):
            f = (qp >> (4 - 2 * pl)) & 3
            planes_c.append(f[..., 0] | (f[..., 1] << 2) | (f[..., 2] << 4) | (f[..., 3] << 6))
        # [nci, chunks, 3, 128] -> [chunks, nci, 3, 128]
        packed = torch.stack(planes_c, dim=2).permute(1, 0, 2, 3).contiguous()
        codes_out[:, c0:c1, :, :] = packed.cpu().numpy()

    if sb == 1:
        scales_raw = sub_out.tobytes() + sup_out.tobytes()
    else:
        scales_raw = sc_out.tobytes()
    sc_pad_bytes = (-len(scales_raw)) % 16
    if sc_pad_bytes:
        scales_bytes = scales_raw + b"\x00" * sc_pad_bytes
    else:
        scales_bytes = scales_raw

    res = {
        "dtype": DT_BP6V31, "group": G,
        "rot": rot, "sb": int(sb), "cb": cb,
        "codes": codes_out.tobytes(),
        "scales": scales_bytes,
        "mins": rd_out.tobytes(),
    }
    if rot == "rht":
        res["rht_signs"] = [int(v) for v in signs_np.tolist()]
    return res


def quantize_linear(W, dtype, group=0, v31_cfg=None):
    """W: [n_out, n_in] fp32 (row-major HF). Returns dict with blob parts.

    Blob layout: codes bytes || scales fp16 || mins fp16 (mins empty for bf16/q8)."""
    n_out, n_in = W.shape
    if dtype == DT_BP6V31:
        cfg = v31_cfg or {"group": 32, "rot": "had", "sb": 1, "cb": "enf6"}
        return quantize_bp6v31(W, G=cfg["group"], rot=cfg["rot"], sb=cfg["sb"], cb=cfg["cb"])
    if dtype == DT_BP6:
        return quantize_bp6(W, group if group else 128)
    if dtype == DT_BP6I:
        return quantize_bp6i(W, group if group else 128)
    if dtype == DT_BF16:
        # column-major bf16: transpose then pack bf16
        u = W.T.astype(np.float32).view(np.uint32) >> 16
        codes = u.astype(np.uint16).tobytes()
        return {"dtype": DT_BF16, "group": 0, "codes": codes, "scales": b"", "mins": b""}
    G = 32 if dtype in (DT_Q4G32, DT_Q8) else 64
    if n_out % G != 0:
        raise ValueError(f"n_out {n_out} not divisible by group {G}")
    # column-major groups: [n_in, n_out] -> [n_in, n_out//G, G]
    M = W.T.reshape(n_in, n_out // G, G).reshape(-1, G).astype(np.float32)
    chunk = max(1, (1 << 22) // G)
    codes_parts, sc_parts, mn_parts = [], [], []
    for s in range(0, M.shape[0], chunk):
        Mc = M[s:s + chunk]
        if dtype in (DT_Q4G32, DT_Q4G64):
            lo, sc, q = quant_q4_groups(Mc)
            # pack nibbles: group of G codes -> G/2 bytes, low nibble = even row
            qg = q.reshape(-1, G // 2, 2)
            packed = (qg[:, :, 0] | (qg[:, :, 1] << 4)).astype(np.uint8)
            codes_parts.append(packed.tobytes())
            sc_parts.append(sc.astype(np.float16).tobytes())
            mn_parts.append(lo.astype(np.float16).tobytes())
        else:  # q8
            sc, q = quant_q8_groups(Mc)
            codes_parts.append(q.tobytes())
            sc_parts.append(sc.astype(np.float16).tobytes())
    codes = b"".join(codes_parts)
    scales = b"".join(sc_parts)
    mins = b"".join(mn_parts)
    return {"dtype": dtype, "group": G, "codes": codes, "scales": scales, "mins": mins}


def bf16_bytes_rowmajor(A):
    u = A.astype(np.float32).view(np.uint32) >> 16
    return u.astype(np.uint16).tobytes()


# ---------------------------------------------------------------- model loading
def bf16_to_f32(u):
    """uint16 bf16 bits -> float32."""
    return ((u.astype(np.uint32) << 16).view(np.float32))


def load_safetensors(model_dir):
    """Return {name: np.uint16 array of bf16 bits}."""
    idx_path = None
    for f in os.listdir(model_dir):
        if f.endswith(".safetensors.index.json"):
            idx_path = os.path.join(model_dir, f)
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    tensors = {}
    if idx_path:
        idx = json.load(open(idx_path))
        wm = idx["weight_map"]
        handles = {}
        for name, f in wm.items():
            if f not in handles:
                handles[f] = safe_open(os.path.join(model_dir, f), framework="pt")
            t = handles[f].get_tensor(name)
            tensors[name] = t.view(torch.uint16).numpy()
    else:
        for f in files:
            with safe_open(os.path.join(model_dir, f), framework="pt") as h:
                for name in h.keys():
                    tensors[name] = h.get_tensor(name).view(torch.uint16).numpy()
    return tensors


def get(tensors, name):
    if name not in tensors:
        return None
    return tensors[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fmt", default="q4g32")
    ap.add_argument("--lm-fmt", default="q8")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    hidden = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", hidden // heads)
    ffn = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    eps = cfg["rms_norm_eps"]
    theta = cfg.get("rope_theta", 1000000.0)
    tie = cfg.get("tie_word_embeddings", False)
    dt = fmt_dtype(args.fmt)
    lm_dt = fmt_dtype(args.lm_fmt)
    dt_grp = fmt_group(args.fmt) if dt in (DT_BP6, DT_BP6I, DT_BP6V31) else 0
    lm_grp = fmt_group(args.lm_fmt) if lm_dt in (DT_BP6, DT_BP6I, DT_BP6V31) else 0
    dt_v31 = V31_SCHEMES.get(args.fmt)
    lm_v31 = V31_SCHEMES.get(args.lm_fmt)

    T = load_safetensors(args.model)

    qkv_out = (heads + 2 * kv_heads) * hd
    o_in = heads * hd

    entries = {}   # name -> dict
    blobs = []     # (name, bytes)
    order = []

    def add_linear(name, W, dtype, grp, v31_cfg=None):
        Wf = bf16_to_f32(np.asarray(W))
        n_out, n_in = Wf.shape
        r = quantize_linear(Wf, dtype, grp, v31_cfg=v31_cfg)
        ent = {"kind": "linear", "dtype": r["dtype"], "group": r["group"],
               "n_in": int(n_in), "n_out": int(n_out),
               "n_codes": len(r["codes"]), "n_scales": len(r["scales"]),
               "n_mins": len(r["mins"])}
        if r["dtype"] == DT_BP6V31:
            ent["rot"] = r["rot"]
            ent["sb"] = r["sb"]
            ent["cb"] = r["cb"]
            if "rht_signs" in r:
                ent["rht_signs"] = r["rht_signs"]
        entries[name] = ent
        blobs.append((name, r["codes"] + r["scales"] + r["mins"]))
        order.append(name)

    def add_rowmajor_bf16(name, A):
        A = np.asarray(A)
        b = A.tobytes()
        entries[name] = {"kind": "tensor", "dtype": DT_BF16, "group": 0,
                         "n_in": int(A.shape[1]) if A.ndim > 1 else int(A.shape[0]),
                         "n_out": int(A.shape[0]) if A.ndim > 1 else 1,
                         "n_codes": len(b), "n_scales": 0, "n_mins": 0,
                         "rm": 1}
        blobs.append((name, b))
        order.append(name)

    add_rowmajor_bf16("embed", np.asarray(T["model.embed_tokens.weight"]))
    add_rowmajor_bf16("norm", np.asarray(T["model.norm.weight"]))
    lm = get(T, "lm_head.weight")
    if lm is None:
        lm = T["model.embed_tokens.weight"]  # tied
    add_linear("lm", np.asarray(lm), lm_dt, lm_grp, v31_cfg=lm_v31)
    print(f"lm_head tied={lm is None or tie} fmt={args.lm_fmt}", file=sys.stderr)

    for l in range(n_layers):
        p = f"model.layers.{l}."
        q = np.asarray(T[p + "self_attn.q_proj.weight"])
        k = np.asarray(T[p + "self_attn.k_proj.weight"])
        v = np.asarray(T[p + "self_attn.v_proj.weight"])
        add_linear(f"l{l}.qkv", np.concatenate([q, k, v], axis=0), dt, dt_grp, v31_cfg=dt_v31)
        add_linear(f"l{l}.o", np.asarray(T[p + "self_attn.o_proj.weight"]), dt, dt_grp, v31_cfg=dt_v31)
        g = np.asarray(T[p + "mlp.gate_proj.weight"])
        u = np.asarray(T[p + "mlp.up_proj.weight"])
        add_linear(f"l{l}.gu", np.concatenate([g, u], axis=0), dt, dt_grp, v31_cfg=dt_v31)
        add_linear(f"l{l}.down", np.asarray(T[p + "mlp.down_proj.weight"]), dt, dt_grp, v31_cfg=dt_v31)
        add_rowmajor_bf16(f"l{l}.input_ln", np.asarray(T[p + "input_layernorm.weight"]))
        add_rowmajor_bf16(f"l{l}.post_ln", np.asarray(T[p + "post_attention_layernorm.weight"]))
        add_rowmajor_bf16(f"l{l}.q_norm", np.asarray(T[p + "self_attn.q_norm.weight"]))
        add_rowmajor_bf16(f"l{l}.k_norm", np.asarray(T[p + "self_attn.k_norm.weight"]))

    # ---- lay out file (header in a fixed-size reserved region so offsets are final
    #      before the JSON that contains them is serialized)
    HEADER_RESERVE = 1 << 20
    cur = 8 + HEADER_RESERVE
    cur = (cur + ALIGN - 1) // ALIGN * ALIGN
    for name, b in blobs:
        e = entries[name]
        e["offset"] = cur
        e["bytes"] = len(b)
        e["codes_off"] = cur
        e["scales_off"] = cur + e["n_codes"]
        e["mins_off"] = cur + e["n_codes"] + e["n_scales"]
        cur += len(b)
        cur = (cur + ALIGN - 1) // ALIGN * ALIGN

    header = {"magic": "CVLM", "version": 1, "fmt": args.fmt, "lm_fmt": args.lm_fmt,
              "config": {"hidden": hidden, "layers": n_layers, "heads": heads,
                         "kv_heads": kv_heads, "hd": hd, "ffn": ffn, "vocab": vocab,
                         "eps": eps, "theta": theta, "tie": bool(tie),
                         "qkv_out": qkv_out, "o_in": o_in},
              "tensors": entries}
    if dt_v31 is not None:
        header["rot"] = dt_v31["rot"]
        header["sb"] = dt_v31["sb"]
        header["cb"] = dt_v31["cb"]
    hj = json.dumps(header).encode()
    assert len(hj) < HEADER_RESERVE, "header too big for reserved region"
    pos = 8 + HEADER_RESERVE
    pos = (pos + ALIGN - 1) // ALIGN * ALIGN
    for name, b in blobs:
        assert entries[name]["offset"] >= pos

    with open(args.out, "wb") as f:
        f.write(b"CVLM")
        f.write(struct.pack("<I", len(hj)))
        f.write(hj)
        f.write(b"\x00" * (HEADER_RESERVE - len(hj)))
        f.write(b"\x00" * (pos - 8 - HEADER_RESERVE))
        for name, b in blobs:
            f.write(b)
            end = entries[name]["offset"] + len(b)
            pad = ((end + ALIGN - 1) // ALIGN * ALIGN) - end
            f.write(b"\x00" * pad)
    total = sum(len(b) for _, b in blobs)
    print(f"wrote {args.out}: {cur/1e9:.3f} GB file, {total/1e9:.3f} GB tensors", file=sys.stderr)


if __name__ == "__main__":
    main()
