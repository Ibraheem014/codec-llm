#!/usr/bin/env python3
"""Offline streaming converter -> .cmoe v1 binary format (the format is defined by this file).

Supports:
  1. HuggingFace safetensors directories:
       - thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8 + BF16/F16/F32, w13 even/odd de-interleave)
       - Qwen/Qwen4-35B-A3B (BF16/F16/F32, merged or per-expert tensors)
  2. GGUF files (single or multi-shard *-00001-of-NNNNN.gguf):
       - Q8_0, BF16, F16, F32, NVFP4 (with .scale), Q4_K, etc. via gguf.GGUFReader + gguf.dequantize

Quantizes one physical layer at a time in small expert batches using E-NF6 + H_32/RHT + SB=512
LSQ super-block scales, streaming plane0/plane1/plane2/sub_scales/sup_scales/rd directly to disk
(< 4 GB peak host RAM, < 2 GB peak VRAM).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
import gguf

ALIGN = 256
DATA_START = 1 << 20  # [0..3]="CMOE", [4..7]=json_len, [8..1<<20)=JSON+zeroes -> 256-B aligned
GROUP = 32
SB_ROWS = 512
NG_SB = SB_ROWS // GROUP  # 16

# Exact IEEE-754 fp32 E-NF6 constants from engine/convert.py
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


def _e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(exponent == 0, np.ldexp(mantissa, -9), np.ldexp(1 + mantissa / 8, exponent - 7))
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3 = _e4m3_table()
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def fwht_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along last dim (exact match to engine/convert.py)."""
    n = x.shape[-1]
    y = x
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def make_rht_signs() -> np.ndarray:
    rng = np.random.RandomState(42 + GROUP)
    return rng.choice([-1, 1], size=GROUP).astype(np.int32)


def align_up(x: int, align: int = ALIGN) -> int:
    return (x + align - 1) // align * align


# ---------------------------------------------------------------------------
# Input Sources: HuggingFace Safetensors & Single/Multi-Shard GGUF
# ---------------------------------------------------------------------------
class SafetensorsSource:
    def __init__(self, model_dir: str, arch_arg: str):
        self.model_dir = model_dir
        cfg_path = os.path.join(model_dir, "config.json")
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Missing config.json in {model_dir}")
        with open(cfg_path, encoding="utf-8") as f:
            raw_cfg = json.load(f)
        # Handle multimodal wrappers (e.g. text_config)
        cfg = dict(raw_cfg)
        if "text_config" in raw_cfg and isinstance(raw_cfg["text_config"], dict):
            cfg.update(raw_cfg["text_config"])
        self.cfg = cfg

        if arch_arg == "auto":
            mt = str(cfg.get("model_type", "")).lower()
            archs = [a.lower() for a in raw_cfg.get("architectures", [])]
            if mt.startswith("inkling2") or "loop_config" in cfg or any("inkling2" in a for a in archs):
                self.arch = "inkling2_loop"
            elif mt in ("qwen4exp", "qwen4_moe", "qwen4", "qwen4_text") or any("qwen4" in a for a in archs):
                self.arch = "qwen4exp"
            else:
                raise ValueError(f"Cannot auto-detect arch from model_type={mt!r}, architectures={archs!r}")
        else:
            self.arch = arch_arg

        self.n_layer_phys = int(cfg["num_hidden_layers"])
        self.n_embd = int(cfg["hidden_size"])
        self.n_expert_used = int(cfg["num_experts_per_tok"])
        self.n_ff_exp = int(cfg.get("moe_intermediate_size", cfg.get("intermediate_size")))

        if self.arch == "inkling2_loop":
            self.n_expert = int(cfg["n_routed_experts"])
            loop = cfg.get("loop_config") or {}
            self.config = {
                "n_layer_phys": self.n_layer_phys,
                "n_expert": self.n_expert,
                "n_expert_used": self.n_expert_used,
                "n_embd": self.n_embd,
                "n_ff_exp": self.n_ff_exp,
                "ffn_op": "situ",
                "situ_beta": float(cfg.get("mlp_gate_softcap", 4.0)),
                "situ_linear_beta": float(cfg.get("mlp_up_softcap", 25.0)),
                "core_start": int(loop.get("core_start", 0)),
                "core_end": int(loop.get("core_end", 0)),
                "n_passes": int(loop.get("num_passes", 1)),
            }
        else:
            self.n_expert = int(cfg.get("num_experts", cfg.get("n_routed_experts")))
            self.config = {
                "n_layer_phys": self.n_layer_phys,
                "n_expert": self.n_expert,
                "n_expert_used": self.n_expert_used,
                "n_embd": self.n_embd,
                "n_ff_exp": self.n_ff_exp,
                "ffn_op": "silu",
                "situ_beta": 0.0,
                "situ_linear_beta": 0.0,
                "core_start": 0,
                "core_end": 0,
                "n_passes": 1,
            }

        # Index all safetensors files without loading tensor data
        self.weight_map: dict[str, str] = {}
        idx_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors.index.json"))
        if idx_files:
            for idx_f in idx_files:
                with open(os.path.join(model_dir, idx_f), encoding="utf-8") as f:
                    wm = json.load(f).get("weight_map", {})
                for k, rel in wm.items():
                    self.weight_map[k] = os.path.join(model_dir, rel)
        else:
            for sf in sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors")):
                full = os.path.join(model_dir, sf)
                with safe_open(full, framework="pt", device="cpu") as h:
                    for k in h.keys():
                        self.weight_map[k] = full

        # Optional hf_quant_config.json for explicit validation
        self.quant_schemes: dict[str, dict] = {}
        qcfg_path = os.path.join(model_dir, "hf_quant_config.json")
        if os.path.isfile(qcfg_path):
            with open(qcfg_path, encoding="utf-8") as f:
                for grp in json.load(f).get("model", {}).get("parameter_groups", []):
                    for tname in grp.get("tensors", []):
                        self.quant_schemes[tname] = grp

    def _find_key(self, candidates: list[str]) -> str | None:
        for c in candidates:
            if c in self.weight_map:
                return c
        return None

    def _slice_tensor(self, name: str, s: slice | None = None) -> torch.Tensor:
        path = self.weight_map[name]
        with safe_open(path, framework="pt", device="cpu") as h:
            if s is None:
                return h.get_tensor(name)
            return h.get_slice(name)[s]

    def _dequant_inkling_expert_batch(self, w_name: str, e0: int, e1: int, is_w13: bool) -> np.ndarray:
        scale_name = w_name + "_scale"
        amax_name = w_name + "_amax"
        denom_name = w_name + "_outer_scale_denominator"

        w_sub = self._slice_tensor(w_name, slice(e0, e1))
        if scale_name not in self.weight_map:
            if not w_sub.dtype.is_floating_point or w_sub.element_size() == 1:
                raise ValueError(f"{w_name}: quantized dtype {w_sub.dtype} missing companion {scale_name}")
            arr = w_sub.float().numpy()
        else:
            s_sub = self._slice_tensor(scale_name, slice(e0, e1))
            if w_sub.dtype == torch.uint8 and s_sub.dtype == torch.float8_e4m3fn:
                # NVFP4 nearest (block [1, 16])
                if amax_name not in self.weight_map or denom_name not in self.weight_map:
                    raise ValueError(f"{w_name}: NVFP4 missing _amax or _outer_scale_denominator")
                packed = w_sub.view(torch.uint8).numpy()
                scales = s_sub.view(torch.uint8).numpy()
                block_scale = _E4M3[scales]
                if np.isnan(block_scale).any():
                    raise ValueError(f"{scale_name}: E4M3FN NaN")
                eb, rows, half_cols = packed.shape
                arr = np.empty((eb, rows, half_cols * 2), dtype=np.float32)
                arr[:, :, 0::2] = _E2M1[packed & 15]
                arr[:, :, 1::2] = _E2M1[packed >> 4]
                arr.reshape(eb, rows, -1, 16)[:] *= block_scale[:, :, :, None]
                a = self._slice_tensor(amax_name, slice(e0, e1)).float().numpy().reshape(eb, 1, 1)
                d = float(self._slice_tensor(denom_name).float().item())
                if not np.isfinite(a).all() or (a < 0).any() or not np.isfinite(d) or d <= 0:
                    raise ValueError(f"{w_name}: invalid NVFP4 amax/denominator")
                arr *= a / np.float32(d)
            elif w_sub.dtype == torch.float8_e4m3fn and s_sub.dtype == torch.uint8:
                # MXFP8 nearest (block [1, 32])
                packed = w_sub.view(torch.uint8).numpy()
                scales = s_sub.view(torch.uint8).numpy()
                if np.any(scales == 255):
                    raise ValueError(f"{scale_name}: UE8M0 byte 255 NaN")
                arr = _E4M3[packed].copy()
                if np.isnan(arr).any():
                    raise ValueError(f"{w_name}: E4M3FN NaN")
                block_scale = np.ldexp(np.ones(scales.shape, dtype=np.float32), scales.astype(np.int32) - 127)
                eb, rows, cols = arr.shape
                arr.reshape(eb, rows, -1, 32)[:] *= block_scale[:, :, :, None]
            else:
                raise ValueError(f"{w_name}: unsupported dtype pair {w_sub.dtype}/{s_sub.dtype}")

        if not np.isfinite(arr).all():
            raise ValueError(f"{w_name}: non-finite values after dequantization")

        if is_w13:
            # De-interleave even (gate) and odd (up) rows: conversion/inkling2.py:319
            eb, rows, cols = arr.shape
            arr = arr.reshape(eb, rows // 2, 2, cols).transpose(0, 2, 1, 3).reshape(eb, rows, cols)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _load_fp_or_fp8_tensor(self, name: str, s: slice | None = None) -> np.ndarray:
        t = self._slice_tensor(name, s)
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            arr = t.float().numpy()
            inv_name = name + "_scale_inv"
            sc_name = name + "_scale"
            if inv_name in self.weight_map:
                sc = self._slice_tensor(inv_name, s).float().numpy()
                # Block-wise 128x128 or per-tensor scale_inv
                if sc.ndim == arr.ndim:
                    bh = arr.shape[-2] // sc.shape[-2]
                    bw = arr.shape[-1] // sc.shape[-1]
                    sc = np.repeat(np.repeat(sc, bh, axis=-2), bw, axis=-1)
                arr = arr * sc
            elif sc_name in self.weight_map:
                sc = self._slice_tensor(sc_name, s).float().numpy()
                arr = arr * sc
            return np.ascontiguousarray(arr, dtype=np.float32)
        return np.ascontiguousarray(t.float().numpy(), dtype=np.float32)

    def get_layer_loader(self, il: int) -> dict[str, Callable[[int, int], np.ndarray]]:
        prefixes = [
            f"model.layers.{il}.mlp.experts.",
            f"model.language_model.layers.{il}.mlp.experts.",
            f"model.llm.layers.{il}.mlp.experts.",
            f"layers.{il}.mlp.experts.",
        ]

        # 1. Inkling-2 style (w13_weight / w2_weight)
        w13_key = self._find_key([p + "w13_weight" for p in prefixes])
        w2_key = self._find_key([p + "w2_weight" for p in prefixes])
        if w13_key and w2_key:
            return {
                "gate_up": lambda e0, e1, k=w13_key: self._dequant_inkling_expert_batch(k, e0, e1, is_w13=True),
                "down": lambda e0, e1, k=w2_key: self._dequant_inkling_expert_batch(k, e0, e1, is_w13=False),
            }

        # 2. Merged Qwen4/MoE style (gate_up_proj / down_proj)
        gu_key = self._find_key([p + s for p in prefixes for s in ("gate_up_proj", "gate_up_proj.weight")])
        dn_key = self._find_key([p + s for p in prefixes for s in ("down_proj", "down_proj.weight")])
        if gu_key and dn_key:
            return {
                "gate_up": lambda e0, e1, k=gu_key: self._load_fp_or_fp8_tensor(k, slice(e0, e1)),
                "down": lambda e0, e1, k=dn_key: self._load_fp_or_fp8_tensor(k, slice(e0, e1)),
            }

        # 3. Merged split gate_proj / up_proj / down_proj
        g_key = self._find_key([p + s for p in prefixes for s in ("gate_proj", "gate_proj.weight")])
        u_key = self._find_key([p + s for p in prefixes for s in ("up_proj", "up_proj.weight")])
        if g_key and u_key and dn_key:
            def load_gu_merged(e0: int, e1: int, gk=g_key, uk=u_key) -> np.ndarray:
                g = self._load_fp_or_fp8_tensor(gk, slice(e0, e1))
                u = self._load_fp_or_fp8_tensor(uk, slice(e0, e1))
                return np.ascontiguousarray(np.concatenate([g, u], axis=1), dtype=np.float32)

            return {
                "gate_up": load_gu_merged,
                "down": lambda e0, e1, k=dn_key: self._load_fp_or_fp8_tensor(k, slice(e0, e1)),
            }

        # 4. Per-expert tensors: experts.{e}.{gate_proj,up_proj,down_proj}.weight
        pfx = None
        for p in prefixes:
            if (p + "0.down_proj.weight") in self.weight_map:
                pfx = p
                break
        if pfx is not None:
            def load_gu_per_expert(e0: int, e1: int, base=pfx) -> np.ndarray:
                chunks = []
                for e in range(e0, e1):
                    g = self._load_fp_or_fp8_tensor(f"{base}{e}.gate_proj.weight")
                    u = self._load_fp_or_fp8_tensor(f"{base}{e}.up_proj.weight")
                    chunks.append(np.concatenate([g, u], axis=0))
                return np.ascontiguousarray(np.stack(chunks, axis=0), dtype=np.float32)

            def load_dn_per_expert(e0: int, e1: int, base=pfx) -> np.ndarray:
                chunks = [self._load_fp_or_fp8_tensor(f"{base}{e}.down_proj.weight") for e in range(e0, e1)]
                return np.ascontiguousarray(np.stack(chunks, axis=0), dtype=np.float32)

            return {"gate_up": load_gu_per_expert, "down": load_dn_per_expert}

        raise KeyError(f"Layer {il}: could not find expert tensors in {self.model_dir}")


class GGUFSource:
    def __init__(self, gguf_path: str, arch_arg: str):
        shard_paths = self._discover_shards(gguf_path)
        self.readers = [gguf.GGUFReader(p, mode="r") for p in shard_paths]
        self.tensors: dict[str, gguf.ReaderTensor] = {}
        for r in self.readers:
            for t in r.tensors:
                self.tensors[t.name] = t

        r0 = self.readers[0]
        arch_field = r0.get_field("general.architecture")
        if arch_field is None:
            raise ValueError(f"GGUF missing general.architecture: {shard_paths[0]}")
        gguf_arch = str(arch_field.contents())
        self.gguf_arch = gguf_arch

        if arch_arg == "auto":
            if gguf_arch in ("inkling2", "inkling2_loop"):
                self.arch = "inkling2_loop"
            elif gguf_arch == "qwen4exp":
                self.arch = "qwen4exp"
            else:
                raise ValueError(f"Cannot auto-detect arch from general.architecture={gguf_arch!r}")
        else:
            self.arch = arch_arg

        def kv(key: str, default=None):
            f = r0.get_field(f"{gguf_arch}.{key}")
            return f.contents() if f is not None else default

        self.n_layer_phys = int(kv("block_count"))
        self.n_expert = int(kv("expert_count"))
        self.n_expert_used = int(kv("expert_used_count"))
        self.n_embd = int(kv("embedding_length"))
        self.n_ff_exp = int(kv("expert_feed_forward_length"))

        if self.arch == "inkling2_loop":
            self.config = {
                "n_layer_phys": self.n_layer_phys,
                "n_expert": self.n_expert,
                "n_expert_used": self.n_expert_used,
                "n_embd": self.n_embd,
                "n_ff_exp": self.n_ff_exp,
                "ffn_op": "situ",
                "situ_beta": float(kv("activation.situ_beta", 4.0)),
                "situ_linear_beta": float(kv("activation.situ_linear_beta", 25.0)),
                "core_start": int(kv("loop.start", 0)),
                "core_end": int(kv("loop.end", 0)),
                "n_passes": int(kv("loop.count", 1)),
            }
        else:
            self.config = {
                "n_layer_phys": self.n_layer_phys,
                "n_expert": self.n_expert,
                "n_expert_used": self.n_expert_used,
                "n_embd": self.n_embd,
                "n_ff_exp": self.n_ff_exp,
                "ffn_op": "silu",
                "situ_beta": 0.0,
                "situ_linear_beta": 0.0,
                "core_start": 0,
                "core_end": 0,
                "n_passes": 1,
            }

    @staticmethod
    def _discover_shards(gguf_path: str) -> list[str]:
        if os.path.isdir(gguf_path):
            ggufs = sorted(f for f in os.listdir(gguf_path) if f.endswith(".gguf"))
            if not ggufs:
                raise FileNotFoundError(f"No .gguf files found in {gguf_path}")
            gguf_path = os.path.join(gguf_path, ggufs[0])

        d = os.path.dirname(os.path.abspath(gguf_path))
        base = os.path.basename(gguf_path)
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", base)
        if not m:
            return [gguf_path]
        prefix, _, total_str = m.groups()
        total = int(total_str)
        shards = []
        for idx in range(1, total + 1):
            sp = os.path.join(d, f"{prefix}-{idx:05d}-of-{total:05d}.gguf")
            if not os.path.isfile(sp):
                raise FileNotFoundError(f"Missing GGUF shard {sp}")
            shards.append(sp)
        return shards

    def _get_scale_array(self, weight_name: str) -> np.ndarray | None:
        scale_name = weight_name.removesuffix(".weight") + ".scale"
        st = self.tensors.get(scale_name)
        if st is None:
            return None
        sc = gguf.dequantize(np.ascontiguousarray(st.data), st.tensor_type).astype(np.float32).reshape(-1)
        return sc

    def _dequant_gguf_experts(self, t: gguf.ReaderTensor, scale: np.ndarray | None, e0: int, e1: int) -> np.ndarray:
        # ReaderTensor.data is [n_expert, n_out, n_in_or_bytes]
        sub = np.ascontiguousarray(t.data[e0:e1])
        arr = gguf.dequantize(sub, t.tensor_type).astype(np.float32, copy=False)
        if scale is not None:
            if scale.size == 1:
                arr = arr * scale[0]
            elif scale.size == self.n_expert:
                arr = arr * scale[e0:e1].reshape(e1 - e0, 1, 1)
            else:
                raise ValueError(f"{t.name}: unexpected scale size {scale.size} for {self.n_expert} experts")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def get_layer_loader(self, il: int) -> dict[str, Callable[[int, int], np.ndarray]]:
        dn_name = f"blk.{il}.ffn_down_exps.weight"
        if dn_name not in self.tensors:
            raise KeyError(f"GGUF missing {dn_name}")
        dn_t = self.tensors[dn_name]
        dn_sc = self._get_scale_array(dn_name)

        gu_name = f"blk.{il}.ffn_gate_up_exps.weight"
        if gu_name in self.tensors:
            gu_t = self.tensors[gu_name]
            gu_sc = self._get_scale_array(gu_name)
            return {
                "gate_up": lambda e0, e1, t=gu_t, sc=gu_sc: self._dequant_gguf_experts(t, sc, e0, e1),
                "down": lambda e0, e1, t=dn_t, sc=dn_sc: self._dequant_gguf_experts(t, sc, e0, e1),
            }

        g_name = f"blk.{il}.ffn_gate_exps.weight"
        u_name = f"blk.{il}.ffn_up_exps.weight"
        if g_name in self.tensors and u_name in self.tensors:
            g_t = self.tensors[g_name]
            u_t = self.tensors[u_name]
            g_sc = self._get_scale_array(g_name)
            u_sc = self._get_scale_array(u_name)

            def load_split_gu(e0: int, e1: int) -> np.ndarray:
                g = self._dequant_gguf_experts(g_t, g_sc, e0, e1)
                u = self._dequant_gguf_experts(u_t, u_sc, e0, e1)
                return np.ascontiguousarray(np.concatenate([g, u], axis=1), dtype=np.float32)

            return {
                "gate_up": load_split_gu,
                "down": lambda e0, e1, t=dn_t, sc=dn_sc: self._dequant_gguf_experts(t, sc, e0, e1),
            }

        raise KeyError(f"GGUF missing {gu_name} (and {g_name}/{u_name})")


# ---------------------------------------------------------------------------
# E-NF6 + H_32/RHT + SB=512 Quantizer & Verifier
# ---------------------------------------------------------------------------
class ENF6Quantizer:
    def __init__(self, rot: str, device: torch.device):
        self.rot = rot
        self.device = device
        self.C2_t = torch.from_numpy(ENF6_C2.copy()).to(device)
        self.C4_t = torch.from_numpy(ENF6_C4.copy()).to(device)
        self.C6_t = torch.from_numpy(ENF6_C6.copy()).to(device)
        self.TB_t = torch.from_numpy(ENF6_TB.copy()).to(device)
        if rot == "rht":
            self.signs_np = make_rht_signs()
            self.signs_t = torch.tensor(self.signs_np, device=device, dtype=torch.float32)
        elif rot == "had":
            self.signs_np = None
            self.signs_t = None
        else:
            raise ValueError(f"Unsupported --rot {rot!r}")

    def quantize_matrix(
        self,
        load_batch: Callable[[int, int], np.ndarray],
        n_expert: int,
        n_in: int,
        n_out: int,
        vram_budget_bytes: int = 128 << 20,
    ) -> dict[str, np.ndarray]:
        if n_out % GROUP != 0 or n_out % 4 != 0:
            raise ValueError(f"n_out={n_out} must be divisible by {GROUP}")
        n_groups = n_out // GROUP
        n_sb = (n_out + SB_ROWS - 1) // SB_ROWS
        col_plane_bytes = n_out // 4
        pad_g = n_sb * NG_SB - n_groups

        plane0 = np.empty((n_expert, n_in, col_plane_bytes), dtype=np.uint8)
        plane1 = np.empty((n_expert, n_in, col_plane_bytes), dtype=np.uint8)
        plane2 = np.empty((n_expert, n_in, col_plane_bytes), dtype=np.uint8)
        sub_scales = np.empty((n_expert, n_in, n_groups), dtype=np.uint8)
        sup_scales = np.empty((n_expert, n_in, n_sb), dtype=np.uint16)
        rd = np.empty((n_expert, 4, n_in), dtype=np.float32)

        # Bound VRAM per batch (<= ~1 GB peak VRAM)
        bytes_per_expert = n_in * n_out * 4
        expert_batch = max(1, min(8, vram_budget_bytes // max(1, bytes_per_expert)))

        for e0 in range(0, n_expert, expert_batch):
            e1 = min(e0 + expert_batch, n_expert)
            eb = e1 - e0
            w_np = load_batch(e0, e1)  # [eb, n_out, n_in] float32
            if w_np.shape != (eb, n_out, n_in):
                raise ValueError(f"Expected weight shape {(eb, n_out, n_in)}, got {w_np.shape}")

            # Transpose to [eb, n_in, n_out] on device and apply G=32 rotation
            w_t = torch.from_numpy(w_np).to(self.device, non_blocking=False)
            wg = w_t.transpose(1, 2).contiguous().reshape(eb, n_in, n_groups, GROUP)
            del w_t, w_np
            if self.rot == "rht":
                wg = fwht_torch(wg * self.signs_t)
            else:
                wg = fwht_torch(wg)

            cn2 = (wg * wg).sum(dim=(2, 3))
            rd[e0:e1, 0, :] = cn2.cpu().numpy()

            std = wg.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            best_cerr = torch.full((eb, n_in, n_sb), float("inf"), device=self.device, dtype=torch.float32)
            best_sup = torch.empty((eb, n_in, n_sb), device=self.device, dtype=torch.float16)
            best_sub = torch.empty((eb, n_in, n_sb, NG_SB), device=self.device, dtype=torch.uint8)
            best_sc_v = torch.empty((eb, n_in, n_groups, 1), device=self.device, dtype=torch.float32)
            best_q = torch.empty_like(wg, dtype=torch.uint8)

            for mult in (0.90, 1.00, 1.12):
                sc = (std * mult).clamp_min(1e-6)
                for _ in range(3):
                    q = torch.bucketize(wg / sc, self.TB_t)
                    c = self.C6_t[q]
                    denom = (c * c).sum(-1, keepdim=True).clamp_min(1e-12)
                    sc = ((wg * c).sum(-1, keepdim=True) / denom).clamp_min(1e-6)

                sc_flat = sc.squeeze(-1)  # [eb, n_in, n_groups]
                sc_pad = F.pad(sc_flat, (0, pad_g)) if pad_g else sc_flat
                sc_sb = sc_pad.reshape(eb, n_in, n_sb, NG_SB)
                smax_16 = sc_sb.amax(-1, keepdim=True).clamp_min(1e-6).half()
                smax = smax_16.float().clamp_min(1e-6)
                u8 = (sc_sb / smax * 255.0).round().clamp(1, 255).to(torch.uint8)
                sc_q_sb = smax * (u8.float() / 255.0)
                sc_q_v = sc_q_sb.reshape(eb, n_in, n_sb * NG_SB)[:, :, :n_groups].unsqueeze(-1)

                q = torch.bucketize(wg / sc_q_v, self.TB_t).to(torch.uint8)
                rec = sc_q_v * self.C6_t[q.long()]
                gerr = ((wg - rec) ** 2).sum(-1)  # [eb, n_in, n_groups]
                gerr_pad = F.pad(gerr, (0, pad_g)) if pad_g else gerr
                cerr = gerr_pad.reshape(eb, n_in, n_sb, NG_SB).sum(-1)  # [eb, n_in, n_sb]

                upd_c = cerr < best_cerr
                best_cerr = torch.where(upd_c, cerr, best_cerr)
                best_sup = torch.where(upd_c, smax_16.squeeze(-1), best_sup)
                best_sub = torch.where(upd_c.unsqueeze(-1), u8, best_sub)
                upd_g = (
                    upd_c.unsqueeze(-1)
                    .expand(eb, n_in, n_sb, NG_SB)
                    .reshape(eb, n_in, n_sb * NG_SB)[:, :, :n_groups]
                    .unsqueeze(-1)
                )
                best_sc_v = torch.where(upd_g, sc_q_v, best_sc_v)
                best_q = torch.where(upd_g, q, best_q)

            # RD tables: err2_L1, err2_L2, err2_L3 in rotated space (orthonormal H_32 preserves L2)
            for li, (C_t, sh) in enumerate(((self.C2_t, 4), (self.C4_t, 2), (self.C6_t, 0)), start=1):
                idx = (best_q >> sh).long()
                rec_g = best_sc_v * C_t[idx]
                err2 = ((wg - rec_g) ** 2).sum(dim=(2, 3))
                rd[e0:e1, li, :] = err2.cpu().numpy()

            sub_scales[e0:e1] = best_sub.reshape(eb, n_in, n_sb * NG_SB)[:, :, :n_groups].cpu().numpy()
            sup_scales[e0:e1] = best_sup.view(torch.uint16).cpu().numpy()

            qf = best_q.reshape(eb, n_in, col_plane_bytes, 4)
            p0 = (qf >> 4) & 3
            p1 = (qf >> 2) & 3
            p2 = qf & 3
            plane0[e0:e1] = (p0[..., 0] | (p0[..., 1] << 2) | (p0[..., 2] << 4) | (p0[..., 3] << 6)).cpu().numpy()
            plane1[e0:e1] = (p1[..., 0] | (p1[..., 1] << 2) | (p1[..., 2] << 4) | (p1[..., 3] << 6)).cpu().numpy()
            plane2[e0:e1] = (p2[..., 0] | (p2[..., 1] << 2) | (p2[..., 2] << 4) | (p2[..., 3] << 6)).cpu().numpy()

            del wg, std, best_cerr, best_sup, best_sub, best_sc_v, best_q

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "plane0": plane0,
            "plane1": plane1,
            "plane2": plane2,
            "sub_scales": sub_scales,
            "sup_scales": sup_scales,
            "rd": rd,
        }

    def verify_unpack_sample(
        self,
        load_batch: Callable[[int, int], np.ndarray],
        blobs: dict[str, np.ndarray],
        n_expert: int,
        n_in: int,
        n_out: int,
    ) -> float:
        """Unpack packed plane0/1/2 + super-block scales on expert 0 and check exact L2 error vs rd[0, 3]."""
        n_groups = n_out // GROUP
        w0 = load_batch(0, 1)[0].T  # [n_in, n_out]

        def unpack_plane(arr: np.ndarray) -> np.ndarray:
            # arr: [n_in, n_out//4] -> [n_in, n_out]
            u = arr[0][..., None]
            cols = np.concatenate([(u >> 0) & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3], axis=-1)
            return cols.reshape(n_in, n_out)

        p0 = unpack_plane(blobs["plane0"])
        p1 = unpack_plane(blobs["plane1"])
        p2 = unpack_plane(blobs["plane2"])
        q6 = (p0 << 4) | (p1 << 2) | p2

        sup_f16 = blobs["sup_scales"][0].view(np.float16).astype(np.float32)  # [n_in, n_sb]
        sub_u8 = blobs["sub_scales"][0].astype(np.float32)  # [n_in, n_groups]
        sb_idx = np.arange(n_groups) // NG_SB
        sc = sup_f16[:, sb_idx] * (sub_u8 / 255.0)  # [n_in, n_groups]

        rec_rot = sc[:, :, None] * ENF6_C6[q6].reshape(n_in, n_groups, GROUP)
        rec_t = fwht_torch(torch.from_numpy(rec_rot).to(self.device))
        if self.signs_t is not None:
            rec_t = rec_t * self.signs_t
        rec = rec_t.reshape(n_in, n_out).cpu().numpy()

        col_err2 = ((w0 - rec) ** 2).sum(axis=1)
        rd_err2 = blobs["rd"][0, 3]
        denom = max(float(blobs["rd"][0, 0].sum()), 1e-12)
        rel_diff = float(np.abs(col_err2 - rd_err2).sum() / denom)
        return rel_diff


def write_aligned_blob(f, arr: np.ndarray) -> dict[str, int]:
    cur = f.tell()
    aligned = align_up(cur)
    if aligned > cur:
        f.write(b"\x00" * (aligned - cur))
    raw = np.ascontiguousarray(arr)
    nbytes = int(raw.nbytes)
    f.write(raw.tobytes())
    end = aligned + nbytes
    pad = align_up(end) - end
    if pad:
        f.write(b"\x00" * pad)
    return {"offset": aligned, "bytes": nbytes}


def summarize_rd(rd: np.ndarray, n_expert: int, n_in: int, n_out: int) -> str:
    n_elems = float(n_expert) * float(n_in) * float(n_out)
    cn2 = float(rd[:, 0, :].astype(np.float64).sum())
    parts = []
    for li, bits in ((1, 2), (2, 4), (3, 6)):
        err2 = float(rd[:, li, :].astype(np.float64).sum())
        rmse = math.sqrt(err2 / n_elems)
        snr = 10.0 * math.log10(max(cn2, 1e-30) / max(err2, 1e-30))
        parts.append(f"{bits}b:RMSE={rmse:.5f}/SNR={snr:.2f}dB")
    return " ".join(parts)


def convert(args: argparse.Namespace) -> None:
    if os.path.isdir(args.input):
        if os.path.isfile(os.path.join(args.input, "config.json")):
            source: SafetensorsSource | GGUFSource = SafetensorsSource(args.input, args.arch)
        else:
            source = GGUFSource(args.input, args.arch)
    elif os.path.isfile(args.input):
        source = GGUFSource(args.input, args.arch)
    else:
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    dev = torch.device(dev_str)

    cfg = dict(source.config)
    n_layers_total = cfg["n_layer_phys"]
    n_layers = min(n_layers_total, args.max_layers) if args.max_layers > 0 else n_layers_total
    if args.max_layers > 0 and n_layers < n_layers_total:
        cfg["n_layer_phys"] = n_layers

    quantizer = ENF6Quantizer(args.rot, dev)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    layers_meta: list[dict] = []
    t_start = time.time()

    with open(args.output, "wb") as f:
        # Reserve [0 .. DATA_START) for header magic + len + JSON + zero padding
        f.write(b"\x00" * DATA_START)

        for il in range(n_layers):
            tl0 = time.time()
            loaders = source.get_layer_loader(il)
            n_exp = cfg["n_expert"]
            n_embd = cfg["n_embd"]
            n_ff = cfg["n_ff_exp"]

            if args.split_gu:
                mat_specs = [
                    ("gate", lambda e0, e1, fn=loaders["gate_up"], nf=n_ff: np.ascontiguousarray(fn(e0, e1)[:, :nf, :]), n_embd, n_ff),
                    ("up",   lambda e0, e1, fn=loaders["gate_up"], nf=n_ff: np.ascontiguousarray(fn(e0, e1)[:, nf:, :]), n_embd, n_ff),
                    ("down", loaders["down"], n_ff, n_embd),
                ]
            else:
                mat_specs = [
                    ("gate_up", loaders["gate_up"], n_embd, 2 * n_ff),
                    ("down",    loaders["down"],    n_ff,   n_embd),
                ]

            layer_desc: dict[str, dict] = {}
            metrics = []
            for mat_name, loader_fn, n_in, n_out in mat_specs:
                blobs = quantizer.quantize_matrix(loader_fn, n_exp, n_in, n_out)
                summary = summarize_rd(blobs["rd"], n_exp, n_in, n_out)
                if args.verify:
                    rel_diff = quantizer.verify_unpack_sample(loader_fn, blobs, n_exp, n_in, n_out)
                    if rel_diff > 1e-4:
                        raise AssertionError(
                            f"Layer {il} {mat_name}: unpack verification failed (rel_diff={rel_diff:.6e})"
                        )
                    summary += f" [chk={rel_diff:.2e}]"

                desc = {
                    "n_expert": n_exp,
                    "n_in": n_in,
                    "n_out": n_out,
                    "n_groups": n_out // GROUP,
                    "n_sb": (n_out + SB_ROWS - 1) // SB_ROWS,
                    "col_plane_bytes": n_out // 4,
                }
                for key in ("plane0", "plane1", "plane2", "sub_scales", "sup_scales", "rd"):
                    desc[key] = write_aligned_blob(f, blobs[key])
                layer_desc[mat_name] = desc
                metrics.append(f"{mat_name}({summary})")
                del blobs

            layers_meta.append(layer_desc)
            gc.collect()
            print(
                f"[layer {il+1:02d}/{n_layers:02d}] {time.time()-tl0:.2f}s | " + " | ".join(metrics),
                flush=True,
            )

        file_end = f.tell()
        header = {
            "magic": "CMOE",
            "version": 1,
            "arch": source.arch,
            "rot": args.rot,
            "group": GROUP,
            "sb_rows": SB_ROWS,
            "config": cfg,
            "layers": layers_meta,
        }
        if args.rot == "rht":
            header["rht_signs"] = [int(v) for v in quantizer.signs_np.tolist()]

        hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if 8 + len(hj) > DATA_START:
            raise RuntimeError(f"JSON header ({len(hj)} B) exceeds reserved 1 MiB region ({DATA_START - 8} B)")

        f.seek(0)
        f.write(b"CMOE")
        f.write(struct.pack("<I", len(hj)))
        f.write(hj)
        f.write(b"\x00" * (DATA_START - 8 - len(hj)))

    print(
        f"Done: wrote {args.output} ({file_end / 1e9:.3f} GB) in {time.time() - t_start:.1f}s "
        f"[arch={source.arch}, rot={args.rot}, layers={n_layers}, device={dev_str}]",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF safetensors or GGUF MoE experts to .cmoe v1")
    ap.add_argument("--arch", default="auto", choices=["auto", "inkling2_loop", "qwen4exp"])
    ap.add_argument("--input", required=True, help="HF safetensors directory or GGUF file (single or shard 1)")
    ap.add_argument("--output", required=True, help="Output .cmoe file path")
    ap.add_argument("--rot", default="rht", choices=["had", "rht"], help="Group-32 rotation (default: rht)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    ap.add_argument("--split-gu", action="store_true", help="Store gate and up separately instead of joint gate_up")
    ap.add_argument("--verify", action="store_true", help="Verify bit-plane unpack & H_32 inverse vs RD table per layer")
    ap.add_argument("--max-layers", type=int, default=0, help="Convert only first N physical layers (0 = all)")
    args = ap.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
