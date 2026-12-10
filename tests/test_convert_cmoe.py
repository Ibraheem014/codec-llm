#!/usr/bin/env python3
"""Black-box acceptance tests for tools/convert_cmoe.py (M1).

Verifies:
  1. Synthetic HuggingFace safetensors (inkling2_loop):
     - NVFP4 (layer 0), MXFP8 (layer 1), BF16 (layer 2) expert dequantization
     - w13_weight even/odd row de-interleaving (gate vs up)
     - E-NF6 + H_32/RHT + SB=512 reconstruction MSE (L=1 > L=2 > L=3)
     - .cmoe v1 binary header schema, 256-byte blob alignment, 64B-aligned plane shapes
     - rd[0..3] exact rotated-space error consistency
  2. Synthetic GGUF (qwen4exp, Q8_0 and BF16):
     - Reading GGUF Q8_0 and BF16 expert tensors accurately
     - .cmoe v1 header schema (ffn_op="silu"), alignment, rd[0..3], reconstruction error

Run directly:
  python tests/test_convert_cmoe.py
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERT_SCRIPT = REPO_ROOT / "tools" / "convert_cmoe.py"

# Exact IEEE-754 fp32 E-NF6 codebooks from engine/convert.py / tools/convert_cmoe.py
_ENF6_C2_U32 = np.array([0xBFBFC49E, 0xBEE4C63C, 0x3EE4C63C, 0x3FBFC49E], dtype=np.uint32)
_ENF6_C4_U32 = np.array(
    [
        0xC02B68F2, 0xBFFC54C4, 0xBFBEC800, 0xBF8FBAB4,
        0xBF51F4CA, 0xBF0F1337, 0xBEA65ABE, 0xBDDA4A76,
        0x3DDA4A76, 0x3EA65ABE, 0x3F0F1337, 0x3F51F4CA,
        0x3F8FBAB4, 0x3FBEC800, 0x3FFC54C4, 0x402B68F2,
    ],
    dtype=np.uint32,
)
_ENF6_C6_U32 = np.array(
    [
        0xC0642FF9, 0xC04294BF, 0xC02CF6F4, 0xC01C8F9B, 0xC00F7D88, 0xC0049188, 0xBFF5ECF0, 0xBFE4BC73,
        0xBFD4F03E, 0xBFC64D47, 0xBFB8D478, 0xBFAC5AA8, 0xBFA079EA, 0xBF95227E, 0xBF8A7FBF, 0xBF807C67,
        0xBF6D8B31, 0xBF5AA3BD, 0xBF48AF43, 0xBF379A2C, 0xBF26E562, 0xBF168466, 0xBF06CE04, 0xBEEF595A,
        0xBED1870E, 0xBEB41028, 0xBE97693C, 0xBE76CE38, 0xBE3F46F4, 0xBE0806B9, 0xBDA2C71A, 0xBCD8D521,
        0x3CD8D521, 0x3DA2C71A, 0x3E0806B9, 0x3E3F46F4, 0x3E76CE38, 0x3E97693C, 0x3EB41028, 0x3ED1870E,
        0x3EEF595A, 0x3F06CE04, 0x3F168466, 0x3F26E562, 0x3F379A2C, 0x3F48AF43, 0x3F5AA3BD, 0x3F6D8B31,
        0x3F807C67, 0x3F8A7FBF, 0x3F95227E, 0x3FA079EA, 0x3FAC5AA8, 0x3FB8D478, 0x3FC64D47, 0x3FD4F03E,
        0x3FE4BC73, 0x3FF5ECF0, 0x40049188, 0x400F7D88, 0x401C8F9B, 0x402CF6F4, 0x404294BF, 0x40642FF9,
    ],
    dtype=np.uint32,
)
ENF6_C2 = _ENF6_C2_U32.view(np.float32)
ENF6_C4 = _ENF6_C4_U32.view(np.float32)
ENF6_C6 = _ENF6_C6_U32.view(np.float32)

# FP8 E4M3 & FP4 E2M1 tables matching llamacpp-src/conversion/inkling2.py
def _e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(exponent == 0, np.ldexp(mantissa, -9), np.ldexp(1.0 + mantissa / 8.0, exponent - 7))
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3 = _e4m3_table()
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def fwht_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform along the last axis (power of 2)."""
    n = x.shape[-1]
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def encode_nvfp4(W: np.ndarray, rng: np.random.Generator):
    """Quantize W [E, rows, cols] -> (packed_u8, scale_e4m3_u8, amax_f32, denom_f32) and return exact dequant."""
    E, rows, cols = W.shape
    assert cols % 16 == 0
    denom = np.array([4.0], dtype=np.float32)
    # Per-expert outer scale so values fit comfortably inside E2M1 * E4M3 range
    exp_amax = np.maximum(np.abs(W).max(axis=(1, 2)), 1e-4).astype(np.float32)
    # Valid finite positive E4M3 codes (exclude NaN 0x7F and negatives >= 0x80 and 0x00)
    valid_e4m3 = np.arange(1, 127, dtype=np.uint8)
    valid_e4m3_vals = _E4M3[valid_e4m3]

    W_blk = W.reshape(E, rows, cols // 16, 16)
    packed = np.zeros((E, rows, cols // 2), dtype=np.uint8)
    scales_u8 = np.zeros((E, rows, cols // 16), dtype=np.uint8)
    dequant = np.zeros_like(W, dtype=np.float32)

    for e in range(E):
        outer = exp_amax[e] / denom[0]
        target_blk = W_blk[e] / np.float32(outer)  # [rows, nb, 16]
        blk_max = np.maximum(np.abs(target_blk).max(axis=-1), 1e-6)  # [rows, nb]
        desired_sc = blk_max / 6.0
        # Pick nearest E4M3 scale code
        idx = np.argmin(np.abs(valid_e4m3_vals[None, None, :] - desired_sc[:, :, None]), axis=-1)
        sc_code = valid_e4m3[idx]
        scales_u8[e] = sc_code
        sc_val = _E4M3[sc_code]
        # Quantize each element to nearest E2M1 code (0..15)
        scaled = target_blk / sc_val[:, :, None]
        q_idx = np.argmin(np.abs(_E2M1[None, None, None, :] - scaled[:, :, :, None]), axis=-1).astype(np.uint8)
        q_flat = q_idx.reshape(rows, cols)
        packed[e] = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
        dq_blk = _E2M1[q_idx] * sc_val[:, :, None] * np.float32(outer)
        dequant[e] = dq_blk.reshape(rows, cols)

    return packed, scales_u8, exp_amax, denom, dequant


def encode_mxfp8(W: np.ndarray):
    """Quantize W [E, rows, cols] -> (fp8_e4m3_u8, ue8m0_u8) and return exact dequant."""
    E, rows, cols = W.shape
    assert cols % 32 == 0
    valid_e4m3 = np.concatenate([np.arange(0, 127, dtype=np.uint8), np.arange(128, 255, dtype=np.uint8)])
    valid_e4m3_vals = _E4M3[valid_e4m3]

    W_blk = W.reshape(E, rows, cols // 32, 32)
    blk_max = np.maximum(np.abs(W_blk).max(axis=-1), 1e-8)
    # Choose UE8M0 power-of-two scale so blk_max / scale <= 448.0
    exp_unbiased = np.clip(np.ceil(np.log2(blk_max / 224.0)).astype(np.int32), -20, 20)
    scales_u8 = (exp_unbiased + 127).astype(np.uint8)
    blk_sc = np.ldexp(np.ones_like(blk_max, dtype=np.float32), exp_unbiased)

    scaled = W_blk / blk_sc[:, :, :, None]
    q_idx = np.argmin(np.abs(valid_e4m3_vals[None, None, None, None, :] - scaled[:, :, :, :, None]), axis=-1)
    q_u8 = valid_e4m3[q_idx]
    dequant = (_E4M3[q_u8] * blk_sc[:, :, :, None]).reshape(E, rows, cols).astype(np.float32)
    return q_u8.reshape(E, rows, cols), scales_u8, dequant


def read_cmoe(path: Path):
    """Independent .cmoe v1 binary parser (format as written by tools/convert_cmoe.py)."""
    raw = path.read_bytes()
    assert len(raw) >= 1 << 20, f"file too small: {len(raw)}"
    assert raw[:4] == b"CMOE", f"bad magic: {raw[:4]!r}"
    header_json_len = struct.unpack_from("<I", raw, 4)[0]
    assert 0 < header_json_len <= (1 << 20) - 8, f"bad header_json_len: {header_json_len}"
    hdr = json.loads(raw[8 : 8 + header_json_len].decode("utf-8"))
    return hdr, raw


def unpack_2bit_plane(blob: bytes, n_expert: int, n_in: int, n_out: int) -> np.ndarray:
    """Unpack [n_expert][n_in][n_out/4] uint8 -> [n_expert, n_in, n_out] uint8 codes in 0..3."""
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(n_expert, n_in, n_out // 4)
    out = np.empty((n_expert, n_in, n_out), dtype=np.uint8)
    out[:, :, 0::4] = arr & 0x03
    out[:, :, 1::4] = (arr >> 2) & 0x03
    out[:, :, 2::4] = (arr >> 4) & 0x03
    out[:, :, 3::4] = (arr >> 6) & 0x03
    return out


def dequant_cmoe_matrix(hdr: dict, raw: bytes, desc: dict):
    """Dequantize a single layer matrix from .cmoe at levels L=1,2,3 and verify layout/alignment."""
    n_expert = desc["n_expert"]
    n_in = desc["n_in"]
    n_out = desc["n_out"]
    n_groups = desc["n_groups"]
    n_sb = desc["n_sb"]
    col_plane_bytes = desc["col_plane_bytes"]

    assert n_out % 32 == 0
    assert n_groups == n_out // 32
    assert n_sb == (n_out + 511) // 512
    assert col_plane_bytes == n_out // 4
    assert col_plane_bytes % 64 == 0, f"alignment invariant violated: {col_plane_bytes}"

    expected_sizes = {
        "plane0": n_expert * n_in * (n_out // 4),
        "plane1": n_expert * n_in * (n_out // 4),
        "plane2": n_expert * n_in * (n_out // 4),
        "sub_scales": n_expert * n_in * n_groups,
        "sup_scales": n_expert * n_in * n_sb * 2,
        "rd": n_expert * 4 * n_in * 4,
    }
    for key, exp_bytes in expected_sizes.items():
        part = desc[key]
        off = part["offset"]
        sz = part["bytes"]
        assert off % 256 == 0, f"{key} offset {off} not 256B aligned"
        assert sz == exp_bytes, f"{key} bytes {sz} != expected {exp_bytes}"
        assert off + sz <= len(raw), f"{key} exceeds file length"

    def slice_bytes(key):
        p = desc[key]
        return raw[p["offset"] : p["offset"] + p["bytes"]]

    p0 = unpack_2bit_plane(slice_bytes("plane0"), n_expert, n_in, n_out)
    p1 = unpack_2bit_plane(slice_bytes("plane1"), n_expert, n_in, n_out)
    p2 = unpack_2bit_plane(slice_bytes("plane2"), n_expert, n_in, n_out)

    sub_u8 = np.frombuffer(slice_bytes("sub_scales"), dtype=np.uint8).reshape(n_expert, n_in, n_groups)
    sup_f16 = np.frombuffer(slice_bytes("sup_scales"), dtype=np.float16).reshape(n_expert, n_in, n_sb)
    rd = np.frombuffer(slice_bytes("rd"), dtype=np.float32).reshape(n_expert, 4, n_in)

    # Effective per-group scale: fp32(smax) * (u8 / 255.0)
    sup_f32 = sup_f16.astype(np.float32)
    g_sb = np.arange(n_groups) // 16
    sc_g = sup_f32[:, :, g_sb] * (sub_u8.astype(np.float32) / 255.0)  # [E, n_in, n_groups]

    idx2 = p0
    idx4 = (p0 << 2) | p1
    idx6 = (p0 << 4) | (p1 << 2) | p2

    rot = hdr["rot"]
    signs = np.array(hdr["rht_signs"], dtype=np.float32) if rot == "rht" else None

    W_rot_levels = {}
    W_out_levels = {}
    for L, idx, cb in ((1, idx2, ENF6_C2), (2, idx4, ENF6_C4), (3, idx6, ENF6_C6)):
        c = cb[idx].reshape(n_expert, n_in, n_groups, 32)
        w_rot_g = c * sc_g[:, :, :, None]
        W_rot_levels[L] = w_rot_g.reshape(n_expert, n_in, n_out)
        if rot in ("had", "rht"):
            w_g = fwht_np(w_rot_g)
            if rot == "rht":
                w_g = w_g * signs[None, None, None, :]
        else:
            w_g = w_rot_g
        # Transpose [E, n_in, n_out] -> [E, n_out, n_in]
        W_out_levels[L] = w_g.reshape(n_expert, n_in, n_out).transpose(0, 2, 1).copy()

    return W_rot_levels, W_out_levels, rd


def check_blob_non_overlap(hdr: dict):
    """Verify all tensor blobs across all layers are non-overlapping and >= 1 MiB."""
    ranges = []
    for li, layer in enumerate(hdr["layers"]):
        for mat_name in ("gate_up", "down"):
            desc = layer[mat_name]
            for key in ("plane0", "plane1", "plane2", "sub_scales", "sup_scales", "rd"):
                off = desc[key]["offset"]
                sz = desc[key]["bytes"]
                ranges.append((off, off + sz, f"l{li}.{mat_name}.{key}"))
    ranges.sort()
    prev_end = 1 << 20
    for start, end, label in ranges:
        assert start >= prev_end, f"overlap/underflow at {label}: {start} < {prev_end}"
        prev_end = end


def discover_converter_cli() -> dict:
    """Inspect tools/convert_cmoe.py --help to find exact CLI flag names cleanly."""
    proc = subprocess.run(
        [sys.executable, str(CONVERT_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    help_txt = proc.stdout + "\n" + proc.stderr
    out_flag = "--out" if "--out " in help_txt or "--out," in help_txt else "--output"
    return {"out_flag": out_flag, "help": help_txt}


class TestConvertCmoe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CONVERT_SCRIPT.is_file():
            raise unittest.SkipTest(f"{CONVERT_SCRIPT} does not exist yet")
        cls.cli = discover_converter_cli()

    def _run_converter(self, input_path: Path, out_path: Path, extra_args: list[str] | None = None):
        cmd = [
            sys.executable,
            str(CONVERT_SCRIPT),
            "--input",
            str(input_path),
            self.cli["out_flag"],
            str(out_path),
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(
            proc.returncode,
            0,
            f"convert_cmoe.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue(out_path.is_file(), f"Output .cmoe not created: {out_path}")

    def test_inkling2_loop_hf_safetensors_nvfp4_mxfp8_bf16(self):
        rng = np.random.default_rng(12345)
        n_layer_phys = 3
        n_expert = 4
        n_expert_used = 2
        n_embd = 512
        n_ff_exp = 384  # gate_up n_out=768 (192B/col, 2 super-blocks!), down n_out=512 (128B/col, 1 SB)

        with tempfile.TemporaryDirectory() as tmpdir:
            hf_dir = Path(tmpdir) / "inkling2_hf"
            hf_dir.mkdir()
            out_cmoe = Path(tmpdir) / "inkling2_test.cmoe"

            cfg = {
                "architectures": ["Inkling2LoopForCausalLM"],
                "model_type": "inkling2_loop",
                "hidden_size": n_embd,
                "num_hidden_layers": n_layer_phys,
                "intermediate_size": n_ff_exp,
                "moe_intermediate_size": n_ff_exp,
                "n_routed_experts": n_expert,
                "num_experts_per_tok": n_expert_used,
                "n_shared_experts": 0,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "n_layers_per_attn_res_block": 1,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 2,
                    "num_passes": 3,
                    "gate_rank": 16,
                    "is_varloop": False,
                },
            }
            (hf_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            quant_groups = [
                {
                    "weight_transform": "nvfp4_nearest",
                    "weight_scale_format": "amax_denominator",
                    "weight_block_shape": [1, 16],
                    "tensors": [
                        "model.layers.0.mlp.experts.w13_weight",
                        "model.layers.0.mlp.experts.w2_weight",
                    ],
                },
                {
                    "weight_transform": "mxfp8_nearest",
                    "weight_block_shape": [1, 32],
                    "tensors": [
                        "model.layers.1.mlp.experts.w13_weight",
                        "model.layers.1.mlp.experts.w2_weight",
                    ],
                },
            ]
            (hf_dir / "hf_quant_config.json").write_text(
                json.dumps({"model": {"parameter_groups": quant_groups}}, indent=2),
                encoding="utf-8",
            )

            tensors = {}
            # Reference de-interleaved weights [E, n_out, n_in] per layer
            ref_gu = {}
            ref_dn = {}

            for layer_idx in range(n_layer_phys):
                # Construct interleaved w13 [E, 2*n_ff_exp, n_embd]:
                # even rows (gate) have +0.5 bias on first 16 cols; odd rows (up) have -0.5 bias on first 16 cols
                # plus zero-mean Gaussian weights so de-interleave errors are unmistakably detected.
                gate_w = rng.normal(0.0, 0.25, size=(n_expert, n_ff_exp, n_embd)).astype(np.float32)
                up_w = rng.normal(0.0, 0.25, size=(n_expert, n_ff_exp, n_embd)).astype(np.float32)
                gate_w[:, :, :16] += 0.6
                up_w[:, :, :16] -= 0.6

                w13_interleaved = np.empty((n_expert, 2 * n_ff_exp, n_embd), dtype=np.float32)
                w13_interleaved[:, 0::2, :] = gate_w
                w13_interleaved[:, 1::2, :] = up_w

                w2_raw = rng.normal(0.0, 0.25, size=(n_expert, n_embd, n_ff_exp)).astype(np.float32)

                prefix = f"model.layers.{layer_idx}.mlp.experts"
                if layer_idx == 0:
                    # NVFP4
                    p13, s13, a13, d13, dq13 = encode_nvfp4(w13_interleaved, rng)
                    p2, s2, a2, d2, dq2 = encode_nvfp4(w2_raw, rng)
                    tensors[f"{prefix}.w13_weight"] = torch.from_numpy(p13)
                    tensors[f"{prefix}.w13_weight_scale"] = torch.from_numpy(s13).view(torch.float8_e4m3fn)
                    tensors[f"{prefix}.w13_weight_amax"] = torch.from_numpy(a13)
                    tensors[f"{prefix}.w13_weight_outer_scale_denominator"] = torch.from_numpy(d13)

                    tensors[f"{prefix}.w2_weight"] = torch.from_numpy(p2)
                    tensors[f"{prefix}.w2_weight_scale"] = torch.from_numpy(s2).view(torch.float8_e4m3fn)
                    tensors[f"{prefix}.w2_weight_amax"] = torch.from_numpy(a2)
                    tensors[f"{prefix}.w2_weight_outer_scale_denominator"] = torch.from_numpy(d2)

                    # De-interleaved reference: [gate_0..n_ff_exp-1, up_0..n_ff_exp-1]
                    ref_gu[layer_idx] = np.concatenate([dq13[:, 0::2, :], dq13[:, 1::2, :]], axis=1)
                    ref_dn[layer_idx] = dq2
                elif layer_idx == 1:
                    # MXFP8
                    q13, s13, dq13 = encode_mxfp8(w13_interleaved)
                    q2, s2, dq2 = encode_mxfp8(w2_raw)
                    tensors[f"{prefix}.w13_weight"] = torch.from_numpy(q13).view(torch.float8_e4m3fn)
                    tensors[f"{prefix}.w13_weight_scale"] = torch.from_numpy(s13)
                    tensors[f"{prefix}.w2_weight"] = torch.from_numpy(q2).view(torch.float8_e4m3fn)
                    tensors[f"{prefix}.w2_weight_scale"] = torch.from_numpy(s2)

                    ref_gu[layer_idx] = np.concatenate([dq13[:, 0::2, :], dq13[:, 1::2, :]], axis=1)
                    ref_dn[layer_idx] = dq2
                else:
                    # BF16
                    t13_bf16 = torch.from_numpy(w13_interleaved).to(torch.bfloat16)
                    t2_bf16 = torch.from_numpy(w2_raw).to(torch.bfloat16)
                    tensors[f"{prefix}.w13_weight"] = t13_bf16
                    tensors[f"{prefix}.w2_weight"] = t2_bf16

                    dq13 = t13_bf16.float().numpy()
                    ref_gu[layer_idx] = np.concatenate([dq13[:, 0::2, :], dq13[:, 1::2, :]], axis=1)
                    ref_dn[layer_idx] = t2_bf16.float().numpy()

            save_file(tensors, str(hf_dir / "model.safetensors"))

            self._run_converter(hf_dir, out_cmoe)

            hdr, raw = read_cmoe(out_cmoe)
            self.assertEqual(hdr["magic"], "CMOE")
            self.assertEqual(hdr["version"], 1)
            self.assertEqual(hdr["arch"], "inkling2_loop")
            self.assertIn(hdr["rot"], ("had", "rht"))
            if hdr["rot"] == "rht":
                self.assertEqual(len(hdr["rht_signs"]), 32)
                self.assertTrue(set(hdr["rht_signs"]).issubset({-1, 1}))
            self.assertEqual(hdr["group"], 32)
            self.assertEqual(hdr["sb_rows"], 512)

            c = hdr["config"]
            self.assertEqual(c["n_layer_phys"], n_layer_phys)
            self.assertEqual(c["n_expert"], n_expert)
            self.assertEqual(c["n_expert_used"], n_expert_used)
            self.assertEqual(c["n_embd"], n_embd)
            self.assertEqual(c["n_ff_exp"], n_ff_exp)
            self.assertEqual(c["ffn_op"], "situ")
            self.assertAlmostEqual(c["situ_beta"], 4.0, places=5)
            self.assertAlmostEqual(c["situ_linear_beta"], 25.0, places=5)
            self.assertEqual(c["core_start"], 1)
            self.assertEqual(c["core_end"], 2)
            self.assertEqual(c["n_passes"], 3)

            self.assertEqual(len(hdr["layers"]), n_layer_phys)
            check_blob_non_overlap(hdr)

            signs = np.array(hdr["rht_signs"], dtype=np.float32) if hdr["rot"] == "rht" else None

            for li in range(n_layer_phys):
                layer_desc = hdr["layers"][li]
                for mat_name, ref_w in (("gate_up", ref_gu[li]), ("down", ref_dn[li])):
                    desc = layer_desc[mat_name]
                    exp_in = n_embd if mat_name == "gate_up" else n_ff_exp
                    exp_out = 2 * n_ff_exp if mat_name == "gate_up" else n_embd
                    self.assertEqual(desc["n_expert"], n_expert)
                    self.assertEqual(desc["n_in"], exp_in)
                    self.assertEqual(desc["n_out"], exp_out)

                    W_rot_L, W_out_L, rd = dequant_cmoe_matrix(hdr, raw, desc)

                    # Verify de-interleave on gate_up: gate half (+0.6 on :16) vs up half (-0.6 on :16)
                    if mat_name == "gate_up":
                        gate_mean = W_out_L[3][:, :n_ff_exp, :16].mean()
                        up_mean = W_out_L[3][:, n_ff_exp:, :16].mean()
                        self.assertGreater(gate_mean, 0.35, f"layer {li} gate half de-interleave failed: {gate_mean}")
                        self.assertLess(up_mean, -0.35, f"layer {li} up half de-interleave failed: {up_mean}")

                    # Reconstruction MSE across L=1,2,3 must decrease strictly and hit E-NF6 accuracy
                    norm_ref = np.linalg.norm(ref_w)
                    rel_rmse = {L: np.linalg.norm(ref_w - W_out_L[L]) / norm_ref for L in (1, 2, 3)}
                    self.assertGreater(rel_rmse[1], rel_rmse[2])
                    self.assertGreater(rel_rmse[2], rel_rmse[3])
                    self.assertLess(
                        rel_rmse[3],
                        0.03,
                        f"layer {li} {mat_name} L=3 rel_rmse too high: {rel_rmse[3]:.5f}",
                    )

                    # Verify rd[0..3] exact consistency in rotated space
                    # ref_w is [E, n_out, n_in] -> [E, n_in, n_groups, 32]
                    ref_g = ref_w.transpose(0, 2, 1).reshape(n_expert, exp_in, exp_out // 32, 32)
                    if hdr["rot"] == "rht":
                        ref_rot = fwht_np(ref_g * signs[None, None, None, :]).reshape(n_expert, exp_in, exp_out)
                    elif hdr["rot"] == "had":
                        ref_rot = fwht_np(ref_g).reshape(n_expert, exp_in, exp_out)
                    else:
                        ref_rot = ref_g.reshape(n_expert, exp_in, exp_out)

                    cn2_expected = np.sum(ref_rot * ref_rot, axis=-1)
                    np.testing.assert_allclose(rd[:, 0, :], cn2_expected, rtol=2e-4, atol=1e-2)
                    for L in (1, 2, 3):
                        err2_expected = np.sum((ref_rot - W_rot_L[L]) ** 2, axis=-1)
                        np.testing.assert_allclose(rd[:, L, :], err2_expected, rtol=5e-4, atol=1e-2)
                    self.assertTrue(np.all(rd[:, 0, :] >= rd[:, 1, :] - 1e-4))
                    self.assertTrue(np.all(rd[:, 1, :] >= rd[:, 2, :] - 1e-4))
                    self.assertTrue(np.all(rd[:, 2, :] >= rd[:, 3, :] - 1e-4))
                    self.assertTrue(np.all(rd[:, 3, :] >= 0.0))

    def _run_qwen4exp_gguf_case(self, use_q8: bool):
        rng = np.random.default_rng(67890 if use_q8 else 54321)
        n_layer_phys = 2
        n_expert = 4
        n_expert_used = 2
        n_embd = 512
        n_ff_exp = 256  # gate_up n_out=512 (128B/col), down n_out=512 (128B/col)

        with tempfile.TemporaryDirectory() as tmpdir:
            gguf_path = Path(tmpdir) / ("qwen4_q8.gguf" if use_q8 else "qwen4_bf16.gguf")
            out_cmoe = Path(tmpdir) / ("qwen4_q8.cmoe" if use_q8 else "qwen4_bf16.cmoe")

            arch = "qwen4exp"
            w = gguf.GGUFWriter(str(gguf_path), arch)
            w.add_uint32(f"{arch}.block_count", n_layer_phys)
            w.add_uint32(f"{arch}.embedding_length", n_embd)
            w.add_uint32(f"{arch}.expert_count", n_expert)
            w.add_uint32(f"{arch}.expert_used_count", n_expert_used)
            w.add_uint32(f"{arch}.expert_feed_forward_length", n_ff_exp)
            w.add_uint32(f"{arch}.context_length", 128)
            w.add_uint32(f"{arch}.attention.head_count", 4)
            w.add_uint32(f"{arch}.attention.head_count_kv", 2)

            ref_gu = {}
            ref_dn = {}
            for li in range(n_layer_phys):
                gu_f32 = rng.normal(0.0, 0.25, size=(n_expert, 2 * n_ff_exp, n_embd)).astype(np.float32)
                dn_f32 = rng.normal(0.0, 0.25, size=(n_expert, n_embd, n_ff_exp)).astype(np.float32)
                if use_q8:
                    gu_q = gguf.quants.quantize(gu_f32, gguf.GGMLQuantizationType.Q8_0)
                    dn_q = gguf.quants.quantize(dn_f32, gguf.GGMLQuantizationType.Q8_0)
                    w.add_tensor(f"blk.{li}.ffn_gate_up_exps.weight", gu_q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    w.add_tensor(f"blk.{li}.ffn_down_exps.weight", dn_q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    ref_gu[li] = gguf.quants.dequantize(gu_q, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
                    ref_dn[li] = gguf.quants.dequantize(dn_q, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
                else:
                    gu_bf16 = (gu_f32.view(np.uint32) >> 16).astype(np.uint16)
                    dn_bf16 = (dn_f32.view(np.uint32) >> 16).astype(np.uint16)
                    w.add_tensor(f"blk.{li}.ffn_gate_up_exps.weight", gu_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
                    w.add_tensor(f"blk.{li}.ffn_down_exps.weight", dn_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
                    ref_gu[li] = gguf.quants.dequantize(gu_bf16.view(np.uint8), gguf.GGMLQuantizationType.BF16).astype(np.float32)
                    ref_dn[li] = gguf.quants.dequantize(dn_bf16.view(np.uint8), gguf.GGMLQuantizationType.BF16).astype(np.float32)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            self._run_converter(gguf_path, out_cmoe)

            hdr, raw = read_cmoe(out_cmoe)
            self.assertEqual(hdr["magic"], "CMOE")
            self.assertEqual(hdr["version"], 1)
            self.assertEqual(hdr["arch"], "qwen4exp")
            self.assertEqual(hdr["group"], 32)
            self.assertEqual(hdr["sb_rows"], 512)

            c = hdr["config"]
            self.assertEqual(c["n_layer_phys"], n_layer_phys)
            self.assertEqual(c["n_expert"], n_expert)
            self.assertEqual(c["n_expert_used"], n_expert_used)
            self.assertEqual(c["n_embd"], n_embd)
            self.assertEqual(c["n_ff_exp"], n_ff_exp)
            self.assertEqual(c["ffn_op"], "silu")

            self.assertEqual(len(hdr["layers"]), n_layer_phys)
            check_blob_non_overlap(hdr)

            signs = np.array(hdr["rht_signs"], dtype=np.float32) if hdr["rot"] == "rht" else None

            for li in range(n_layer_phys):
                for mat_name, ref_w in (("gate_up", ref_gu[li]), ("down", ref_dn[li])):
                    desc = hdr["layers"][li][mat_name]
                    exp_in = n_embd if mat_name == "gate_up" else n_ff_exp
                    exp_out = 2 * n_ff_exp if mat_name == "gate_up" else n_embd
                    W_rot_L, W_out_L, rd = dequant_cmoe_matrix(hdr, raw, desc)

                    norm_ref = np.linalg.norm(ref_w)
                    rel_rmse = {L: np.linalg.norm(ref_w - W_out_L[L]) / norm_ref for L in (1, 2, 3)}
                    self.assertGreater(rel_rmse[1], rel_rmse[2])
                    self.assertGreater(rel_rmse[2], rel_rmse[3])
                    self.assertLess(rel_rmse[3], 0.025, f"qwen4exp layer {li} {mat_name} rel_rmse={rel_rmse[3]:.5f}")

                    ref_g = ref_w.transpose(0, 2, 1).reshape(n_expert, exp_in, exp_out // 32, 32)
                    if hdr["rot"] == "rht":
                        ref_rot = fwht_np(ref_g * signs[None, None, None, :]).reshape(n_expert, exp_in, exp_out)
                    elif hdr["rot"] == "had":
                        ref_rot = fwht_np(ref_g).reshape(n_expert, exp_in, exp_out)
                    else:
                        ref_rot = ref_g.reshape(n_expert, exp_in, exp_out)

                    cn2_expected = np.sum(ref_rot * ref_rot, axis=-1)
                    np.testing.assert_allclose(rd[:, 0, :], cn2_expected, rtol=2e-4, atol=1e-2)
                    for L in (1, 2, 3):
                        err2_expected = np.sum((ref_rot - W_rot_L[L]) ** 2, axis=-1)
                        np.testing.assert_allclose(rd[:, L, :], err2_expected, rtol=5e-4, atol=1e-2)

    def test_qwen4exp_gguf_q8_0(self):
        self._run_qwen4exp_gguf_case(use_q8=True)

    def test_qwen4exp_gguf_bf16(self):
        self._run_qwen4exp_gguf_case(use_q8=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
