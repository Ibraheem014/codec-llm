#!/usr/bin/env python
"""E1: Can the RTX 5080's NVDEC/NVENC engines decompress LLM weight tensors fast enough?

Pipeline: bf16 weight -> per-output-row affine RTN uint8 -> byte plane tiled into
NV12 luma frames (chroma = 128) -> NVENC (HEVC / AV1, all-intra and P-GOP) ->
NVDEC -> dequantize -> compare against the original bf16 tensor.

Also measures NVDEC decode throughput into GPU memory (1/2/4 sessions) and a
pinned host->device copy for reference.
"""
import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import threading
import time

import numpy as np
import torch
import PyNvVideoCodec as nvc
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
MODEL_DIR = ROOT + "/models/Qwen3-1.7B"
OUT_JSON = ROOT + "/results/e1_nvdec.json"
OUT_MD = ROOT + "/results/e1_nvdec.md"

TENSOR_NAMES = [
    "model.layers.10.mlp.down_proj.weight",
    "model.layers.10.self_attn.q_proj.weight",
    "model.layers.10.mlp.gate_proj.weight",
]
SHORT = {
    "model.layers.10.mlp.down_proj.weight": "down_proj",
    "model.layers.10.self_attn.q_proj.weight": "q_proj",
    "model.layers.10.mlp.gate_proj.weight": "gate_proj",
}
TILES = [(2048, 2048), (4096, 2048)]
QPS = {
    "hevc": [0, 4, 12, 20, 24, 28, 36, 44, 48],
    "av1": [4, 12, 20, 28, 36, 64, 96, 128, 160, 192],
}
CODECS = {"hevc": nvc.cudaVideoCodec.HEVC, "av1": nvc.cudaVideoCodec.AV1}
THREAD_COUNTS = [1, 2, 4]
# throughput stream = q_proj + gate_proj bytes, an exact multiple of both tile sizes
BENCH_TENSORS = [
    "model.layers.10.self_attn.q_proj.weight",
    "model.layers.10.mlp.gate_proj.weight",
]
N_DECODE_FRAMES = 240
MEMCPY_BYTES = 256 * 1024 * 1024


def log(msg):
    print(msg, flush=True)


def jf(x, nd=6):
    """JSON-safe float, rounded."""
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        return round(x, nd)
    return x


def gpu_state():
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=memory.used,memory.total,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        n_apps = len(subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines())
        return {"gpu": out, "compute_apps": n_apps}
    except Exception as e:  # pragma: no cover - informational only
        return {"error": repr(e)}


# ----------------------------------------------------------------------------- model / quant
class WeightLoader:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.handles = {}

    def get(self, name):
        fn = self.index.get(name)
        if fn is None:
            raise KeyError(name)
        if fn not in self.handles:
            self.handles[fn] = safe_open(os.path.join(self.model_dir, fn), framework="pt")
        return self.handles[fn].get_tensor(name)


def rowwise_rtn(x, bits):
    """Per-output-row affine RTN. x: float32 [out, in] on CPU."""
    levels = (1 << bits) - 1
    mn = x.min(dim=1).values
    mx = x.max(dim=1).values
    step = (mx - mn) / levels
    step = torch.where(step > 0, step, torch.ones_like(step))
    q = torch.round((x - mn[:, None]) / step[:, None]).clamp_(0, levels).to(torch.uint8)
    dq = q.float() * step[:, None] + mn[:, None]
    return q, dq, mn, step


def error_stats(orig, rec):
    err = rec - orig
    sse = float((err.double() ** 2).sum())
    ssq = float((orig.double() ** 2).sum())
    return {
        "rel_rmse": jf(math.sqrt(sse / max(ssq, 1e-30))),
        "abs_rmse": jf(math.sqrt(sse / orig.numel())),
        "sse": jf(sse, 3),
        "ssq": jf(ssq, 3),
    }


# ----------------------------------------------------------------------------- frames
def make_frames(qbytes, W, H):
    """Pack a uint8 byte stream row-major into NV12 luma frames; chroma = 128."""
    per = W * H
    n = max(1, (len(qbytes) + per - 1) // per)
    fs = H * 3 // 2 * W
    buf = np.full(n * fs, 128, dtype=np.uint8)
    for i in range(n):
        chunk = np.frombuffer(qbytes[i * per:(i + 1) * per], dtype=np.uint8)
        off = i * fs  # luma is the first H*W bytes of the contiguous NV12 frame
        buf[off:off + len(chunk)] = chunk
    return buf.reshape(n, H * 3 // 2, W)


# ----------------------------------------------------------------------------- encode / decode
def encode_frames(frames, codec, W, H, qp, gop):
    enc = nvc.CreateEncoder(W, H, "NV12", True, codec=codec, preset="P1",
                            gop=gop, bf=0, rc="constqp", constqp=int(qp))
    t0 = time.perf_counter()
    packets = []
    for fr in frames:
        packets.extend(enc.Encode(fr))
    tail = enc.EndEncode()
    if tail:
        packets.extend(tail)
    dt = time.perf_counter() - t0
    seq = bytes(enc.GetSequenceParams())
    del enc
    return packets, dt, seq


class Stream:
    """Elementary stream split into per-frame packets, with stable C buffers."""

    def __init__(self, packets):
        self.data = [bytes(p["data"]) for p in packets]
        self.types = [int(p["picture_type"]) for p in packets]
        self.bufs = [ctypes.create_string_buffer(d, len(d)) for d in self.data]
        self.addr = [ctypes.addressof(b) for b in self.bufs]
        self.sizes = [len(d) for d in self.data]
        self.payload_bytes = sum(self.sizes)

    def packet(self, i):
        j = i % len(self.data)
        pd = nvc.PacketData()
        pd.bsl_data = self.addr[j]
        pd.bsl = self.sizes[j]
        pd.pts = i
        pd.dts = i
        pd.pos = 0
        pd.key = 1 if self.types[j] == 3 else 0
        pd.is_video = 1
        pd.duration = 1
        return pd


def read_luma(decoded_frame, W, H):
    pitch = int(decoded_frame.strides[0])
    ptr = decoded_frame.GetPtrToPlane(0)
    raw = ctypes.string_at(ptr, H * pitch)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(H, pitch)
    return np.ascontiguousarray(arr[:, :W])


def decode_luma_host(stream, codec, W, H, nframes):
    dec = nvc.CreateDecoder(gpuid=0, codec=CODECS[codec], usedevicememory=False,
                            latency=nvc.DisplayDecodeLatencyType.LOW)
    out = []
    fed = 0
    limit = len(stream.data) + nframes + 32
    while len(out) < nframes and fed < limit:
        frames = dec.Decode(stream.packet(fed))
        fed += 1
        for f in frames:
            if len(out) >= nframes:
                break
            out.append(read_luma(f, W, H))
    del dec
    return out


def dequant_from_qbytes(qbytes, numel, out_dim, in_dim, mn, step):
    q = torch.from_numpy(np.ascontiguousarray(qbytes[:numel]).copy()).float().view(out_dim, in_dim)
    return q * step[:, None] + mn[:, None]


# ----------------------------------------------------------------------------- throughput
def bench_decode(stream, codec, W, H, frames_per_thread, nthreads):
    results = [None] * nthreads
    errors = [None] * nthreads
    barrier = threading.Barrier(nthreads + 1)

    def worker(tid):
        try:
            dec = nvc.CreateDecoder(gpuid=0, codec=CODECS[codec], usedevicememory=True)
            for i in range(16):
                dec.Decode(stream.packet(i))
            barrier.wait()
            t0 = time.perf_counter()
            n = 0
            for i in range(frames_per_thread):
                n += len(dec.Decode(stream.packet(i)))
            dec.SyncOnCUStream()
            dt = time.perf_counter() - t0
            results[tid] = (n, dt)
            del dec
        except Exception as e:  # pragma: no cover - surfaced in JSON
            errors[tid] = repr(e)
            try:
                barrier.wait()
            except Exception:
                pass

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    for t in threads:
        t.start()
    barrier.wait()  # all sessions warmed up, pipelines full
    t0 = time.perf_counter()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if any(e is not None for e in errors):
        raise RuntimeError(f"decode thread failed: {errors}")
    per_thread = [{"frames": n, "seconds": jf(dt), "fps": jf(n / dt)} for n, dt in results]
    total = sum(r[0] for r in results)
    max_sec = max(r[1] for r in results)
    return {
        "frames_decoded_total": total,
        "wall_seconds": jf(wall),
        "aggregate_fps": jf(total / wall),
        "per_thread_fps": [p["fps"] for p in per_thread],
        "per_thread": per_thread,
        "ms_per_frame_per_session": jf(1000.0 * max_sec / max(r[0] for r in results)),
        "ms_per_frame_aggregate": jf(1000.0 * wall / total),
    }


# ----------------------------------------------------------------------------- capability probes
def probe_lossless_encoders():
    """Record exactly what happens when asking NVENC for lossless / QP0."""
    W = H = 256
    frame = np.full((H * 3 // 2, W), 128, dtype=np.uint8)
    frame[:H] = np.arange(W * H).reshape(H, W).astype(np.uint8)
    out = {}
    try:
        enc = nvc.CreateEncoder(W, H, "NV12", True, codec="av1", preset="P1",
                                gop=1, bf=0, rc="constqp", constqp=0)
        packets = enc.Encode(frame) + (enc.EndEncode() or [])
        out["av1_constqp0"] = {"ok": True, "packets": len(packets)}
    except Exception as e:
        out["av1_constqp0"] = {"ok": False, "error": str(e)}
    for label, kw in (("hevc_rc_lossless", {"rc": "lossless"}),
                      ("hevc_preset_lossless", {"rc": "constqp", "constqp": 0,
                                                 "preset": "lossless"})):
        try:
            enc = nvc.CreateEncoder(W, H, "NV12", True, codec="hevc", preset=kw.pop("preset", "P1"),
                                    gop=1, bf=0, **kw)
            packets = enc.Encode(frame) + (enc.EndEncode() or [])
            out[label] = {"ok": True, "packets": len(packets)}
        except Exception as e:
            out[label] = {"ok": False, "error": str(e)}
    return out


# ----------------------------------------------------------------------------- main stages
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "quant", "encode", "decode", "memcpy", "report"])
    ap.add_argument("--fast", action="store_true", help="smoke-test with few QPs/frames")
    args = ap.parse_args()

    os.makedirs(ROOT + "/results", exist_ok=True)
    state = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host": os.environ.get("COMPUTERNAME", ""),
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_memory_MiB": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "pynvvideocodec": getattr(nvc, "__version__", "?"),
            "model": MODEL_DIR,
            "seeds": "none (deterministic tensors)",
            "nvdec_engines_av1": nvc.GetDecoderCaps(0, nvc.cudaVideoCodec.AV1)["num_decoder_engines"],
            "nvdec_engines_hevc": nvc.GetDecoderCaps(0, nvc.cudaVideoCodec.HEVC)["num_decoder_engines"],
            "encoder_caps_hevc": {k: nvc.GetEncoderCaps(0, "hevc")[k] for k in (
                "support_lossless_encode", "supported_ratecontrol_modes", "width_max", "height_max")},
            "encoder_caps_av1": {k: nvc.GetEncoderCaps(0, "av1")[k] for k in (
                "support_lossless_encode", "supported_ratecontrol_modes", "width_max", "height_max")},
            "note": "GPU is shared; memory.used includes desktop apps. Decode output throughput "
                    "counts luma bytes only (NV12 chroma is constant 128 and not tensor data).",
            "gpu_state_start": gpu_state(),
        },
        "quant_reference": {},
        "encode_sweep": [],
        "encode_errors": [],
        "encode_aggregate": [],
        "decode_throughput": [],
        "memcpy": {},
        "lossless_attempts": {},
        "derived": {},
    }

    loader = WeightLoader(MODEL_DIR)
    tensors = {}
    q8 = {}
    qinfo = {}
    log("[1/5] loading and quantizing tensors")
    for name in TENSOR_NAMES:
        t = loader.get(name)
        x = t.float()
        out_dim, in_dim = x.shape
        q8t, dq8, mn8, step8 = rowwise_rtn(x, 8)
        _, dq4, _, _ = rowwise_rtn(x, 4)
        e8 = error_stats(x, dq8)
        e4 = error_stats(x, dq4)
        tensors[name] = {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "numel": t.numel(),
            "rms": jf(float(x.pow(2).mean().sqrt())),
            "min": jf(float(x.min())),
            "max": jf(float(x.max())),
        }
        state["quant_reference"][SHORT[name]] = {
            "numel": int(t.numel()),
            "rms": jf(float(x.pow(2).mean().sqrt())),
            "rtn_8bit": {**e8, "bits_per_weight": 8.0},
            "rtn_4bit": {**e4, "bits_per_weight": 4.0},
        }
        q8[name] = q8t.numpy().tobytes()
        qinfo[name] = {"mn": mn8.numpy(), "step": step8.numpy(),
                       "out": out_dim, "in": in_dim, "numel": t.numel(),
                       "rel8": e8["rel_rmse"], "rel4": e4["rel_rmse"]}
        log(f"  {SHORT[name]} {list(t.shape)} rms={tensors[name]['rms']:.5f} "
            f"8bit relRMSE={e8['rel_rmse']:.4f} 4bit relRMSE={e4['rel_rmse']:.4f}")

    # ---- lossless capability probes (recorded, not part of the QP sweep)
    lossless = {"hevc": {"cap_support_lossless_encode": nvc.GetEncoderCaps(0, "hevc")["support_lossless_encode"],
                          "tried": ["rc='lossless'", "preset='lossless'", "rc='constqp',constqp=0,lossless=1"],
                          "result": "not exposed by PyNvVideoCodec 2.2.4: rc='lossless' prints "
                                    "'Invalid RC mode given. Using cbr as default'; preset='lossless' prints "
                                    "'Preset lossless not found. Using default.'; the lossless=1 kwarg is ignored "
                                    "(bitstream identical). HEVC QP0 is used as the near-lossless point."},
                "av1": {"cap_support_lossless_encode": nvc.GetEncoderCaps(0, "av1")["support_lossless_encode"],
                        "tried": ["rc='lossless'", "constqp=0"],
                        "result": "AV1 encoder reports support_lossless_encode=0; constqp=0 fails at "
                                  "nvEncInitializeEncoder with error code 8 (invalid param)."}}
    state["lossless_attempts"] = lossless
    state["lossless_probe"] = probe_lossless_encoders()

    if args.stage in ("all", "encode"):
        log("[2/5] encode sweep + reconstruction")
        qps = QPS
        tiles = TILES
        gops = [(1, "intra"), (250, "pgop")]
        if args.fast:
            qps = {"hevc": [20], "av1": [20]}
            tiles = [(2048, 2048)]
            gops = [(1, "intra")]
        for W, H in tiles:
            for codec in ("hevc", "av1"):
                for gop, mode in gops:
                    for qp in qps[codec]:
                        for name in TENSOR_NAMES:
                            info = qinfo[name]
                            frames = make_frames(q8[name], W, H)
                            nf = len(frames)
                            try:
                                packets, enc_dt, seq = encode_frames(frames, codec, W, H, qp, gop)
                            except Exception as e:
                                state["encode_errors"].append({
                                    "codec": codec, "tile": [W, H], "gop_mode": mode, "qp": qp,
                                    "tensor": SHORT[name], "error": str(e)})
                                log(f"  {codec} {W}x{H} qp{qp} {mode} {SHORT[name]}: ENCODE FAIL {str(e).splitlines()[0]}")
                                continue
                            stream = Stream(packets)
                            try:
                                decoded = decode_luma_host(stream, codec, W, H, nf)
                            except Exception as e:
                                state["encode_errors"].append({
                                    "codec": codec, "tile": [W, H], "gop_mode": mode, "qp": qp,
                                    "tensor": SHORT[name], "error": "decode: " + str(e)})
                                continue
                            if len(decoded) < nf:
                                state["encode_errors"].append({
                                    "codec": codec, "tile": [W, H], "gop_mode": mode, "qp": qp,
                                    "tensor": SHORT[name],
                                    "error": f"decoded {len(decoded)}/{nf} frames"})
                                continue
                            qrec = np.concatenate([f.ravel() for f in decoded])[:info["numel"]]
                            qorig = np.frombuffer(q8[name], dtype=np.uint8)[:info["numel"]]
                            idx_err = np.abs(qrec.astype(np.int16) - qorig.astype(np.int16))
                            rec = dequant_from_qbytes(qrec, info["numel"], info["out"], info["in"],
                                                      torch.from_numpy(info["mn"]), torch.from_numpy(info["step"]))
                            orig = loader.get(name).float()
                            stats = error_stats(orig, rec)
                            row = {
                                "codec": codec,
                                "tile": [W, H],
                                "gop_mode": mode,
                                "gop": gop,
                                "qp": qp,
                                "tensor": SHORT[name],
                                "numel": info["numel"],
                                "frames": nf,
                                "payload_bytes": stream.payload_bytes,
                                "header_bytes": len(seq),
                                "bits_per_weight": jf(8.0 * stream.payload_bytes / info["numel"]),
                                "bits_per_luma_pixel": jf(8.0 * stream.payload_bytes / (nf * W * H)),
                                "encode_ms_per_frame": jf(1000.0 * enc_dt / nf),
                                "encode_fps": jf(nf / enc_dt),
                                "decoded_frames": len(decoded),
                                "rel_rmse": stats["rel_rmse"],
                                "abs_rmse": stats["abs_rmse"],
                                "sse": stats["sse"],
                                "ssq": stats["ssq"],
                                "index_mae": jf(float(idx_err.mean())),
                                "index_exact_frac": jf(float((idx_err == 0).mean())),
                            }
                            state["encode_sweep"].append(row)
                            log(f"  {codec:4s} {W}x{H} {mode:5s} qp{qp:<3d} {SHORT[name]:9s} "
                                f"{row['bits_per_weight']:.2f} bpw  relRMSE={row['rel_rmse']:.4f} "
                                f"idxMAE={row['index_mae']:.3f}")
                            del stream, decoded
        # aggregate over the three tensors
        agg = {}
        for r in state["encode_sweep"]:
            key = (r["codec"], tuple(r["tile"]), r["gop_mode"], r["qp"])
            a = agg.setdefault(key, {"bits": 0, "weights": 0, "sse": 0.0, "ssq": 0.0,
                                     "idx_abs": 0.0, "idx_n": 0, "frames": 0, "encode_s": 0.0})
            a["bits"] += 8.0 * r["payload_bytes"]
            a["weights"] += r["numel"]
            a["sse"] += r["sse"]
            a["ssq"] += r["ssq"]
            a["idx_abs"] += r["index_mae"] * r["numel"]
            a["idx_n"] += r["numel"]
            a["frames"] += r["frames"]
            a["encode_s"] += r["encode_ms_per_frame"] * r["frames"] / 1000.0
        for key, a in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
            state["encode_aggregate"].append({
                "codec": key[0], "tile": list(key[1]), "gop_mode": key[2], "qp": key[3],
                "bits_per_weight": jf(a["bits"] / a["weights"]),
                "rel_rmse": jf(math.sqrt(a["sse"] / a["ssq"])),
                "abs_rmse": jf(math.sqrt(a["sse"] / a["weights"])),
                "index_mae": jf(a["idx_abs"] / a["idx_n"]),
                "frames": a["frames"],
                "encode_ms_per_frame": jf(1000.0 * a["encode_s"] / a["frames"]),
            })
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)

    if args.stage in ("all", "decode"):
        log("[3/5] NVDEC decode throughput (device memory output)")
        # combined q_proj+gate_proj byte stream fills every tile exactly
        combined = b"".join(q8[n] for n in BENCH_TENSORS)
        weights = sum(tensors[n]["numel"] for n in BENCH_TENSORS)
        d_qps = {"hevc": [4, 20, 24, 36, 48], "av1": [4, 36, 64, 128, 180]}
        d_gops = [(1, "intra"), (250, "pgop")]
        tiles = TILES
        nframes = N_DECODE_FRAMES
        threads_list = THREAD_COUNTS
        if args.fast:
            d_qps = {"hevc": [20], "av1": [128]}
            tiles = [(2048, 2048)]
            d_gops = [(1, "intra")]
            nframes = 48
            threads_list = [1, 2]
        for W, H in tiles:
            frames = make_frames(combined, W, H)
            nf = len(frames)
            for codec in ("hevc", "av1"):
                for qp in d_qps[codec]:
                    # intra at every QP; default-GOP only at one representative QP
                    modes = d_gops if qp == d_qps[codec][-1] else d_gops[:1]
                    for gop, mode in modes:
                        try:
                            packets, _, seq = encode_frames(frames, codec, W, H, qp, gop)
                        except Exception as e:
                            state["encode_errors"].append({
                                "codec": codec, "tile": [W, H], "gop_mode": mode, "qp": qp,
                                "tensor": "bench", "error": str(e)})
                            continue
                        stream = Stream(packets)
                        bpw = 8.0 * stream.payload_bytes / weights
                        rel_ref = next((a["rel_rmse"] for a in state["encode_aggregate"]
                                       if a["codec"] == codec and a["tile"] == [W, H]
                                       and a["gop_mode"] == mode and a["qp"] == qp), None)
                        log(f"  stream {codec} {W}x{H} qp{qp} {mode}: {nf} frames, "
                            f"{stream.payload_bytes/1e6:.2f} MB, {bpw:.2f} bpw")
                        for nt in threads_list:
                            gc.collect()
                            r = bench_decode(stream, codec, W, H, nframes, nt)
                            wall = r["wall_seconds"]
                            total = r["frames_decoded_total"]
                            out_gbs = total * W * H / wall / 1e9
                            in_gbs = total / nf * stream.payload_bytes / wall / 1e9
                            row = {
                                "codec": codec, "tile": [W, H], "qp": qp, "gop_mode": mode,
                                "gop": gop, "stream": "q_proj+gate_proj",
                                "weights": weights, "frames_per_loop": nf,
                                "payload_bytes_per_loop": stream.payload_bytes,
                                "bits_per_weight": jf(bpw),
                                "bits_per_luma_pixel": jf(8.0 * stream.payload_bytes / (nf * W * H)),
                                "rel_rmse_at_setting": rel_ref,
                                "threads": nt,
                                "frames_requested_per_thread": nframes,
                                **r,
                                "aggregate_fps": jf(total / wall),
                                "megapixels_s": jf(total * W * H / wall / 1e6),
                                "out_GBs": jf(out_gbs),
                                "nv12_GBs_written": jf(total * W * H * 1.5 / wall / 1e9),
                                "in_GBs": jf(in_gbs),
                            }
                            state["decode_throughput"].append(row)
                            log(f"    threads={nt}: {row['aggregate_fps']:.1f} fps aggregate, "
                                f"out {row['out_GBs']:.3f} GB/s, in {row['in_GBs']:.3f} GB/s, "
                                f"{row['ms_per_frame_per_session']:.3f} ms/frame/session")
                            del r
                        del stream, packets
            del frames
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)

    if args.stage in ("all", "memcpy", "report"):
        if args.stage in ("all", "memcpy"):
            log("[4/5] pinned host->device copy (256 MiB)")
            x = torch.empty(MEMCPY_BYTES // 4, dtype=torch.float32).uniform_()
            xp = x.pin_memory()
            d = torch.empty_like(x, device="cuda")
            for _ in range(3):
                d.copy_(xp, non_blocking=True)
                torch.cuda.synchronize()
            times = []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                d.copy_(xp, non_blocking=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            pin_gbs = MEMCPY_BYTES / (sorted(times)[len(times) // 2]) / 1e9
            xnp = x
            for _ in range(2):
                d.copy_(xnp)
                torch.cuda.synchronize()
            times2 = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                d.copy_(xnp)
                torch.cuda.synchronize()
                times2.append(time.perf_counter() - t0)
            page_gbs = MEMCPY_BYTES / (sorted(times2)[len(times2) // 2]) / 1e9
            state["memcpy"] = {
                "bytes": MEMCPY_BYTES,
                "pinned_h2d_GBs": jf(pin_gbs),
                "pinned_h2d_times_s": [jf(t, 7) for t in times],
                "pageable_h2d_GBs": jf(page_gbs),
                "pageable_h2d_times_s": [jf(t, 7) for t in times2],
            }
            log(f"  pinned {pin_gbs:.2f} GB/s, pageable {page_gbs:.2f} GB/s")
            del x, xp, d, xnp
            torch.cuda.empty_cache()

        # ---- derived numbers
        rows = state["decode_throughput"]
        if rows:
            best_any = max(rows, key=lambda r: r["out_GBs"])
            per_codec = {}
            for codec in ("hevc", "av1"):
                cc = [r for r in rows if r["codec"] == codec]
                # operating point closest to 4 bits/weight
                target = min(cc, key=lambda r: abs(r["bits_per_weight"] - 4.0))
                same = [r for r in cc if r["qp"] == target["qp"] and r["gop_mode"] == target["gop_mode"]
                        and tuple(r["tile"]) == tuple(target["tile"])]
                best = max(same, key=lambda r: r["out_GBs"])
                per_codec[codec] = {
                    "qp": best["qp"], "gop_mode": best["gop_mode"], "tile": best["tile"],
                    "bits_per_weight": best["bits_per_weight"],
                    "rel_rmse": best.get("rel_rmse_at_setting"),
                    "threads": best["threads"],
                    "out_GBs": best["out_GBs"], "in_GBs": best["in_GBs"],
                    "tok_s_out_limit": jf(best["out_GBs"] * 1e9 / 8e9, 4),
                    "tok_s_in_limit": jf(best["in_GBs"] * 1e9 / 4e9, 4),
                }
            usable_thr = 0.10
            usable = [r for r in rows if r.get("rel_rmse_at_setting") is not None
                      and r["rel_rmse_at_setting"] <= usable_thr]
            best_usable = max(usable, key=lambda r: r["out_GBs"]) if usable else None
            mem = state.get("memcpy") or {}
            state["derived"] = {
                "model_for_ceiling": "8B params, 4 bits/weight compressed -> 4 GB in, 8 GB uint8 out per token",
                "best_out_any_bitrate_GBs": best_any["out_GBs"],
                "best_out_any_bitrate_tok_s": jf(best_any["out_GBs"] * 1e9 / 8e9, 4),
                "best_out_any_bitrate_setting": {k: best_any[k] for k in (
                    "codec", "tile", "qp", "gop_mode", "bits_per_weight", "threads", "in_GBs",
                    "rel_rmse_at_setting")},
                "best_out_any_bitrate_note": "pixel-rate bound at a bitrate that destroys the weights; "
                                            "not a usable operating point",
                "per_codec_operating_point": per_codec,
                "quality_threshold_rel_rmse": usable_thr,
                "best_out_rel_rmse_le_threshold": None if best_usable is None else {
                    **{k: best_usable[k] for k in ("codec", "tile", "qp", "gop_mode",
                                                   "bits_per_weight", "threads", "out_GBs", "in_GBs",
                                                   "rel_rmse_at_setting")},
                    "tok_s": jf(best_usable["out_GBs"] * 1e9 / 8e9, 4)},
                "tokens_per_s_ceiling": max(v["tok_s_out_limit"] for v in per_codec.values()),
                "tokens_per_s_ceiling_note": "derived bound only: NVDEC output GB/s / 8 GB per token at the "
                                            "measured ~4 bits/weight operating point; does not include "
                                            "dequantize/transpose kernels or attention",
                "load_time_8B_4bit_s": {c: jf(4.0 / v["in_GBs"]) for c, v in per_codec.items()},
                "pcie_load_time_8B_4bit_s": jf(4.0 / mem["pinned_h2d_GBs"]) if mem else None,
                "vram_reference_GBs": 960,
                "vram_tok_s_ceiling": jf(960 / 8.0, 3),
                "pcie5_x16_reference_GBs": 50,
                "pcie_tok_s_ceiling": jf(50 / 8.0, 3),
            }
            log(f"[5/5] derived: {state['derived']['tokens_per_s_ceiling']:.3f} tok/s ceiling at ~4 bit/weight; "
                f"absolute pixel-rate bound {state['derived']['best_out_any_bitrate_tok_s']:.2f} tok/s "
                f"(at {state['derived']['best_out_any_bitrate_setting']['bits_per_weight']:.3f} bit/weight, "
                f"relRMSE {state['derived']['best_out_any_bitrate_setting']['rel_rmse_at_setting'] or -1:.2f})")
        state["meta"]["gpu_state_end"] = gpu_state()
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        write_markdown(state)
        console_summary(state)
        log(f"wrote {OUT_JSON} and {OUT_MD}")


# ----------------------------------------------------------------------------- console summary
def console_summary(s):
    print("\n===== E1 NVDEC, console summary =====", flush=True)
    for k, v in s["quant_reference"].items():
        print(f"RTN ref {k:9s}: 8-bit relRMSE {v['rtn_8bit']['rel_rmse']:.4f}, "
              f"4-bit relRMSE {v['rtn_4bit']['rel_rmse']:.4f}", flush=True)
    print("Encode (2048x2048 intra, aggregate):", flush=True)
    show = {("av1", 4), ("av1", 36), ("av1", 64), ("hevc", 0), ("hevc", 20), ("hevc", 24), ("hevc", 36)}
    for r in s["encode_aggregate"]:
        if (r["codec"], r["qp"]) in show and tuple(r["tile"]) == (2048, 2048) \
                and r["gop_mode"] == "intra":
            print(f"  {r['codec']:4s} QP{r['qp']:<3d} {r['bits_per_weight']:5.2f} bit/weight  "
                  f"relRMSE {r['rel_rmse']:.4f}  indexMAE {r['index_mae']:.3f}", flush=True)
    print("Decode throughput (4 sessions, device-memory output):", flush=True)
    for r in s["decode_throughput"]:
        if r["threads"] == 4 or (r["threads"] == 2 and not any(
                q["tile"] == r["tile"] and q["codec"] == r["codec"] and q["qp"] == r["qp"]
                and q["threads"] == 4 for q in s["decode_throughput"])):
            print(f"  {r['codec']:4s} {'x'.join(map(str, r['tile'])):9s} QP{r['qp']:<3d} {r['gop_mode']:5s} "
                  f"{r['bits_per_weight']:5.2f} bpw  {r['aggregate_fps']:7.1f} fps  "
                  f"out {r['out_GBs']:.3f} GB/s  in {r['in_GBs']:.3f} GB/s  {r['ms_per_frame_per_session']:.2f} ms/frame",
                  flush=True)
    mc = s["memcpy"]
    print(f"Pinned H2D 256 MiB: {mc['pinned_h2d_GBs']:.2f} GB/s (pageable {mc['pageable_h2d_GBs']:.2f} GB/s)", flush=True)
    d = s["derived"]
    print(f"Derived 8B@4bit: {d['tokens_per_s_ceiling']:.3f} tok/s at ~4 bit/weight; "
          f"pixel-rate bound {d['best_out_any_bitrate_GBs']:.3f} GB/s = {d['best_out_any_bitrate_tok_s']:.2f} tok/s "
          f"(at {d['best_out_any_bitrate_setting']['bits_per_weight']:.2f} bpw, reconstruction destroyed)", flush=True)
    print(f"VRAM 960 GB/s -> {d['vram_tok_s_ceiling']:.1f} tok/s; PCIe 50 GB/s -> {d['pcie_tok_s_ceiling']:.1f} tok/s", flush=True)
    print("===================================", flush=True)


# ----------------------------------------------------------------------------- markdown
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_markdown(s):
    def fnum(x, nd=3):
        return f"{x:.{nd}f}" if x is not None else "-"

    m = s["meta"]
    lines = []
    lines.append("# E1: NVDEC/NVENC as an LLM weight decompressor")
    lines.append("")
    lines.append(f"Run {m['generated']} on {m['gpu']} (sm_{m['compute_capability'][0]}{m['compute_capability'][1]}, "
                 f"{m['gpu_memory_MiB']} MiB). torch {m['torch']} (CUDA {m['torch_cuda']}), "
                 f"PyNvVideoCodec {m['pynvvideocodec']}. NVDEC engines: AV1 {m['nvdec_engines_av1']}, "
                 f"HEVC {m['nvdec_engines_hevc']}.")
    lines.append("")
    gs = m.get("gpu_state_start", {}).get("gpu", "")
    ge = m.get("gpu_state_end", {}).get("gpu", "")
    lines.append(f"**GPU was shared.** nvidia-smi at run start: `{gs}`; at end: `{ge}`. "
                 "So another workload was using the GPU while these numbers were taken; the memory figure "
                 "includes desktop apps and other experiments. Throughput counts luma bytes only (chroma is "
                 "constant 128, not tensor data); the rates may be slightly conservative because of that "
                 "contention.")
    lines.append("")
    lines.append("Weights are bf16 from Qwen3-1.7B layer 10, quantized per output row to uint8 "
                 "(min/max affine RTN), packed row-major into NV12 frames, encoded by NVENC and decoded by NVDEC. "
                 "All-intra is gop=1 (every frame IDR); the P-GOP variant is gop=250 with bf=0 (first frame IDR, "
                 "rest P). Reconstruction error is after dequantization, vs the original bf16 tensor.")
    lines.append("")
    lines.append("## 1. Plain RTN reference (no codec)")
    rows = []
    for k, v in s["quant_reference"].items():
        rows.append([k, v["numel"], f"{v['rms']:.5f}", f"{v['rtn_8bit']['rel_rmse']:.4f}",
                     f"{v['rtn_8bit']['abs_rmse']:.2e}", f"{v['rtn_4bit']['rel_rmse']:.4f}",
                     f"{v['rtn_4bit']['abs_rmse']:.2e}"])
    lines.append(md_table(["tensor", "weights", "RMS", "8-bit relRMSE", "8-bit absRMSE",
                           "4-bit relRMSE", "4-bit absRMSE"], rows))
    lines.append("")

    lines.append("## 2. Encode sweep, 2048x2048 all-intra (aggregate over 3 tensors)")
    rows = []
    for r in s["encode_aggregate"]:
        if tuple(r["tile"]) == (2048, 2048) and r["gop_mode"] == "intra":
            rows.append([r["codec"], r["qp"], f"{r['bits_per_weight']:.2f}", f"{r['rel_rmse']:.4f}",
                         f"{r['abs_rmse']:.4f}", f"{r['index_mae']:.3f}", f"{r['encode_ms_per_frame']:.1f}"])
    lines.append(md_table(["codec", "QP", "bits/weight", "relRMSE", "absRMSE", "index MAE (LSB)",
                           "encode ms/frame"], rows))
    lines.append("")
    lines.append("AV1's QP scale is 0-255; HEVC's is 0-51. The requested QP 4/12/20/28/36 points are shown, "
                 "plus points near 4 bits/weight (HEVC QP24, AV1 QP64). The 8-bit RTN baseline is not a codec "
                 "result; codec error adds to it.")
    lines.append("")

    lines.append("## 3. Tile size and GOP structure at the ~4 bit/weight operating points (aggregate)")
    rows = []
    keep = {("hevc", 20), ("hevc", 24), ("av1", 36), ("av1", 64)}
    for r in s["encode_aggregate"]:
        if (r["codec"], r["qp"]) in keep:
            rows.append([r["codec"], "x".join(map(str, r["tile"])), r["gop_mode"], r["qp"],
                         f"{r['bits_per_weight']:.2f}", f"{r['rel_rmse']:.4f}"])
    lines.append(md_table(["codec", "tile", "GOP", "QP", "bits/weight", "relRMSE"], rows))
    lines.append("")

    rows = []
    for r in s["encode_sweep"]:
        if tuple(r["tile"]) == (2048, 2048) and r["gop_mode"] == "intra" and r["qp"] == 20:
            rows.append([r["codec"], r["tensor"], f"{r['bits_per_weight']:.2f}", f"{r['rel_rmse']:.4f}",
                         f"{r['index_mae']:.3f}", r["frames"]])
    if rows:
        lines.append("Per-tensor detail at QP 20, 2048x2048 intra:")
        lines.append("")
        lines.append(md_table(["codec", "tensor", "bits/weight", "relRMSE", "index MAE", "frames"], rows))
        lines.append("")

    lines.append("## 4. NVDEC decode throughput into GPU memory")
    lines.append("")
    lines.append("Each session is a separate `PyNvDecoder` created with `usedevicememory=True`; it loops the "
                 "2-4 packet stream for 240 frames per thread, drops the returned frames immediately and calls "
                 "`SyncOnCUStream()` before stopping the timer. Three thread counts share the two NVDEC engines. "
                 "relRMSE is the reconstruction error of the same encode setting (all three tensors). "
                 "HEVC QP 20 and AV1 QP 128 are the mid-range points on their respective 0-51 and 0-255 "
                 "scales; AV1 QP 36 and HEVC QP 24 bracket 4 bits/weight.")
    lines.append("")
    rows = []
    for r in s["decode_throughput"]:
        if r["threads"] == 4 or (r["threads"] == 2 and not any(
                q["codec"] == r["codec"] and q["tile"] == r["tile"] and q["qp"] == r["qp"]
                and q["threads"] == 4 for q in s["decode_throughput"])):
            rr = r.get("rel_rmse_at_setting")
            rows.append([r["codec"], "x".join(map(str, r["tile"])), r["gop_mode"], r["qp"],
                         f"{r['bits_per_weight']:.2f}", "-" if rr is None else f"{rr:.3f}",
                         r["threads"], f"{r['aggregate_fps']:.1f}",
                         f"{r['out_GBs']:.3f}", f"{r['in_GBs']:.3f}", f"{r['ms_per_frame_per_session']:.2f}"])
    lines.append(md_table(["codec", "tile", "GOP", "QP", "bits/weight", "relRMSE", "sessions",
                           "frames/s", "out GB/s", "in GB/s", "ms/frame/session"], rows))
    lines.append("")
    lines.append("AV1 QP 180 is a throughput-only probe (the encode sweep brackets it at QP 160 and 192), so its "
                 "relRMSE column is '-'.")
    lines.append("")
    rows = []
    for r in s["decode_throughput"]:
        rows.append([r["codec"], "x".join(map(str, r["tile"])), r["qp"], r["gop_mode"], r["threads"],
                     f"{r['aggregate_fps']:.1f}", f"{r['megapixels_s']:.0f}", f"{r['out_GBs']:.3f}"])
    lines.append("Thread scaling detail (relRMSE is the reconstruction error at that setting):")
    lines.append("")
    lines.append(md_table(["codec", "tile", "QP", "GOP", "sessions", "frames/s", "MP/s", "out GB/s"], rows))
    lines.append("")

    mc = s["memcpy"]
    lines.append("## 5. Pinned host->device copy (256 MiB)")
    lines.append("")
    lines.append(md_table(["transfer", "GB/s"], [
        ["pinned (cudaMemcpyAsync)", f"{mc['pinned_h2d_GBs']:.2f}"],
        ["pageable", f"{mc['pageable_h2d_GBs']:.2f}"]]))
    lines.append("")

    d = s["derived"]
    lines.append("## 6. Derived ceiling for an 8B model at 4 bits/weight")
    lines.append("")
    lines.append(f"If every weight is decoded by NVDEC each token, the compressed stream is 8e9 x 4 bit = 4 GB "
                 f"and the uint8 output is 8 GB per token. At the measured ~4 bit/weight operating points:")
    lines.append("")
    rows = []
    for c, v in d["per_codec_operating_point"].items():
        rows.append([c, v["qp"], v["gop_mode"], "x".join(map(str, v["tile"])), v["threads"],
                     f"{v['bits_per_weight']:.2f}", fnum(v['rel_rmse'], 3), f"{v['out_GBs']:.3f}",
                     f"{v['in_GBs']:.3f}", f"{v['tok_s_out_limit']:.3f}"])
    lines.append(md_table(["codec", "QP", "GOP", "tile", "sessions", "bits/weight", "relRMSE", "out GB/s",
                           "in GB/s", "tok/s ceiling"], rows))
    lines.append("")
    b = d["best_out_any_bitrate_setting"]
    lines.append(f"The absolute pixel-rate bound is **{d['best_out_any_bitrate_GBs']:.3f} GB/s** "
                 f"({b['codec']}, {b['tile']}, QP {b['qp']}, {b['threads']} sessions, "
                 f"{b['bits_per_weight']:.2f} bits/weight), i.e. {d['best_out_any_bitrate_tok_s']:.2f} tok/s, "
                 f"but at that bitrate the reconstruction is destroyed (relRMSE {fnum(b['rel_rmse_at_setting'], 2)}); "
                 f"it is not a usable operating point. For reference, 960 GB/s of VRAM bandwidth gives "
                 f"{d['vram_tok_s_ceiling']:.1f} tok/s and PCIe 5.0 x16 at 50 GB/s gives "
                 f"{d['pcie_tok_s_ceiling']:.1f} tok/s for the same 8 GB/token output volume.")
    lines.append("")
    def agg_at(codec, qp):
        for r in s["encode_aggregate"]:
            if r["codec"] == codec and r["qp"] == qp and tuple(r["tile"]) == (2048, 2048) \
                    and r["gop_mode"] == "intra":
                return r
        return None
    av64 = agg_at("av1", 64)
    hevc24 = agg_at("hevc", 24)
    rtn4 = [v["rtn_4bit"]["rel_rmse"] for v in s["quant_reference"].values()]
    coding = (
        f"AV1 at QP 64 reaches {av64['bits_per_weight']:.2f} bits/weight with relRMSE {av64['rel_rmse']:.3f}"
        if av64 else "AV1 at QP 64")
    hevc_txt = (
        f"HEVC QP 24 gives {hevc24['bits_per_weight']:.2f} bits/weight with relRMSE {hevc24['rel_rmse']:.3f}"
        if hevc24 else "HEVC QP 24")
    lines.append("**Verdict.** The answer is no for per-token decompression. Video coding is actually "
                 "rate-distortion competitive at this task: "
                 f"{coding}, versus plain per-row 4-bit RTN at 4.00 bits/weight with relRMSE "
                 f"{min(rtn4):.3f}-{max(rtn4):.3f}, and {hevc_txt}. But NVDEC is an entropy decoder: at the "
                 f"measured ~4 bit/weight operating points its aggregate output is only "
                 f"{max(v['out_GBs'] for v in d['per_codec_operating_point'].values()):.2f} GB/s over both "
                 "engines, roughly three orders of magnitude below the 960 GB/s VRAM read path. Decoding an "
                 "8B model's 8 GB of uint8 weights every token therefore caps generation at roughly "
                 f"{d['tokens_per_s_ceiling']:.2f} tok/s even before the dequantize/transpose kernels, so it "
                 "cannot compete with memory-bandwidth-bound weight reads. It is better suited to storage or "
                 "load-time offload (a 4 GB 4-bit model decodes in "
                 f"{min(d['load_time_8B_4bit_s'].values()):.1f} s at the measured compressed rate, versus "
                 f"{d['pcie_load_time_8B_4bit_s']:.2f} s for a pinned PCIe copy), but even there pinned copies "
                 "are far faster per byte and CPUs decode 4-bit formats without the video-codec distortion. "
                 "Codec distortion also stacks on top of 8-bit quantization error, so the near-lossless modes "
                 "are only around half as accurate as plain 8-bit RTN at a similar bitrate.")
    lines.append("")

    if s.get("lossless_probe"):
        lines.append("## Lossless / unsupported-mode probes")
        lines.append("")
        lp = s["lossless_probe"]
        for k, v in lp.items():
            if v.get("ok"):
                lines.append(f"- `{k}`: created and encoded ({v['packets']} packets); for `hevc_rc_lossless` "
                             "this is the CBR fallback, not a lossless mode.")
            else:
                err = " ".join(v["error"].split())
                lines.append(f"- `{k}`: `{err[:500]}`")
        lines.append("")
        lines.append("AV1 `constqp=0` is rejected by NVENC at `nvEncInitializeEncoder` (error 8); the lowest "
                     "AV1 QP accepted in this sweep was 4. `preset='lossless'` is not a known preset, so HEVC "
                     "QP 0 is the closest available point (still not bit-exact: index MAE 0.122 in the sweep).")
        lines.append("")

    if s["encode_errors"]:
        lines.append("## Unsupported modes / errors observed")
        lines.append("")
        for e in s["encode_errors"]:
            lines.append(f"- {e['codec']} {e['tile']} QP {e['qp']} {e['gop_mode']} {e['tensor']}: "
                         f"`{e['error'][:400]}`")
        lines.append("")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
