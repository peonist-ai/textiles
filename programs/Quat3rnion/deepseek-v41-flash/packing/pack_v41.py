#!/usr/bin/env python3
"""Repack a DeepSeek-V4.1-Flash 1.65bpw hybrid GGUF (1MAD13 + VQ12 + Q4_K + FP8_32X32 + DSpark)
into Loom-ready safetensors shards for programs/Quat3rnion/deepseek-v41-flash.

Also exposes pure-NumPy reference decoders (1MAD13, VQ12, Q4_K, FP8_32X32, FP4 cache,
HC4 Sinkhorn, sqrtsoftplus router, Engram gate) used by GPU unit tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

# ---- Architectural constants (DeepSeek-V4.1-Flash-1214) ----
VOCAB_SIZE = 129280
HIDDEN = 5120
MOE_INTER = 2304
N_LAYERS = 40
N_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA_RANK = 1280
O_LORA_RANK = 1024
O_GROUPS = 8
N_EXPERTS = 384
N_ROUTES = 6
N_DRAFT_STAGES = 3
N_DRAFT_EXPERTS = 128
N_DRAFT_ROUTES = 3
MARKOV_RANK = 256
HC_MULT = 4
HC_SINKHORN_ITERS = 20
HC_EPS = 1e-6
RMS_EPS = 1e-20
SWIGLU_CLAMP = 10.0
ROUTER_SCALE = 1.5

# Trellis 1MAD13 constants (QTIP Section 3.1.1 / halo/trellis_mad.h)
TRELLIS_MAD_K_BITS = 0x3BDDB447
TRELLIS_MAD_K = struct.unpack("<f", struct.pack("<I", TRELLIS_MAD_K_BITS))[0]
TRELLIS_MAD_A = 34038481
TRELLIS_MAD_B = 76625530

# FP4 E2M1 magnitudes
FP4_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_F32 = 0
GGUF_TYPE_F16 = 1
GGUF_TYPE_Q4_K = 12
GGUF_TYPE_I32 = 26
GGUF_TYPE_I64 = 27
GGUF_TYPE_BF16 = 30
GGUF_TYPE_VQBLOB = 42
GGUF_TYPE_FP8_32X32 = 44


# ---- Exact reference math ----

def round_bf16(x: np.ndarray) -> np.ndarray:
    """RNE float32 -> bf16 -> float32 matching v41_bf16 / haloinfer_nd_bf16."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    finite = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    u[finite] += np.uint32(0x7FFF) + ((u[finite] >> np.uint32(16)) & np.uint32(1))
    return (u & np.uint32(0xFFFF0000)).view(np.float32)


def e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
    """Exact E4M3FN byte -> float32 decode."""
    u = np.asarray(codes, dtype=np.uint32)
    sign = np.where((u & 128) != 0, -1.0, 1.0).astype(np.float32)
    e = (u >> 3) & 15
    m = u & 7
    val = np.where(
        e == 0,
        m.astype(np.float32) * np.float32(2.0 ** -9),
        (8.0 + m.astype(np.float32)) * np.ldexp(np.ones_like(e, dtype=np.float32), e.astype(np.int32) - 10),
    )
    val = np.where((e == 15) & (m == 7), np.float32(np.nan), val)
    return sign * val


def e4m3fn_to_f16_bits(codes: np.ndarray) -> np.ndarray:
    """Exact E4M3FN byte -> IEEE FP16 uint16 (matches halo_vq_expand_codebook)."""
    sub = np.array([0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300], dtype=np.uint16)
    u = np.asarray(codes, dtype=np.uint16)
    e = (u >> 3) & 15
    m = u & 7
    mag = np.where(
        e == 0,
        sub[m],
        np.where((e == 15) & (m == 7), np.uint16(0x7E00), ((e + 8) << 10) | (m << 7)),
    )
    return (((u & 128) << 8) | mag).astype(np.uint16)


def e8m0_to_f32(scales: np.ndarray) -> np.ndarray:
    """Exact E8M0 scale byte -> float32 (type 44 rule: 255 -> NaN, 0 -> 2^-127)."""
    s = np.asarray(scales, dtype=np.uint32)
    bits = np.where(s == 255, np.uint32(0x7FC00000), np.where(s == 0, np.uint32(0x00400000), s << np.uint32(23)))
    return bits.view(np.float32)


def trellis_xorshift32(state: int) -> int:
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def trellis_map(seed: int, cols: int) -> np.ndarray:
    """Exact halo_trellis_map: descending Fisher-Yates + sign flip."""
    m = np.arange(1, cols + 1, dtype=np.int32)
    s = seed & 0xFFFFFFFF
    for i in range(cols - 1, 0, -1):
        s = trellis_xorshift32(s)
        j = s % (i + 1)
        m[i], m[j] = m[j], m[i]
    for i in range(cols):
        s = trellis_xorshift32(s)
        if (s & 1) == 0:
            m[i] = -m[i]
    return m


def trellis_1mad_int(state: np.ndarray) -> np.ndarray:
    """Exact halo_trellis_mad_integer: z = s*A + B (mod 2^32), sum(bytes(z)) - 510."""
    s = np.asarray(state, dtype=np.uint64)
    z = (s * np.uint64(TRELLIS_MAD_A) + np.uint64(TRELLIS_MAD_B)) & np.uint64(0xFFFFFFFF)
    b0 = z & 255
    b1 = (z >> 8) & 255
    b2 = (z >> 16) & 255
    b3 = (z >> 24) & 255
    return (b0 + b1 + b2 + b3).astype(np.int32) - np.int32(510)


def trellis_decode_row_1mad13(stream_u32: np.ndarray, gain_f16: float, cols: int) -> np.ndarray:
    """Decode one Trellis 1MAD13 row (bits=13, dim=1) matching halo_trellis_detail::state<13,1>."""
    words = np.asarray(stream_u32, dtype=np.uint32)
    t = np.arange(cols, dtype=np.uint32)
    end = ((t + 1) * 13) // 8
    widx = (end - 1) // 32
    shift = (32 - (end & 31)) & 31
    prev = np.where(widx > 0, words[np.maximum(widx, 1) - 1], np.uint32(0))
    cur = words[widx]
    comb = (prev.astype(np.uint64) << np.uint64(32)) | cur.astype(np.uint64)
    states = ((comb >> shift.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint32)
    y = trellis_1mad_int(states).astype(np.float32)
    return y * np.float32(gain_f16) * np.float32(TRELLIS_MAD_K)


def trellis_prep_ref(x: np.ndarray, tmap: np.ndarray, inv_scale: np.ndarray, block: int) -> np.ndarray:
    """Exact halo_trellis_detail::prep (permute + sign + inv_scale + normalized block WHT)."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    src_idx = np.abs(tmap) - 1
    sgn = np.where(tmap < 0, -1.0, 1.0).astype(np.float32)
    v = x[:, src_idx] * sgn[None, :] * inv_scale[None, :]
    v = v.reshape(rows, cols // block, block).copy()
    step = 1
    while step < block:
        v = v.reshape(rows, cols // block, block // (2 * step), 2, step)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        v = v.reshape(rows, cols // block, block)
        step *= 2
    norm = np.float32(1.0 / math.sqrt(block))
    return (v * norm).reshape(rows, cols)


def vq12_decode_matrix(indices_u8: np.ndarray, gains_f16: np.ndarray, codebook_f16: np.ndarray, cols: int) -> np.ndarray:
    """Decode VQ12 matrix [rows, cols] from packed 12-bit indices + F16 gains + F16 codebook [4096, 8]."""
    rows = indices_u8.shape[0]
    groups = cols // 8
    cb = codebook_f16.astype(np.float32)
    g = np.arange(groups, dtype=np.int64)
    byte = g + (g // 2)
    b0 = indices_u8[:, byte].astype(np.uint32)
    b1 = indices_u8[:, byte + 1].astype(np.uint32)
    raw = (b0 | (b1 << 8)) >> ((g & 1) * 4)
    idx = raw & 4095
    w = cb[idx].reshape(rows, cols)
    return w * gains_f16.astype(np.float32)[:, None]


def q4k_decode_matrix(raw_u8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Exact Q4_K decode [rows, cols] matching haloinfer_nd_weight(type=12)."""
    n_blk = cols // 256
    b = raw_u8.reshape(rows, n_blk, 144)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    dmin = b[:, :, 2:4].copy().view(np.float16).astype(np.float32)[..., 0]
    sc = b[:, :, 4:16].astype(np.uint32)
    qs = b[:, :, 16:144]
    out = np.empty((rows, n_blk, 8, 32), dtype=np.float32)
    for j in range(8):
        if j < 4:
            scale = sc[:, :, j] & 63
            mn = sc[:, :, j + 4] & 63
        else:
            scale = (sc[:, :, j + 4] & 15) | ((sc[:, :, j - 4] >> 6) << 4)
            mn = (sc[:, :, j + 4] >> 4) | ((sc[:, :, j] >> 6) << 4)
        q = (qs[:, :, (j // 2) * 32 : (j // 2 + 1) * 32] >> (4 * (j & 1))) & 15
        dj = (d * scale.astype(np.float32))[:, :, None]
        mj = (dmin * mn.astype(np.float32))[:, :, None]
        out[:, :, j, :] = dj * q.astype(np.float32) - mj
    return out.reshape(rows, cols)


def fp8_32x32_decode_matrix(codes_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Exact FP8_32X32 decode [R, C]."""
    r, c = codes_u8.shape
    w = e4m3fn_to_f32(codes_u8)
    s = e8m0_to_f32(scales_u8)
    s_exp = np.repeat(np.repeat(s, 32, axis=0), 32, axis=1)
    return w * s_exp


# ---- Safetensors writer ----

class SafetensorsWriter:
    """Append tensors to a shard as they arrive, so RAM holds one source tensor or blob at a time."""

    RESERVED_HEADER = 1 << 20  # space-padded JSON; the largest shard needs about 120 KiB

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.partial = path.with_name(path.name + ".partial")
        self.file = open(self.partial, "wb")
        self.file.seek(8 + self.RESERVED_HEADER)
        self.header: Dict[str, object] = {}
        self.offset = 0

    def update(self, tensors: Dict[str, Tuple[np.ndarray, str]]) -> None:
        for name, (arr, dtype) in tensors.items():
            end = self.offset + arr.nbytes
            self.header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [self.offset, end]}
            self.offset = end
            self.file.write(np.ascontiguousarray(arr))

    def close(self) -> None:
        hdr = json.dumps(self.header, separators=(",", ":")).encode("utf-8")
        assert len(hdr) <= self.RESERVED_HEADER
        self.file.seek(0)
        self.file.write(struct.pack("<Q", self.RESERVED_HEADER))
        self.file.write(hdr.ljust(self.RESERVED_HEADER, b" "))
        self.file.close()
        self.partial.replace(self.path)


# ---- Engram row tables (official source shards, not part of the GGUF) ----

ENGRAM_SHARDS = {1: 47, 14: 48}  # layer -> model-000NN-of-00048.safetensors


def _read_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def _engram_plane(header: Dict[str, dict], layer: int, part: str, dtype: str, width: int) -> Tuple[int, int]:
    """Return (rows, offset in the data section) of one source Engram plane."""
    suffix = f"layers.{layer}.engram.embed.{part}"
    found = [v for k, v in header.items() if k == suffix or k.endswith("." + suffix)]
    if len(found) != 1:
        raise ValueError(f"Expected one {suffix} tensor, found {len(found)}")
    shape, (begin, end) = found[0]["shape"], found[0]["data_offsets"]
    if found[0]["dtype"] != dtype or len(shape) != 2 or shape[1] != width or end - begin != shape[0] * width:
        raise ValueError(f"{suffix}: expected {dtype} [rows, {width}], got {found[0]}")
    return shape[0], begin


def _read_exact(f, offset: int, out: np.ndarray) -> None:
    f.seek(offset)
    if f.readinto(out) != out.nbytes:
        raise ValueError(f"Truncated source shard {f.name}")


def prepare_engram(source_dir: Path, out_dir: Path, chunk_rows: int = 1 << 18) -> None:
    """Interleave the split Engram planes into parameter/engram_{1,14}.safetensors (264-byte rows).

    A complete output is kept, and an interrupted .partial resumes. RAM holds about two chunks.
    """
    out_dir = Path(out_dir)
    (out_dir / "parameter").mkdir(parents=True, exist_ok=True)
    for layer, shard in ENGRAM_SHARDS.items():
        source = Path(source_dir) / f"model-{shard:05d}-of-00048.safetensors"
        base, header = _read_safetensors_header(source)
        rows, weight_at = _engram_plane(header, layer, "weight", "F8_E4M3", 256)
        scale_rows, scale_at = _engram_plane(header, layer, "scale", "F8_E8M0", 8)
        if rows != scale_rows:
            raise ValueError(f"Layer {layer}: {rows} weight rows but {scale_rows} scale rows")

        # __metadata__ ties a finished or partial output to the source it came from.
        stat = source.stat()
        origin = {"source": source.name, "source_bytes": str(stat.st_size),
                  "source_mtime_ns": str(stat.st_mtime_ns), "source_inode": f"{stat.st_dev}:{stat.st_ino}",
                  "weight_offset": str(base + weight_at), "scale_offset": str(base + scale_at)}
        entry = {"dtype": "U8", "shape": [rows, 264], "data_offsets": [0, rows * 264]}
        hdr = json.dumps({"__metadata__": origin, f"blk.{layer}.engram_rows": entry}).encode("utf-8")
        prefix = struct.pack("<Q", 4088) + hdr.ljust(4088, b" ")
        size = len(prefix) + rows * 264

        def started(path: Path) -> bool:
            if not path.exists():
                return False
            with open(path, "rb") as f:
                return f.read(len(prefix)) == prefix

        target = out_dir / "parameter" / f"engram_{layer}.safetensors"
        if started(target) and target.stat().st_size == size:
            continue
        partial = target.with_name(target.name + ".partial")
        done = 0
        if started(partial):
            # Redo the last chunk: a crash can leave its tail unwritten.
            done = max(0, min((partial.stat().st_size - len(prefix)) // 264, rows) - chunk_rows)
        with open(source, "rb") as src, open(partial, "r+b" if started(partial) else "wb") as dst:
            dst.write(prefix)
            dst.seek(len(prefix) + done * 264)
            dst.truncate()
            out = np.empty((chunk_rows, 264), dtype=np.uint8)
            for row in range(done, rows, chunk_rows):
                n = min(chunk_rows, rows - row)
                codes = np.empty((n, 256), dtype=np.uint8)
                scales = np.empty((n, 8), dtype=np.uint8)
                _read_exact(src, base + weight_at + row * 256, codes)
                _read_exact(src, base + scale_at + row * 8, scales)
                out[:n, :256] = codes
                out[:n, 256:] = scales
                dst.write(out[:n])
                dst.flush()
                os.fdatasync(dst.fileno())
        partial.replace(target)
        print(f"wrote {target} ({rows} rows)")

    index_path = out_dir / "model.safetensors.index.json"
    if index_path.exists():
        _write_index(out_dir, json.loads(index_path.read_text(encoding="utf-8")))


def _write_index(out_dir: Path, index: dict) -> None:
    """Add any finished Engram files to the index, then replace it atomically."""
    for layer in ENGRAM_SHARDS:
        path = out_dir / "parameter" / f"engram_{layer}.safetensors"
        key = f"blk.{layer}.engram_rows"
        if path.exists() and key not in index["weight_map"]:
            begin, end = _read_safetensors_header(path)[1][key]["data_offsets"]
            index["weight_map"][key] = path.relative_to(out_dir).as_posix()
            index["metadata"]["total_size"] += end - begin
    target = out_dir / "model.safetensors.index.json"
    partial = target.with_suffix(".json.partial")
    partial.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(target)


# ---- Minimal GGUFv3 directory parser ----

def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f, vtype: int) -> None:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        f.seek(fixed[vtype], 1)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fixed:
            f.seek(fixed[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF metadata type {vtype}")


def parse_gguf(path: Path) -> Tuple[int, Dict[str, Tuple[Tuple[int, ...], int, int]]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Expected GGUF v2 or v3, got {ver}")
        align = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        data_start = (f.tell() + align - 1) // align * align
    return data_start, tensors


def unpack_trellis_blob(blob: bytes, layer: int) -> Dict[str, object]:
    """Unpack a DQTL v3 / DQM1 1MAD13 blob (384 experts x 3 projections) into flat GPU-ready tensors."""
    magic, ver, lid, n_exp = struct.unpack_from("<4sIII", blob, 0)
    assert magic == b"DQTL" and ver == 3 and lid == layer and n_exp == N_EXPERTS
    proj_specs = [
        ("gate", MOE_INTER, HIDDEN, 1040, 0),
        ("up", MOE_INTER, HIDDEN, 1040, 1),
        ("down", HIDDEN, MOE_INTER, 468, 2),
    ]
    out: Dict[str, object] = {}
    for pname, rows, cols, row_bytes, p in proj_specs:
        gains = np.empty((n_exp, rows), dtype=np.float16)
        streams = np.empty((n_exp, rows, row_bytes // 4), dtype=np.uint32)
        seed0 = None
        scale_base0 = None
        for e in range(n_exp):
            off = struct.unpack_from("<Q", blob, 16 + (e * 3 + p) * 8)[0]
            mm, bits, blk, r, c, seed, kbits, sbase = struct.unpack_from("<4sHHIIIIQ", blob, off)
            assert mm == b"DQM1" and bits == 13 and r == rows and c == cols and kbits == TRELLIS_MAD_K_BITS
            if seed0 is None:
                seed0, scale_base0 = seed, sbase
            g_off = off + 32
            s_off = g_off + rows * 2
            gains[e] = np.frombuffer(blob, dtype=np.float16, count=rows, offset=g_off)
            streams[e] = np.frombuffer(blob, dtype=np.uint32, count=rows * (row_bytes // 4), offset=s_off).reshape(
                rows, row_bytes // 4
            )
        tmap = trellis_map(seed0, cols)
        sc_off = scale_base0 + (HIDDEN * 2 if p == 2 else 0)
        f16_scales = np.frombuffer(blob, dtype=np.float16, count=cols, offset=sc_off).astype(np.float32)
        src_idx = np.abs(tmap) - 1
        inv_scale = (1.0 / f16_scales[src_idx]).astype(np.float32)
        prefix = f"blk.{layer}.moe.{pname}"
        out[f"{prefix}.gains"] = (gains, "F16")
        out[f"{prefix}.streams"] = (streams, "U32")
        out[f"{prefix}.map"] = (tmap, "I32")
        out[f"{prefix}.inv_scale"] = (inv_scale, "F32")
    return out


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """RNE float32 -> uint16 bf16."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    r = u + np.uint32(0x7FFF) + lsb
    return (r >> np.uint32(16)).astype(np.uint16)


def q4k_encode_matrix(w_f32: np.ndarray, chunk_rows: int = 512) -> np.ndarray:
    """Vectorized L2-optimal GGML Q4_K encoder -> [rows, (cols//256)*144] uint8."""
    rows, cols = w_f32.shape
    assert cols % 256 == 0, f"cols={cols} not divisible by 256"
    n_blk = cols // 256
    out = np.empty((rows, n_blk, 144), dtype=np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rc = r1 - r0
        x = np.asarray(w_f32[r0:r1], dtype=np.float32).reshape(rc, n_blk, 8, 32)
        xmin0 = np.minimum(0.0, x.min(axis=-1))
        xmax0 = np.maximum(0.0, x.max(axis=-1))
        best_err = np.full((rc, n_blk, 8), np.inf, dtype=np.float32)
        best_sc = np.zeros((rc, n_blk, 8), dtype=np.float32)
        best_m = np.zeros((rc, n_blk, 8), dtype=np.float32)
        x_sum = x.sum(axis=-1)
        for alpha in (1.00, 0.94, 0.88, 0.82, 0.76):
            xmin = xmin0 * alpha
            xmax = xmax0 * alpha
            rng_x = xmax - xmin
            inv_step = np.where(rng_x > 0.0, 15.0 / np.where(rng_x > 0.0, rng_x, 1.0), 0.0)
            q = np.clip(np.rint((x - xmin[..., None]) * inv_step[..., None]), 0.0, 15.0)
            sq = q.sum(axis=-1)
            sq2 = (q * q).sum(axis=-1)
            sqx = (q * x).sum(axis=-1)
            det = 32.0 * sq2 - sq * sq
            safe_det = np.where(det > 1e-12, det, 1.0)
            sc = np.maximum(np.where(det > 1e-12, (32.0 * sqx - sq * x_sum) / safe_det, 0.0), 0.0)
            m = np.maximum((sc * sq - x_sum) / 32.0, 0.0)
            rec = sc[..., None] * q - m[..., None]
            err = ((rec - x) ** 2).sum(axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_sc = np.where(better, sc, best_sc)
            best_m = np.where(better, m, best_m)

        d_f16 = (best_sc.max(axis=-1) / np.float32(63.0)).astype(np.float16)
        dmin_f16 = (best_m.max(axis=-1) / np.float32(63.0)).astype(np.float16)
        d_eff = d_f16.astype(np.float32)[..., None]
        dmin_eff = dmin_f16.astype(np.float32)[..., None]
        inv_d = np.where(d_eff > 0.0, 1.0 / np.where(d_eff > 0.0, d_eff, 1.0), 0.0)
        inv_dm = np.where(dmin_eff > 0.0, 1.0 / np.where(dmin_eff > 0.0, dmin_eff, 1.0), 0.0)
        isc = np.clip(np.rint(best_sc * inv_d), 0, 63).astype(np.uint8)
        im = np.clip(np.rint(best_m * inv_dm), 0, 63).astype(np.uint8)
        dj = d_eff * isc.astype(np.float32)
        mj = dmin_eff * im.astype(np.float32)
        inv_dj = np.where(dj > 0.0, 1.0 / np.where(dj > 0.0, dj, 1.0), 0.0)
        q = np.clip(np.rint((x + mj[..., None]) * inv_dj[..., None]), 0, 15).astype(np.uint8)

        blk_out = out[r0:r1]
        blk_out[:, :, 0:2] = d_f16.view(np.uint8).reshape(rc, n_blk, 2)
        blk_out[:, :, 2:4] = dmin_f16.view(np.uint8).reshape(rc, n_blk, 2)
        blk_out[:, :, 4:8] = (isc[:, :, 0:4] & 63) | ((isc[:, :, 4:8] >> 4) << 6)
        blk_out[:, :, 8:12] = (im[:, :, 0:4] & 63) | ((im[:, :, 4:8] >> 4) << 6)
        blk_out[:, :, 12:16] = (isc[:, :, 4:8] & 15) | ((im[:, :, 4:8] & 15) << 4)
        for g in range(4):
            blk_out[:, :, 16 + g * 32 : 16 + (g + 1) * 32] = q[:, :, 2 * g, :] | (q[:, :, 2 * g + 1, :] << 4)
    return out.reshape(rows, n_blk * 144)


def unpack_vq13_i8_blob(blob: bytes, layer: int) -> Dict[str, object]:
    """Unpack a DQVL v3 / DQV3 VQ13 (nc=8192, flags=3, bw=12) blob into:
      - 64 KiB signed INT8 codebook [8192, 8] (fits 100% in gfx1151 LDS)
      - F16 row gains with (amax / 127) folded in
      - Interleaved 52-byte superblocks (12 u32 low12 + 1 u32 high4B per 256 weights = 1.625 bpw).
    """
    magic, ver, _lid, n_exp = struct.unpack_from("<4sIII", blob, 0)
    assert magic == b"DQVL" and ver == 3 and n_exp == N_EXPERTS
    off0 = struct.unpack_from("<Q", blob, 16)[0]
    mm, vw, nc, _r, _c, flags, bw, cb_off = struct.unpack_from("<4sHHIIIIQ", blob, off0)
    assert mm == b"DQV3" and vw == 8 and nc == 8192 and flags == 3 and bw == 12
    cb_u8 = np.frombuffer(blob, dtype=np.uint8, count=8192 * 8, offset=cb_off)
    cb_f32 = e4m3fn_to_f32(cb_u8).reshape(8192, 8)
    amax = float(np.abs(cb_f32).max())
    sc = np.float32(amax / 127.0)
    cb_i8 = np.clip(np.rint(cb_f32 / sc), -127, 127).astype(np.int8)

    prefix_base = f"blk.{layer}.moe"
    out: Dict[str, object] = {f"{prefix_base}.codebook": (cb_i8, "I8")}
    for pname, rows, cols, idx_stride, n_sb, p in [
        ("gate", MOE_INTER, HIDDEN, 960, 20, 0),
        ("up", MOE_INTER, HIDDEN, 960, 20, 1),
        ("down", HIDDEN, MOE_INTER, 432, 9, 2),
    ]:
        gains = np.empty((N_EXPERTS, rows), dtype=np.float16)
        packed = np.empty((N_EXPERTS, rows, n_sb, 13), dtype=np.uint32)
        for e in range(N_EXPERTS):
            off = struct.unpack_from("<Q", blob, 16 + (e * 3 + p) * 8)[0]
            g_off = off + 32
            i_off = g_off + rows * 2
            h_off = i_off + rows * idx_stride
            g_f32 = np.frombuffer(blob, dtype=np.float16, count=rows, offset=g_off).astype(np.float32)
            gains[e] = (g_f32 * sc).astype(np.float16)
            packed[e, :, :, 0:12] = np.frombuffer(blob, dtype=np.uint32, count=rows * n_sb * 12, offset=i_off).reshape(rows, n_sb, 12)
            packed[e, :, :, 12:13] = np.frombuffer(blob, dtype=np.uint32, count=rows * n_sb, offset=h_off).reshape(rows, n_sb, 1)
        out[f"{prefix_base}.{pname}.gains"] = (gains, "F16")
        out[f"{prefix_base}.{pname}.indices"] = (packed.view(np.uint8).reshape(N_EXPERTS, rows, n_sb * 52), "U8")
    return out


def unpack_vq12_blob(blob: bytes, prefix_base: str, expected_experts: int) -> Dict[str, object]:
    """Unpack a DQVL v3 / DQV3 VQ12 blob into pre-expanded F16 codebook + F16 gains + packed U8 indices."""
    magic, ver, _lid, n_exp = struct.unpack_from("<4sIII", blob, 0)
    assert magic == b"DQVL" and ver == 3 and n_exp == expected_experts
    off0 = struct.unpack_from("<Q", blob, 16)[0]
    mm, vw, nc, _r, _c, flags, bw, cb_off = struct.unpack_from("<4sHHIIIIQ", blob, off0)
    assert mm == b"DQV3" and vw == 8 and nc == 4096 and flags == 1 and bw == 12
    cb_u8 = np.frombuffer(blob, dtype=np.uint8, count=4096 * 8, offset=cb_off)
    cb_f16 = e4m3fn_to_f16_bits(cb_u8).view(np.float16).reshape(4096, 8)

    out: Dict[str, object] = {f"{prefix_base}.codebook": (cb_f16, "F16")}
    for pname, rows, cols, stride, p in [
        ("gate", MOE_INTER, HIDDEN, 960, 0),
        ("up", MOE_INTER, HIDDEN, 960, 1),
        ("down", HIDDEN, MOE_INTER, 432, 2),
    ]:
        gains = np.empty((n_exp, rows), dtype=np.float16)
        indices = np.empty((n_exp, rows, stride), dtype=np.uint8)
        for e in range(n_exp):
            off = struct.unpack_from("<Q", blob, 16 + (e * 3 + p) * 8)[0]
            g_off = off + 32
            i_off = g_off + rows * 2
            gains[e] = np.frombuffer(blob, dtype=np.float16, count=rows, offset=g_off)
            indices[e] = np.frombuffer(blob, dtype=np.uint8, count=rows * stride, offset=i_off).reshape(rows, stride)
        out[f"{prefix_base}.{pname}.gains"] = (gains, "F16")
        out[f"{prefix_base}.{pname}.indices"] = (indices, "U8")
    return out


def pack_gguf_to_loom(gguf_path: Path, out_dir: Path, engram_source: Optional[Path] = None) -> None:
    """Convert DeepSeek-V4.1-Flash-1mad13-vq12-mtpnative.gguf into Loom safetensors shards."""
    if engram_source is not None:
        prepare_engram(engram_source, out_dir)
    data_start, tensors = parse_gguf(gguf_path)
    names = [
        "io.safetensors",
        "dense.safetensors",
        "routed_1mad13_00_06.safetensors",
        "routed_1mad13_07_13.safetensors",
        "routed_vq12_14_26.safetensors",
        "routed_vq12_27_39.safetensors",
        "mtp.safetensors",
    ]
    shards: Dict[str, SafetensorsWriter] = {}

    def shard(name: str) -> SafetensorsWriter:
        assert name in names
        if name not in shards:
            shards[name] = SafetensorsWriter(out_dir / "parameter" / name)
        return shards[name]

    def tensor_nbytes(dims: Tuple[int, ...], ttype: int) -> int:
        elems = math.prod(dims)
        if ttype == GGUF_TYPE_F32 or ttype == GGUF_TYPE_I32:
            return elems * 4
        if ttype == GGUF_TYPE_F16 or ttype == GGUF_TYPE_BF16:
            return elems * 2
        if ttype == GGUF_TYPE_I64:
            return elems * 8
        if ttype == GGUF_TYPE_Q4_K:
            return (elems // 256) * 144
        if ttype == GGUF_TYPE_VQBLOB:
            return elems
        if ttype == GGUF_TYPE_FP8_32X32:
            cols, rows = dims[0], dims[1]
            return rows * cols + (rows // 32) * (cols // 32)
        raise ValueError(f"Unsupported GGUF type {ttype}")

    with open(gguf_path, "rb") as f:
        for name, (dims, ttype, rel_off) in tensors.items():
            f.seek(data_start + rel_off)
            nbytes = tensor_nbytes(dims, ttype)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"Truncated tensor {name}: {len(raw)} of {nbytes} bytes")
            if ttype == GGUF_TYPE_VQBLOB:
                if name.startswith("blk."):
                    layer = int(name.split(".")[1])
                    if layer < 14:
                        dst = "routed_1mad13_00_06.safetensors" if layer < 7 else "routed_1mad13_07_13.safetensors"
                        if raw[:4] != b"DQVL":
                            raise ValueError(
                                f"Layer {layer} tensor {name} has magic {raw[:4]!r}, expected b'DQVL' "
                                "(VQ13 container from Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF "
                                "vq8sh14-q4k-mtpnative). Trellis DQTL blobs are not consumed by the "
                                "shipped VQ13-INT8 Loom kernels."
                            )
                        shard(dst).update(unpack_vq13_i8_blob(raw, layer))
                    else:
                        dst = "routed_vq12_14_26.safetensors" if layer < 27 else "routed_vq12_27_39.safetensors"
                        shard(dst).update(unpack_vq12_blob(raw, f"blk.{layer}.moe", N_EXPERTS))
                else:
                    stage = int(name.split(".")[1])
                    shard("mtp.safetensors").update(unpack_vq12_blob(raw, f"mtp.{stage}.moe", N_DRAFT_EXPERTS))
                continue

            if name.startswith("mtp."):
                dst = "mtp.safetensors"
            elif name.startswith("blk."):
                dst = "dense.safetensors"
            else:
                dst = "io.safetensors"

            if ttype == GGUF_TYPE_FP8_32X32:
                cols, rows = dims[0], dims[1]
                codes = np.frombuffer(raw, dtype=np.uint8, count=rows * cols).reshape(rows, cols)
                scales = np.frombuffer(raw, dtype=np.uint8, count=(rows // 32) * (cols // 32), offset=rows * cols).reshape(
                    rows // 32, cols // 32
                )
                w_f32 = fp8_32x32_decode_matrix(codes, scales)
                shard(dst).update({name: (q4k_encode_matrix(w_f32), "U8")})
            elif ttype == GGUF_TYPE_Q4_K:
                shard(dst).update({name: (np.frombuffer(raw, dtype=np.uint8), "U8")})
            elif ttype == GGUF_TYPE_F32 and (name.endswith(".hc_attn_fn.weight") or name.endswith(".hc_ffn_fn.weight")):
                arr = np.frombuffer(raw, dtype=np.float32).reshape(tuple(reversed(dims)))
                shard(dst).update({name: (f32_to_bf16_u16(arr), "BF16")})
            else:
                dtype, kind = {
                    GGUF_TYPE_F32: (np.float32, "F32"),
                    GGUF_TYPE_F16: (np.float16, "F16"),
                    GGUF_TYPE_BF16: (np.uint16, "BF16"),
                    GGUF_TYPE_I32: (np.int32, "I32"),
                    GGUF_TYPE_I64: (np.int64, "I64"),
                }[ttype]
                shard(dst).update({name: (np.frombuffer(raw, dtype=dtype).reshape(tuple(reversed(dims))), kind)})

    for writer in shards.values():
        writer.close()
        print(f"wrote {writer.path} ({len(writer.header)} tensors)")

    index = {
        "metadata": {"total_size": sum(w.offset for w in shards.values())},
        "weight_map": {
            key: w.path.relative_to(out_dir).as_posix()
            for w in shards.values()
            for key in w.header
        },
    }
    _write_index(out_dir, index)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack DeepSeek-V4.1-Flash 1.65bpw GGUF to Loom safetensors")
    ap.add_argument("gguf", type=Path, help="Input DeepSeek-V4.1-Flash-1mad13-vq12-mtpnative.gguf")
    ap.add_argument("out_dir", type=Path, help="Output package directory (writes parameter/*.safetensors)")
    ap.add_argument("--engram-source", type=Path, metavar="HF_CHECKPOINT_DIR",
                    help="Official checkpoint directory with source shards 47 and 48 (Engram tables)")
    args = ap.parse_args()
    pack_gguf_to_loom(args.gguf, args.out_dir, args.engram_source)


if __name__ == "__main__":
    main()
