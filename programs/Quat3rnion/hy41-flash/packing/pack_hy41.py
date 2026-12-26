#!/usr/bin/env python3
"""Pack tencent/Hy4.1-flash (BF16) or tencent/Hy4.1-flash-INT4 into Loom 0.3.0 safetensors shards
for programs/Quat3rnion/hy41-flash.

Supports:
  1. Direct lossless repack of tencent/Hy4.1-flash-INT4 (INT4-g128 routed experts,
     FP8-128x128 attention q_b/gate/o_proj on layers 1..41, BF16 dense/norms/embed/lm_head).
  2. Quantization from BF16 tencent/Hy4.1-flash into the exact same INT4-g128 + FP8-128x128 schema.
  3. Zero-copy hardlinking (or copying with --copy-engram) of the 4 single-tensor file-backed
     Engram BF16 tables (layers 1, 11, 21, 31).

Also exposes pure-NumPy reference implementations used by GPU kernel verification tests.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---- Hy4.1-Flash architectural constants ----
VOCAB_SIZE = 120832
HIDDEN = 3072
HC_MULT = 4
N_LAYERS = 42
DENSE_INTER = 13824
MOE_INTER = 1536
ROUTED_DIM = 1536
N_EXPERTS = 512
TOPK = 16
Q_LORA_RANK = 1024
KV_LORA_RANK = 512
QK_NOPE = 192
QK_ROPE = 64
V_HEAD_DIM = 256
DSA_HEADS = 32
SWA_HEADS = 64
SWA_WINDOW = 512
INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_RATIO = 4
INDEX_GROUPS = 512
ENGRAM_LAYERS = (1, 11, 21, 31)
ENGRAM_HEADS_TOTAL = 16  # 2 n-gram orders (2, 3) x 8 heads
ENGRAM_HEAD_DIM = 96
ENGRAM_PAD_ID = 120002
RMS_EPS = 1e-5
HC_EPS = 1e-6
HC_MAG = 2.0
ROUTED_SCALE = 3.998
SWIGLU_LIMIT = 10.0

DSA_LAYERS = frozenset({0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41})

EXPERT_SHARD_RANGES = (
    ("experts_01_10.safetensors", range(1, 11)),
    ("experts_11_20.safetensors", range(11, 21)),
    ("experts_21_30.safetensors", range(21, 31)),
    ("experts_31_41.safetensors", range(31, 42)),
)


# ---- Exact BF16 / FP8 / INT4 codecs & NumPy reference math ----

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    finite = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    u[finite] += np.uint32(0x7FFF) + ((u[finite] >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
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


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> E4M3FN uint8 (saturating at +-448)."""
    arr = np.asarray(x, dtype=np.float32)
    sign = (arr.view(np.uint32) >> np.uint32(31)).astype(np.uint8) << np.uint8(7)
    mag = np.minimum(np.abs(arr), np.float32(448.0))
    # Build LUT-free exact RN-even encoding:
    out = np.zeros(arr.shape, dtype=np.uint8)
    sub = mag < np.float32(2.0 ** -6)
    if np.any(sub):
        q = np.rint(mag[sub] * np.float32(2.0 ** 9)).astype(np.int32)
        q = np.clip(q, 0, 8)
        out[sub] = q.astype(np.uint8)  # q==8 cleanly becomes e=1, m=0 -> 0x08!
    norm = ~sub
    if np.any(norm):
        v = mag[norm]
        mant, exp = np.frexp(v)  # v = mant * 2^exp, mant in [0.5, 1.0)
        # mant * 16 in [8, 16), round to integer in [8, 16]
        q = np.rint(mant * np.float32(16.0)).astype(np.int32)
        carry = q == 16
        q = np.where(carry, 8, q)
        exp = np.where(carry, exp + 1, exp)
        e_field = np.clip(exp + 6, 1, 15)
        m_field = np.where((e_field == 15) & (q - 8 == 7), 6, q - 8)
        out[norm] = ((e_field << 3) | m_field).astype(np.uint8)
    return (sign | out).astype(np.uint8)


def quantize_int4_g128(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-128 INT4 quantization matching compressed-tensors pack-quantized format.

    Input shape: [..., K] with K % 128 == 0.
    Returns:
      packed: int32 [..., K // 8] (8 unsigned 4-bit nibbles (q + 8) per int32, little-endian)
      scales: uint16 (BF16) [..., K // 128]
    """
    orig = w_f32.shape
    assert orig[-1] % 128 == 0
    k = orig[-1]
    g = w_f32.reshape(*orig[:-1], k // 128, 128)
    amax = np.max(np.abs(g), axis=-1)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    scale_bf16 = f32_to_bf16_u16(scale_f32)
    scale_q = bf16_u16_to_f32(scale_bf16)
    inv = np.where(scale_q > 0.0, np.float32(1.0) / scale_q, np.float32(0.0))
    q = np.clip(np.rint(g * inv[..., None]).astype(np.int32), -8, 7)
    u4 = (q + 8).astype(np.uint32).reshape(*orig[:-1], k // 8, 8)
    packed = np.zeros(orig[:-1] + (k // 8,), dtype=np.uint32)
    for b in range(8):
        packed |= u4[..., b] << np.uint32(4 * b)
    return packed.view(np.int32), scale_bf16


def dequantize_int4_g128(packed_i32: np.ndarray, scales_bf16: np.ndarray) -> np.ndarray:
    u = packed_i32.view(np.uint32)
    orig = u.shape[:-1]
    k8 = u.shape[-1]
    nib = np.empty(orig + (k8, 8), dtype=np.float32)
    for b in range(8):
        nib[..., b] = (((u >> np.uint32(4 * b)) & np.uint32(0xF)).astype(np.int32) - 8).astype(np.float32)
    w = nib.reshape(*orig, k8 // 16, 128)
    sc = bf16_u16_to_f32(scales_bf16)
    return (w * sc[..., None]).reshape(*orig, k8 * 8)


def quantize_fp8_128x128(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric block-128x128 FP8_E4M3 quantization matching compressed-tensors float-quantized."""
    m, k = w_f32.shape
    assert m % 128 == 0 and k % 128 == 0
    blk = w_f32.reshape(m // 128, 128, k // 128, 128)
    amax = np.max(np.abs(blk), axis=(1, 3))
    scale_f32 = np.where(amax > 0.0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    scale_bf16 = f32_to_bf16_u16(scale_f32)
    scale_q = bf16_u16_to_f32(scale_bf16)
    inv = np.where(scale_q > 0.0, np.float32(1.0) / scale_q, np.float32(0.0))
    codes = f32_to_e4m3fn(blk * inv[:, None, :, None]).reshape(m, k)
    return codes, scale_bf16


def quantize_fp8_g128(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row group-128 FP8_E4M3 quantization (used for attn_kv_b [H*448, 512])."""
    orig = w_f32.shape
    assert orig[-1] % 128 == 0
    k = orig[-1]
    g = w_f32.reshape(-1, k // 128, 128)
    amax = np.max(np.abs(g), axis=-1)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    scale_bf16 = f32_to_bf16_u16(scale_f32)
    scale_q = bf16_u16_to_f32(scale_bf16)
    inv = np.where(scale_q > 0.0, np.float32(1.0) / scale_q, np.float32(0.0))
    codes = f32_to_e4m3fn(g * inv[..., None]).reshape(orig)
    return codes, scale_bf16.reshape(*orig[:-1], k // 128)


def quantize_q4_0_aligned(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 Q4_0 quantization (GGUF split-half nibble order, K % 512 == 0).

    Uses the exact nemochonk scale convention: d = dom / -8.0 (stored as F16),
    q = clip(rint(w / d), -8, 7) + 8 in [0..15].
    Returns:
      codes:  uint8   [M, K // 512, 32, 8]  (lane = blk*4 + part; bytes 0..3 = blk0, 4..7 = blk1)
      scales: float16 [M, K // 512, 8, 2]
    """
    m, k = w_f32.shape
    assert k % 512 == 0, f"Q4_0 aligned requires K % 512 == 0, got {k}"
    k512 = k // 512
    g = np.asarray(w_f32, dtype=np.float32).reshape(m, k512, 8, 2, 32)
    lo = g.min(axis=-1)
    hi = g.max(axis=-1)
    dom = np.where(-lo > hi, lo, hi)
    d_f16 = (dom / np.float32(-8.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    d_safe = np.where(d_f32 != 0.0, d_f32, np.float32(1.0))
    q = np.where(d_f32[..., None] != 0.0, np.clip(np.rint(g / d_safe[..., None]), -8.0, 7.0), 0.0)
    u4 = (q + 8.0).astype(np.uint8).reshape(m, k512, 8, 2, 2, 16)
    packed = (u4[..., 0, :] | (u4[..., 1, :] << np.uint8(4))).reshape(m, k512, 8, 2, 4, 4)
    codes = np.ascontiguousarray(packed.transpose(0, 1, 2, 4, 3, 5).reshape(m, k512, 32, 8))
    return codes, np.ascontiguousarray(d_f16)


def tile_bf16_n16(w_f32: np.ndarray) -> np.ndarray:
    """Pre-tile [M, K] weight into [M // 16, K // 16, 16, 16] BF16 (u16) for 46 TF/s LDS WMMA."""
    m, k = w_f32.shape
    assert m % 16 == 0 and k % 16 == 0, f"n16 tile requires M,K % 16 == 0, got {m}x{k}"
    u16 = f32_to_bf16_u16(w_f32)
    return np.ascontiguousarray(u16.reshape(m // 16, 16, k // 16, 16).transpose(0, 2, 1, 3))


def tile_kv_b_bf16(w_f32: np.ndarray, n_heads: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split attn_kv_b [H*448, 512] into pre-tiled BF16 kv_b_k [H,32,12,16,16] and kv_b_v [H,16,32,16,16]."""
    w = w_f32.reshape(n_heads, 448, 512)
    k_nope = np.ascontiguousarray(w[:, :192, :].transpose(0, 2, 1))  # [H, 512, 192]
    v_proj = np.ascontiguousarray(w[:, 192:448, :])  # [H, 256, 512]
    k_pt = np.ascontiguousarray(f32_to_bf16_u16(k_nope).reshape(n_heads, 32, 16, 12, 16).transpose(0, 1, 3, 2, 4))
    v_pt = np.ascontiguousarray(f32_to_bf16_u16(v_proj).reshape(n_heads, 16, 16, 32, 16).transpose(0, 1, 3, 2, 4))
    return k_pt, v_pt


# ---- Exact 12-bit Viterbi LDS12-HT5 / HT4 Hadamard-Transform Trellis Codec ----

def make_ht12_codebook() -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 4096-entry exact inverse-CDF N(0,1) Gaussian codebook (f32 + f16)."""
    n_states = 4096
    qs = np.empty(n_states, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(n_states):
        u = (i + 0.5) / n_states
        lo, hi = -6.0, 6.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(-mid * inv_s2) < u:
                lo = mid
            else:
                hi = mid
        qs[i] = 0.5 * (lo + hi)
    perm = np.random.default_rng(0x517CC1B7).permutation(n_states)
    cb_f32 = np.ascontiguousarray(qs[perm].astype(np.float32))
    cb_f16 = np.ascontiguousarray(cb_f32.astype(np.float16))
    return cb_f32, cb_f16


def make_ht12_shared_signs() -> Tuple[np.ndarray, np.ndarray]:
    """Shared deterministic +-1 signs for 128-point (su128) and 64-point (su64) WHT."""
    su128 = np.random.default_rng(0x48543132).choice(np.array([-1.0, 1.0], dtype=np.float32), size=128)
    su64 = np.random.default_rng(0x48543036).choice(np.array([-1.0, 1.0], dtype=np.float32), size=64)
    return np.ascontiguousarray(su128), np.ascontiguousarray(su64)


def wht_block_np(x: np.ndarray, block: int) -> np.ndarray:
    orig = x.shape
    y = x.reshape(-1, block).astype(np.float64, copy=True)
    step = 1
    while step < block:
        y = y.reshape(-1, block // (2 * step), 2, step)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, block)
        step *= 2
    return (y * (1.0 / math.sqrt(block))).reshape(orig).astype(np.float32)


def pack_ht_msb_u32(codes_u8: np.ndarray, bits: int) -> np.ndarray:
    """Pack [..., K] symbol indices MSB-first into [..., K*bits//32] uint32."""
    orig = codes_u8.shape
    k = orig[-1]
    assert (k * bits) % 32 == 0
    flat = codes_u8.reshape(-1, k).astype(np.uint32)
    n = flat.shape[0]
    n_words = (k * bits) // 32
    mask = np.uint32((1 << bits) - 1)
    if bits == 4:
        g = (flat & mask).reshape(n, n_words, 8)
        words = np.zeros((n, n_words), dtype=np.uint32)
        for j in range(8):
            words |= g[:, :, j] << np.uint32(28 - 4 * j)
    else:
        assert k % 32 == 0
        n_blk = k // 32
        g = (flat & mask).reshape(n, n_blk, 32)
        w_blk = np.zeros((n, n_blk, bits), dtype=np.uint32)
        for j in range(32):
            b0 = j * bits
            w0 = b0 >> 5
            rem = b0 & 31
            sym = g[:, :, j]
            if rem + bits <= 32:
                w_blk[:, :, w0] |= sym << np.uint32(32 - rem - bits)
            else:
                hi_bits = 32 - rem
                lo_bits = bits - hi_bits
                w_blk[:, :, w0] |= sym >> np.uint32(lo_bits)
                w_blk[:, :, w0 + 1] |= (sym & np.uint32((1 << lo_bits) - 1)) << np.uint32(32 - lo_bits)
        words = w_blk.reshape(n, n_words)
    return np.ascontiguousarray(words.reshape(*orig[:-1], n_words), dtype=np.uint32)


def decode_ht12_np(codes_u8: np.ndarray, bits: int, cb_f32: np.ndarray) -> np.ndarray:
    orig = codes_u8.shape
    k = orig[-1]
    flat = codes_u8.reshape(-1, k)
    n = flat.shape[0]
    mask = np.uint32((1 << bits) - 1)
    st = np.zeros(n, dtype=np.uint32)
    out = np.empty((n, k), dtype=np.float32)
    for t in range(k):
        st = ((st << np.uint32(bits)) | (flat[:, t].astype(np.uint32) & mask)) & np.uint32(0xFFF)
        out[:, t] = cb_f32[st]
    return out.reshape(orig)


def _viterbi_ht12_cpu(rows: np.ndarray, cb_f32: np.ndarray, bits: int) -> np.ndarray:
    """Exact 12-bit global-optimal Viterbi CPU fallback (matches ht12_viterbi_hip.hip)."""
    n_rows, length = rows.shape
    k_sym = 1 << bits
    k_h = 4096 >> bits
    k_g = k_h >> bits
    cb_mat = cb_f32.reshape(k_sym, k_h)
    h_hi = np.arange(k_h, dtype=np.int32) >> bits
    prev_idx = (np.arange(k_sym, dtype=np.int32)[:, None] * k_g) + h_hi[None, :]
    codes = np.empty((n_rows, length), dtype=np.uint8)
    trace = np.empty((length, k_h), dtype=np.uint8)
    for r in range(n_rows):
        x = rows[r]
        dp = np.full(k_h, 1e30, dtype=np.float32)
        dp[0] = 0.0
        for t in range(length):
            diff = x[t] - cb_mat
            cand = dp[prev_idx] + diff * diff
            best_p = np.argmin(cand, axis=0)
            dp = cand[best_p, np.arange(k_h)]
            trace[t] = best_p.astype(np.uint8)
            if (t & 63) == 63:
                dp -= dp[0]
        cur_h = int(np.argmin(dp))
        for t in range(length - 1, -1, -1):
            codes[r, t] = cur_h & (k_sym - 1)
            p = int(trace[t, cur_h])
            cur_h = p * k_g + (cur_h >> bits)
    return codes


class HT12Encoder:
    """Exact 12-bit Viterbi LDS12-HT5 encoder (auto-uses HIP GPU library if available)."""

    def __init__(self, hip_lib: Path | None = None):
        self.cb_f32, self.cb_f16 = make_ht12_codebook()
        self.su128, self.su64 = make_ht12_shared_signs()
        self.lib = None
        if hip_lib is None:
            cand = Path(__file__).resolve().parent / "libht12_viterbi_hip.so"
            hip_src = Path(__file__).resolve().parent / "ht12_viterbi_hip.hip"
            if not cand.exists() and hip_src.exists() and shutil.which("hipcc"):
                try:
                    subprocess.run(
                        ["hipcc", "-O3", "-shared", "-fPIC", str(hip_src), "-o", str(cand)],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    pass
            if cand.exists():
                hip_lib = cand
        if hip_lib is not None and hip_lib.exists():
            lib = ctypes.CDLL(str(hip_lib))
            lib.ht12_viterbi_hip_rows.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.ht12_viterbi_hip_rows.restype = ctypes.c_int
            self.lib = lib

    def encode(self, w_f32: np.ndarray, bits: int = 5, block: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        orig = w_f32.shape
        k = orig[-1]
        assert k % block == 0 and (k * bits) % 32 == 0
        su = self.su128 if block == 128 else self.su64
        su_full = np.tile(su, k // block)
        flat = np.asarray(w_f32, dtype=np.float32).reshape(-1, k)
        n = flat.shape[0]
        w_rot = np.ascontiguousarray(wht_block_np(flat * su_full[None, :], block), dtype=np.float32)
        rms = np.sqrt(np.mean(w_rot.astype(np.float64) ** 2, axis=1)).astype(np.float32)
        alive = rms > np.float32(1e-12)
        rms_safe = np.where(alive, rms, np.float32(1.0))
        w_norm = np.ascontiguousarray(np.where(alive[:, None], w_rot / rms_safe[:, None], 0.0), dtype=np.float32)
        if self.lib is not None:
            codes_u8 = np.empty((n, k), dtype=np.uint8)
            rc = self.lib.ht12_viterbi_hip_rows(
                w_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.cb_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                codes_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n, k, bits,
            )
            assert rc == 0, f"ht12_viterbi_hip_rows failed rc={rc}"
        else:
            codes_u8 = _viterbi_ht12_cpu(w_norm, self.cb_f32, bits)
        dec = decode_ht12_np(codes_u8, bits, self.cb_f32)
        num = np.sum(w_rot.astype(np.float64) * dec.astype(np.float64), axis=1)
        den = np.sum(dec.astype(np.float64) ** 2, axis=1)
        sv_opt = np.where(alive & (den > 1e-12), num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
        packed = pack_ht_msb_u32(codes_u8, bits).view(np.int32).reshape(*orig[:-1], (k * bits) // 32)
        scales = sv_opt.reshape(*orig[:-1])
        return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def dequantize_fp8_128x128(codes_u8: np.ndarray, scales_bf16: np.ndarray) -> np.ndarray:
    m, k = codes_u8.shape
    w = e4m3fn_to_f32(codes_u8).reshape(m // 128, 128, k // 128, 128)
    sc = bf16_u16_to_f32(scales_bf16)
    return (w * sc[:, None, :, None]).reshape(m, k)


def engram_multipliers(seed: int, layer_1based: int, max_id: int, order: int = 3) -> np.ndarray:
    """Exact NumPy PCG64 multipliers matching halo-infer/rocm/hy4/engram.inc."""
    rng = np.random.default_rng(seed + 10007 * layer_1based)
    bound = ((1 << 63) - 1) // (max_id + 1) // 2
    vals = rng.integers(0, bound, size=order, dtype=np.int64)
    return (vals * np.int64(2) + np.int64(1)).astype(np.int64)


# ---- Safetensors reader / streaming writer ----

DTYPE_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "F8_E4M3": np.uint8,
}


class HFSourceDB:
    """Memory-lean random-access reader for multi-shard HF safetensors checkpoints."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        self.config = json.loads((src_dir / "config.json").read_text())
        self.index = json.loads((src_dir / "model.safetensors.index.json").read_text())
        self.weight_map: Dict[str, str] = self.index["weight_map"]
        self._headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}

    def _shard_header(self, shard: str) -> Tuple[int, Dict[str, dict]]:
        if shard not in self._headers:
            with open(self.src_dir / shard, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[shard] = (8 + hlen, hdr)
        return self._headers[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> Tuple[str, List[int]]:
        shard = self.weight_map[name]
        _, hdr = self._shard_header(shard)
        m = hdr[name]
        return m["dtype"], list(m["shape"])

    def read_raw(self, name: str) -> Tuple[np.ndarray, str]:
        shard = self.weight_map[name]
        base, hdr = self._shard_header(shard)
        m = hdr[name]
        dtype_s = m["dtype"]
        shape = m["shape"]
        s, e = m["data_offsets"]
        with open(self.src_dir / shard, "rb") as f:
            f.seek(base + s)
            buf = f.read(e - s)
        arr = np.frombuffer(buf, dtype=DTYPE_NP[dtype_s]).reshape(shape).copy()
        return arr, dtype_s

    def read_bf16_u16(self, name: str) -> np.ndarray:
        arr, dt = self.read_raw(name)
        if dt == "BF16":
            return arr
        if dt == "F32":
            return f32_to_bf16_u16(arr)
        raise ValueError(f"{name}: unexpected dtype {dt} for BF16")

    def read_f32(self, name: str) -> np.ndarray:
        arr, dt = self.read_raw(name)
        if dt == "F32":
            return arr
        if dt == "BF16":
            return bf16_u16_to_f32(arr)
        raise ValueError(f"{name}: unexpected dtype {dt} for F32")


class SafetensorsWriter:
    """Stream tensors directly to disk with a 1 MiB reserved JSON header."""

    RESERVED_HEADER = 1 << 20

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.partial = path.with_name(path.name + ".partial")
        self.fp = open(self.partial, "wb")
        self.fp.seek(8 + self.RESERVED_HEADER)
        self.header: Dict[str, dict] = {}
        self.offset = 0

    def add(self, name: str, arr: np.ndarray, dtype: str) -> None:
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes()
        end = self.offset + len(raw)
        self.header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [self.offset, end],
        }
        self.fp.write(raw)
        self.offset = end

    def close(self) -> None:
        hdr_bytes = json.dumps(self.header, separators=(",", ":")).encode("utf-8")
        if len(hdr_bytes) > self.RESERVED_HEADER:
            raise RuntimeError(f"{self.path}: header {len(hdr_bytes)} > {self.RESERVED_HEADER}")
        padded = hdr_bytes.ljust(self.RESERVED_HEADER, b" ")
        self.fp.seek(0)
        self.fp.write(struct.pack("<Q", len(padded)))
        self.fp.write(padded)
        self.fp.flush()
        os.fsync(self.fp.fileno())
        self.fp.close()
        os.replace(self.partial, self.path)


def read_weight_f32(db: HFSourceDB, src_key: str) -> np.ndarray:
    """Read a dense linear weight as float32 whether stored as BF16/F32 or FP8-128x128."""
    scale_key = src_key + "_scale"
    if db.has(scale_key):
        codes, dt = db.read_raw(src_key)
        assert dt == "F8_E4M3", f"{src_key}: expected F8_E4M3, got {dt}"
        scales = db.read_bf16_u16(scale_key)
        return dequantize_fp8_128x128(codes, scales)
    return db.read_f32(src_key)


def pack_q4_0(db: HFSourceDB, writer: SafetensorsWriter, src_key: str, dst_stem: str, pf_writer: SafetensorsWriter | None = None) -> None:
    w = read_weight_f32(db, src_key)
    codes, scales = quantize_q4_0_aligned(w)
    writer.add(f"{dst_stem}.q4_codes", codes, "U8")
    writer.add(f"{dst_stem}.q4_scales", scales, "F16")
    if pf_writer is not None:
        pf_writer.add(f"{dst_stem}.bf16_pt", tile_bf16_n16(w), "BF16")


def pack_ht5_dense(
    db: HFSourceDB, enc: HT12Encoder, writer: SafetensorsWriter, src_key: str, dst_stem: str,
    pf_writer: SafetensorsWriter | None = None,
) -> None:
    w = read_weight_f32(db, src_key)
    codes, scales = enc.encode(w, bits=5, block=128)
    writer.add(f"{dst_stem}.ht5_codes", codes, "I32")
    writer.add(f"{dst_stem}.ht5_scales", scales, "F32")
    if pf_writer is not None:
        pf_writer.add(f"{dst_stem}.bf16_pt", tile_bf16_n16(w), "BF16")


def pack_ht5_kvb(
    db: HFSourceDB, enc: HT12Encoder, writer: SafetensorsWriter, src_key: str, blk_stem: str,
    n_heads: int, pf_writer: SafetensorsWriter | None = None,
) -> None:
    w = db.read_f32(src_key)
    w3 = w.reshape(n_heads, 448, 512)
    k_nope = np.ascontiguousarray(w3[:, :192, :].transpose(0, 2, 1))
    v_proj = np.ascontiguousarray(w3[:, 192:448, :])
    ck, sk = enc.encode(k_nope, bits=5, block=64)
    cv, sv = enc.encode(v_proj, bits=5, block=128)
    writer.add(f"{blk_stem}.kv_b_k.ht5_codes", ck, "I32")
    writer.add(f"{blk_stem}.kv_b_k.ht5_scales", sk, "F32")
    writer.add(f"{blk_stem}.kv_b_v.ht5_codes", cv, "I32")
    writer.add(f"{blk_stem}.kv_b_v.ht5_scales", sv, "F32")
    if pf_writer is not None:
        k_pt, v_pt = tile_kv_b_bf16(w, n_heads)
        pf_writer.add(f"{blk_stem}.kv_b_k.bf16_pt", k_pt, "BF16")
        pf_writer.add(f"{blk_stem}.kv_b_v.bf16_pt", v_pt, "BF16")


def pack_fp8_or_quant(db: HFSourceDB, writer: SafetensorsWriter, src_key: str, dst_stem: str, pf_writer: SafetensorsWriter | None = None) -> None:
    scale_key = src_key + "_scale"
    if db.has(scale_key):
        codes, dt = db.read_raw(src_key)
        assert dt == "F8_E4M3", f"{src_key}: expected F8_E4M3, got {dt}"
        scales = db.read_bf16_u16(scale_key)
        if pf_writer is not None:
            pf_writer.add(f"{dst_stem}.bf16_pt", tile_bf16_n16(dequantize_fp8_128x128(codes, scales)), "BF16")
    else:
        w = db.read_f32(src_key)
        codes, scales = quantize_fp8_128x128(w)
        if pf_writer is not None:
            pf_writer.add(f"{dst_stem}.bf16_pt", tile_bf16_n16(w), "BF16")
    writer.add(f"{dst_stem}.codes", codes, "U8")
    writer.add(f"{dst_stem}.scales", scales, "BF16")


def pack_experts_layer(db: HFSourceDB, writer: SafetensorsWriter, layer: int) -> None:
    """Pack routed experts in coalesced tile-major layout serving both decode (16/16) and WMMA128 prefill."""
    for src_base, dst_stem, is_gu in (
        (f"model.layers.{layer}.mlp.experts.gate_up_proj", f"blk.{layer}.exp_gu", True),
        (f"model.layers.{layer}.mlp.experts.down_proj", f"blk.{layer}.exp_down", False),
    ):
        if db.has(src_base + "_packed"):
            packed, dt_p = db.read_raw(src_base + "_packed")
            scales, dt_s = db.read_raw(src_base + "_scale")
            assert dt_p == "I32" and dt_s == "BF16", f"{src_base}: {dt_p}/{dt_s}"
        else:
            arr, dt = db.read_raw(src_base)
            assert dt == "BF16"
            n_exp, rows, cols = arr.shape
            packed = np.empty((n_exp, rows, cols // 8), dtype=np.int32)
            scales = np.empty((n_exp, rows, cols // 128), dtype=np.uint16)
            for e in range(n_exp):
                p, s = quantize_int4_g128(bf16_u16_to_f32(arr[e]))
                packed[e] = p
                scales[e] = s
        u8 = packed.view(np.uint8)
        if is_gu:
            # [512, 3072, 768] -> [512, 24, 12, 4, 2, 128, 8] U8 (tid = wave*32 + half*16 + lane16)
            p_c = np.ascontiguousarray(
                u8.reshape(N_EXPERTS, 2, 24, 4, 16, 12, 4, 2, 8)
                .transpose(0, 2, 5, 6, 1, 3, 7, 4, 8)
                .reshape(N_EXPERTS, 24, 12, 4, 2, 128, 8)
            )
            # [512, 3072, 12] -> [512, 24, 12, 2, 64] BF16
            s_c = np.ascontiguousarray(
                scales.reshape(N_EXPERTS, 2, 24, 64, 12).transpose(0, 2, 4, 1, 3)
            )
        else:
            # [512, 1536, 768] -> [512, 12, 12, 4, 128, 16] U8
            p_c = np.ascontiguousarray(
                u8.reshape(N_EXPERTS, 12, 128, 12, 4, 16).transpose(0, 1, 3, 4, 2, 5)
            )
            # [512, 1536, 12] -> [512, 12, 12, 128] BF16
            s_c = np.ascontiguousarray(
                scales.reshape(N_EXPERTS, 12, 128, 12).transpose(0, 1, 3, 2)
            )
        writer.add(f"{dst_stem}.packed", p_c, "U8")
        writer.add(f"{dst_stem}.scales", s_c, "BF16")


def pack_fp8_g128(db: HFSourceDB, writer: SafetensorsWriter, src_key: str, dst_stem: str, pf_writer: SafetensorsWriter | None = None, n_heads: int = 0) -> None:
    w = db.read_f32(src_key)
    codes, scales = quantize_fp8_g128(w)
    writer.add(f"{dst_stem}.codes", codes, "U8")
    writer.add(f"{dst_stem}.scales", scales, "BF16")
    if pf_writer is not None and n_heads > 0:
        k_pt, v_pt = tile_kv_b_bf16(w, n_heads)
        stem_base = dst_stem.replace(".attn_kv_b", "")
        pf_writer.add(f"{stem_base}.kv_b_k.bf16_pt", k_pt, "BF16")
        pf_writer.add(f"{stem_base}.kv_b_v.bf16_pt", v_pt, "BF16")


def pack_dfly(db: HFSourceDB, dst_path: Path) -> None:
    """Pack built-in DFly2 block-parallel speculative drafter into Q4_0 dfly.safetensors (~0.65 GiB)."""
    if not db.has("model.dfly_layers.final_norm.weight"):
        print("  (no model.dfly_layers.* found in source; skipping dfly.safetensors)")
        return
    print(f"[6/6] Writing Q4_0 {dst_path} ...")
    w = SafetensorsWriter(dst_path)
    for i in range(5):
        p = f"model.dfly_layers.{i}"
        d = f"dfly.{i}"
        w.add(f"{d}.attn_norm.weight", db.read_bf16_u16(f"{p}.input_layernorm.weight"), "BF16")
        w.add(f"{d}.post_attn_norm.weight", db.read_bf16_u16(f"{p}.self_attn.post_proj_norm.weight"), "BF16")
        w.add(f"{d}.ffn_norm.weight", db.read_bf16_u16(f"{p}.post_attention_layernorm.weight"), "BF16")
        pack_q4_0(db, w, f"{p}.self_attn.q_a_proj.weight", f"{d}.attn_q_a")
        w.add(f"{d}.attn_q_a_norm.weight", db.read_bf16_u16(f"{p}.self_attn.q_a_layernorm.weight"), "BF16")
        w.add(f"{d}.attn_kv_a.weight", db.read_bf16_u16(f"{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16")
        w.add(f"{d}.attn_kv_a_norm.weight", db.read_bf16_u16(f"{p}.self_attn.kv_a_layernorm.weight"), "BF16")
        pack_fp8_g128(db, w, f"{p}.self_attn.kv_b_proj.weight", f"{d}.attn_kv_b")
        w.add(f"{d}.attn_sinks.weight", db.read_f32(f"{p}.self_attn.learnable_sink_param"), "F32")
        pack_q4_0(db, w, f"{p}.self_attn.q_b_proj.weight", f"{d}.attn_q_b")
        pack_q4_0(db, w, f"{p}.self_attn.linear_gate.weight", f"{d}.attn_gate")
        pack_q4_0(db, w, f"{p}.self_attn.o_proj.weight", f"{d}.attn_o")
        pack_q4_0(db, w, f"{p}.mlp.gate_proj.weight", f"{d}.ffn_gate")
        pack_q4_0(db, w, f"{p}.mlp.up_proj.weight", f"{d}.ffn_up")
        pack_q4_0(db, w, f"{p}.mlp.down_proj.weight", f"{d}.ffn_down")
    mp = "model.dfly_layers.mtp_fusion"
    w.add("dfly.mtp.enorm.weight", db.read_bf16_u16(f"{mp}.enorm.weight"), "BF16")
    w.add("dfly.mtp.hnorm.weight", db.read_bf16_u16(f"{mp}.hnorm.weight"), "BF16")
    pack_q4_0(db, w, f"{mp}.eh_proj.weight", "dfly.mtp.eh_proj")
    w.add("dfly.mtp.gate.weight", db.read_bf16_u16(f"{mp}.gate"), "BF16")
    w.add("dfly.mtp.gate1.weight", db.read_bf16_u16(f"{mp}.gate1"), "BF16")
    w.add("dfly.mtp.gate2.weight", db.read_bf16_u16(f"{mp}.gate2"), "BF16")
    w.add("dfly.final_norm.weight", db.read_bf16_u16("model.dfly_layers.final_norm.weight"), "BF16")
    pack_q4_0(db, w, "model.dfly_layers.lm_head.weight", "dfly.lm_head")
    lc = "model.dfly_layers.logit_correction"
    w.add("dfly.lc.hidden_norm.weight", db.read_bf16_u16(f"{lc}.hidden_norm.weight"), "BF16")
    w.add("dfly.lc.embed_norm.weight", db.read_bf16_u16(f"{lc}.embed_norm.weight"), "BF16")
    w.add("dfly.lc.slot_scale.weight", db.read_f32(f"{lc}.slot_scale"), "F32")
    for proj in ("gate_proj", "up_proj", "down_proj", "out_proj"):
        pk, dt_p = db.read_raw(f"{lc}.{proj}.weight_packed")
        sc, dt_s = db.read_raw(f"{lc}.{proj}.weight_scale")
        assert dt_p == "I32" and dt_s == "BF16", f"{lc}.{proj}: {dt_p}/{dt_s}"
        w.add(f"dfly.lc.{proj}.packed", pk, "I32")
        w.add(f"dfly.lc.{proj}.scales", sc, "BF16")
    w.add("dfly.conf.weight", db.read_f32("model.dfly_layers.confidence_head.proj.weight"), "F32")
    w.add("dfly.conf.bias", db.read_f32("model.dfly_layers.confidence_head.proj.bias"), "F32")
    w.close()


def pack_all(src_dir: Path, dst_dir: Path, copy_engram: bool = False, skip_experts: bool = False) -> None:
    db = HFSourceDB(src_dir)
    tc = db.config["text_config"]
    param_dir = dst_dir / "parameter"
    param_dir.mkdir(parents=True, exist_ok=True)

    # 1. io.safetensors (lm_head quantized to Q4_0; token_embd stays BF16)
    io_path = param_dir / "io.safetensors"
    print(f"[1/6] Writing {io_path} ...")
    w_io = SafetensorsWriter(io_path)
    w_io.add("token_embd.weight", db.read_bf16_u16("model.embed_tokens.weight"), "BF16")
    pack_q4_0(db, w_io, "lm_head.weight", "lm_head")
    w_io.add("output_norm.weight", db.read_bf16_u16("model.norm.weight"), "BF16")
    w_io.add("output_hc_fn.weight", db.read_f32("model.hc_head.hc_head_fn"), "F32")
    w_io.add("output_hc_base.weight", db.read_f32("model.hc_head.hc_head_base"), "F32")
    w_io.add("output_hc_scale.weight", db.read_f32("model.hc_head.hc_head_scale"), "F32")

    raw_map, dt = db.read_raw("model.layers.1.engram_layer.lookup_table")
    assert dt == "I32"
    token_map = np.arange(VOCAB_SIZE, dtype=np.int32)
    token_map[: len(raw_map)] = raw_map
    max_id = int(np.max(raw_map))
    seed = int(tc.get("engram_seed", 0))
    order = int(tc.get("engram_max_ngram_size", 3))
    muls = np.zeros((len(ENGRAM_LAYERS), order), dtype=np.int64)
    primes = np.zeros((len(ENGRAM_LAYERS), ENGRAM_HEADS_TOTAL), dtype=np.int64)
    offsets = np.zeros((len(ENGRAM_LAYERS), ENGRAM_HEADS_TOTAL), dtype=np.int64)
    vocab_sizes = tc["engram_layer_head_vocab_sizes"]
    for idx_e, layer in enumerate(ENGRAM_LAYERS):
        muls[idx_e] = engram_multipliers(seed, layer + 1, max_id, order)
        groups = vocab_sizes[str(layer + 1)]
        flat_p = [int(p) for grp in groups for p in grp]
        assert len(flat_p) == ENGRAM_HEADS_TOTAL
        primes[idx_e] = np.array(flat_p, dtype=np.int64)
        cur = 0
        for h, p in enumerate(flat_p):
            offsets[idx_e, h] = cur
            cur += p
    w_io.add("engram.token_map", token_map, "I32")
    w_io.add("engram.multipliers", muls, "I64")
    w_io.add("engram.primes", primes, "I64")
    w_io.add("engram.offsets", offsets, "I64")
    w_io.close()

    # 2 & 3. dense.safetensors (Q4_0 on blk.1..41 attn_gate/o/q_b/sh_*; LDS12-HT5 on blk.0/kv_b/routed/q_a/idx_q/engram)
    #      + dense_pf.safetensors (n16 pre-tiled BF16 for all 128-aligned dense & MLA kv_b prefill!)
    dense_path = param_dir / "dense.safetensors"
    pf_path = param_dir / "dense_pf.safetensors"
    print(f"[2-3/6] Writing {dense_path} (LDS12-HT5 + Q4_0) + {pf_path} ...")
    ht_enc = HT12Encoder()
    w_dense = SafetensorsWriter(dense_path)
    w_pf = SafetensorsWriter(pf_path)
    w_dense.add("ht12.cb_f32", ht_enc.cb_f32, "F32")
    w_dense.add("ht12.cb_f16", ht_enc.cb_f16, "F16")
    w_dense.add("ht12.su128", ht_enc.su128, "F32")
    w_dense.add("ht12.su64", ht_enc.su64, "F32")
    for l in range(N_LAYERS):
        p = f"model.layers.{l}"
        b = f"blk.{l}"
        n_heads = DSA_HEADS if l in DSA_LAYERS else SWA_HEADS
        for site, dst_site in (("attn", "attn"), ("mlp", "ffn")):
            w_dense.add(f"{b}.hc_{dst_site}_fn.weight", db.read_f32(f"{p}.hc_{site}_layer.hc_pre.hc_fn"), "F32")
            w_dense.add(f"{b}.hc_{dst_site}_base.weight", db.read_f32(f"{p}.hc_{site}_layer.hc_pre.hc_base"), "F32")
            w_dense.add(f"{b}.hc_{dst_site}_scale.weight", db.read_f32(f"{p}.hc_{site}_layer.hc_pre.hc_scale"), "F32")
        w_dense.add(f"{b}.attn_norm.weight", db.read_bf16_u16(f"{p}.input_layernorm.weight"), "BF16")
        w_dense.add(f"{b}.post_attn_norm.weight", db.read_bf16_u16(f"{p}.self_attn.post_proj_norm.weight"), "BF16")
        w_dense.add(f"{b}.ffn_norm.weight", db.read_bf16_u16(f"{p}.post_attention_layernorm.weight"), "BF16")
        post_ffn_key = f"{p}.mlp.post_fc2_norm.weight" if l == 0 else f"{p}.mlp.combine_output_norm.weight"
        w_dense.add(f"{b}.post_ffn_norm.weight", db.read_bf16_u16(post_ffn_key), "BF16")
        pack_ht5_dense(db, ht_enc, w_dense, f"{p}.self_attn.q_a_proj.weight", f"{b}.attn_q_a", w_pf)
        w_dense.add(f"{b}.attn_q_a_norm.weight", db.read_bf16_u16(f"{p}.self_attn.q_a_layernorm.weight"), "BF16")
        w_dense.add(f"{b}.attn_kv_a.weight", db.read_bf16_u16(f"{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16")
        w_dense.add(f"{b}.attn_kv_a_norm.weight", db.read_bf16_u16(f"{p}.self_attn.kv_a_layernorm.weight"), "BF16")
        pack_ht5_kvb(db, ht_enc, w_dense, f"{p}.self_attn.kv_b_proj.weight", b, n_heads, w_pf)
        w_dense.add(f"{b}.attn_sinks.weight", db.read_f32(f"{p}.self_attn.learnable_sink_param"), "F32")
        if l == 0:
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.self_attn.q_b_proj.weight", f"{b}.attn_q_b", w_pf)
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.self_attn.linear_gate.weight", f"{b}.attn_gate", w_pf)
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.self_attn.o_proj.weight", f"{b}.attn_o", w_pf)
        else:
            pack_q4_0(db, w_dense, f"{p}.self_attn.q_b_proj.weight", f"{b}.attn_q_b", w_pf)
            pack_q4_0(db, w_dense, f"{p}.self_attn.linear_gate.weight", f"{b}.attn_gate", w_pf)
            pack_q4_0(db, w_dense, f"{p}.self_attn.o_proj.weight", f"{b}.attn_o", w_pf)
        if l in DSA_LAYERS:
            ci = f"{p}.self_attn.compressed_indexer"
            w_dense.add(f"{b}.idx_k.weight", db.read_bf16_u16(f"{ci}.token_key_projection.weight"), "BF16")
            w_dense.add(f"{b}.idx_k_norm.weight", db.read_bf16_u16(f"{ci}.token_key_norm.weight"), "BF16")
            w_dense.add(f"{b}.idx_comp_v.weight", db.read_f32(f"{ci}.key_value_projection.weight"), "F32")
            w_dense.add(f"{b}.idx_comp_g.weight", db.read_f32(f"{ci}.key_gate_projection.weight"), "F32")
            w_dense.add(f"{b}.idx_comp_ape.weight", db.read_f32(f"{ci}.intra_group_ape"), "F32")
            w_dense.add(f"{b}.idx_comp_norm.weight", db.read_f32(f"{ci}.key_norm.weight"), "F32")
            pack_ht5_dense(db, ht_enc, w_dense, f"{ci}.query_projection.weight", f"{b}.idx_q", w_pf)
            w_dense.add(f"{b}.idx_head_w.weight", db.read_bf16_u16(f"{ci}.head_weight_projection.weight"), "BF16")
        if l == 0:
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.mlp.gate_proj.weight", f"{b}.ffn_gate", w_pf)
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.mlp.up_proj.weight", f"{b}.ffn_up", w_pf)
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.mlp.down_proj.weight", f"{b}.ffn_down", w_pf)
        else:
            pack_q4_0(db, w_dense, f"{p}.mlp.shared_experts.gate_proj.weight", f"{b}.sh_gate", w_pf)
            pack_q4_0(db, w_dense, f"{p}.mlp.shared_experts.up_proj.weight", f"{b}.sh_up", w_pf)
            pack_q4_0(db, w_dense, f"{p}.mlp.shared_experts.down_proj.weight", f"{b}.sh_down", w_pf)
            w_dense.add(f"{b}.router_w.weight", db.read_bf16_u16(f"{p}.mlp.gate.weight"), "BF16")
            w_dense.add(f"{b}.router_bias.weight", db.read_f32(f"{p}.mlp.gate.e_score_correction_bias"), "F32")
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.mlp.routed_expert_down_proj.weight", f"{b}.routed_down", w_pf)
            pack_ht5_dense(db, ht_enc, w_dense, f"{p}.mlp.routed_expert_up_proj.weight", f"{b}.routed_up", w_pf)
        if l in ENGRAM_LAYERS:
            eg = f"{p}.engram_layer"
            lnorms = np.stack([db.read_bf16_u16(f"{eg}.lookup_per_head_norms.{h}.weight") for h in range(ENGRAM_HEADS_TOTAL)], axis=0)
            w_dense.add(f"{b}.eg_lookup_norms.weight", lnorms, "BF16")
            pack_ht5_dense(db, ht_enc, w_dense, f"{eg}.value_proj.weight", f"{b}.eg_v_proj", w_pf)
            w_dense.add(f"{b}.eg_v_proj.bias", db.read_bf16_u16(f"{eg}.value_proj.bias"), "BF16")
            w_dense.add(f"{b}.eg_pre_gamma.weight", db.read_bf16_u16(f"{eg}.unified_pre_gamma"), "BF16")
            for c in range(HC_MULT):
                pack_ht5_dense(db, ht_enc, w_dense, f"{eg}.key_projs.{c}.weight", f"{b}.eg_k_proj_{c}", w_pf)
            k_b = np.stack([db.read_bf16_u16(f"{eg}.key_projs.{c}.bias") for c in range(HC_MULT)], axis=0)
            n_k = np.stack([db.read_bf16_u16(f"{eg}.norm_key.{c}.weight") for c in range(HC_MULT)], axis=0)
            n_q = np.stack([db.read_bf16_u16(f"{eg}.norm_query.{c}.weight") for c in range(HC_MULT)], axis=0)
            sc = np.stack([db.read_bf16_u16(f"{eg}.unified_per_hc_scales.{c}") for c in range(HC_MULT)], axis=0)
            w_dense.add(f"{b}.eg_k_projs.bias", k_b, "BF16")
            w_dense.add(f"{b}.eg_norm_k.weight", n_k, "BF16")
            w_dense.add(f"{b}.eg_norm_q.weight", n_q, "BF16")
            w_dense.add(f"{b}.eg_hc_scales.weight", sc, "BF16")
    w_dense.close()
    w_pf.close()

    # 4. Routed expert coalesced INT4-g128 shards
    if not skip_experts:
        print("[4/6] Writing coalesced tile-major INT4-g128 routed expert shards ...")
        for shard_name, layer_range in EXPERT_SHARD_RANGES:
            sp = param_dir / shard_name
            print(f"  -> {sp} (layers {layer_range.start}..{layer_range.stop - 1})", flush=True)
            w_exp = SafetensorsWriter(sp)
            for l in layer_range:
                pack_experts_layer(db, w_exp, l)
            w_exp.close()
    else:
        print("[4/6] Skipping unchanged expert shards (--skip-experts)")

    # 5. File-backed Engram BF16 tables (single-tensor source shards)
    if not skip_experts:
        print("[5/6] Linking file-backed Engram shards ...")
        for l in ENGRAM_LAYERS:
            key = f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
            src_shard = src_dir / db.weight_map[key]
            dst_shard = param_dir / f"engram_{l}.safetensors"
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            if copy_engram:
                shutil.copy2(src_shard, dst_shard)
            else:
                try:
                    os.link(src_shard, dst_shard)
                except OSError:
                    shutil.copy2(src_shard, dst_shard)
            print(f"  -> {dst_shard.name} ({src_shard.name})")
    else:
        print("[5/6] Skipping unchanged Engram shards (--skip-experts)")

    # 6. Built-in Q4_0 DFly2 speculative drafter
    pack_dfly(db, param_dir / "dfly.safetensors")

    tok_src = src_dir / "tokenizer.json"
    if tok_src.exists() and not (dst_dir / "tokenizer.json").exists():
        shutil.copy2(tok_src, dst_dir / "tokenizer.json")
    print("Done.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Path to tencent/Hy4.1-flash-INT4 or tencent/Hy4.1-flash")
    ap.add_argument("output", type=Path, help="Destination Loom package directory")
    ap.add_argument("--copy-engram", action="store_true", help="Copy Engram shards instead of hardlinking")
    ap.add_argument("--skip-experts", action="store_true", help="Skip rewriting unchanged expert and Engram shards")
    args = ap.parse_args()
    pack_all(args.source, args.output, copy_engram=args.copy_engram, skip_experts=args.skip_experts)


if __name__ == "__main__":
    main()
