"""Coupled packers & dequantizers for PR #50 Zero-LDS Zero-Trellis 4-bit formats.

Both formats share ONE unified 64B-coalesced tensor layout (4.125 bpw):
  - codes:  ``[M/16, K/128, 16, 16]`` int32 (16 u32 words per 128 weights = 4 bpw)
  - scales: ``[M/16, K/128, 16]`` float16 (1 FP16 scale per 128 weights = +0.125 bpw)

Formats (coupled with ``kernels/linear/fp4_direct.loom``):
  - **PermNF4**: 16-level Lloyd-Max Gaussian centroids snapped to E5M2 FP16 high bytes,
    unpacked in 1-cycle ``v_perm_b32`` (``vector.table.lookup``), 8 sequential nibbles/u32.
  - **BitForge-FP4**: Zero-LUT direct IEEE FP16 synthesis ``(sgn | 0x3800 | (q<<8)) - (sgn | 0x36DC)``,
    packed with even weights (0,2,4,6) in bits 0..15 and odd weights (1,3,5,7) in bits 16..31
    so each sequential pair decodes via 4 single-cycle SWAR ops + ``v_pk_sub_f16``.
"""

from __future__ import annotations

import numpy as np


# Exact 16-level Lloyd-Max Gaussian centroids snapped to FP16 high bytes (signed i8).
PERMNF4_LUT_I8: tuple[int, ...] = (
    -63, -64, -66, -67, -68, -71, -74, -80,
    48, 54, 57, 60, 61, 62, 64, 65,
)


def permnf4_levels_f16() -> np.ndarray:
    """Exact 16 float16 levels decoded by @codec.permnf4_unpack8."""
    u8 = np.array(PERMNF4_LUT_I8, dtype=np.int8).view(np.uint8)
    return (u8.astype(np.uint16) << np.uint16(8)).view(np.float16)


def bitforge_fp4_levels_f16() -> np.ndarray:
    """Exact 16 float16 levels indexed by 4-bit code ``(sign << 3) | mag``."""
    codes = np.arange(16, dtype=np.uint16)
    sgn = ((codes >> np.uint16(3)) & np.uint16(1)) << np.uint16(15)
    mag = (codes & np.uint16(7)) << np.uint16(8)
    raw = (sgn | np.uint16(0x3800) | mag).view(np.float16)
    bias = (sgn | np.uint16(0x36DC)).view(np.float16)
    return (raw - bias).astype(np.float16)


def _quantize_16level_g128(
    W: np.ndarray,
    levels_f32: np.ndarray,
    scale_mul: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``W[M, K]`` per 128-weight group to 16-level indices + L2-optimal f16 scales."""
    W_f = np.asarray(W, dtype=np.float32)
    if W_f.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {W_f.shape}")
    M, K = W_f.shape
    if M <= 0 or M % 16 != 0 or K <= 0 or K % 128 != 0:
        raise ValueError(f"Need M % 16 == 0 and K % 128 == 0, got {(M, K)}")

    kb = K // 128
    blk = W_f.reshape(M, kb, 128)
    rms = np.sqrt(np.mean(blk * blk, axis=-1, keepdims=True))
    init_sc = np.maximum(rms * np.float32(scale_mul), np.float32(1e-8))
    norm = blk / init_sc  # [M, kb, 128]
    idx = np.argmin(np.abs(norm[..., None] - levels_f32[None, None, None, :]), axis=-1).astype(np.uint32)

    recon = levels_f32[idx]
    num = np.sum(blk * recon, axis=-1)
    den = np.sum(recon * recon, axis=-1)
    opt_sc = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float16)
    # One refinement pass with exact FP16 scale for minimum MSE.
    sc_f32 = opt_sc.astype(np.float32)[..., None]
    safe_sc = np.where(np.abs(sc_f32) > 1e-8, sc_f32, np.float32(1.0))
    idx = np.where(
        np.abs(sc_f32) > 1e-8,
        np.argmin(np.abs(blk[..., None] / safe_sc[..., None] - levels_f32), axis=-1),
        0,
    ).astype(np.uint32)
    recon = levels_f32[idx]
    num = np.sum(blk * recon, axis=-1)
    den = np.sum(recon * recon, axis=-1)
    opt_sc = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float16)
    return idx, opt_sc  # [M, kb, 128], [M, kb]


def pack_permnf4(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``W[M, K]`` into unified 64B-coalesced PermNF4 tensors.

    Returns ``(codes_i32[M/16, K/128, 16, 16], scales_f16[M/16, K/128, 16])``.
    Each u32 holds 8 sequential 4-bit nibbles (``q0..q7`` LSB-first).
    """
    levels = permnf4_levels_f16().astype(np.float32)
    idx, sc_f16 = _quantize_16level_g128(W, levels, scale_mul=1.0)
    M, kb, _ = idx.shape
    g8 = idx.reshape(M, kb, 16, 8)
    words = np.zeros((M, kb, 16), dtype=np.uint32)
    for j in range(8):
        words |= g8[:, :, :, j] << np.uint32(4 * j)
    codes = words.reshape(M // 16, 16, kb, 16).transpose(0, 2, 3, 1).copy()
    scales = sc_f16.reshape(M // 16, 16, kb).transpose(0, 2, 1).copy()
    return codes.view(np.int32), scales


def dequantize_permnf4(codes_i32: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit reference dequantizer matching Loom PermNF4 kernels."""
    c = np.asarray(codes_i32).view(np.uint32)
    s = np.asarray(scales_f16, dtype=np.float16).astype(np.float32)
    m16, kb, nw, r16 = c.shape
    if nw != 16 or r16 != 16 or s.shape != (m16, kb, 16):
        raise ValueError(f"Unexpected shapes codes={c.shape}, scales={s.shape}")
    levels = permnf4_levels_f16().astype(np.float32)
    w_row = c.transpose(0, 3, 1, 2).reshape(m16 * 16, kb, 16)
    s_row = s.transpose(0, 2, 1).reshape(m16 * 16, kb)
    out = np.empty((m16 * 16, kb, 16, 8), dtype=np.float32)
    for j in range(8):
        q = (w_row >> np.uint32(4 * j)) & np.uint32(15)
        out[:, :, :, j] = levels[q]
    return (out.reshape(m16 * 16, kb, 128) * s_row[:, :, None]).reshape(m16 * 16, kb * 128)


def pack_bitforge_fp4(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``W[M, K]`` into unified 64B-coalesced BitForge-FP4 tensors.

    Returns ``(codes_i32[M/16, K/128, 16, 16], scales_f16[M/16, K/128, 16])``.
    Each u32 interleaves even/odd nibbles into low/high 16-bit lanes:
    ``bits 0..15 = (q0, q2, q4, q6)``, ``bits 16..31 = (q1, q3, q5, q7)``
    so each sequential pair ``(q_{2k}, q_{2k+1})`` aligns at bits 0..3 & 16..19
    after a single ``w >> (4*k)``.
    """
    levels = bitforge_fp4_levels_f16().astype(np.float32)
    # BitForge-FP4 levels span [-1.3213, +1.3213] (RMS ~0.625), so init scale_mul ~2.05
    idx, sc_f16 = _quantize_16level_g128(W, levels, scale_mul=2.05)
    M, kb, _ = idx.shape
    g8 = idx.reshape(M, kb, 16, 8)
    words = np.zeros((M, kb, 16), dtype=np.uint32)
    for k in range(4):
        words |= g8[:, :, :, 2 * k] << np.uint32(4 * k)
        words |= g8[:, :, :, 2 * k + 1] << np.uint32(16 + 4 * k)
    codes = words.reshape(M // 16, 16, kb, 16).transpose(0, 2, 3, 1).copy()
    scales = sc_f16.reshape(M // 16, 16, kb).transpose(0, 2, 1).copy()
    return codes.view(np.int32), scales


def dequantize_bitforge_fp4(codes_i32: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit reference dequantizer matching Loom BitForge-FP4 kernels."""
    c = np.asarray(codes_i32).view(np.uint32)
    s = np.asarray(scales_f16, dtype=np.float16).astype(np.float32)
    m16, kb, nw, r16 = c.shape
    if nw != 16 or r16 != 16 or s.shape != (m16, kb, 16):
        raise ValueError(f"Unexpected shapes codes={c.shape}, scales={s.shape}")
    levels = bitforge_fp4_levels_f16().astype(np.float32)
    w_row = c.transpose(0, 3, 1, 2).reshape(m16 * 16, kb, 16)
    s_row = s.transpose(0, 2, 1).reshape(m16 * 16, kb)
    out = np.empty((m16 * 16, kb, 16, 8), dtype=np.float32)
    for k in range(4):
        q_ev = (w_row >> np.uint32(4 * k)) & np.uint32(15)
        q_od = (w_row >> np.uint32(16 + 4 * k)) & np.uint32(15)
        out[:, :, :, 2 * k] = levels[q_ev]
        out[:, :, :, 2 * k + 1] = levels[q_od]
    return (out.reshape(m16 * 16, kb, 128) * s_row[:, :, None]).reshape(m16 * 16, kb * 128)
