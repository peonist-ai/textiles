"""Coupled packers & dequantizers for PR #50 Zero-LDS 2-bit formats (2.0625 bpw).

Both formats share ONE unified 64B-coalesced tensor layout:
  - codes:  ``[M/16, K/128, 8, 16]`` int32 (8 u32 words per 128 weights = 2 bpw)
  - scales: ``[M/16, K/128, 16]`` uint8 (positive E4M3FN per 128 weights = +0.0625 bpw)

Formats (coupled with ``kernels/linear/zero_lds_2b.loom``):
  - **SymPerm4D 2.06b**: Zero-trellis 4D sign + 16-shape K-means register LUT (``v_perm_b32``).
    1 byte = 4 weights (bits 3..0 = shape index 0..15, bits 7..4 = 4 sign bits).
  - **SP-BitForge-SWAR 2.06b**: Zero-LUT, zero-LDS, 5-op SWAR trellis (``L=12, V=2, R=4``).
"""

from __future__ import annotations

import numpy as np

from .selfsynth import mix_h32, swar_u2_to_f16x2
from .wht import (
    e4m3fn_decode_pos,
    e4m3fn_encode_pos,
    pack_symbols_lsb_u32,
    unpack_symbols_lsb_u32,
    viterbi_encode_l12,
)


# 16 K-means-optimal 4D positive shapes on |N(0,1)|^4, snapped to FP16 high bytes (signed i8).
SYMPERM4D_SHAPE0_I8: tuple[int, ...] = (55, 61, 57, 57, 55, 53, 61, 56, 57, 57, 58, 62, 55, 65, 58, 62)
SYMPERM4D_SHAPE1_I8: tuple[int, ...] = (53, 56, 62, 62, 62, 56, 55, 60, 57, 57, 56, 57, 55, 57, 65, 62)
SYMPERM4D_SHAPE2_I8: tuple[int, ...] = (54, 61, 63, 57, 56, 61, 54, 54, 57, 62, 65, 57, 55, 60, 57, 57)
SYMPERM4D_SHAPE3_I8: tuple[int, ...] = (54, 56, 57, 62, 54, 56, 55, 56, 65, 62, 56, 62, 61, 57, 58, 57)


def symperm4d_shapes_f16() -> np.ndarray:
    """Return ``[16, 4]`` float16 positive shape codebook matching Loom SymPerm4D."""
    cols = []
    for tup in (SYMPERM4D_SHAPE0_I8, SYMPERM4D_SHAPE1_I8, SYMPERM4D_SHAPE2_I8, SYMPERM4D_SHAPE3_I8):
        u8 = np.array(tup, dtype=np.int8).view(np.uint8)
        cols.append((u8.astype(np.uint16) << np.uint16(8)).view(np.float16))
    return np.stack(cols, axis=-1)


def pack_symperm4d(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``W[M, K]`` into unified 64B-coalesced SymPerm4D 2.0625 bpw tensors.

    Returns ``(codes_i32[M/16, K/128, 8, 16], scales_u8[M/16, K/128, 16])``.
    Each u32 word packs 4 bytes (16 weights); byte ``j`` holds 4 weights
    ``(4*j .. 4*j+3)`` with ``shape_idx = byte & 0xF`` and sign bit ``d`` at bit ``4+d``.
    """
    W_f = np.asarray(W, dtype=np.float32)
    if W_f.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {W_f.shape}")
    M, K = W_f.shape
    if M <= 0 or M % 16 != 0 or K <= 0 or K % 128 != 0:
        raise ValueError(f"Need M % 16 == 0 and K % 128 == 0, got {(M, K)}")

    kb = K // 128
    shapes = symperm4d_shapes_f16().astype(np.float32)  # [16, 4]
    blk = W_f.reshape(M, kb, 32, 4)  # 32 groups of 4 weights per 128
    rms = np.sqrt(np.mean(blk * blk, axis=(2, 3), keepdims=True))
    safe_rms = np.maximum(rms, np.float32(1e-8))
    abs_n = np.abs(blk) / safe_rms  # [M, kb, 32, 4]
    d2 = np.sum((abs_n[:, :, :, None, :] - shapes[None, None, None, :, :]) ** 2, axis=-1)
    idx = np.argmin(d2, axis=-1).astype(np.uint32)  # [M, kb, 32]
    neg = (blk < 0.0).astype(np.uint32)  # [M, kb, 32, 4]
    sgn_f = np.where(blk < 0.0, np.float32(-1.0), np.float32(1.0))

    recon = (sgn_f * shapes[idx]).reshape(M, kb, 128)
    orig = blk.reshape(M, kb, 128)
    num = np.sum(orig * recon, axis=-1)
    den = np.sum(recon * recon, axis=-1)
    sc_f32 = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0).astype(np.float32)
    sc_u8 = e4m3fn_encode_pos(sc_f32)  # [M, kb]

    # Pack each 4-weight group into 1 byte: bits 3..0 = idx, bits 7..4 = s0..s3
    bytes_u32 = (
        (idx & np.uint32(15))
        | (neg[:, :, :, 0] << np.uint32(4))
        | (neg[:, :, :, 1] << np.uint32(5))
        | (neg[:, :, :, 2] << np.uint32(6))
        | (neg[:, :, :, 3] << np.uint32(7))
    )  # [M, kb, 32]
    b4 = bytes_u32.reshape(M, kb, 8, 4)
    words = (
        b4[:, :, :, 0]
        | (b4[:, :, :, 1] << np.uint32(8))
        | (b4[:, :, :, 2] << np.uint32(16))
        | (b4[:, :, :, 3] << np.uint32(24))
    )
    codes = words.reshape(M // 16, 16, kb, 8).transpose(0, 2, 3, 1).copy()
    scales = sc_u8.reshape(M // 16, 16, kb).transpose(0, 2, 1).copy()
    return codes.view(np.int32), scales


def dequantize_symperm4d(codes_i32: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit reference dequantizer matching Loom SymPerm4D kernels."""
    c = np.asarray(codes_i32).view(np.uint32)
    s_u8 = np.asarray(scales_u8).view(np.uint8)
    m16, kb, nw, r16 = c.shape
    if nw != 8 or r16 != 16 or s_u8.shape != (m16, kb, 16):
        raise ValueError(f"Unexpected shapes codes={c.shape}, scales={s_u8.shape}")
    shapes = symperm4d_shapes_f16().astype(np.float32)  # [16, 4]
    w_row = c.transpose(0, 3, 1, 2).reshape(m16 * 16, kb, 8)
    s_row = e4m3fn_decode_pos(s_u8.transpose(0, 2, 1).reshape(m16 * 16, kb))
    out = np.empty((m16 * 16, kb, 8, 4, 4), dtype=np.float32)
    for b_idx in range(4):
        byte = (w_row >> np.uint32(8 * b_idx)) & np.uint32(255)
        idx = byte & np.uint32(15)
        vals = shapes[idx]  # [M, kb, 8, 4]
        for d in range(4):
            neg = ((byte >> np.uint32(4 + d)) & np.uint32(1)) != 0
            out[:, :, :, b_idx, d] = np.where(neg, -vals[:, :, :, d], vals[:, :, :, d])
    return (out.reshape(m16 * 16, kb, 128) * s_row[:, :, None]).reshape(m16 * 16, kb * 128)


def make_sp_bitforge_swar_2b_codebook() -> np.ndarray:
    """Exact ``[4096, 2]`` float16 codebook for SP-BitForge-SWAR 2.06b (L=12, V=2, R=4)."""
    s = np.arange(4096, dtype=np.uint32)
    k = s & np.uint32(15)
    h = s >> np.uint32(4)
    z = mix_h32(h)
    u0 = ((z & np.uint32(0xFFFF)) + np.uint32(49472) * k) & np.uint32(0xFFFF)
    u1 = ((z >> np.uint32(16)) + np.uint32(37345) * k) & np.uint32(0xFFFF)
    return swar_u2_to_f16x2(u0, u1)


def pack_sp_bitforge_swar_2b(
    W: np.ndarray,
    h_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``W[M, K]`` into unified 64B-coalesced SP-BitForge-SWAR 2.0625 bpw tensors."""
    W_f = np.asarray(W, dtype=np.float32)
    if W_f.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {W_f.shape}")
    M, K = W_f.shape
    if M <= 0 or M % 16 != 0 or K <= 0 or K % 128 != 0:
        raise ValueError(f"Need M % 16 == 0 and K % 128 == 0, got {(M, K)}")

    kb = K // 128
    cb_f32 = make_sp_bitforge_swar_2b_codebook().astype(np.float32)
    chunks = W_f.reshape(M, kb, 128).reshape(M * kb, 128)
    h_chunks = None
    if h_diag is not None:
        H = np.asarray(h_diag, dtype=np.float32)
        h_chunks = (
            np.broadcast_to(H.reshape(1, kb, 128), (M, kb, 128)).reshape(M * kb, 128)
            if H.shape == (K,) else H.reshape(M * kb, 128)
        )
    syms, sc_u8 = viterbi_encode_l12(chunks, cb_f32, R=4, V=2, h_diag=h_chunks)
    words_u32 = pack_symbols_lsb_u32(syms, bits_per_sym=4)  # [M*kb, 8]
    codes = words_u32.reshape(M // 16, 16, kb, 8).transpose(0, 2, 3, 1).copy()
    scales = sc_u8.reshape(M // 16, 16, kb).transpose(0, 2, 1).copy()
    return codes.view(np.int32), scales


def dequantize_sp_bitforge_swar_2b(codes_i32: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit reference dequantizer matching Loom SP-BitForge-SWAR 2.06b."""
    c = np.asarray(codes_i32).view(np.uint32)
    s_u8 = np.asarray(scales_u8).view(np.uint8)
    m16, kb, nw, r16 = c.shape
    if nw != 8 or r16 != 16 or s_u8.shape != (m16, kb, 16):
        raise ValueError(f"Unexpected shapes codes={c.shape}, scales={s_u8.shape}")
    cb_f32 = make_sp_bitforge_swar_2b_codebook().astype(np.float32)
    w_row = c.transpose(0, 3, 1, 2).reshape(m16 * 16 * kb, 8)
    syms = unpack_symbols_lsb_u32(w_row, bits_per_sym=4, n_steps=64)
    sc_row = e4m3fn_decode_pos(s_u8.transpose(0, 2, 1).reshape(m16 * 16 * kb))
    out = np.empty((m16 * 16 * kb, 64, 2), dtype=np.float32)
    state = np.zeros(m16 * 16 * kb, dtype=np.uint32)
    for t in range(64):
        state = ((state << np.uint32(4)) | syms[:, t]) & np.uint32(4095)
        out[:, t, :] = cb_f32[state]
    return (out.reshape(m16 * 16 * kb, 128) * sc_row[:, None]).reshape(m16 * 16, kb * 128)
