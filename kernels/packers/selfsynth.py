"""Coupled packers and dequantizers for PR #50 SelfSynth-LDS trellis formats.

All 6 modes share ONE unified 64B-coalesced tensor layout:
  - codes:  ``[M/16, K/128, NW, 16]`` int32 (or ``[E, M/16, K/128, NW, 16]`` for MoE)
  - scales: ``[M/16, K/128, 16]`` uint8 (positive IEEE FP8 E4M3FN per 128 weights)
  - codebook on disk: **0 bytes** (synthesized deterministically in LDS at WG entry)

Coupled Loom kernel modules:
  - ``kernels/linear/selfsynth_dualperm.loom``: ``dualperm_4b`` (4.0625 bpw), ``dualperm_3b`` (3.0625 bpw)
  - ``kernels/linear/selfsynth_v2.loom``:       ``dualperm_2b`` (2.0625 bpw), ``swar_1p5b`` (1.5625 bpw)
  - ``kernels/linear/selfsynth_v4.loom``:       ``swar_v4_1p25b`` (1.3125 bpw), ``swar_v4_1p5b`` (1.5625 bpw)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wht import (
    e4m3fn_decode_pos,
    pack_symbols_lsb_u32,
    unpack_symbols_lsb_u32,
    viterbi_encode_l12,
)


# Exact E5M2 FP16 high-byte LUT tables (signed i8 matching Loom vector.constant).
DUALPERM_4B_LUTA_I8 = (-65, -68, -70, -72, -74, -77, -81, -89, 39, 47, 51, 54, 56, 58, 60, 63)
DUALPERM_4B_LUTB_I8 = (-67, -70, -71, -73, -76, -78, -82, -91, 37, 46, 50, 52, 55, 57, 58, 61)

DUALPERM_3B_LUTA_I8 = (-65, -68, -70, -71, -73, -76, -79, -87, 41, 49, 52, 55, 57, 58, 60, 63)
DUALPERM_3B_LUTB_I8 = (-67, -69, -71, -73, -75, -77, -81, -88, 40, 47, 51, 53, 55, 57, 59, 61)

DUALPERM_2B_LUTA_I8 = (-66, -68, -70, -72, -74, -76, -80, -87, 41, 48, 52, 54, 56, 58, 60, 62)
DUALPERM_2B_LUTB_I8 = (-66, -68, -70, -72, -74, -76, -80, -87, 41, 48, 52, 54, 56, 58, 60, 62)


@dataclass(frozen=True)
class SelfSynthSpec:
    name: str
    R: int
    V: int
    nw: int
    kind: str  # "dualperm" or "swar"
    lutA_i8: tuple[int, ...] = ()
    lutB_i8: tuple[int, ...] = ()

    @property
    def bpw(self) -> float:
        return (self.nw * 32 + 8) / 128.0


SELFSYNTH_SPECS: dict[str, SelfSynthSpec] = {
    "dualperm_4b": SelfSynthSpec(
        "dualperm_4b", R=4, V=1, nw=16, kind="dualperm",
        lutA_i8=DUALPERM_4B_LUTA_I8, lutB_i8=DUALPERM_4B_LUTB_I8,
    ),
    "dualperm_3b": SelfSynthSpec(
        "dualperm_3b", R=3, V=1, nw=12, kind="dualperm",
        lutA_i8=DUALPERM_3B_LUTA_I8, lutB_i8=DUALPERM_3B_LUTB_I8,
    ),
    "dualperm_2b": SelfSynthSpec(
        "dualperm_2b", R=4, V=2, nw=8, kind="dualperm",
        lutA_i8=DUALPERM_2B_LUTA_I8, lutB_i8=DUALPERM_2B_LUTB_I8,
    ),
    "swar_1p5b": SelfSynthSpec("swar_1p5b", R=3, V=2, nw=6, kind="swar"),
    "swar_v4_1p25b": SelfSynthSpec("swar_v4_1p25b", R=5, V=4, nw=5, kind="swar"),
    "swar_v4_1p5b": SelfSynthSpec("swar_v4_1p5b", R=6, V=4, nw=6, kind="swar"),
}


def mix_h32(h: np.ndarray) -> np.ndarray:
    """Exact 2-multiply Weyl/Murmur integer hash matching Loom @mix_h32."""
    u = np.asarray(h, dtype=np.uint32)
    z = (u * np.uint32(2654435761) + np.uint32(1013904223)).astype(np.uint32)
    z = ((z ^ (z >> np.uint32(16))) * np.uint32(2246822519)).astype(np.uint32)
    return z


def swar_u2_to_f16x2(u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Bit-exact 5-op unfolded SWAR decode matching Loom @swar_u2_to_f16x2."""
    upair = (
        (np.asarray(u0, dtype=np.uint32) & np.uint32(0xFFFF))
        | ((np.asarray(u1, dtype=np.uint32) & np.uint32(0xFFFF)) << np.uint32(16))
    )
    sgn = upair & np.uint32(0x80008000)
    mag = (upair >> np.uint32(3)) & np.uint32(0x0FFF0FFF)
    bits = sgn | (mag + np.uint32(0x32003200))
    f0 = (bits & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    f1 = (bits >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return np.stack([f0, f1], axis=-1)


def _hibyte_lut_f16(lut_i8: tuple[int, ...]) -> np.ndarray:
    u8 = np.array(lut_i8, dtype=np.int8).view(np.uint8)
    return (u8.astype(np.uint16) << np.uint16(8)).view(np.float16)


def make_selfsynth_codebook(mode: str) -> np.ndarray:
    """Build exact ``[4096, V]`` float16 codebook matching Loom LDS prologue synthesis."""
    spec = SELFSYNTH_SPECS[mode]
    s = np.arange(4096, dtype=np.uint32)
    k = s & np.uint32((1 << spec.R) - 1)
    h = s >> np.uint32(spec.R)

    if spec.kind == "dualperm":
        lutA = _hibyte_lut_f16(spec.lutA_i8)
        lutB = _hibyte_lut_f16(spec.lutB_i8)
        if spec.V == 1:
            z = mix_h32(h)
            d0 = z & np.uint32(0xFFFF)
            d1 = z >> np.uint32(16)
            u0 = (d0 + np.uint32(49472) * k) & np.uint32(0xFFFF)
            u1 = (d1 + np.uint32(37345) * k) & np.uint32(0xFFFF)
            w = (lutA[u0 >> np.uint32(12)] + lutB[u1 >> np.uint32(12)]).astype(np.float16)
            return w[:, None]
        if spec.V == 2:
            z0 = mix_h32(h)
            z1 = mix_h32(h ^ np.uint32(0x9E37))
            d0 = z0 & np.uint32(0xFFFF)
            d1 = z0 >> np.uint32(16)
            d2 = z1 & np.uint32(0xFFFF)
            d3 = z1 >> np.uint32(16)
            u0 = (d0 + np.uint32(56143) * k) & np.uint32(0xFFFF)
            u1 = (d1 + np.uint32(48096) * k) & np.uint32(0xFFFF)
            u2 = (d2 + np.uint32(41203) * k) & np.uint32(0xFFFF)
            u3 = (d3 + np.uint32(35297) * k) & np.uint32(0xFFFF)
            w0 = (lutA[u0 >> np.uint32(12)] + lutB[u1 >> np.uint32(12)]).astype(np.float16)
            w1 = (lutA[u2 >> np.uint32(12)] + lutB[u3 >> np.uint32(12)]).astype(np.float16)
            return np.stack([w0, w1], axis=-1)
        raise ValueError(f"Unsupported DualPerm V={spec.V}")

    if spec.kind == "swar":
        if spec.V == 2:
            z = mix_h32(h)
            d0 = z & np.uint32(0xFFFF)
            d1 = z >> np.uint32(16)
            u0 = (d0 + np.uint32(49472) * k) & np.uint32(0xFFFF)
            u1 = (d1 + np.uint32(37345) * k) & np.uint32(0xFFFF)
            return swar_u2_to_f16x2(u0, u1)
        if spec.V == 4:
            # True 4D Kronecker phi_4 multipliers (56143, 48096, 41203, 35297)
            z0 = mix_h32(h)
            z1 = mix_h32(h ^ np.uint32(0x9E37))
            d0 = z0 & np.uint32(0xFFFF)
            d1 = z0 >> np.uint32(16)
            d2 = z1 & np.uint32(0xFFFF)
            d3 = z1 >> np.uint32(16)
            u0 = (d0 + np.uint32(56143) * k) & np.uint32(0xFFFF)
            u1 = (d1 + np.uint32(48096) * k) & np.uint32(0xFFFF)
            u2 = (d2 + np.uint32(41203) * k) & np.uint32(0xFFFF)
            u3 = (d3 + np.uint32(35297) * k) & np.uint32(0xFFFF)
            return np.concatenate(
                [swar_u2_to_f16x2(u0, u1), swar_u2_to_f16x2(u2, u3)], axis=-1
            )
        raise ValueError(f"Unsupported SWAR V={spec.V}")

    raise ValueError(f"Unknown kind {spec.kind!r}")


def pack_selfsynth(
    W: np.ndarray,
    mode: str,
    h_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize & pack ``W[M, K]`` into unified 64B-coalesced SelfSynth-LDS tensors.

    Returns
    -------
    codes_i32 : ``[M/16, K/128, NW, 16]`` int32
    scales_u8 : ``[M/16, K/128, 16]`` uint8 (positive E4M3FN)
    """
    spec = SELFSYNTH_SPECS[mode]
    W_f = np.asarray(W, dtype=np.float32)
    if W_f.ndim != 2:
        raise ValueError(f"Expected 2D weight [M, K], got {W_f.shape}")
    M, K = W_f.shape
    if M <= 0 or M % 16 != 0 or K <= 0 or K % 128 != 0:
        raise ValueError(f"Need M % 16 == 0 and K % 128 == 0, got {(M, K)}")

    cb_f32 = make_selfsynth_codebook(mode).astype(np.float32)
    kb = K // 128
    chunks = W_f.reshape(M, kb, 128).reshape(M * kb, 128)
    h_chunks = None
    if h_diag is not None:
        H = np.asarray(h_diag, dtype=np.float32)
        if H.shape == (K,):
            h_chunks = np.broadcast_to(H.reshape(1, kb, 128), (M, kb, 128)).reshape(M * kb, 128)
        elif H.shape == (M, K):
            h_chunks = H.reshape(M * kb, 128)
        else:
            raise ValueError(f"Expected h_diag[K] or [M, K], got {H.shape}")

    syms, sc_u8 = viterbi_encode_l12(chunks, cb_f32, spec.R, spec.V, h_diag=h_chunks)
    words_u32 = pack_symbols_lsb_u32(syms, spec.R)  # [M*kb, NW]

    # Repack to unified 64B-coalesced [M/16, K/128, NW, 16] and [M/16, K/128, 16]
    codes = words_u32.reshape(M // 16, 16, kb, spec.nw).transpose(0, 2, 3, 1).copy()
    scales = sc_u8.reshape(M // 16, 16, kb).transpose(0, 2, 1).copy()
    return codes.view(np.int32), scales


def dequantize_selfsynth(codes_i32: np.ndarray, scales_u8: np.ndarray, mode: str) -> np.ndarray:
    """Exact bit-for-bit reference dequantizer matching the Loom SelfSynth-LDS kernels."""
    spec = SELFSYNTH_SPECS[mode]
    c = np.asarray(codes_i32).view(np.uint32)
    s_u8 = np.asarray(scales_u8).view(np.uint8)
    m16, kb, nw, r16 = c.shape
    if nw != spec.nw or r16 != 16 or s_u8.shape != (m16, kb, 16):
        raise ValueError(f"Unexpected shapes codes={c.shape}, scales={s_u8.shape} for {mode}")

    M = m16 * 16
    K = kb * 128
    steps = 128 // spec.V
    cb_f32 = make_selfsynth_codebook(mode).astype(np.float32)

    # Transpose back to [M, kb, NW]
    w_row = c.transpose(0, 3, 1, 2).reshape(M * kb, nw)
    syms = unpack_symbols_lsb_u32(w_row, spec.R, steps)  # [M*kb, steps]
    sc_row = e4m3fn_decode_pos(s_u8.transpose(0, 2, 1).reshape(M * kb))  # [M*kb]

    out = np.empty((M * kb, steps, spec.V), dtype=np.float32)
    state = np.zeros(M * kb, dtype=np.uint32)
    mask12 = np.uint32(4095)
    shift_r = np.uint32(spec.R)
    for t in range(steps):
        state = ((state << shift_r) | syms[:, t]) & mask12
        out[:, t, :] = cb_f32[state]
    out = out.reshape(M * kb, 128) * sc_row[:, None]
    return out.reshape(M, K)


def pack_selfsynth_moe(
    W_experts: np.ndarray,
    mode: str,
    h_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``[E, M, K]`` routed MoE expert weights into ``[E, M/16, K/128, NW, 16]``."""
    W_e = np.asarray(W_experts, dtype=np.float32)
    if W_e.ndim != 3:
        raise ValueError(f"Expected 3D expert tensor [E, M, K], got {W_e.shape}")
    E = W_e.shape[0]
    codes_list, scales_list = [], []
    for e in range(E):
        hd = None if h_diag is None else (h_diag[e] if h_diag.ndim >= 2 else h_diag)
        c, s = pack_selfsynth(W_e[e], mode, h_diag=hd)
        codes_list.append(c)
        scales_list.append(s)
    return np.stack(codes_list, axis=0), np.stack(scales_list, axis=0)
