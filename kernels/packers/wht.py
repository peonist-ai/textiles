"""Shared Smooth+WHT64, IEEE E4M3FN micro-scale, HV-Viterbi, and Block-GPTQ utilities.

Coupled with:
  - kernels/norm_rope/wht.loom (@transform.wht64_sign, @transform.wht64_sign_f16)
  - kernels/packers/selfsynth.py
  - kernels/packers/fp4_direct.py
  - kernels/packers/zero_lds_2b.py
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Fast 64-point Walsh-Hadamard Transform (WHT-64) + Smooth equalization
# ---------------------------------------------------------------------------

def wht64_forward(x: np.ndarray) -> np.ndarray:
    """Apply orthonormal 64-point Walsh-Hadamard transform along the last axis.

    Matches ``@transform.wht64_value`` (dividing by ``sqrt(64) = 8.0``).
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % 64 != 0:
        raise ValueError(f"Last dim must be a multiple of 64, got {arr.shape[-1]}")
    orig_shape = arr.shape
    y = arr.reshape(-1, 64).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 64)
        h *= 2
    y *= np.float32(0.125)
    return y.reshape(orig_shape)


def make_wht64_signs(K: int, seed: int = 0) -> np.ndarray:
    """Generate deterministic +-1 sign vector ``s[K]`` in F32."""
    if K <= 0 or K % 64 != 0:
        raise ValueError(f"K must be a positive multiple of 64, got {K}")
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)


def smooth_wht64_transform(
    W: np.ndarray,
    signs: np.ndarray,
    act_rms: np.ndarray | None = None,
    gamma: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Smooth curvature equalization (optional) + signed WHT-64 to weights.

    Given ``W[M, K]``, ``signs[K]`` (+-1), and optional calibration input RMS
    ``act_rms[K]``:
      - ``e = clip((act_rms / mean(act_rms))**gamma, 0.1, 10.0)`` (or ones if None)
      - ``W_rot = WHT_64((W * e) * signs)``
      - ``signs_eff = signs / e`` (passed to ``@transform.wht64_sign[_f16]``)
    Satisfies ``W_rot @ WHT_64(x * signs_eff) == W @ x`` identically.
    """
    W_f = np.asarray(W, dtype=np.float32)
    s_f = np.asarray(signs, dtype=np.float32)
    if W_f.ndim != 2 or W_f.shape[1] != s_f.shape[0]:
        raise ValueError(f"Expected W[M, K] and signs[K], got {W_f.shape} and {s_f.shape}")
    if act_rms is not None:
        h = np.asarray(act_rms, dtype=np.float32)
        h_mean = max(float(np.mean(h)), 1e-8)
        e = np.clip((np.maximum(h, 1e-8) / h_mean) ** gamma, 0.1, 10.0).astype(np.float32)
    else:
        e = np.ones_like(s_f)
    W_rot = wht64_forward(W_f * (e * s_f)[None, :])
    signs_eff = (s_f / e).astype(np.float32)
    return W_rot, signs_eff


# ---------------------------------------------------------------------------
# Bit-exact positive IEEE FP8 E4M3FN micro-scale codec (0..126 -> [0, 448])
# ---------------------------------------------------------------------------

def _build_e4m3fn_pos_table() -> np.ndarray:
    """Exact 127-entry positive E4M3FN lookup table matching @codec.e4m3_pos_f32."""
    vals = np.zeros(127, dtype=np.float32)
    for b in range(1, 127):
        if b < 8:
            vals[b] = np.float32(b * (2.0 ** -9))
        else:
            exp = b >> 3
            mant = b & 7
            vals[b] = np.float32((1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return vals


E4M3FN_POS_TABLE: np.ndarray = _build_e4m3fn_pos_table()


def e4m3fn_encode_pos(scales: np.ndarray) -> np.ndarray:
    """Quantize non-negative F32 scales to nearest positive E4M3FN bytes (u8 in 0..126)."""
    s = np.clip(np.asarray(scales, dtype=np.float32), 0.0, 448.0)
    flat = s.reshape(-1)
    # Binary search + nearest-neighbor pick in 127-entry monotonic table.
    idx = np.searchsorted(E4M3FN_POS_TABLE, flat, side="left")
    idx_hi = np.clip(idx, 0, 126)
    idx_lo = np.clip(idx - 1, 0, 126)
    d_hi = np.abs(E4M3FN_POS_TABLE[idx_hi] - flat)
    d_lo = np.abs(E4M3FN_POS_TABLE[idx_lo] - flat)
    best = np.where(d_lo <= d_hi, idx_lo, idx_hi).astype(np.uint8)
    return best.reshape(s.shape)


def e4m3fn_decode_pos(codes: np.ndarray) -> np.ndarray:
    """Decode positive E4M3FN scale bytes (u8/i8) to exact F32 values."""
    u = np.asarray(codes).view(np.uint8) & np.uint8(0x7F)
    u = np.minimum(u, np.uint8(126))
    return E4M3FN_POS_TABLE[u]


# ---------------------------------------------------------------------------
# General LSB-first bit-packing helpers (exact match to Loom shift-extract)
# ---------------------------------------------------------------------------

def pack_symbols_lsb_u32(syms: np.ndarray, bits_per_sym: int) -> np.ndarray:
    """Pack ``[..., n_steps]`` unsigned symbols (``bits_per_sym`` bits each)
    LSB-first into ``[..., (n_steps * bits_per_sym) // 32]`` ``uint32`` words.
    """
    s = np.asarray(syms, dtype=np.uint32)
    n_steps = s.shape[-1]
    total_bits = n_steps * bits_per_sym
    if total_bits % 32 != 0:
        raise ValueError(f"n_steps*bits_per_sym ({total_bits}) must be a multiple of 32")
    nw = total_bits // 32
    lead = s.shape[:-1]
    flat = s.reshape(-1, n_steps)
    out = np.zeros((flat.shape[0], nw), dtype=np.uint32)
    mask = np.uint32((1 << bits_per_sym) - 1)
    for t in range(n_steps):
        bit_pos = t * bits_per_sym
        w_idx = bit_pos >> 5
        shift = bit_pos & 31
        val = flat[:, t] & mask
        out[:, w_idx] |= val << np.uint32(shift)
        if shift + bits_per_sym > 32:
            out[:, w_idx + 1] |= val >> np.uint32(32 - shift)
    return out.reshape(*lead, nw)


def unpack_symbols_lsb_u32(words: np.ndarray, bits_per_sym: int, n_steps: int) -> np.ndarray:
    """Inverse of :func:`pack_symbols_lsb_u32`."""
    w = np.asarray(words, dtype=np.uint32)
    lead = w.shape[:-1]
    nw = w.shape[-1]
    if nw * 32 != n_steps * bits_per_sym:
        raise ValueError(f"Word count {nw} incompatible with {n_steps}*{bits_per_sym} bits")
    flat = w.reshape(-1, nw)
    out = np.empty((flat.shape[0], n_steps), dtype=np.uint32)
    mask = np.uint32((1 << bits_per_sym) - 1)
    for t in range(n_steps):
        bit_pos = t * bits_per_sym
        w_idx = bit_pos >> 5
        shift = bit_pos & 31
        val = flat[:, w_idx] >> np.uint32(shift)
        if shift + bits_per_sym > 32:
            val |= flat[:, w_idx + 1] << np.uint32(32 - shift)
        out[:, t] = val & mask
    return out.reshape(*lead, n_steps)


# ---------------------------------------------------------------------------
# L=12 Viterbi encoder with optional Diagonal-Hessian Weighting (HV-Viterbi)
# ---------------------------------------------------------------------------

def viterbi_encode_l12(
    chunks: np.ndarray,
    codebook_f32: np.ndarray,
    R: int,
    V: int,
    h_diag: np.ndarray | None = None,
    use_rd_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``[N, 128]`` weight chunks using zero-init L=12 Viterbi trellis.

    Parameters
    ----------
    chunks:
        ``[N, 128]`` float32 weight blocks (each block = one ``g=128`` scale group).
    codebook_f32:
        ``[4096, V]`` float32 codebook entries (exact FP16-decoded values).
    R:
        Bits emitted per trellis step (e.g. 3, 4, 5, 6).
    V:
        Weights emitted per trellis step (1, 2, or 4).
    h_diag:
        Optional ``[N, 128]`` or ``[128]`` non-negative diagonal Hessian weights
        for ``HV-Viterbi`` (zero runtime cost, +2.4–2.7 dB MoE output SNR).
    use_rd_scale:
        If True, scale target weights by ``1 / sqrt(1 - 2**(-2*R/V))`` relative to
        codebook RMS during path search so reproduction radius matches optimal
        Gaussian rate-distortion (absorbed into the stored E4M3FN block scale).

    Returns
    -------
    syms : ``[N, 128 // V]`` uint32
        R-bit trellis branch symbols per step (state starts at 0 per chunk).
    scales_u8 : ``[N]`` uint8
        L2-optimal (or H-weighted L2-optimal) positive E4M3FN block scales.
    """
    X = np.asarray(chunks, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != 128:
        raise ValueError(f"Expected chunks[N, 128], got {X.shape}")
    cb = np.asarray(codebook_f32, dtype=np.float32)
    if cb.shape != (4096, V):
        raise ValueError(f"Expected codebook[4096, {V}], got {cb.shape}")

    N = X.shape[0]
    steps = 128 // V
    L = 12
    n_states = 1 << L
    branch = 1 << R
    n_hist = n_states >> R

    cb_rms = math.sqrt(max(float(np.mean(cb ** 2)), 1e-12))
    rd = math.sqrt(max(1.0 - 2.0 ** (-2.0 * (R / V)), 0.1)) if use_rd_scale else 1.0
    cb_norm = (cb * np.float32(rd / cb_rms)).astype(np.float32)  # [4096, V]

    if h_diag is not None:
        H = np.asarray(h_diag, dtype=np.float32)
        if H.ndim == 1:
            H = np.broadcast_to(H[None, :], (N, 128))
        H = np.maximum(H, 1e-8)
    else:
        H = None

    syms = np.empty((N, steps), dtype=np.uint32)
    scales_f32 = np.empty(N, dtype=np.float32)
    hist_idx = np.arange(n_hist, dtype=np.uint16)

    for i in range(N):
        x = X[i]
        if H is not None:
            w_h = H[i]
            rms = math.sqrt(float(np.sum(w_h * x * x) / max(float(np.sum(w_h)), 1e-12)))
            h_steps = w_h.reshape(steps, V)
        else:
            rms = math.sqrt(float(np.mean(x * x)))
            h_steps = None

        if rms < 1e-12:
            syms[i].fill(0)
            scales_f32[i] = 0.0
            continue

        xn = (x / np.float32(rms)).reshape(steps, V)
        cost = np.full(n_states, 1e30, dtype=np.float32)
        cost[0] = 0.0
        bp = np.empty((steps, n_states), dtype=np.uint16)

        for t in range(steps):
            c_mat = cost.reshape(branch, n_hist)
            best_top = np.argmin(c_mat, axis=0)
            min_h = c_mat[best_top, hist_idx]
            prev_best = (best_top.astype(np.uint16) << np.uint16(L - R)) | hist_idx
            diff = cb_norm - xn[t]
            if h_steps is not None:
                em = np.sum(diff * diff * h_steps[t], axis=-1).reshape(n_hist, branch)
            else:
                em = np.sum(diff * diff, axis=-1).reshape(n_hist, branch)
            new_cost = (min_h[:, None] + em).reshape(n_states)
            bp[t] = np.repeat(prev_best, branch)
            cost = new_cost - new_cost[0]

        s = int(np.argmin(cost))
        recon = np.empty((steps, V), dtype=np.float32)
        k_mask = (1 << R) - 1
        for t in range(steps - 1, -1, -1):
            syms[i, t] = s & k_mask
            recon[t] = cb[s]
            s = int(bp[t, s])

        r_flat = recon.reshape(128)
        if H is not None:
            num = float(np.sum(H[i] * x * r_flat))
            den = float(np.sum(H[i] * r_flat * r_flat))
        else:
            num = float(np.dot(x, r_flat))
            den = float(np.dot(r_flat, r_flat))
        scales_f32[i] = max(num / max(den, 1e-12), 0.0)

    scales_u8 = e4m3fn_encode_pos(scales_f32)
    return syms, scales_u8


# ---------------------------------------------------------------------------
# Exact Cholesky Block-GPTQ in the Smooth+WHT64 basis
# ---------------------------------------------------------------------------

def block_gptq_quantize(
    W_rot: np.ndarray,
    H_rot: np.ndarray,
    quant_block_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    block_size: int = 128,
    damp: float = 0.01,
) -> np.ndarray:
    """Run exact Cholesky Block-GPTQ error propagation on ``W_rot[M, K]``.

    ``quant_block_fn(W_blk, h_diag_blk) -> W_hat_blk`` quantizes a ``[M, block_size]``
    column block (and receives the block's diagonal Hessian ``h_diag_blk[block_size]``
    for optional ``HV-Viterbi``) and returns its dequantized reconstruction.
    """
    W = np.array(W_rot, dtype=np.float64, copy=True)
    M, K = W.shape
    if K % block_size != 0:
        raise ValueError(f"K ({K}) must be a multiple of block_size ({block_size})")
    H = 0.5 * (np.asarray(H_rot, dtype=np.float64) + np.asarray(H_rot, dtype=np.float64).T)
    mean_diag = float(np.mean(np.diag(H)))
    H = H + (damp * max(mean_diag, 1e-8)) * np.eye(K, dtype=np.float64)
    L_h = np.linalg.cholesky(H)
    L_inv = np.linalg.inv(L_h)
    H_inv = L_inv.T @ L_inv
    H_inv = 0.5 * (H_inv + H_inv.T)
    U = np.linalg.cholesky(H_inv).T  # upper triangular: U.T @ U == H_inv
    h_diag_full = np.diag(H).astype(np.float32)

    Q_out = np.empty((M, K), dtype=np.float32)
    for c0 in range(0, K, block_size):
        c1 = c0 + block_size
        W_blk = W[:, c0:c1].astype(np.float32)
        W_hat = np.asarray(quant_block_fn(W_blk, h_diag_full[c0:c1]), dtype=np.float32)
        Q_out[:, c0:c1] = W_hat
        if c1 < K:
            E = W[:, c0:c1] - W_hat.astype(np.float64)
            # Solve U[c0:c1, c0:c1] @ X = U[c0:c1, c1:]
            U_bb = U[c0:c1, c0:c1]
            U_br = U[c0:c1, c1:]
            X_comp = np.linalg.solve(U_bb, U_br)
            W[:, c1:] -= E @ X_comp
    return Q_out
