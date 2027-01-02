#!/usr/bin/env python3
"""Pack the Qwen or Agnes DFlash2 checkpoint into hybrid W4-N16K16 + FP8-blk64 (536 MB).

- Propose-only large projections (q_proj, o_proj, mlp.gate/up/down_proj; 816 MB BF16 -> 207 MB):
  NemoChonk W4-N16K16 (Sylvester H_128 + 5-pt MSE INT4 [-7, 7], G=256) for zero-LDS 8-token dot8i4 propose.
- Warm/shared & small projections (fc, k_proj, v_proj, conv.kernel_projection, hidden_projection; 134 MB -> 70 MB):
  1D row-wise block-64 FP8 E4M3FN + F16 scale (16x64 WMMA, zero prefill warm overhead).
- Norms, base_kernel, and rank-256 predecessor/successor codebooks (256 MB): lossless BF16.
"""

import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def pack_fp8_blk64(w_t: torch.Tensor):
    w = w_t.to(torch.float32)
    M, K = w.shape
    assert K % 64 == 0
    wb = w.view(M, K // 64, 64)
    amax = wb.abs().amax(dim=-1)
    scales = (amax / 448.0).clamp(min=1e-12).to(torch.float16)
    inv = (1.0 / scales.to(torch.float32)).unsqueeze(-1)
    q = (wb * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    codes = q.view(torch.uint8).reshape(M, K).contiguous()
    return codes, scales.contiguous()


def fwht128_rows(x: np.ndarray) -> np.ndarray:
    y = x.reshape(-1, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        h *= 2
    y *= 1.0 / np.sqrt(128.0)
    return y.reshape(x.shape)


def pack_w4_n16k16_g256(w_t: torch.Tensor):
    w = w_t.to(torch.float32).numpy()
    M, K = w.shape
    assert M % 16 == 0 and K % 256 == 0
    wr = fwht128_rows(w.reshape(M, K // 128, 128)).reshape(M, K // 256, 256)
    amax = np.max(np.abs(wr), axis=-1, keepdims=True)
    best_sc = np.maximum(amax / 7.0, 1e-12)
    best_err = np.full(amax.shape, np.inf, dtype=np.float32)
    for mult in (1.0, 0.96, 0.92, 0.88, 0.84):
        sc = np.maximum((amax * mult) / 7.0, 1e-12)
        q = np.clip(np.rint(wr / sc), -7.0, 7.0)
        err = np.sum((wr - q * sc) ** 2, axis=-1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc, best_sc)
    q = np.clip(np.rint(wr / best_sc), -7.0, 7.0).astype(np.int32)
    n16, nkg = M // 16, K // 256
    q = q.reshape(n16, 16, nkg, 16, 2, 8).transpose(0, 2, 3, 1, 4, 5)
    u = (q & 0xF).astype(np.uint32)
    packed = (
        u[..., 0] | (u[..., 1] << 4) | (u[..., 2] << 8) | (u[..., 3] << 12)
        | (u[..., 4] << 16) | (u[..., 5] << 20) | (u[..., 6] << 24) | (u[..., 7] << 28)
    ).astype(np.int32)
    wsc = best_sc.squeeze(-1).reshape(n16, 16, nkg).transpose(0, 2, 1).astype(np.float16)
    return torch.from_numpy(np.ascontiguousarray(packed)), torch.from_numpy(np.ascontiguousarray(wsc))


def pack(src: Path, dest: Path):
    t0 = time.perf_counter()
    w4_suffixes = (
        ".self_attn.q_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    )
    fp8_suffixes = (
        "fc.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".kernel_projection.weight",
        "candidate_selector.hidden_projection.weight",
    )

    out = {}
    with safe_open(str(src), framework="pt") as f:
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            if k.endswith(w4_suffixes):
                base = k[:-7]
                wq, wsc = pack_w4_n16k16_g256(t)
                out[f"{base}.wq"] = wq
                out[f"{base}.wsc"] = wsc
            elif k.endswith(fp8_suffixes):
                base = k[:-7]
                c, s = pack_fp8_blk64(t)
                out[f"{base}.codes"] = c
                out[f"{base}.scales"] = s
            else:
                out[k] = t.contiguous()

    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dest))
    print(f"Wrote {dest}: {os.path.getsize(dest)/1e6:.2f} MB ({len(out)} tensors) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Path to DFlash2 model.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output path (e.g. parameter/dflash.safetensors)")
    args = ap.parse_args()
    pack(args.src, args.out)
