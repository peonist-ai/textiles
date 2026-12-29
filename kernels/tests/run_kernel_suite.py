#!/usr/bin/env python3
"""Standalone Loom 0.3.0 hardware parity & microbench suite for kernels/.

Links canonical kernel modules verbatim via `--library=...` (mirroring how
Halogen links `model.json` libraries), validates exact numerical parity against
the coupled Python packers in `kernels/packers/`, and benchmarks cold-DRAM
throughput via `loom-benchmark --measure=dispatch_complete`.

Usage (on a host with Loom 0.3.0 binaries, e.g. frame inside resource-queue):
  python3 kernels/tests/run_kernel_suite.py --loom-bin '/arboretum/zaya-loom.*' --mode opt
  python3 kernels/tests/run_kernel_suite.py --loom-bin '/arboretum/zaya-loom.*' --mode all --target amdgpu:gfx1151
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kernels.packers.bf16_n16 import bf16_u16_to_f32, f32_to_bf16_u16
from kernels.packers.fp8_blk import dequantize_fp8_e4m3_blk128, quantize_fp8_e4m3_blk128
from kernels.packers.lds12_ht5 import (
    decode_ht12_np,
    make_ht12_codebook,
    make_ht12_shared_signs,
    pack_ht_msb_u32,
    wht_block_np,
)
from kernels.packers.q4_0 import dequantize_q4_0_aligned, quantize_q4_0_aligned
from kernels.packers.q4_k import q4k_decode_matrix, q4k_encode_matrix
from kernels.packers.vq12 import dequantize_vq12_expert, pack_vq12_idx8
from kernels.packers.vq13 import dequantize_vq13, pack_vq13_indices
from kernels.packers.wht import make_wht64_signs, wht64_forward
from kernels.packers.selfsynth import dequantize_selfsynth, pack_selfsynth, pack_selfsynth_moe
from kernels.packers.fp4_direct import (
    dequantize_bitforge_fp4,
    dequantize_permnf4,
    pack_bitforge_fp4,
    pack_permnf4,
)
from kernels.packers.zero_lds_2b import (
    dequantize_sp_bitforge_swar_2b,
    dequantize_symperm4d,
    pack_sp_bitforge_swar_2b,
    pack_symperm4d,
)


def gen_bf16_wmma_case(work: Path) -> dict:
    M, K, N = 512, 2048, 2048
    rng = np.random.default_rng(101)
    x_f32 = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    w_f32 = rng.normal(0.0, 0.25, size=(N, K)).astype(np.float32)
    b_f32 = rng.normal(0.0, 0.1, size=(N,)).astype(np.float32)
    x_u16 = f32_to_bf16_u16(x_f32)
    w_u16 = f32_to_bf16_u16(w_f32)
    b_u16 = f32_to_bf16_u16(b_f32)
    ref_f32 = (bf16_u16_to_f32(x_u16) @ bf16_u16_to_f32(w_u16).T) + bf16_u16_to_f32(b_u16)[None, :]
    ref_bf16_f32 = bf16_u16_to_f32(f32_to_bf16_u16(ref_f32))

    # Store as int32 views (2 BF16 per i32) so tensor<Nxi32> loads cleanly in Loom check.case.
    x_i32 = x_u16.view(np.int32).reshape(-1)
    w_i32 = w_u16.view(np.int32).reshape(-1)
    b_i32 = b_u16.view(np.int32).reshape(-1)
    np.save(work / "bf16_x.npy", x_i32)
    np.save(work / "bf16_w.npy", w_i32)
    np.save(work / "bf16_b.npy", b_i32)

    n_out_i32 = (M * N) // 2
    loom = f"""
amdgpu.target<gfx11-generic> @tensor_projection_tiled_rdna3
amdgpu.target<gfx11-generic> @test_bf16_w32 {{subgroup_size = 32}}

template.decl @linear.bf16_wmma_64x128_k64(%rows: index, %inputs: index, %outputs: index, %group_size: index, %has_bias: i1, %apply_gelu: i1, %output_layout: encoding<layout>, %input: buffer, %weight: buffer, %bias: buffer, %output: buffer)

kernel.def target(@test_bf16_w32) @test_bf16_wmma() {{
  %rt = index.constant {M // 64} : index
  %ot = index.constant {N // 128} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %ot, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%in: buffer, %w: buffer, %b: buffer, %out: buffer) {{
  %rows = index.constant {M} : index
  %inputs = index.constant {K} : index
  %outputs = index.constant {N} : index
  %grp = index.constant 8 : index
  %has_bias = scalar.constant true : i1
  %gelu = scalar.constant false : i1
  %lay = encoding.layout.dense : encoding<layout>
  template.apply<@linear.bf16_wmma_64x128_k64>(%rows, %inputs, %outputs, %grp, %has_bias, %gelu, %lay, %in, %w, %b, %out) : (index, index, index, index, i1, i1, encoding<layout>, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_bf16_wmma_parity {{
  %x = check.file.read.npy path("{work / 'bf16_x.npy'}") : tensor<{x_i32.size}xi32>
  %w = check.file.read.npy path("{work / 'bf16_w.npy'}") : tensor<{w_i32.size}xi32>
  %b = check.file.read.npy path("{work / 'bf16_b.npy'}") : tensor<{b_i32.size}xi32>
  %out = check.generate.fill value(0) : tensor<{n_out_i32}xi32>
  kernel.launch @test_bf16_wmma(%x, %w, %b, %out) : (tensor<{x_i32.size}xi32>, tensor<{w_i32.size}xi32>, tensor<{b_i32.size}xi32>, tensor<{n_out_i32}xi32>)
  check.file.write.npy value(%out) path("bf16_out.npy") mode(always) : tensor<{n_out_i32}xi32>
  check.return
}}

check.case public @bench_bf16_wmma_case {{
  %x = check.file.read.npy path("{work / 'bf16_x.npy'}") : tensor<{x_i32.size}xi32>
  %w = check.file.read.npy path("{work / 'bf16_w.npy'}") : tensor<{w_i32.size}xi32>
  %b = check.file.read.npy path("{work / 'bf16_b.npy'}") : tensor<{b_i32.size}xi32>
  %out = check.generate.fill value(0) : tensor<{n_out_i32}xi32>
  kernel.launch @test_bf16_wmma(%x, %w, %b, %out) : (tensor<{x_i32.size}xi32>, tensor<{w_i32.size}xi32>, tensor<{b_i32.size}xi32>, tensor<{n_out_i32}xi32>)
  check.return
}}

check.benchmark<@bench_bf16_wmma_case> @bench_bf16_wmma {{}}
"""
    p = work / "test_bf16_wmma.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_u16 = np.load(work / "bf16_out.npy").view(np.uint16).reshape(M, N)
        got_f32 = bf16_u16_to_f32(got_u16)
        diff = np.abs(got_f32 - ref_bf16_f32)
        max_abs = float(diff.max())
        snr = float(10.0 * np.log10(np.mean(ref_bf16_f32 ** 2) / max(np.mean(diff ** 2), 1e-30)))
        assert max_abs <= 0.25 and snr > 40.0, f"bf16_wmma mismatch: max_abs={max_abs}, snr={snr:.1f} dB"
        return f"max_abs={max_abs:.4g}, SNR={snr:.1f} dB"

    return {
        "name": "linear/bf16_wmma (64x128 k64)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/motif/linear_tiled.loom", REPO_ROOT / "kernels/linear/bf16_wmma.loom"],
        "test_cases": ["@test_bf16_wmma_parity"],
        "verify": verify,
        "flops": 2 * M * K * N,
        "bytes": (M * K + N * K + M * N) * 2,
    }


def gen_q4_0_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(102)
    x = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    codes, scales = quantize_q4_0_aligned(w)
    w_rec = dequantize_q4_0_aligned(codes, scales)
    ref = (x @ w_rec.T).astype(np.float32)

    x_flat = x.reshape(-1)
    c_i8 = codes.view(np.int8).reshape(-1)
    s_i8 = scales.view(np.int8).reshape(-1)
    np.save(work / "q4_0_x.npy", x_flat)
    np.save(work / "q4_0_codes.npy", c_i8)
    np.save(work / "q4_0_scales.npy", s_i8)

    loom = f"""
amdgpu.target<gfx11-generic> @test_q4_0_w32 {{subgroup_size = 32}}

template.decl @linear.q4_0_gemv_mt1(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)

kernel.def target(@test_q4_0_w32) @test_q4_0_gemv() {{
  %rt = index.constant {M // 4} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_0_gemv_mt1>(%M, %K, %T, %rb, %x, %codes, %scales, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4_0_parity {{
  %x = check.file.read.npy path("{work / 'q4_0_x.npy'}") : tensor<{x_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'q4_0_codes.npy'}") : tensor<{c_i8.size}xi8>
  %scales = check.file.read.npy path("{work / 'q4_0_scales.npy'}") : tensor<{s_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_0_gemv(%x, %codes, %scales, %out) : (tensor<{x_flat.size}xf32>, tensor<{c_i8.size}xi8>, tensor<{s_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_0_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_q4_0_case {{
  %x = check.file.read.npy path("{work / 'q4_0_x.npy'}") : tensor<{x_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'q4_0_codes.npy'}") : tensor<{c_i8.size}xi8>
  %scales = check.file.read.npy path("{work / 'q4_0_scales.npy'}") : tensor<{s_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_0_gemv(%x, %codes, %scales, %out) : (tensor<{x_flat.size}xf32>, tensor<{c_i8.size}xi8>, tensor<{s_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_q4_0_case> @bench_q4_0 {{}}
"""
    p = work / "test_q4_0.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got = np.load(work / "q4_0_out.npy").reshape(T, M)
        max_abs = float(np.max(np.abs(got - ref)))
        assert max_abs < 1.0e-3, f"q4_0 mismatch: max_abs={max_abs}"
        return f"max_abs={max_abs:.2e}"

    return {
        "name": "linear/q4_0 (mt1 GEMV)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/linear/q4_0.loom"],
        "test_cases": ["@test_q4_0_parity"],
        "verify": verify,
        "bytes": codes.nbytes + scales.nbytes + x.nbytes + ref.nbytes,
    }


def gen_q4_k_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(103)
    x = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    w_q4k = q4k_encode_matrix(w)
    w_rec = q4k_decode_matrix(w_q4k, M, K)
    ref = (x @ w_rec.T).astype(np.float32)

    x_flat = x.reshape(-1)
    w_i8 = w_q4k.view(np.int8).reshape(-1)
    np.save(work / "q4_k_x.npy", x_flat)
    np.save(work / "q4_k_w.npy", w_i8)

    loom = f"""
amdgpu.target<gfx11-generic> @test_q4_k_w32 {{subgroup_size = 32}}

template.decl @linear.q4_k_gemv_ks4_2r(%out_dim: index, %in_dim: index, %tokens: index, %groups: index, %round_bf16: i1, %x: buffer, %w: buffer, %out: buffer)
template.decl @linear.q4_k_gemv_p160_4r(%out_dim: index, %in_dim: index, %tokens: index, %groups: index, %round_bf16: i1, %x: buffer, %w: buffer, %out: buffer)

kernel.def target(@test_q4_k_w32) @test_q4_k_ks4_2r() {{
  %rg = index.constant {M // 2} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rg, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %G = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_k_gemv_ks4_2r>(%M, %K, %T, %G, %rb, %x, %w, %out) : (index, index, index, index, i1, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_q4_k_w32) @test_q4_k_p160_4r() {{
  %pg = index.constant 160 : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%pg, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %G = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_k_gemv_p160_4r>(%M, %K, %T, %G, %rb, %x, %w, %out) : (index, index, index, index, i1, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4_k_ks4_parity {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_ks4_2r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_k_ks4_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @test_q4_k_p160_parity {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_p160_4r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_k_p160_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_q4_k_ks4_case {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_ks4_2r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.case public @bench_q4_k_p160_case {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_p160_4r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_q4_k_ks4_case> @bench_q4_k_ks4 {{}}
check.benchmark<@bench_q4_k_p160_case> @bench_q4_k_p160 {{}}
"""
    p = work / "test_q4_k.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_ks4 = np.load(work / "q4_k_ks4_out.npy").reshape(T, M)
        got_p160 = np.load(work / "q4_k_p160_out.npy").reshape(T, M)
        e_ks4 = float(np.max(np.abs(got_ks4 - ref)))
        e_p160 = float(np.max(np.abs(got_p160 - ref)))
        assert e_ks4 < 2.0e-3 and e_p160 < 2.0e-3, f"q4_k mismatch: ks4={e_ks4}, p160={e_p160}"
        return f"ks4 max_abs={e_ks4:.2e}, p160 max_abs={e_p160:.2e}"

    return {
        "name": "linear/q4_k (ks4_2r + p160_4r)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/linear/q4_k.loom"],
        "test_cases": ["@test_q4_k_ks4_parity", "@test_q4_k_p160_parity"],
        "verify": verify,
        "bytes": w_q4k.nbytes + x.nbytes + ref.nbytes,
    }


def gen_lds12_ht5_wht_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(104)
    cb_f32, _ = make_ht12_codebook()
    su128, _ = make_ht12_shared_signs()
    x_raw = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    x_wht_ref = wht_block_np(x_raw.reshape(T, K // 128, 128) * su128[None, None, :], 128).reshape(T, K)

    codes_u8 = rng.integers(0, 32, size=(M, K), dtype=np.uint8)
    packed_u32 = pack_ht_msb_u32(codes_u8, bits=5)
    scales = rng.uniform(0.05, 0.25, size=(M,)).astype(np.float32)
    w_rec = decode_ht12_np(codes_u8, cb_f32, bits=5) * scales[:, None]
    y_ref = (x_wht_ref @ w_rec.T).astype(np.float32)

    x_raw_flat = x_raw.reshape(-1)
    x_wht_flat = x_wht_ref.reshape(-1)
    c_i32 = packed_u32.view(np.int32).reshape(-1)
    np.save(work / "ht5_x_raw.npy", x_raw_flat)
    np.save(work / "ht5_su128.npy", su128)
    np.save(work / "ht5_x_wht.npy", x_wht_flat)
    np.save(work / "ht5_codes.npy", c_i32)
    np.save(work / "ht5_scales.npy", scales)
    np.save(work / "ht5_cb.npy", cb_f32)

    loom = f"""
amdgpu.target<gfx11-generic> @test_ht5_w32 {{subgroup_size = 32}}

template.decl @transform.wht128_sign(%K: index, %T: index, %x: buffer, %su: buffer, %out: buffer)
template.decl @linear.lds12_ht5_gemv_mt1(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer)

kernel.def target(@test_ht5_w32) @test_wht128() {{
  %k128 = index.constant {K // 128} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%k128, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %su: buffer, %out: buffer) {{
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  template.apply<@transform.wht128_sign>(%K, %T, %x, %su, %out) : (index, index, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_ht5_w32) @test_ht5_gemv() {{
  %rt = index.constant {M // 8} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%rt, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.lds12_ht5_gemv_mt1>(%M, %K, %T, %rb, %x, %codes, %scales, %cb, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_wht128_parity {{
  %x = check.file.read.npy path("{work / 'ht5_x_raw.npy'}") : tensor<{x_raw_flat.size}xf32>
  %su = check.file.read.npy path("{work / 'ht5_su128.npy'}") : tensor<128xf32>
  %out = check.generate.fill value(0.0) : tensor<{x_raw_flat.size}xf32>
  kernel.launch @test_wht128(%x, %su, %out) : (tensor<{x_raw_flat.size}xf32>, tensor<128xf32>, tensor<{x_raw_flat.size}xf32>)
  check.file.write.npy value(%out) path("wht128_out.npy") mode(always) : tensor<{x_raw_flat.size}xf32>
  check.return
}}

check.case public @test_ht5_parity {{
  %x = check.file.read.npy path("{work / 'ht5_x_wht.npy'}") : tensor<{x_wht_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'ht5_codes.npy'}") : tensor<{c_i32.size}xi32>
  %scales = check.file.read.npy path("{work / 'ht5_scales.npy'}") : tensor<{M}xf32>
  %cb = check.file.read.npy path("{work / 'ht5_cb.npy'}") : tensor<4096xf32>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_ht5_gemv(%x, %codes, %scales, %cb, %out) : (tensor<{x_wht_flat.size}xf32>, tensor<{c_i32.size}xi32>, tensor<{M}xf32>, tensor<4096xf32>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("ht5_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_ht5_case {{
  %x = check.file.read.npy path("{work / 'ht5_x_wht.npy'}") : tensor<{x_wht_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'ht5_codes.npy'}") : tensor<{c_i32.size}xi32>
  %scales = check.file.read.npy path("{work / 'ht5_scales.npy'}") : tensor<{M}xf32>
  %cb = check.file.read.npy path("{work / 'ht5_cb.npy'}") : tensor<4096xf32>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_ht5_gemv(%x, %codes, %scales, %cb, %out) : (tensor<{x_wht_flat.size}xf32>, tensor<{c_i32.size}xi32>, tensor<{M}xf32>, tensor<4096xf32>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_ht5_case> @bench_ht5 {{}}
"""
    p = work / "test_lds12_ht5_wht.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_wht = np.load(work / "wht128_out.npy").reshape(T, K)
        got_ht5 = np.load(work / "ht5_out.npy").reshape(T, M)
        e_wht = float(np.max(np.abs(got_wht - x_wht_ref)))
        e_ht5 = float(np.max(np.abs(got_ht5 - y_ref)))
        assert e_wht < 1.0e-5 and e_ht5 < 2.0e-3, f"ht5/wht mismatch: wht={e_wht}, ht5={e_ht5}"
        return f"wht128 max_abs={e_wht:.2e}, ht5 max_abs={e_ht5:.2e}"

    return {
        "name": "norm_rope/wht + linear/lds12_ht5",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/norm_rope/wht.loom", REPO_ROOT / "kernels/linear/lds12_ht5.loom"],
        "test_cases": ["@test_wht128_parity", "@test_ht5_parity"],
        "verify": verify,
        "bytes": packed_u32.nbytes + scales.nbytes + cb_f32.nbytes + x_wht_ref.nbytes + y_ref.nbytes,
    }


def gen_mhc4_and_fork_case(work: Path) -> dict:
    rows, iters = 16, 20
    rng = np.random.default_rng(105)
    mix = rng.normal(0.0, 0.5, size=(rows, 32)).astype(np.float32)
    mix[:, 24] = rng.uniform(0.5, 1.5, size=(rows,)).astype(np.float32)
    scale = np.array([0.8, 0.9, 1.1], dtype=np.float32)
    base = rng.normal(0.0, 0.2, size=(24,)).astype(np.float32)
    eps = 1.0e-6
    ref = np.zeros((rows, 24), dtype=np.float32)
    for r in range(rows):
        inv = mix[r, 24]
        zp = mix[r, 0:4] * (scale[0] * inv) + base[0:4]
        ref[r, 0:4] = 1.0 / (1.0 + np.exp(-zp)) + eps
        zq = mix[r, 4:8] * (scale[1] * inv) + base[4:8]
        ref[r, 4:8] = 2.0 / (1.0 + np.exp(-zq))
        c = (mix[r, 8:24] * (scale[2] * inv) + base[8:24]).reshape(4, 4)
        c = c - c.max(axis=1, keepdims=True)
        e = np.exp(c)
        m = e / e.sum(axis=1, keepdims=True) + eps
        m = m / (m.sum(axis=0, keepdims=True) + eps)
        for _ in range(1, iters):
            m = m / (m.sum(axis=1, keepdims=True) + eps)
            m = m / (m.sum(axis=0, keepdims=True) + eps)
        ref[r, 8:24] = m.reshape(16)

    mix_flat = mix.reshape(-1)
    np.save(work / "mhc4_mix.npy", mix_flat)
    np.save(work / "mhc4_scale.npy", scale)
    np.save(work / "mhc4_base.npy", base)

    # Recurrent fork test (span 0 non-speculative preserves [16..24); span 1 speculative overwrites all)
    vec4_count = 64
    skip_lo, skip_hi = 16, 24
    slot_bytes = vec4_count * 16
    meta = np.zeros(4 + 2 * 9, dtype=np.int32)
    meta[0] = 2
    meta[4 + 1], meta[4 + 3], meta[4 + 6] = 10, 0, 0
    meta[4 + 9 + 1], meta[4 + 9 + 3], meta[4 + 9 + 6] = 20, 1, 4
    origins = np.zeros((4, 5), dtype=np.int64)
    origins[0] = [0, slot_bytes, 0, 10, 0]
    origins[1] = [2 * slot_bytes, 3 * slot_bytes, 0, 20, 0]
    arena = np.zeros((4, vec4_count, 4), dtype=np.int32)
    arena[0], arena[1], arena[2], arena[3] = 111, 222, 333, 444
    arena_ref = arena.copy()
    arena_ref[1, :skip_lo] = 111
    arena_ref[1, skip_hi:] = 111
    arena_ref[3, :] = 333

    origins_i32 = origins.view(np.int32).reshape(-1)
    arena_flat = arena.reshape(-1)
    np.save(work / "fork_meta.npy", meta)
    np.save(work / "fork_origins.npy", origins_i32)
    np.save(work / "fork_arena.npy", arena_flat)

    loom = f"""
amdgpu.target<gfx11-generic> @test_sys_w32 {{subgroup_size = 32}}

template.decl @mhc4.split_sinkhorn(%rows: index, %iters: index, %mix: buffer, %scale: buffer, %base: buffer, %out: buffer)
template.decl @runtime.recurrent_fork(%spans: index, %max_rows: index, %vec4_count: index, %skip_lo: index, %skip_hi: index, %meta: buffer, %origins: buffer, %arena: buffer)

kernel.def target(@test_sys_w32) @test_mhc4() {{
  %rows = index.constant {rows} : index
  %c1 = index.constant 1 : index
  %th = index.constant 32 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%mix: buffer, %scale: buffer, %base: buffer, %out: buffer) {{
  %rows = index.constant {rows} : index
  %iters = index.constant {iters} : index
  template.apply<@mhc4.split_sinkhorn>(%rows, %iters, %mix, %scale, %base, %out) : (index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_sys_w32) @test_fork() {{
  %n = index.constant 256 : index
  %sp = index.constant 2 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%n, %sp, %c1) workgroup_size(%n, %c1, %c1) : index
}} launch(%meta: buffer, %origins: buffer, %arena: buffer) {{
  %spans = index.constant 2 : index
  %max_rows = index.constant 4 : index
  %vc = index.constant {vec4_count} : index
  %slo = index.constant {skip_lo} : index
  %shi = index.constant {skip_hi} : index
  template.apply<@runtime.recurrent_fork>(%spans, %max_rows, %vc, %slo, %shi, %meta, %origins, %arena) : (index, index, index, index, index, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_mhc4_parity {{
  %mix = check.file.read.npy path("{work / 'mhc4_mix.npy'}") : tensor<{mix_flat.size}xf32>
  %scale = check.file.read.npy path("{work / 'mhc4_scale.npy'}") : tensor<3xf32>
  %base = check.file.read.npy path("{work / 'mhc4_base.npy'}") : tensor<24xf32>
  %out = check.generate.fill value(0.0) : tensor<{rows * 24}xf32>
  kernel.launch @test_mhc4(%mix, %scale, %base, %out) : (tensor<{mix_flat.size}xf32>, tensor<3xf32>, tensor<24xf32>, tensor<{rows * 24}xf32>)
  check.file.write.npy value(%out) path("mhc4_out.npy") mode(always) : tensor<{rows * 24}xf32>
  check.return
}}

check.case public @test_fork_parity {{
  %meta = check.file.read.npy path("{work / 'fork_meta.npy'}") : tensor<{meta.size}xi32>
  %origins = check.file.read.npy path("{work / 'fork_origins.npy'}") : tensor<{origins_i32.size}xi32>
  %arena = check.file.read.npy path("{work / 'fork_arena.npy'}") : tensor<{arena_flat.size}xi32>
  kernel.launch @test_fork(%meta, %origins, %arena) : (tensor<{meta.size}xi32>, tensor<{origins_i32.size}xi32>, tensor<{arena_flat.size}xi32>)
  check.file.write.npy value(%arena) path("fork_out.npy") mode(always) : tensor<{arena_flat.size}xi32>
  check.return
}}
"""
    p = work / "test_mhc4_fork.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_mhc4 = np.load(work / "mhc4_out.npy").reshape(rows, 24)
        e_mhc4 = float(np.max(np.abs(got_mhc4 - ref)))
        assert e_mhc4 < 1.0e-4, f"mhc4 mismatch: max_abs={e_mhc4}"
        got_arena = np.load(work / "fork_out.npy").reshape(4, vec4_count, 4)
        assert np.array_equal(got_arena, arena_ref), "recurrent_fork bitwise mismatch"
        return f"mhc4 max_abs={e_mhc4:.2e}, recurrent_fork=BITWISE EXACT"

    return {
        "name": "norm_rope/mhc4 + runtime/recurrent_fork",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/norm_rope/mhc4.loom", REPO_ROOT / "kernels/runtime/recurrent_fork.loom"],
        "test_cases": ["@test_mhc4_parity", "@test_fork_parity"],
        "verify": verify,
    }


def gen_moe_route_sort_case(work: Path) -> dict:
    n_experts, tile_m, pairs, ng_cap = 128, 16, 1024, 512
    rng = np.random.default_rng(106)
    ids = rng.integers(0, n_experts, size=(pairs,), dtype=np.int32)
    np.save(work / "moe_ids.npy", ids)

    # Exact CPU reference for groups & group_count
    counts = np.bincount(ids, minlength=n_experts)
    ref_groups = []
    off = 0
    for e in range(n_experts):
        c = int(counts[e])
        for s in range(0, c, tile_m):
            ref_groups.append((e, off + s, min(tile_m, c - s)))
        off += c
    ref_ng = len(ref_groups)
    ref_groups_arr = np.array(ref_groups, dtype=np.int32)

    loom = f"""
amdgpu.target<gfx11-generic> @test_moe_w32 {{subgroup_size = 32}}

template.decl @moe.route_sort_tiled(%n_experts: index, %tile_m: index, %pairs: index, %ng_cap: index, %ids: buffer, %groups: buffer, %group_count: buffer, %route_list: buffer)

kernel.def target(@test_moe_w32) @test_moe_route_sort() {{
  %c1 = index.constant 1 : index
  %c512 = index.constant 512 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c512, %c1, %c1) : index
}} launch(%ids: buffer, %groups: buffer, %group_count: buffer, %route_list: buffer) {{
  %ne = index.constant {n_experts} : index
  %tm = index.constant {tile_m} : index
  %pr = index.constant {pairs} : index
  %nc = index.constant {ng_cap} : index
  template.apply<@moe.route_sort_tiled>(%ne, %tm, %pr, %nc, %ids, %groups, %group_count, %route_list) : (index, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_moe_route_sort_parity {{
  %ids = check.file.read.npy path("{work / 'moe_ids.npy'}") : tensor<{pairs}xi32>
  %groups = check.generate.fill value(0) : tensor<{ng_cap * 3}xi32>
  %gcnt = check.generate.fill value(0) : tensor<1xi32>
  %rlist = check.generate.fill value(-1) : tensor<{pairs}xi32>
  kernel.launch @test_moe_route_sort(%ids, %groups, %gcnt, %rlist) : (tensor<{pairs}xi32>, tensor<{ng_cap * 3}xi32>, tensor<1xi32>, tensor<{pairs}xi32>)
  check.file.write.npy value(%groups) path("moe_groups.npy") mode(always) : tensor<{ng_cap * 3}xi32>
  check.file.write.npy value(%gcnt) path("moe_gcnt.npy") mode(always) : tensor<1xi32>
  check.file.write.npy value(%rlist) path("moe_rlist.npy") mode(always) : tensor<{pairs}xi32>
  check.return
}}
"""
    p = work / "test_moe_route_sort.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_ng = int(np.load(work / "moe_gcnt.npy")[0])
        got_groups = np.load(work / "moe_groups.npy").reshape(ng_cap, 3)[:got_ng]
        got_rlist = np.load(work / "moe_rlist.npy")
        assert got_ng == ref_ng, f"group_count mismatch: {got_ng} vs {ref_ng}"
        assert np.array_equal(got_groups, ref_groups_arr), "groups table mismatch"
        assert np.array_equal(np.sort(got_rlist), np.arange(pairs, dtype=np.int32)), "route_list not a permutation"
        # Every pair in each group must route to that group's expert
        for e, st, cnt in got_groups:
            assert np.all(ids[got_rlist[st : st + cnt]] == e), f"wrong expert in group {(e, st, cnt)}"
        return f"groups={got_ng}, exact permutation & expert grouping"

    return {
        "name": "moe/route_sort (tiled histogram+scatter)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/moe/route_sort.loom"],
        "test_cases": ["@test_moe_route_sort_parity"],
        "verify": verify,
    }


def gen_wave2_batch_and_fp8_case(work: Path) -> dict:
    # 1. Q4_0 mt4 (T=4), Q4_K ks4_4r (T=1), LDS12-HT5 mt4 (T=4), FP8 blk128 mt1 (T=1)
    M, K, T4 = 4096, 4096, 4
    rng = np.random.default_rng(201)
    x4 = rng.normal(0.0, 0.4, size=(T4, K)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)

    q4_codes, q4_scales = quantize_q4_0_aligned(w)
    q4_ref = (x4 @ dequantize_q4_0_aligned(q4_codes, q4_scales).T).astype(np.float32)

    q4k_w = q4k_encode_matrix(w)
    q4k_ref = (x4[:1] @ q4k_decode_matrix(q4k_w, M, K).T).astype(np.float32)

    cb_f32, _ = make_ht12_codebook()
    ht5_u8 = rng.integers(0, 32, size=(M, K), dtype=np.uint8)
    ht5_packed = pack_ht_msb_u32(ht5_u8, bits=5)
    ht5_scales = rng.uniform(0.05, 0.25, size=(M,)).astype(np.float32)
    ht5_ref = (x4 @ (decode_ht12_np(ht5_u8, cb_f32, bits=5) * ht5_scales[:, None]).T).astype(np.float32)

    fp8_codes, fp8_scales = quantize_fp8_e4m3_blk128(w)
    fp8_ref = (x4[:1] @ dequantize_fp8_e4m3_blk128(fp8_codes, fp8_scales).T).astype(np.float32)

    np.save(work / "w2_x4.npy", x4.reshape(-1))
    np.save(work / "w2_x1.npy", x4[:1].reshape(-1))
    np.save(work / "w2_q4_c.npy", q4_codes.view(np.int8).reshape(-1))
    np.save(work / "w2_q4_s.npy", q4_scales.view(np.int8).reshape(-1))
    np.save(work / "w2_q4k_w.npy", q4k_w.view(np.int8).reshape(-1))
    np.save(work / "w2_ht5_c.npy", ht5_packed.view(np.int32).reshape(-1))
    np.save(work / "w2_ht5_s.npy", ht5_scales)
    np.save(work / "w2_ht5_cb.npy", cb_f32)
    np.save(work / "w2_fp8_c.npy", fp8_codes.view(np.int8).reshape(-1))
    np.save(work / "w2_fp8_s.npy", fp8_scales.view(np.int8).reshape(-1))

    loom = f"""
amdgpu.target<gfx11-generic> @test_w2_w32 {{subgroup_size = 32}}

template.decl @linear.q4_0_gemv_mt4(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)
template.decl @linear.q4_k_gemv_ks4_4r(%out_dim: index, %in_dim: index, %tokens: index, %groups: index, %round_bf16: i1, %x: buffer, %w: buffer, %out: buffer)
template.decl @linear.lds12_ht5_gemv_mt4(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer)
template.decl @linear.fp8_blk128_gemv_mt1(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)

kernel.def target(@test_w2_w32) @test_q4_0_mt4() {{
  %rt = index.constant {M // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T4} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_0_gemv_mt4>(%M, %K, %T, %rb, %x, %codes, %scales, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w2_w32) @test_q4_k_ks4_4r() {{
  %rg = index.constant {M // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rg, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant 1 : index
  %G = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_k_gemv_ks4_4r>(%M, %K, %T, %G, %rb, %x, %w, %out) : (index, index, index, index, i1, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w2_w32) @test_ht5_mt4() {{
  %rt = index.constant {M // 8} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%rt, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T4} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.lds12_ht5_gemv_mt4>(%M, %K, %T, %rb, %x, %codes, %scales, %cb, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w2_w32) @test_fp8_mt1() {{
  %rt = index.constant {M // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.fp8_blk128_gemv_mt1>(%M, %K, %T, %rb, %x, %codes, %scales, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4_0_mt4_parity {{
  %x = check.file.read.npy path("{work / 'w2_x4.npy'}") : tensor<{T4 * K}xf32>
  %c = check.file.read.npy path("{work / 'w2_q4_c.npy'}") : tensor<{q4_codes.size}xi8>
  %s = check.file.read.npy path("{work / 'w2_q4_s.npy'}") : tensor<{q4_scales.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{T4 * M}xf32>
  kernel.launch @test_q4_0_mt4(%x, %c, %s, %o) : (tensor<{T4 * K}xf32>, tensor<{q4_codes.size}xi8>, tensor<{q4_scales.nbytes}xi8>, tensor<{T4 * M}xf32>)
  check.file.write.npy value(%o) path("w2_q4_mt4_out.npy") mode(always) : tensor<{T4 * M}xf32>
  check.return
}}

check.case public @test_q4_k_ks4_4r_parity {{
  %x = check.file.read.npy path("{work / 'w2_x1.npy'}") : tensor<{K}xf32>
  %w = check.file.read.npy path("{work / 'w2_q4k_w.npy'}") : tensor<{q4k_w.size}xi8>
  %o = check.generate.fill value(0.0) : tensor<{M}xf32>
  kernel.launch @test_q4_k_ks4_4r(%x, %w, %o) : (tensor<{K}xf32>, tensor<{q4k_w.size}xi8>, tensor<{M}xf32>)
  check.file.write.npy value(%o) path("w2_q4k_4r_out.npy") mode(always) : tensor<{M}xf32>
  check.return
}}

check.case public @test_ht5_mt4_parity {{
  %x = check.file.read.npy path("{work / 'w2_x4.npy'}") : tensor<{T4 * K}xf32>
  %c = check.file.read.npy path("{work / 'w2_ht5_c.npy'}") : tensor<{ht5_packed.size}xi32>
  %s = check.file.read.npy path("{work / 'w2_ht5_s.npy'}") : tensor<{M}xf32>
  %cb = check.file.read.npy path("{work / 'w2_ht5_cb.npy'}") : tensor<4096xf32>
  %o = check.generate.fill value(0.0) : tensor<{T4 * M}xf32>
  kernel.launch @test_ht5_mt4(%x, %c, %s, %cb, %o) : (tensor<{T4 * K}xf32>, tensor<{ht5_packed.size}xi32>, tensor<{M}xf32>, tensor<4096xf32>, tensor<{T4 * M}xf32>)
  check.file.write.npy value(%o) path("w2_ht5_mt4_out.npy") mode(always) : tensor<{T4 * M}xf32>
  check.return
}}

check.case public @test_fp8_mt1_parity {{
  %x = check.file.read.npy path("{work / 'w2_x1.npy'}") : tensor<{K}xf32>
  %c = check.file.read.npy path("{work / 'w2_fp8_c.npy'}") : tensor<{fp8_codes.size}xi8>
  %s = check.file.read.npy path("{work / 'w2_fp8_s.npy'}") : tensor<{fp8_scales.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{M}xf32>
  kernel.launch @test_fp8_mt1(%x, %c, %s, %o) : (tensor<{K}xf32>, tensor<{fp8_codes.size}xi8>, tensor<{fp8_scales.nbytes}xi8>, tensor<{M}xf32>)
  check.file.write.npy value(%o) path("w2_fp8_out.npy") mode(always) : tensor<{M}xf32>
  check.return
}}

check.case public @bench_fp8_case {{
  %x = check.file.read.npy path("{work / 'w2_x1.npy'}") : tensor<{K}xf32>
  %c = check.file.read.npy path("{work / 'w2_fp8_c.npy'}") : tensor<{fp8_codes.size}xi8>
  %s = check.file.read.npy path("{work / 'w2_fp8_s.npy'}") : tensor<{fp8_scales.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{M}xf32>
  kernel.launch @test_fp8_mt1(%x, %c, %s, %o) : (tensor<{K}xf32>, tensor<{fp8_codes.size}xi8>, tensor<{fp8_scales.nbytes}xi8>, tensor<{M}xf32>)
  check.return
}}

check.benchmark<@bench_fp8_case> @bench_fp8 {{}}
"""
    p = work / "test_wave2_linear.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_q4 = float(np.max(np.abs(np.load(work / "w2_q4_mt4_out.npy").reshape(T4, M) - q4_ref)))
        e_q4k = float(np.max(np.abs(np.load(work / "w2_q4k_4r_out.npy").reshape(1, M) - q4k_ref)))
        e_ht5 = float(np.max(np.abs(np.load(work / "w2_ht5_mt4_out.npy").reshape(T4, M) - ht5_ref)))
        e_fp8 = float(np.max(np.abs(np.load(work / "w2_fp8_out.npy").reshape(1, M) - fp8_ref)))
        assert e_q4 < 1e-3 and e_q4k < 2e-3 and e_ht5 < 2e-3 and e_fp8 < 1e-3, (
            f"wave2 linear mismatch: q4={e_q4}, q4k4r={e_q4k}, ht5={e_ht5}, fp8={e_fp8}"
        )
        return f"q4_mt4={e_q4:.2e}, q4k_4r={e_q4k:.2e}, ht5_mt4={e_ht5:.2e}, fp8={e_fp8:.2e}"

    return {
        "name": "wave2 linear (q4_0_mt4 + q4_k_4r + ht5_mt4 + fp8_blk128)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/linear/q4_0.loom",
            REPO_ROOT / "kernels/linear/q4_k.loom",
            REPO_ROOT / "kernels/linear/lds12_ht5.loom",
            REPO_ROOT / "kernels/linear/fp8_block.loom",
        ],
        "test_cases": [
            "@test_q4_0_mt4_parity",
            "@test_q4_k_ks4_4r_parity",
            "@test_ht5_mt4_parity",
            "@test_fp8_mt1_parity",
        ],
        "verify": verify,
        "bytes": fp8_codes.nbytes + fp8_scales.nbytes + x4[:1].nbytes + fp8_ref.nbytes,
    }


def gen_wave2_systems_case(work: Path) -> dict:
    # 1. MoE weighted_reduce (T=4, routes=6, H=1024, add_shared=true)
    T_m, R_m, H_m = 4, 6, 1024
    rng = np.random.default_rng(202)
    down = rng.normal(0.0, 0.5, size=(T_m, R_m, H_m)).astype(np.float32)
    wts = rng.uniform(0.05, 0.5, size=(T_m, R_m)).astype(np.float32)
    shared = rng.normal(0.0, 0.3, size=(T_m, H_m)).astype(np.float32)
    moe_ref = np.einsum("tr,trh->th", wts, down) + shared

    # 2. Compact active rows (T=32, H=512, max_active=8, n_active=5)
    T_c, H_c, MA_c, NA_c = 32, 512, 8, 5
    hidden = rng.normal(0.0, 1.0, size=(T_c, H_c)).astype(np.float32)
    row_map = np.array([0, 7, 15, 22, 31, 0, 0, 0], dtype=np.int32)
    n_active = np.array([NA_c], dtype=np.int32)
    compact_ref = np.zeros((MA_c, H_c), dtype=np.float32)
    compact_ref[:NA_c] = hidden[row_map[:NA_c]]

    # 3. GDN single-token step (heads=8, head_dim=128)
    heads = 8
    d_tot = heads * 128
    qkv_f32 = rng.normal(0.0, 0.5, size=(3 * d_tot,)).astype(np.float32)
    qkv_u16 = f32_to_bf16_u16(qkv_f32)
    qkv_eff = bf16_u16_to_f32(qkv_u16)
    beta = rng.uniform(0.1, 0.9, size=(heads,)).astype(np.float32)
    g = rng.uniform(-1.5, -0.05, size=(heads,)).astype(np.float32)
    state = rng.normal(0.0, 0.2, size=(heads, 128, 128)).astype(np.float32)

    state_ref = np.empty_like(state)
    gdn_out_ref = np.empty((d_tot,), dtype=np.float32)
    for h in range(heads):
        q = qkv_eff[h * 128 : (h + 1) * 128]
        k = qkv_eff[d_tot + h * 128 : d_tot + (h + 1) * 128]
        v = qkv_eff[2 * d_tot + h * 128 : 2 * d_tot + (h + 1) * 128]
        qn = q / np.sqrt(np.sum(q * q) + 1.0e-6) * (1.0 / np.sqrt(128.0))
        kn = k / np.sqrt(np.sum(k * k) + 1.0e-6)
        s_dec = state[h] * np.exp(g[h])
        kv_mem = s_dec @ kn
        delta = beta[h] * (v - kv_mem)
        s_new = s_dec + np.outer(delta, kn)
        state_ref[h] = s_new
        gdn_out_ref[h * 128 : (h + 1) * 128] = bf16_u16_to_f32(f32_to_bf16_u16(s_new @ qn))

    np.save(work / "sys_down.npy", down.reshape(-1))
    np.save(work / "sys_wts.npy", wts.reshape(-1))
    np.save(work / "sys_sh.npy", shared.reshape(-1))
    np.save(work / "sys_hid.npy", hidden.reshape(-1))
    np.save(work / "sys_rmap.npy", row_map)
    np.save(work / "sys_nact.npy", n_active)
    np.save(work / "sys_qkv.npy", qkv_u16.view(np.int32).reshape(-1))
    np.save(work / "sys_beta.npy", beta)
    np.save(work / "sys_g.npy", g)
    np.save(work / "sys_state.npy", state.reshape(-1))

    loom = f"""
amdgpu.target<gfx11-generic> @test_w2s_w32 {{subgroup_size = 32}}

template.decl @moe.weighted_reduce(%tokens: index, %hidden: index, %routes: index, %add_shared: i1, %round_bf16: i1, %down: buffer, %weights: buffer, %shared: buffer, %out: buffer)
template.decl @runtime.compact_active_rows(%T: index, %hidden: index, %max_active: index, %hidden_buf: buffer, %row_map: buffer, %n_active: buffer, %out: buffer)
template.decl @attention.gdn_step_d128_bf16(%heads: index, %qkv: buffer, %beta_buf: buffer, %g_buf: buffer, %state_io: buffer, %out_buf: buffer)

kernel.def target(@test_w2s_w32) @test_moe_reduce() {{
  %gx = index.constant {H_m // 256} : index
  %gy = index.constant {T_m} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%down: buffer, %wts: buffer, %sh: buffer, %out: buffer) {{
  %T = index.constant {T_m} : index
  %H = index.constant {H_m} : index
  %R = index.constant {R_m} : index
  %add_sh = scalar.constant true : i1
  %rb = scalar.constant false : i1
  template.apply<@moe.weighted_reduce>(%T, %H, %R, %add_sh, %rb, %down, %wts, %sh, %out) : (index, index, index, i1, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w2s_w32) @test_compact_rows() {{
  %gx = index.constant 1 : index
  %gy = index.constant {MA_c} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%hid: buffer, %rmap: buffer, %nact: buffer, %out: buffer) {{
  %T = index.constant {T_c} : index
  %H = index.constant {H_c} : index
  %MA = index.constant {MA_c} : index
  template.apply<@runtime.compact_active_rows>(%T, %H, %MA, %hid, %rmap, %nact, %out) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w2s_w32) @test_gdn_step() {{
  %gx = index.constant {heads * 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%qkv: buffer, %beta: buffer, %g: buffer, %st: buffer, %out: buffer) {{
  %H = index.constant {heads} : index
  template.apply<@attention.gdn_step_d128_bf16>(%H, %qkv, %beta, %g, %st, %out) : (index, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_moe_reduce_parity {{
  %d = check.file.read.npy path("{work / 'sys_down.npy'}") : tensor<{down.size}xf32>
  %w = check.file.read.npy path("{work / 'sys_wts.npy'}") : tensor<{wts.size}xf32>
  %s = check.file.read.npy path("{work / 'sys_sh.npy'}") : tensor<{shared.size}xf32>
  %o = check.generate.fill value(0.0) : tensor<{T_m * H_m}xf32>
  kernel.launch @test_moe_reduce(%d, %w, %s, %o) : (tensor<{down.size}xf32>, tensor<{wts.size}xf32>, tensor<{shared.size}xf32>, tensor<{T_m * H_m}xf32>)
  check.file.write.npy value(%o) path("sys_moe_out.npy") mode(always) : tensor<{T_m * H_m}xf32>
  check.return
}}

check.case public @test_compact_rows_parity {{
  %h = check.file.read.npy path("{work / 'sys_hid.npy'}") : tensor<{hidden.size}xf32>
  %r = check.file.read.npy path("{work / 'sys_rmap.npy'}") : tensor<{MA_c}xi32>
  %n = check.file.read.npy path("{work / 'sys_nact.npy'}") : tensor<1xi32>
  %o = check.generate.fill value(0.0) : tensor<{MA_c * H_c}xf32>
  kernel.launch @test_compact_rows(%h, %r, %n, %o) : (tensor<{hidden.size}xf32>, tensor<{MA_c}xi32>, tensor<1xi32>, tensor<{MA_c * H_c}xf32>)
  check.file.write.npy value(%o) path("sys_compact_out.npy") mode(always) : tensor<{MA_c * H_c}xf32>
  check.return
}}

check.case public @test_gdn_step_parity {{
  %qkv = check.file.read.npy path("{work / 'sys_qkv.npy'}") : tensor<{(3 * d_tot) // 2}xi32>
  %beta = check.file.read.npy path("{work / 'sys_beta.npy'}") : tensor<{heads}xf32>
  %g = check.file.read.npy path("{work / 'sys_g.npy'}") : tensor<{heads}xf32>
  %st = check.file.read.npy path("{work / 'sys_state.npy'}") : tensor<{state.size}xf32>
  %o = check.generate.fill value(0) : tensor<{d_tot // 2}xi32>
  kernel.launch @test_gdn_step(%qkv, %beta, %g, %st, %o) : (tensor<{(3 * d_tot) // 2}xi32>, tensor<{heads}xf32>, tensor<{heads}xf32>, tensor<{state.size}xf32>, tensor<{d_tot // 2}xi32>)
  check.file.write.npy value(%st) path("sys_gdn_state.npy") mode(always) : tensor<{state.size}xf32>
  check.file.write.npy value(%o) path("sys_gdn_out.npy") mode(always) : tensor<{d_tot // 2}xi32>
  check.return
}}
"""
    p = work / "test_wave2_systems.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_moe = float(np.max(np.abs(np.load(work / "sys_moe_out.npy").reshape(T_m, H_m) - moe_ref)))
        got_c = np.load(work / "sys_compact_out.npy").reshape(MA_c, H_c)
        assert np.array_equal(got_c, compact_ref), "compact_active_rows bitwise mismatch"
        got_st = np.load(work / "sys_gdn_state.npy").reshape(heads, 128, 128)
        got_o = bf16_u16_to_f32(np.load(work / "sys_gdn_out.npy").view(np.uint16).reshape(d_tot))
        e_st = float(np.max(np.abs(got_st - state_ref)))
        e_go = float(np.max(np.abs(got_o - gdn_out_ref)))
        assert e_moe < 1e-5 and e_st < 1e-4 and e_go < 2e-2, f"systems mismatch: moe={e_moe}, st={e_st}, gdn_o={e_go}"
        return f"moe_reduce={e_moe:.2e}, compact=BITWISE EXACT, gdn_state={e_st:.2e}, gdn_out={e_go:.2e}"

    return {
        "name": "wave2 systems (moe/reduce + runtime/compact_logits + attention/gdn_wy)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/moe/reduce.loom",
            REPO_ROOT / "kernels/runtime/compact_logits.loom",
            REPO_ROOT / "kernels/attention/gdn_wy.loom",
        ],
        "test_cases": [
            "@test_moe_reduce_parity",
            "@test_compact_rows_parity",
            "@test_gdn_step_parity",
        ],
        "verify": verify,
    }


def gen_wave3_case(work: Path) -> dict:
    # 1. FP8 blk128 K-split 1-row/WG (M=2048 < K=8192, typical o_proj shape)
    M_f, K_f = 2048, 8192
    rng = np.random.default_rng(301)
    x_f = rng.normal(0.0, 0.4, size=(1, K_f)).astype(np.float32)
    w_f = rng.normal(0.0, 0.25, size=(M_f, K_f)).astype(np.float32)
    fp8_c, fp8_s = quantize_fp8_e4m3_blk128(w_f)
    fp8_ref = (x_f @ dequantize_fp8_e4m3_blk128(fp8_c, fp8_s).T).astype(np.float32)

    # 2. VQ12 down-proj (n_exp=4, pairs=2, out_dim=5120, k_blk64=36 -> in_dim=2304, matches DeepSeek-V4.1)
    n_exp, pairs, out_dim, k_blk64 = 4, 2, 5120, 36
    ids_v = np.array([2, 0], dtype=np.int32)
    mid_v = rng.normal(0.0, 0.5, size=(pairs, k_blk64 * 64)).astype(np.float32)
    cb_v = rng.normal(0.0, 0.4, size=(4096, 8)).astype(np.float16)
    idx_v = rng.integers(0, 4096, size=(n_exp, out_dim, k_blk64, 8), dtype=np.uint16)
    d_idx_v = pack_vq12_idx8(idx_v)
    d_gains_v = rng.uniform(0.1, 0.8, size=(n_exp, out_dim)).astype(np.float16)
    vq12_ref = np.empty((pairs, out_dim), dtype=np.float32)
    for pi in range(pairs):
        e = int(ids_v[pi])
        w_e = dequantize_vq12_expert(d_idx_v[e], d_gains_v[e], cb_v)
        vq12_ref[pi] = mid_v[pi] @ w_e.T

    # 3. 6-gram rolling ring proposer (testing wrap-around past 65,536!)
    hist = rng.integers(100, 50000, size=(65536,), dtype=np.int32)
    hist_len = 66000
    pattern = np.array([701, 702, 703, 704, 705, 706], dtype=np.int32)
    cont_early = np.array([801, 802, 803, 804, 805], dtype=np.int32)
    cont_late = np.array([901, 902, 903, 904, 905], dtype=np.int32)
    # Place earlier match at logical pos 10000..10005, later match at 65533..65538 (wraps ring!)
    for i, tok in enumerate(np.concatenate([pattern, cont_early])):
        hist[(10000 + i) & 65535] = tok
    for i, tok in enumerate(np.concatenate([pattern, cont_late])):
        hist[(65533 + i) & 65535] = tok
    # Place preceding 5 tokens of query at hist_len - 5 .. hist_len - 1
    for i in range(5):
        hist[(hist_len - 5 + i) & 65535] = pattern[i]
    query_tok = int(pattern[5])
    max_k = 5

    np.save(work / "w3_fp8_x.npy", x_f.reshape(-1))
    np.save(work / "w3_fp8_c.npy", fp8_c.view(np.int8).reshape(-1))
    np.save(work / "w3_fp8_s.npy", fp8_s.view(np.int8).reshape(-1))
    np.save(work / "w3_vq_ids.npy", ids_v)
    np.save(work / "w3_vq_mid.npy", mid_v.reshape(-1))
    np.save(work / "w3_vq_cb.npy", cb_v.view(np.int8).reshape(-1))
    np.save(work / "w3_vq_idx.npy", d_idx_v.view(np.int32).reshape(-1))
    np.save(work / "w3_vq_g.npy", d_gains_v.view(np.int8).reshape(-1))
    np.save(work / "w3_ng_hist.npy", hist)

    loom = f"""
amdgpu.target<gfx11-generic> @test_w3_w32 {{subgroup_size = 32}}

template.decl @linear.fp8_blk128_k4_1row(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)
template.decl @linear.vq12_down_dec(%pairs: index, %n_exp: index, %out_dim: index, %k_blk64: index, %round_bf16: i1, %ids: buffer, %mid: buffer, %codebook: buffer, %d_idx: buffer, %d_gains: buffer, %out: buffer)
template.decl @runtime.ngram6_match_ring(%hist_len: i32, %query_tok: i32, %max_k: i32, %hist: buffer, %out_cnt: buffer, %out_toks: buffer)

kernel.def target(@test_w3_w32) @test_fp8_1row() {{
  %m = index.constant {M_f} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%m, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %c: buffer, %s: buffer, %o: buffer) {{
  %M = index.constant {M_f} : index
  %K = index.constant {K_f} : index
  %T = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.fp8_blk128_k4_1row>(%M, %K, %T, %rb, %x, %c, %s, %o) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w3_w32) @test_vq12_down() {{
  %wg = index.constant {out_dim // 256} : index
  %pr = index.constant {pairs} : index
  %c1 = index.constant 1 : index
  %th = index.constant 1024 : index
  kernel.launch.config workgroups(%wg, %pr, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%ids: buffer, %mid: buffer, %cb: buffer, %didx: buffer, %dg: buffer, %out: buffer) {{
  %P = index.constant {pairs} : index
  %E = index.constant {n_exp} : index
  %OD = index.constant {out_dim} : index
  %KB = index.constant {k_blk64} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.vq12_down_dec>(%P, %E, %OD, %KB, %rb, %ids, %mid, %cb, %didx, %dg, %out) : (index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w3_w32) @test_ngram6() {{
  %c1 = index.constant 1 : index
  %th = index.constant 512 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%hist: buffer, %cnt: buffer, %toks: buffer) {{
  %L = scalar.constant {hist_len} : i32
  %q = scalar.constant {query_tok} : i32
  %mk = scalar.constant {max_k} : i32
  template.apply<@runtime.ngram6_match_ring>(%L, %q, %mk, %hist, %cnt, %toks) : (i32, i32, i32, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_fp8_1row_parity {{
  %x = check.file.read.npy path("{work / 'w3_fp8_x.npy'}") : tensor<{K_f}xf32>
  %c = check.file.read.npy path("{work / 'w3_fp8_c.npy'}") : tensor<{fp8_c.size}xi8>
  %s = check.file.read.npy path("{work / 'w3_fp8_s.npy'}") : tensor<{fp8_s.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{M_f}xf32>
  kernel.launch @test_fp8_1row(%x, %c, %s, %o) : (tensor<{K_f}xf32>, tensor<{fp8_c.size}xi8>, tensor<{fp8_s.nbytes}xi8>, tensor<{M_f}xf32>)
  check.file.write.npy value(%o) path("w3_fp8_1row_out.npy") mode(always) : tensor<{M_f}xf32>
  check.return
}}

check.case public @test_vq12_down_parity {{
  %ids = check.file.read.npy path("{work / 'w3_vq_ids.npy'}") : tensor<{pairs}xi32>
  %mid = check.file.read.npy path("{work / 'w3_vq_mid.npy'}") : tensor<{mid_v.size}xf32>
  %cb = check.file.read.npy path("{work / 'w3_vq_cb.npy'}") : tensor<{cb_v.nbytes}xi8>
  %didx = check.file.read.npy path("{work / 'w3_vq_idx.npy'}") : tensor<{d_idx_v.size}xi32>
  %dg = check.file.read.npy path("{work / 'w3_vq_g.npy'}") : tensor<{d_gains_v.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{pairs * out_dim}xf32>
  kernel.launch @test_vq12_down(%ids, %mid, %cb, %didx, %dg, %o) : (tensor<{pairs}xi32>, tensor<{mid_v.size}xf32>, tensor<{cb_v.nbytes}xi8>, tensor<{d_idx_v.size}xi32>, tensor<{d_gains_v.nbytes}xi8>, tensor<{pairs * out_dim}xf32>)
  check.file.write.npy value(%o) path("w3_vq12_out.npy") mode(always) : tensor<{pairs * out_dim}xf32>
  check.return
}}

check.case public @test_ngram6_parity {{
  %h = check.file.read.npy path("{work / 'w3_ng_hist.npy'}") : tensor<65536xi32>
  %c = check.generate.fill value(0) : tensor<1xi32>
  %t = check.generate.fill value(0) : tensor<16xi32>
  kernel.launch @test_ngram6(%h, %c, %t) : (tensor<65536xi32>, tensor<1xi32>, tensor<16xi32>)
  check.file.write.npy value(%c) path("w3_ng_cnt.npy") mode(always) : tensor<1xi32>
  check.file.write.npy value(%t) path("w3_ng_toks.npy") mode(always) : tensor<16xi32>
  check.return
}}

check.case public @bench_fp8_1row_case {{
  %x = check.file.read.npy path("{work / 'w3_fp8_x.npy'}") : tensor<{K_f}xf32>
  %c = check.file.read.npy path("{work / 'w3_fp8_c.npy'}") : tensor<{fp8_c.size}xi8>
  %s = check.file.read.npy path("{work / 'w3_fp8_s.npy'}") : tensor<{fp8_s.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{M_f}xf32>
  kernel.launch @test_fp8_1row(%x, %c, %s, %o) : (tensor<{K_f}xf32>, tensor<{fp8_c.size}xi8>, tensor<{fp8_s.nbytes}xi8>, tensor<{M_f}xf32>)
  check.return
}}

check.benchmark<@bench_fp8_1row_case> @bench_fp8_1row {{}}
"""
    p = work / "test_wave3.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_fp8 = float(np.max(np.abs(np.load(work / "w3_fp8_1row_out.npy").reshape(1, M_f) - fp8_ref)))
        e_vq = float(np.max(np.abs(np.load(work / "w3_vq12_out.npy").reshape(pairs, out_dim) - vq12_ref)))
        ng_cnt = int(np.load(work / "w3_ng_cnt.npy")[0])
        ng_toks = np.load(work / "w3_ng_toks.npy")[:ng_cnt]
        assert e_fp8 < 1e-3 and e_vq < 1e-3, f"wave3 mismatch: fp8_1row={e_fp8}, vq12={e_vq}"
        assert ng_cnt == max_k and np.array_equal(ng_toks, cont_late), (
            f"ngram6 mismatch: cnt={ng_cnt}, toks={ng_toks.tolist()} vs {cont_late.tolist()}"
        )
        return f"fp8_1row={e_fp8:.2e}, vq12_down={e_vq:.2e}, ngram6=EXACT (wrap-around hit {ng_cnt} toks)"

    return {
        "name": "wave3 (fp8_1row + vq12_down + ngram6_ring)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/linear/fp8_block.loom",
            REPO_ROOT / "kernels/linear/vq12.loom",
            REPO_ROOT / "kernels/runtime/ngram6.loom",
        ],
        "test_cases": [
            "@test_fp8_1row_parity",
            "@test_vq12_down_parity",
            "@test_ngram6_parity",
        ],
        "verify": verify,
        "bytes": fp8_c.nbytes + fp8_s.nbytes + x_f.nbytes + fp8_ref.nbytes,
    }


def resolve_loom_bin(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise SystemExit(f"No Loom binary directory matches {pattern!r}")
    return Path(matches[-1])


def merge_for_benchmark(harness: Path, libraries: list[Path], out_path: Path) -> Path:
    """Merge libraries + benchmark harness into one module for loom-benchmark (which lacks --library)."""
    import re

    decl_re = re.compile(r"^\s*(?:template\.decl|target\.decl)\s+(@[^\s(]+)")
    defined_targets: set[str] = set()
    harness_txt = harness.read_text(encoding="utf-8")
    for m in re.finditer(r"^\s*amdgpu\.target<[^>]+>\s+(@[^\s{]+)", harness_txt, re.M):
        defined_targets.add(m.group(1))

    seen_decls: set[str] = set()
    chunks: list[str] = []
    for path in [*libraries, harness]:
        kept: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = decl_re.match(line)
            if m:
                sym = m.group(1)
                if line.lstrip().startswith("target.decl") and sym in defined_targets:
                    continue
                if sym in seen_decls:
                    continue
                seen_decls.add(sym)
            kept.append(line)
        chunks.append("\n".join(kept))
    out_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    return out_path


def gen_wave4_case(work: Path) -> dict:
    # 1. VQ13 i8 LDS down-proj (4 experts, M=5120, K=2304 -> K_blk64=36, K_sb256=9, pairs=4)
    rng = np.random.default_rng(401)
    n_exp, M_v, K_blk64, K_sb256, pairs_v = 4, 5120, 36, 9, 4
    K_v = K_blk64 * 64
    cb13 = rng.integers(-64, 65, size=(8192, 8), dtype=np.int8)
    idx13 = rng.integers(0, 8192, size=(n_exp, M_v, K_blk64, 8), dtype=np.int32)
    d_idx13 = pack_vq13_indices(idx13)
    gains13 = rng.uniform(0.01, 0.08, size=(n_exp, M_v)).astype(np.float16)
    ids13 = np.array([2, 0, 3, 1], dtype=np.int32)
    mid13 = rng.normal(0.0, 0.25, size=(pairs_v, K_v)).astype(np.float32)
    w13 = dequantize_vq13(d_idx13, cb13, gains13)  # [n_exp, M_v, K_v]
    ref_vq13 = np.stack([(mid13[p] @ w13[ids13[p]].T) for p in range(pairs_v)], axis=0).astype(np.float32)

    np.save(work / "w4_vq13_ids.npy", ids13)
    np.save(work / "w4_vq13_mid.npy", mid13.reshape(-1))
    np.save(work / "w4_vq13_cb.npy", cb13.reshape(-1))
    np.save(work / "w4_vq13_idx.npy", d_idx13.reshape(-1))
    np.save(work / "w4_vq13_gains.npy", gains13.view(np.int8).reshape(-1))

    # 2. Q8_1 activation quantizer + row_scale_f16 (4 x 1024)
    q_rows, q_width = 4, 1024
    x_q8 = rng.normal(0.0, 2.0, size=(q_rows, q_width)).astype(np.float32)
    x_q8[1, :32] = 0.0  # zero block edge case
    x_q8[2, 0] = 20000.0  # triggers power-of-two scaling in row_scale_f16 (20000 > 2^13=8192)
    x_q8_g = x_q8.reshape(q_rows, q_width // 32, 32)
    amax = np.max(np.abs(x_q8_g), axis=-1)
    d_q8 = amax / 127.0
    nz = amax != 0.0
    q_ref = np.where(nz[..., None], np.round(x_q8_g / np.where(nz[..., None], d_q8[..., None], 1.0)), 0.0).astype(np.int8)
    d_ref = d_q8.astype(np.float16).astype(np.float32)
    sum_ref = np.sum(q_ref.astype(np.int32), axis=-1).astype(np.float32)
    meta_ref = np.stack([d_ref, sum_ref], axis=-1).astype(np.float32)

    # row_scale_f16 reference
    rmax = np.max(np.abs(x_q8), axis=-1)
    bits = rmax.view(np.int32)
    biased = (bits >> 23) & 255
    e = np.clip((biased - 127) - 13, 0, 100)
    sc_ref = ((127 - e) << 23).astype(np.int32).view(np.float32)
    inv_ref = ((127 + e) << 23).astype(np.int32).view(np.float32)
    x16_ref = (x_q8 * sc_ref[:, None]).astype(np.float16)

    np.save(work / "w4_x_q8.npy", x_q8.reshape(-1))

    # 3. xIELU (4 x 1024)
    x_xi = np.linspace(-6.0, 6.0, q_rows * q_width, dtype=np.float32).reshape(q_rows, q_width)
    x_xi[0, :64] = np.linspace(-0.04, 0.04, 64, dtype=np.float32)  # straddles |x| < 1/32 Taylor branch
    an, ap, bt, eps = 0.8, 0.35, 0.5, -1e-6
    pos = ap * x_xi * x_xi + bt * x_xi
    xmin = np.minimum(x_xi, eps)
    neg = (np.expm1(xmin) - x_xi) * an + bt * x_xi
    xi_ref = np.where(x_xi > 0.0, pos, neg).astype(np.float32)
    np.save(work / "w4_x_xi.npy", x_xi.reshape(-1))

    # 4. GGML 18-byte Q4_0 r1 (M=24, K=3072 -> K_blk1024=3)
    M_g, K_g = 24, 3072
    x_g = rng.normal(0.0, 0.5, size=(K_g,)).astype(np.float32)
    # Build raw 18-byte GGML Q4_0 blocks [M_g, K_g/32, 18] int8
    g_scales = rng.uniform(0.02, 0.2, size=(M_g, K_g // 32)).astype(np.float16)
    g_lo = rng.integers(0, 16, size=(M_g, K_g // 32, 16), dtype=np.uint8)
    g_hi = rng.integers(0, 16, size=(M_g, K_g // 32, 16), dtype=np.uint8)
    g_raw = np.empty((M_g, K_g // 32, 18), dtype=np.uint8)
    g_raw[:, :, :2] = g_scales.view(np.uint8).reshape(M_g, K_g // 32, 2)
    g_raw[:, :, 2:] = g_lo | (g_hi << 4)
    g_vals = np.concatenate([g_lo.astype(np.float32) - 8.0, g_hi.astype(np.float32) - 8.0], axis=-1)
    g_w = (g_vals * g_scales.astype(np.float32)[:, :, None]).reshape(M_g, K_g)
    ref_ggml = (g_w @ x_g).astype(np.float32)
    np.save(work / "w4_ggml_x.npy", x_g)
    np.save(work / "w4_ggml_w.npy", g_raw.view(np.int8).reshape(-1))

    # 5. Packed split-d/w Q4_0 r1 (M=256, step_b=16, end=3 -> K=3072)
    M_p, step_b, end_p = 256, 16, 3
    step_w = step_b * 4
    w_rows = M_p * end_p * step_w
    d_tail = M_p * end_p * step_b
    # Pack codes [M_p, end_p, step_b, 4, 8] -> [w_rows, 8] uint8, scales [M_p, end_p, step_b, 2] f16
    p_lo0 = rng.integers(0, 16, size=(M_p, end_p, step_b, 4, 4), dtype=np.uint8)
    p_hi0 = rng.integers(0, 16, size=(M_p, end_p, step_b, 4, 4), dtype=np.uint8)
    p_lo1 = rng.integers(0, 16, size=(M_p, end_p, step_b, 4, 4), dtype=np.uint8)
    p_hi1 = rng.integers(0, 16, size=(M_p, end_p, step_b, 4, 4), dtype=np.uint8)
    p_codes = np.concatenate([p_lo0 | (p_hi0 << 4), p_lo1 | (p_hi1 << 4)], axis=-1).reshape(w_rows, 8)
    p_scales = rng.uniform(0.02, 0.2, size=(M_p, end_p, step_b, 2)).astype(np.float16)
    p_buf = np.concatenate([p_codes.reshape(-1), p_scales.view(np.uint8).reshape(-1)])
    # Input x viewed as [end_p, 2, step_b, 2, 4, 4] f32
    x_p = x_g.reshape(end_p, 2, step_b, 2, 4, 4)
    # Reconstruct dot product
    v0_w = np.concatenate([p_lo0.astype(np.float32) - 8.0, p_hi0.astype(np.float32) - 8.0], axis=-1)  # [M,end,sb,4,8]
    v1_w = np.concatenate([p_lo1.astype(np.float32) - 8.0, p_hi1.astype(np.float32) - 8.0], axis=-1)
    x0 = np.concatenate([x_p[:, 0, :, 0, :, :], x_p[:, 0, :, 1, :, :]], axis=-1)  # [end,sb,4,8]
    x1 = np.concatenate([x_p[:, 1, :, 0, :, :], x_p[:, 1, :, 1, :, :]], axis=-1)
    dot0 = np.sum(v0_w * x0[None, ...], axis=(-2, -1)) * p_scales[..., 0].astype(np.float32)
    dot1 = np.sum(v1_w * x1[None, ...], axis=(-2, -1)) * p_scales[..., 1].astype(np.float32)
    ref_packed = np.sum(dot0 + dot1, axis=(-2, -1)).astype(np.float32)
    np.save(work / "w4_packed_w.npy", p_buf.view(np.int8))

    xq_bytes = q_rows * q_width + q_rows * (q_width // 32) * 8
    loom = f"""
amdgpu.target<gfx11-generic> @test_w4_w32 {{subgroup_size = 32}}

template.decl @linear.vq13_i8_lds_down_dec(%pairs: index, %n_exp: index, %M_out: index, %K_blk64: index, %K_sb256: index, %round_bf16: i1, %ids: buffer, %mid: buffer, %codebook: buffer, %d_idx: buffer, %d_gains: buffer, %out: buffer)
template.decl @quant.f32_to_q8_1(%rows: index, %width: index, %x: buffer, %xq: buffer)
template.decl @quant.row_scale_f16(%rows: index, %k: index, %x: buffer, %scales: buffer, %x16: buffer)
template.decl @activation.xielu_f32(%tokens: index, %n: index, %f: buffer, %alpha_n: f32, %alpha_p: f32, %beta: f32, %eps: f32)
template.decl @linear.ggml_q4_0_gemv_r1(%M: index, %K_blk1024: index, %input: buffer, %weights: buffer, %out: buffer)
template.decl @linear.packed_q4_0_gemv_r1(%M: index, %step_b: index, %end: index, %input: buffer, %weights: buffer, %out: buffer)

kernel.def target(@test_w4_w32) @test_vq13() {{
  %wg = index.constant {M_v // 256} : index
  %pr = index.constant {pairs_v} : index
  %c1 = index.constant 1 : index
  %th = index.constant 1024 : index
  kernel.launch.config workgroups(%wg, %pr, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%ids: buffer, %mid: buffer, %cb: buffer, %d_idx: buffer, %d_gains: buffer, %out: buffer) {{
  %pr = index.constant {pairs_v} : index
  %ne = index.constant {n_exp} : index
  %mo = index.constant {M_v} : index
  %kb = index.constant {K_blk64} : index
  %ks = index.constant {K_sb256} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.vq13_i8_lds_down_dec>(%pr, %ne, %mo, %kb, %ks, %rb, %ids, %mid, %cb, %d_idx, %d_gains, %out) : (index, index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_q8_quant() {{
  %wgs = index.constant 1 : index
  %rows = index.constant {q_rows} : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%wgs, %rows, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %xq: buffer) {{
  %rows = index.constant {q_rows} : index
  %w = index.constant {q_width} : index
  template.apply<@quant.f32_to_q8_1>(%rows, %w, %x, %xq) : (index, index, buffer, buffer)
  kernel.return
}}

kernel.def @test_row_scale() {{
  %rows = index.constant {q_rows} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %scales: buffer, %x16: buffer) {{
  %rows = index.constant {q_rows} : index
  %k = index.constant {q_width} : index
  template.apply<@quant.row_scale_f16>(%rows, %k, %x, %scales, %x16) : (index, index, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_xielu() {{
  %toks = index.constant {q_rows} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%toks, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%f: buffer) {{
  %toks = index.constant {q_rows} : index
  %n = index.constant {q_width} : index
  %an = scalar.constant {an} : f32
  %ap = scalar.constant {ap} : f32
  %bt = scalar.constant {bt} : f32
  %ep = scalar.constant {eps} : f32
  template.apply<@activation.xielu_f32>(%toks, %n, %f, %an, %ap, %bt, %ep) : (index, index, buffer, f32, f32, f32, f32)
  kernel.return
}}

kernel.def @test_ggml_q4() {{
  %m = index.constant {M_g} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%m, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %m = index.constant {M_g} : index
  %kb = index.constant {K_g // 1024} : index
  template.apply<@linear.ggml_q4_0_gemv_r1>(%m, %kb, %x, %w, %y) : (index, index, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_packed_q4() {{
  %m = index.constant {M_p} : index
  %c1 = index.constant 1 : index
  %th = index.constant {step_b * 4} : index
  kernel.launch.config workgroups(%m, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %m = index.constant {M_p} : index
  %sb = index.constant {step_b} : index
  %en = index.constant {end_p} : index
  template.apply<@linear.packed_q4_0_gemv_r1>(%m, %sb, %en, %x, %w, %y) : (index, index, index, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_vq13_parity {{
  %ids = check.file.read.npy path("{work / 'w4_vq13_ids.npy'}") : tensor<{pairs_v}xi32>
  %mid = check.file.read.npy path("{work / 'w4_vq13_mid.npy'}") : tensor<{pairs_v * K_v}xf32>
  %cb = check.file.read.npy path("{work / 'w4_vq13_cb.npy'}") : tensor<{8192 * 8}xi8>
  %idx = check.file.read.npy path("{work / 'w4_vq13_idx.npy'}") : tensor<{d_idx13.size}xi32>
  %gn = check.file.read.npy path("{work / 'w4_vq13_gains.npy'}") : tensor<{gains13.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{pairs_v * M_v}xf32>
  kernel.launch @test_vq13(%ids, %mid, %cb, %idx, %gn, %o) : (tensor<{pairs_v}xi32>, tensor<{pairs_v * K_v}xf32>, tensor<{8192 * 8}xi8>, tensor<{d_idx13.size}xi32>, tensor<{gains13.nbytes}xi8>, tensor<{pairs_v * M_v}xf32>)
  check.file.write.npy value(%o) path("w4_vq13_out.npy") mode(always) : tensor<{pairs_v * M_v}xf32>
  check.return
}}

check.case public @test_q8_and_scale_parity {{
  %x = check.file.read.npy path("{work / 'w4_x_q8.npy'}") : tensor<{q_rows * q_width}xf32>
  %xq = check.generate.fill value(0) : tensor<{xq_bytes}xi8>
  %sc = check.generate.fill value(0.0) : tensor<{q_rows * 2}xf32>
  %x16 = check.generate.fill value(0) : tensor<{q_rows * q_width * 2}xi8>
  kernel.launch @test_q8_quant(%x, %xq) : (tensor<{q_rows * q_width}xf32>, tensor<{xq_bytes}xi8>)
  kernel.launch @test_row_scale(%x, %sc, %x16) : (tensor<{q_rows * q_width}xf32>, tensor<{q_rows * 2}xf32>, tensor<{q_rows * q_width * 2}xi8>)
  check.file.write.npy value(%xq) path("w4_xq.npy") mode(always) : tensor<{xq_bytes}xi8>
  check.file.write.npy value(%sc) path("w4_sc.npy") mode(always) : tensor<{q_rows * 2}xf32>
  check.file.write.npy value(%x16) path("w4_x16.npy") mode(always) : tensor<{q_rows * q_width * 2}xi8>
  check.return
}}

check.case public @test_xielu_parity {{
  %f = check.file.read.npy path("{work / 'w4_x_xi.npy'}") : tensor<{q_rows * q_width}xf32>
  kernel.launch @test_xielu(%f) : (tensor<{q_rows * q_width}xf32>)
  check.file.write.npy value(%f) path("w4_xi_out.npy") mode(always) : tensor<{q_rows * q_width}xf32>
  check.return
}}

check.case public @test_q4_variants_parity {{
  %x = check.file.read.npy path("{work / 'w4_ggml_x.npy'}") : tensor<{K_g}xf32>
  %wg = check.file.read.npy path("{work / 'w4_ggml_w.npy'}") : tensor<{g_raw.size}xi8>
  %yg = check.generate.fill value(0.0) : tensor<{M_g}xf32>
  %wp = check.file.read.npy path("{work / 'w4_packed_w.npy'}") : tensor<{p_buf.size}xi8>
  %yp = check.generate.fill value(0.0) : tensor<{M_p}xf32>
  kernel.launch @test_ggml_q4(%x, %wg, %yg) : (tensor<{K_g}xf32>, tensor<{g_raw.size}xi8>, tensor<{M_g}xf32>)
  kernel.launch @test_packed_q4(%x, %wp, %yp) : (tensor<{K_g}xf32>, tensor<{p_buf.size}xi8>, tensor<{M_p}xf32>)
  check.file.write.npy value(%yg) path("w4_ggml_y.npy") mode(always) : tensor<{M_g}xf32>
  check.file.write.npy value(%yp) path("w4_packed_y.npy") mode(always) : tensor<{M_p}xf32>
  check.return
}}

check.case public @bench_vq13_case {{
  %ids = check.file.read.npy path("{work / 'w4_vq13_ids.npy'}") : tensor<{pairs_v}xi32>
  %mid = check.file.read.npy path("{work / 'w4_vq13_mid.npy'}") : tensor<{pairs_v * K_v}xf32>
  %cb = check.file.read.npy path("{work / 'w4_vq13_cb.npy'}") : tensor<{8192 * 8}xi8>
  %idx = check.file.read.npy path("{work / 'w4_vq13_idx.npy'}") : tensor<{d_idx13.size}xi32>
  %gn = check.file.read.npy path("{work / 'w4_vq13_gains.npy'}") : tensor<{gains13.nbytes}xi8>
  %o = check.generate.fill value(0.0) : tensor<{pairs_v * M_v}xf32>
  kernel.launch @test_vq13(%ids, %mid, %cb, %idx, %gn, %o) : (tensor<{pairs_v}xi32>, tensor<{pairs_v * K_v}xf32>, tensor<{8192 * 8}xi8>, tensor<{d_idx13.size}xi32>, tensor<{gains13.nbytes}xi8>, tensor<{pairs_v * M_v}xf32>)
  check.return
}}

check.benchmark<@bench_vq13_case> @bench_vq13 {{}}
"""
    p = work / "test_wave4.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_vq13 = float(np.max(np.abs(np.load(work / "w4_vq13_out.npy").reshape(pairs_v, M_v) - ref_vq13)))
        xq_raw = np.load(work / "w4_xq.npy")
        got_q = xq_raw[: q_rows * q_width].reshape(q_rows, q_width // 32, 32)
        got_m = xq_raw[q_rows * q_width :].view(np.float32).reshape(q_rows, q_width // 32, 2)
        q_diff = int(np.max(np.abs(got_q.astype(np.int32) - q_ref.astype(np.int32))))
        e_m0 = float(np.max(np.abs(got_m[..., 0] - meta_ref[..., 0])))
        got_sc = np.load(work / "w4_sc.npy").reshape(q_rows, 2)
        got_x16 = np.load(work / "w4_x16.npy").view(np.float16).reshape(q_rows, q_width)
        assert np.array_equal(got_sc[:, 0], sc_ref) and np.array_equal(got_sc[:, 1], inv_ref), "row_scale mismatch"
        assert np.array_equal(got_x16, x16_ref), "row_scale x16 mismatch"
        e_xi = float(np.max(np.abs(np.load(work / "w4_xi_out.npy").reshape(q_rows, q_width) - xi_ref)))
        e_ggml = float(np.max(np.abs(np.load(work / "w4_ggml_y.npy") - ref_ggml)))
        e_pack = float(np.max(np.abs(np.load(work / "w4_packed_y.npy") - ref_packed)))
        assert e_vq13 < 5e-3 and q_diff <= 1 and e_m0 < 1e-4 and e_xi < 1e-4 and e_ggml < 1e-3 and e_pack < 1e-3, (
            f"wave4 mismatch: vq13={e_vq13}, q8_diff={q_diff}, m0={e_m0}, xi={e_xi}, ggml={e_ggml}, pack={e_pack}"
        )
        return f"vq13={e_vq13:.2e}, q8_diff={q_diff}, row_scale=EXACT, xielu={e_xi:.2e}, ggml_q4={e_ggml:.2e}, packed_q4={e_pack:.2e}"

    return {
        "name": "wave4 (vq13 + q8_quant + row_scale_f16 + xielu + ggml_q4 + packed_q4)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/linear/vq13.loom",
            REPO_ROOT / "kernels/linear/q8_quant.loom",
            REPO_ROOT / "kernels/norm_rope/xielu.loom",
            REPO_ROOT / "kernels/linear/q4_0.loom",
        ],
        "test_cases": [
            "@test_vq13_parity",
            "@test_q8_and_scale_parity",
            "@test_xielu_parity",
            "@test_q4_variants_parity",
        ],
        "verify": verify,
        "bytes": pairs_v * M_v * K_sb256 * 13 * 4 + pairs_v * M_v * 2,
    }


def gen_wave5_case(work: Path) -> dict:
    rng = np.random.default_rng(501)
    # 1. Q4_K WMMA (m64, m128, m256) on M=256, K=1024, N=512
    M_w, K_w, N_w = 256, 1024, 512
    x_w = rng.normal(0.0, 0.5, size=(M_w, K_w)).astype(np.float32)
    x_w_f16 = x_w.astype(np.float16)
    sc_w = np.ones((M_w, 2), dtype=np.float32)  # scale=1.0, inv=1.0
    w_q4k_f32 = rng.normal(0.0, 0.25, size=(N_w, K_w)).astype(np.float32)
    w_q4k_raw = q4k_encode_matrix(w_q4k_f32)
    w_q4k_deq = q4k_decode_matrix(w_q4k_raw, N_w, K_w)
    ref_q4k_wmma = (x_w_f16.astype(np.float32) @ w_q4k_deq.T).astype(np.float32)

    np.save(work / "w5_x_f16.npy", x_w_f16.view(np.int8).reshape(-1))
    np.save(work / "w5_sc.npy", sc_w.reshape(-1))
    np.save(work / "w5_q4k_w.npy", w_q4k_raw.view(np.int8).reshape(-1))

    # 2. Q6_K WMMA (m64) on M=128, K=1024, N=256 (exact 210-byte GGUF Q6_K blocks)
    M_6, K_6, N_6 = 128, 1024, 256
    x6_f16 = x_w_f16[:M_6]
    sc6 = sc_w[:M_6]
    n_blk6 = K_6 // 256
    q6_raw = np.zeros((N_6, n_blk6, 210), dtype=np.uint8)
    ql = rng.integers(0, 256, size=(N_6, n_blk6, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(N_6, n_blk6, 64), dtype=np.uint8)
    q6_sc = rng.integers(-16, 17, size=(N_6, n_blk6, 16), dtype=np.int8)
    q6_d = rng.uniform(0.005, 0.02, size=(N_6, n_blk6)).astype(np.float16)
    q6_raw[:, :, 0:128] = ql
    q6_raw[:, :, 128:192] = qh
    q6_raw[:, :, 192:208] = q6_sc.view(np.uint8)
    q6_raw[:, :, 208:210] = q6_d.view(np.uint8).reshape(N_6, n_blk6, 2)
    # Reference Q6_K dequantization
    w6_deq = np.zeros((N_6, n_blk6, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, :, half * 64 : half * 64 + 64]
        qh_h = qh[:, :, half * 32 : half * 32 + 32]
        sc_h = q6_sc[:, :, half * 8 : half * 8 + 8].astype(np.float32)
        d_f = q6_d.astype(np.float32)[:, :, None]
        for l in range(32):
            is_ = l // 16
            q1 = ((ql_h[:, :, l] & 0xF) | (((qh_h[:, :, l] >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_h[:, :, l + 32] & 0xF) | (((qh_h[:, :, l] >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_h[:, :, l] >> 4) | (((qh_h[:, :, l] >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_h[:, :, l + 32] >> 4) | (((qh_h[:, :, l] >> 6) & 3) << 4)).astype(np.int32) - 32
            base = half * 128
            w6_deq[:, :, base + l + 0] = d_f[:, :, 0] * sc_h[:, :, is_ + 0] * q1
            w6_deq[:, :, base + l + 32] = d_f[:, :, 0] * sc_h[:, :, is_ + 2] * q2
            w6_deq[:, :, base + l + 64] = d_f[:, :, 0] * sc_h[:, :, is_ + 4] * q3
            w6_deq[:, :, base + l + 96] = d_f[:, :, 0] * sc_h[:, :, is_ + 6] * q4
    ref_q6k_wmma = (x6_f16.astype(np.float32) @ w6_deq.reshape(N_6, K_6).T).astype(np.float32)
    np.save(work / "w5_x6_f16.npy", x6_f16.view(np.int8).reshape(-1))
    np.save(work / "w5_sc6.npy", sc6.reshape(-1))
    np.save(work / "w5_q6k_w.npy", q6_raw.view(np.int8).reshape(-1))

    # 3. VQ13 fused gate+up+SwiGLU (4 experts, M_inter=512, K=1024 -> K_blk64=16, K_sb256=4, pairs=4, routes=2)
    n_exp, M_gu, Kb_gu, Ks_gu, pairs_gu, routes_gu = 4, 512, 16, 4, 4, 2
    toks_gu = pairs_gu // routes_gu
    K_gu = Kb_gu * 64
    cb13 = rng.integers(-64, 65, size=(8192, 8), dtype=np.int8)
    g_idx = pack_vq13_indices(rng.integers(0, 8192, size=(n_exp, M_gu, Kb_gu, 8), dtype=np.int32))
    u_idx = pack_vq13_indices(rng.integers(0, 8192, size=(n_exp, M_gu, Kb_gu, 8), dtype=np.int32))
    g_gains = rng.uniform(0.01, 0.05, size=(n_exp, M_gu)).astype(np.float16)
    u_gains = rng.uniform(0.01, 0.05, size=(n_exp, M_gu)).astype(np.float16)
    ids_gu = np.array([1, 3, 0, 2], dtype=np.int32)
    x_gu = rng.normal(0.0, 0.2, size=(toks_gu, K_gu)).astype(np.float32)
    wg13 = dequantize_vq13(g_idx, cb13, g_gains)
    wu13 = dequantize_vq13(u_idx, cb13, u_gains)
    ref_gu = np.empty((pairs_gu, M_gu), dtype=np.float32)
    for p in range(pairs_gu):
        t = p // routes_gu
        e = ids_gu[p]
        gv = x_gu[t] @ wg13[e].T
        uv = x_gu[t] @ wu13[e].T
        ref_gu[p] = (gv / (1.0 + np.exp(-gv))) * uv
    np.save(work / "w5_gu_ids.npy", ids_gu)
    np.save(work / "w5_gu_x.npy", x_gu.reshape(-1))
    np.save(work / "w5_gu_cb.npy", cb13.reshape(-1))
    np.save(work / "w5_gu_gidx.npy", g_idx.reshape(-1))
    np.save(work / "w5_gu_gg.npy", g_gains.view(np.int8).reshape(-1))
    np.save(work / "w5_gu_uidx.npy", u_idx.reshape(-1))
    np.save(work / "w5_gu_ug.npy", u_gains.view(np.int8).reshape(-1))

    # 4. Packed split-d/w Q4_0 r2 (2 tokens, M=256, step_b=16, end=3 -> K=3072)
    M_p, sb_p, en_p = 256, 16, 3
    sw_p = sb_p * 4
    wr_p = M_p * en_p * sw_p
    x_r2 = rng.normal(0.0, 0.4, size=(2, 3072)).astype(np.float32)
    p_lo0 = rng.integers(0, 16, size=(M_p, en_p, sb_p, 4, 4), dtype=np.uint8)
    p_hi0 = rng.integers(0, 16, size=(M_p, en_p, sb_p, 4, 4), dtype=np.uint8)
    p_lo1 = rng.integers(0, 16, size=(M_p, en_p, sb_p, 4, 4), dtype=np.uint8)
    p_hi1 = rng.integers(0, 16, size=(M_p, en_p, sb_p, 4, 4), dtype=np.uint8)
    p_codes = np.concatenate([p_lo0 | (p_hi0 << 4), p_lo1 | (p_hi1 << 4)], axis=-1).reshape(wr_p, 8)
    p_scales = rng.uniform(0.02, 0.2, size=(M_p, en_p, sb_p, 2)).astype(np.float16)
    p_buf = np.concatenate([p_codes.reshape(-1), p_scales.view(np.uint8).reshape(-1)])
    v0_w = np.concatenate([p_lo0.astype(np.float32) - 8.0, p_hi0.astype(np.float32) - 8.0], axis=-1)
    v1_w = np.concatenate([p_lo1.astype(np.float32) - 8.0, p_hi1.astype(np.float32) - 8.0], axis=-1)
    ref_r2 = np.empty((2, M_p), dtype=np.float32)
    for t in range(2):
        xp = x_r2[t].reshape(en_p, 2, sb_p, 2, 4, 4)
        x0 = np.concatenate([xp[:, 0, :, 0, :, :], xp[:, 0, :, 1, :, :]], axis=-1)
        x1 = np.concatenate([xp[:, 1, :, 0, :, :], xp[:, 1, :, 1, :, :]], axis=-1)
        d0 = np.sum(v0_w * x0[None, ...], axis=(-2, -1)) * p_scales[..., 0].astype(np.float32)
        d1 = np.sum(v1_w * x1[None, ...], axis=(-2, -1)) * p_scales[..., 1].astype(np.float32)
        ref_r2[t] = np.sum(d0 + d1, axis=(-2, -1)).astype(np.float32)
    np.save(work / "w5_r2_x.npy", x_r2.reshape(-1))
    np.save(work / "w5_r2_w.npy", p_buf.view(np.int8))

    # 5. compact_verify_rows (slots=8, T=32, S=3, hidden=512)
    # span0: plain len=10 cur=0 flags=0 -> tail tok 9
    # span1: spec  len=4  cur=10 flags=4 -> toks 10,11,12,13
    # span2: plain len=5  cur=14 flags=0 -> tail tok 18
    # slots 6,7 -> -1
    slots_c, T_c, S_c, H_c = 8, 32, 3, 512
    meta_c = np.zeros(4 + S_c * 9, dtype=np.int32)
    meta_c[0] = 3
    recs_c = meta_c[4:].reshape(S_c, 9)
    recs_c[0, 0], recs_c[0, 4], recs_c[0, 6] = 10, 0, 0
    recs_c[1, 0], recs_c[1, 4], recs_c[1, 6] = 4, 10, 4
    recs_c[2, 0], recs_c[2, 4], recs_c[2, 6] = 5, 14, 0
    nin_c = rng.standard_normal((T_c, H_c)).astype(np.float32)
    ref_oidx = np.array([9, 10, 11, 12, 13, 18, -1, -1], dtype=np.int32)
    ref_nout = np.zeros((slots_c, H_c), dtype=np.float32)
    for si, ti in enumerate(ref_oidx):
        if ti >= 0:
            ref_nout[si] = nin_c[ti]
    np.save(work / "w5_cv_meta.npy", meta_c)
    np.save(work / "w5_cv_in.npy", nin_c.reshape(-1))

    loom = f"""
amdgpu.target<gfx11-generic> @test_w5_rdna3
amdgpu.target<gfx11-generic> @test_w5_w32 {{subgroup_size = 32}}

template.decl @linear.q4_k_wmma_m64(%rows: index, %k: index, %n: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer)
template.decl @linear.q4_k_wmma_m128(%rows: index, %k: index, %n: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer)
template.decl @linear.q4_k_wmma_m256(%rows: index, %k: index, %n: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer)
template.decl @linear.q6_k_wmma_m64(%rows: index, %k: index, %n: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer)
template.decl @linear.vq13_i8_lds_gate_up_dec(%pairs: index, %routes: index, %n_exp: index, %M_inter: index, %K_blk64: index, %K_sb256: index, %clamp_bf16: i1, %ids: buffer, %x: buffer, %codebook: buffer, %g_idx: buffer, %g_gains: buffer, %u_idx: buffer, %u_gains: buffer, %mid: buffer)
template.decl @linear.packed_q4_0_gemv_r2(%M: index, %step_b: index, %end: index, %input: buffer, %weights: buffer, %out: buffer)
template.decl @runtime.compact_verify_rows(%slots: index, %T: index, %S: index, %hidden: index, %meta: buffer, %norm_in: buffer, %norm_out: buffer, %orig_idx: buffer)

kernel.def target(@test_w5_rdna3) @test_q4k_m64() {{
  %ox = index.constant {N_w // 64} : index
  %ry = index.constant {M_w // 64} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%ox, %ry, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %sc: buffer, %w: buffer, %y: buffer) {{
  %r = index.constant {M_w} : index
  %k = index.constant {K_w} : index
  %n = index.constant {N_w} : index
  template.apply<@linear.q4_k_wmma_m64>(%r, %k, %n, %x, %sc, %w, %y) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w5_rdna3) @test_q4k_m128() {{
  %ox = index.constant {N_w // 128} : index
  %ry = index.constant {M_w // 128} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%ox, %ry, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %sc: buffer, %w: buffer, %y: buffer) {{
  %r = index.constant {M_w} : index
  %k = index.constant {K_w} : index
  %n = index.constant {N_w} : index
  template.apply<@linear.q4_k_wmma_m128>(%r, %k, %n, %x, %sc, %w, %y) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w5_rdna3) @test_q4k_m256() {{
  %ox = index.constant {N_w // 128} : index
  %ry = index.constant {M_w // 256} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%ox, %ry, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %sc: buffer, %w: buffer, %y: buffer) {{
  %r = index.constant {M_w} : index
  %k = index.constant {K_w} : index
  %n = index.constant {N_w} : index
  template.apply<@linear.q4_k_wmma_m256>(%r, %k, %n, %x, %sc, %w, %y) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w5_rdna3) @test_q6k_m64() {{
  %ox = index.constant {N_6 // 64} : index
  %ry = index.constant {M_6 // 64} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%ox, %ry, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %sc: buffer, %w: buffer, %y: buffer) {{
  %r = index.constant {M_6} : index
  %k = index.constant {K_6} : index
  %n = index.constant {N_6} : index
  template.apply<@linear.q6_k_wmma_m64>(%r, %k, %n, %x, %sc, %w, %y) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w5_w32) @test_vq13_gu() {{
  %wg = index.constant {M_gu // 128} : index
  %pr = index.constant {pairs_gu} : index
  %c1 = index.constant 1 : index
  %th = index.constant 1024 : index
  kernel.launch.config workgroups(%wg, %pr, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%ids: buffer, %x: buffer, %cb: buffer, %gi: buffer, %gg: buffer, %ui: buffer, %ug: buffer, %mid: buffer) {{
  %pr = index.constant {pairs_gu} : index
  %rt = index.constant {routes_gu} : index
  %ne = index.constant {n_exp} : index
  %mi = index.constant {M_gu} : index
  %kb = index.constant {Kb_gu} : index
  %ks = index.constant {Ks_gu} : index
  %cl = scalar.constant false : i1
  template.apply<@linear.vq13_i8_lds_gate_up_dec>(%pr, %rt, %ne, %mi, %kb, %ks, %cl, %ids, %x, %cb, %gi, %gg, %ui, %ug, %mid) : (index, index, index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_packed_r2() {{
  %m = index.constant {M_p} : index
  %c1 = index.constant 1 : index
  %th = index.constant {sw_p} : index
  kernel.launch.config workgroups(%m, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %m = index.constant {M_p} : index
  %sb = index.constant {sb_p} : index
  %en = index.constant {en_p} : index
  template.apply<@linear.packed_q4_0_gemv_r2>(%m, %sb, %en, %x, %w, %y) : (index, index, index, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_cv_rows() {{
  %sl = index.constant {slots_c} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%sl, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%meta: buffer, %nin: buffer, %nout: buffer, %oidx: buffer) {{
  %sl = index.constant {slots_c} : index
  %T = index.constant {T_c} : index
  %S = index.constant {S_c} : index
  %H = index.constant {H_c} : index
  template.apply<@runtime.compact_verify_rows>(%sl, %T, %S, %H, %meta, %nin, %nout, %oidx) : (index, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4k_wmma_parity {{
  %x = check.file.read.npy path("{work / 'w5_x_f16.npy'}") : tensor<{x_w_f16.nbytes}xi8>
  %sc = check.file.read.npy path("{work / 'w5_sc.npy'}") : tensor<{sc_w.size}xf32>
  %w = check.file.read.npy path("{work / 'w5_q4k_w.npy'}") : tensor<{w_q4k_raw.size}xi8>
  %y64 = check.generate.fill value(0.0) : tensor<{M_w * N_w}xf32>
  %y128 = check.generate.fill value(0.0) : tensor<{M_w * N_w}xf32>
  %y256 = check.generate.fill value(0.0) : tensor<{M_w * N_w}xf32>
  kernel.launch @test_q4k_m64(%x, %sc, %w, %y64) : (tensor<{x_w_f16.nbytes}xi8>, tensor<{sc_w.size}xf32>, tensor<{w_q4k_raw.size}xi8>, tensor<{M_w * N_w}xf32>)
  kernel.launch @test_q4k_m128(%x, %sc, %w, %y128) : (tensor<{x_w_f16.nbytes}xi8>, tensor<{sc_w.size}xf32>, tensor<{w_q4k_raw.size}xi8>, tensor<{M_w * N_w}xf32>)
  kernel.launch @test_q4k_m256(%x, %sc, %w, %y256) : (tensor<{x_w_f16.nbytes}xi8>, tensor<{sc_w.size}xf32>, tensor<{w_q4k_raw.size}xi8>, tensor<{M_w * N_w}xf32>)
  check.file.write.npy value(%y64) path("w5_y64.npy") mode(always) : tensor<{M_w * N_w}xf32>
  check.file.write.npy value(%y128) path("w5_y128.npy") mode(always) : tensor<{M_w * N_w}xf32>
  check.file.write.npy value(%y256) path("w5_y256.npy") mode(always) : tensor<{M_w * N_w}xf32>
  check.return
}}

check.case public @test_q6k_wmma_parity {{
  %x = check.file.read.npy path("{work / 'w5_x6_f16.npy'}") : tensor<{x6_f16.nbytes}xi8>
  %sc = check.file.read.npy path("{work / 'w5_sc6.npy'}") : tensor<{sc6.size}xf32>
  %w = check.file.read.npy path("{work / 'w5_q6k_w.npy'}") : tensor<{q6_raw.size}xi8>
  %y = check.generate.fill value(0.0) : tensor<{M_6 * N_6}xf32>
  kernel.launch @test_q6k_m64(%x, %sc, %w, %y) : (tensor<{x6_f16.nbytes}xi8>, tensor<{sc6.size}xf32>, tensor<{q6_raw.size}xi8>, tensor<{M_6 * N_6}xf32>)
  check.file.write.npy value(%y) path("w5_y6k.npy") mode(always) : tensor<{M_6 * N_6}xf32>
  check.return
}}

check.case public @test_vq13_gu_parity {{
  %ids = check.file.read.npy path("{work / 'w5_gu_ids.npy'}") : tensor<{pairs_gu}xi32>
  %x = check.file.read.npy path("{work / 'w5_gu_x.npy'}") : tensor<{toks_gu * K_gu}xf32>
  %cb = check.file.read.npy path("{work / 'w5_gu_cb.npy'}") : tensor<{8192 * 8}xi8>
  %gi = check.file.read.npy path("{work / 'w5_gu_gidx.npy'}") : tensor<{g_idx.size}xi32>
  %gg = check.file.read.npy path("{work / 'w5_gu_gg.npy'}") : tensor<{g_gains.nbytes}xi8>
  %ui = check.file.read.npy path("{work / 'w5_gu_uidx.npy'}") : tensor<{u_idx.size}xi32>
  %ug = check.file.read.npy path("{work / 'w5_gu_ug.npy'}") : tensor<{u_gains.nbytes}xi8>
  %m = check.generate.fill value(0.0) : tensor<{pairs_gu * M_gu}xf32>
  kernel.launch @test_vq13_gu(%ids, %x, %cb, %gi, %gg, %ui, %ug, %m) : (tensor<{pairs_gu}xi32>, tensor<{toks_gu * K_gu}xf32>, tensor<{8192 * 8}xi8>, tensor<{g_idx.size}xi32>, tensor<{g_gains.nbytes}xi8>, tensor<{u_idx.size}xi32>, tensor<{u_gains.nbytes}xi8>, tensor<{pairs_gu * M_gu}xf32>)
  check.file.write.npy value(%m) path("w5_gu_out.npy") mode(always) : tensor<{pairs_gu * M_gu}xf32>
  check.return
}}

check.case public @test_r2_and_cv_parity {{
  %x = check.file.read.npy path("{work / 'w5_r2_x.npy'}") : tensor<{x_r2.size}xf32>
  %w = check.file.read.npy path("{work / 'w5_r2_w.npy'}") : tensor<{p_buf.size}xi8>
  %y = check.generate.fill value(0.0) : tensor<{2 * M_p}xf32>
  kernel.launch @test_packed_r2(%x, %w, %y) : (tensor<{x_r2.size}xf32>, tensor<{p_buf.size}xi8>, tensor<{2 * M_p}xf32>)
  check.file.write.npy value(%y) path("w5_r2_y.npy") mode(always) : tensor<{2 * M_p}xf32>

  %meta = check.file.read.npy path("{work / 'w5_cv_meta.npy'}") : tensor<{meta_c.size}xi32>
  %nin = check.file.read.npy path("{work / 'w5_cv_in.npy'}") : tensor<{T_c * H_c}xf32>
  %nout = check.generate.fill value(0.0) : tensor<{slots_c * H_c}xf32>
  %oidx = check.generate.fill value(-9) : tensor<{slots_c}xi32>
  kernel.launch @test_cv_rows(%meta, %nin, %nout, %oidx) : (tensor<{meta_c.size}xi32>, tensor<{T_c * H_c}xf32>, tensor<{slots_c * H_c}xf32>, tensor<{slots_c}xi32>)
  check.file.write.npy value(%nout) path("w5_cv_out.npy") mode(always) : tensor<{slots_c * H_c}xf32>
  check.file.write.npy value(%oidx) path("w5_cv_oidx.npy") mode(always) : tensor<{slots_c}xi32>
  check.return
}}

check.case public @bench_q4k_wmma_case {{
  %x = check.file.read.npy path("{work / 'w5_x_f16.npy'}") : tensor<{x_w_f16.nbytes}xi8>
  %sc = check.file.read.npy path("{work / 'w5_sc.npy'}") : tensor<{sc_w.size}xf32>
  %w = check.file.read.npy path("{work / 'w5_q4k_w.npy'}") : tensor<{w_q4k_raw.size}xi8>
  %y = check.generate.fill value(0.0) : tensor<{M_w * N_w}xf32>
  kernel.launch @test_q4k_m256(%x, %sc, %w, %y) : (tensor<{x_w_f16.nbytes}xi8>, tensor<{sc_w.size}xf32>, tensor<{w_q4k_raw.size}xi8>, tensor<{M_w * N_w}xf32>)
  check.return
}}

check.benchmark<@bench_q4k_wmma_case> @bench_q4k_wmma {{}}
"""
    p = work / "test_wave5.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e64 = float(np.max(np.abs(np.load(work / "w5_y64.npy").reshape(M_w, N_w) - ref_q4k_wmma)))
        e128 = float(np.max(np.abs(np.load(work / "w5_y128.npy").reshape(M_w, N_w) - ref_q4k_wmma)))
        e256 = float(np.max(np.abs(np.load(work / "w5_y256.npy").reshape(M_w, N_w) - ref_q4k_wmma)))
        got_y6k = np.load(work / "w5_y6k.npy").reshape(M_6, N_6)
        e6k = float(np.max(np.abs(got_y6k - ref_q6k_wmma)))
        snr6k = 10.0 * np.log10(np.mean(ref_q6k_wmma ** 2) / max(np.mean((got_y6k - ref_q6k_wmma) ** 2), 1e-12))
        egu = float(np.max(np.abs(np.load(work / "w5_gu_out.npy").reshape(pairs_gu, M_gu) - ref_gu)))
        er2 = float(np.max(np.abs(np.load(work / "w5_r2_y.npy").reshape(2, M_p) - ref_r2)))
        got_oidx = np.load(work / "w5_cv_oidx.npy")
        got_nout = np.load(work / "w5_cv_out.npy").reshape(slots_c, H_c)
        assert np.array_equal(got_oidx, ref_oidx), f"compact_verify oidx mismatch: {got_oidx} vs {ref_oidx}"
        assert np.array_equal(got_nout, ref_nout), "compact_verify hidden rows mismatch"
        assert max(e64, e128, e256) < 0.05 and snr6k > 55.0 and e6k < 0.1 and egu < 2e-3 and er2 < 1e-3, (
            f"wave5 mismatch: q4k=({e64},{e128},{e256}), q6k={e6k} ({snr6k:.1f} dB), vq13_gu={egu}, r2={er2}"
        )
        return f"q4k_wmma=({e64:.3e},{e128:.3e},{e256:.3e}), q6k_wmma={e6k:.3e} ({snr6k:.1f} dB), vq13_gu={egu:.2e}, r2={er2:.2e}, compact_verify=EXACT"

    return {
        "name": "wave5 (q4_k_wmma + q6_k_wmma + vq13_gu + packed_q4_r2 + compact_verify)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/linear/q4_k_wmma.loom",
            REPO_ROOT / "kernels/linear/q6_k_wmma.loom",
            REPO_ROOT / "kernels/linear/vq13.loom",
            REPO_ROOT / "kernels/linear/q4_0.loom",
            REPO_ROOT / "kernels/runtime/compact_logits.loom",
        ],
        "test_cases": [
            "@test_q4k_wmma_parity",
            "@test_q6k_wmma_parity",
            "@test_vq13_gu_parity",
            "@test_r2_and_cv_parity",
        ],
        "verify": verify,
        "bytes": x_w_f16.nbytes + w_q4k_raw.size + M_w * N_w * 4,
        "flops": 2 * M_w * K_w * N_w,
    }


def gen_wave6_case(work: Path) -> dict:
    rng = np.random.default_rng(601)
    # 1. runtime/engram: engram_gate_add_f32 (T=4, S=4, H=512)
    T_e, S_e, H_e = 4, 4, 512
    res_in = rng.normal(0.0, 0.5, size=(T_e, S_e, H_e)).astype(np.float32)
    kv_in = rng.normal(0.0, 0.5, size=(T_e, S_e + 1, H_e)).astype(np.float32)
    qw_in = rng.uniform(0.5, 1.5, size=(S_e, H_e)).astype(np.float32)
    kw_in = rng.uniform(0.5, 1.5, size=(S_e, H_e)).astype(np.float32)
    inv_sh = float(1.0 / np.sqrt(H_e))

    def bf16_rne(arr: np.ndarray) -> np.ndarray:
        return bf16_u16_to_f32(f32_to_bf16_u16(arr))

    ref_res = res_in.copy()
    for t in range(T_e):
        v = bf16_rne(kv_in[t, S_e])
        for s in range(S_e):
            h = res_in[t, s]
            k = bf16_rne(kv_in[t, s])
            h_rsq = 1.0 / np.sqrt(np.mean(h * h) + 1e-20)
            k_rsq = 1.0 / np.sqrt(np.mean(k * k) + 1e-20)
            dot = np.sum(h * qw_in[s] * kw_in[s] * k) * h_rsq * k_rsq * inv_sh
            sq = np.sqrt(max(abs(dot), 1e-6))
            signed_sq = -sq if dot < 0 else sq
            gate = 1.0 / (1.0 + np.exp(-signed_sq))
            ref_res[t, s] = bf16_rne(h + gate * v)

    np.save(work / "w6_eg_res.npy", res_in.reshape(-1))
    np.save(work / "w6_eg_kv.npy", kv_in.reshape(-1))
    np.save(work / "w6_eg_qw.npy", qw_in.reshape(-1))
    np.save(work / "w6_eg_kw.npy", kw_in.reshape(-1))

    # 2. runtime/engram: engram_gate_add_masked (T=4, S=4, c=1, H=512; tok 2 masked!)
    toks_m = np.array([10, 20, 120002, 30], dtype=np.int32)
    eg_k_m = rng.normal(0.0, 0.4, size=(T_e, H_e)).astype(np.float32)
    eg_v_m = rng.normal(0.0, 0.4, size=(T_e, H_e)).astype(np.float32)
    str_m = rng.normal(0.0, 0.4, size=(T_e, S_e, H_e)).astype(np.float32)
    kb_m = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(S_e, H_e)).astype(np.float32))
    nk_m = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(S_e, H_e)).astype(np.float32))
    nq_m = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(S_e, H_e)).astype(np.float32))
    sc_m = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(S_e, H_e)).astype(np.float32))

    ref_str = str_m.copy()
    c_sel = 1
    for t in range(T_e):
        if toks_m[t] in (120002, 120120, 120124):
            continue
        k = bf16_rne(eg_k_m[t] + bf16_u16_to_f32(kb_m[c_sel]))
        q = str_m[t, c_sel]
        kr = 1.0 / np.sqrt(np.mean(k * k) + 1.1920928955078125e-7)
        qr = 1.0 / np.sqrt(np.mean(q * q) + 1.1920928955078125e-7)
        a = bf16_rne(k * kr * bf16_u16_to_f32(nk_m[c_sel]))
        b = bf16_rne(q * qr * bf16_u16_to_f32(nq_m[c_sel]))
        dot = bf16_rne(np.array([np.sum(bf16_rne(a * b))], dtype=np.float32))[0]
        d = bf16_rne(np.array([dot * inv_sh], dtype=np.float32))[0]
        if d == 0.0:
            z = 0.0
        else:
            sq = bf16_rne(np.array([np.sqrt(max(abs(d), 1.0021030902862549e-6))], dtype=np.float32))[0]
            z = -sq if d < 0 else sq
        gate = bf16_rne(np.array([1.0 / (1.0 + np.exp(-z))], dtype=np.float32))[0]
        gs = gate + bf16_u16_to_f32(sc_m[c_sel])
        term = bf16_rne(gs * eg_v_m[t])
        ref_str[t, c_sel] = bf16_rne(q + term)

    np.save(work / "w6_m_toks.npy", toks_m)
    np.save(work / "w6_m_k.npy", eg_k_m.reshape(-1))
    np.save(work / "w6_m_v.npy", eg_v_m.reshape(-1))
    np.save(work / "w6_m_str.npy", str_m.reshape(-1))
    np.save(work / "w6_m_kb.npy", kb_m.view(np.int8).reshape(-1))
    np.save(work / "w6_m_nk.npy", nk_m.view(np.int8).reshape(-1))
    np.save(work / "w6_m_nq.npy", nq_m.view(np.int8).reshape(-1))
    np.save(work / "w6_m_sc.npy", sc_m.view(np.int8).reshape(-1))

    # 3. moe/reduce: weighted_reduce_bf16_live (T=4, R=8, H=512; tok 2 dead!)
    T_r, R_r, H_r = 4, 8, 512
    desc_r = np.zeros((T_r, 4), dtype=np.int32)
    desc_r[:, 3] = [1, 1, 0, 1]
    dn_f32 = rng.normal(0.0, 0.5, size=(T_r, R_r, H_r)).astype(np.float32)
    dn_bf16 = f32_to_bf16_u16(dn_f32)
    rw_r = rng.uniform(0.05, 0.25, size=(T_r, R_r)).astype(np.float32)
    ref_red = np.zeros((T_r, H_r), dtype=np.float32)
    for t in range(T_r):
        if desc_r[t, 3] != 0:
            s = np.sum(bf16_u16_to_f32(dn_bf16[t]) * rw_r[t, :, None], axis=0)
            ref_red[t] = bf16_rne(s)
    np.save(work / "w6_r_desc.npy", desc_r.reshape(-1))
    np.save(work / "w6_r_dn.npy", dn_bf16.view(np.int8).reshape(-1))
    np.save(work / "w6_r_rw.npy", rw_r.reshape(-1))

    loom = f"""
amdgpu.target<gfx11-generic> @test_w6_w32 {{subgroup_size = 32}}

template.decl @runtime.engram_gate_add_f32(%tokens: index, %n_streams: index, %hidden: index, %inv_sqrt_h: f32, %residual: buffer, %kv: buffer, %qw: buffer, %kw: buffer)
template.decl @runtime.engram_gate_add_masked(%tokens: index, %n_streams: index, %stream_c: index, %hidden: index, %inv_sqrt_h: f32, %mask0: i32, %mask1: i32, %mask2: i32, %toks: buffer, %eg_k: buffer, %eg_v: buffer, %streams: buffer, %kbias: buffer, %nk: buffer, %nq: buffer, %hc_sc: buffer)
template.decl @moe.weighted_reduce_bf16_live(%tokens: index, %hidden: index, %routes: index, %desc: buffer, %moe_dn: buffer, %route_w: buffer, %out: buffer)

kernel.def target(@test_w6_w32) @test_engram_f32() {{
  %t = index.constant {T_e} : index
  %s = index.constant {S_e} : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %s, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%res: buffer, %kv: buffer, %qw: buffer, %kw: buffer) {{
  %t = index.constant {T_e} : index
  %s = index.constant {S_e} : index
  %h = index.constant {H_e} : index
  %inv = scalar.constant {inv_sh} : f32
  template.apply<@runtime.engram_gate_add_f32>(%t, %s, %h, %inv, %res, %kv, %qw, %kw) : (index, index, index, f32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_engram_masked() {{
  %t = index.constant {T_e} : index
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%toks: buffer, %k: buffer, %v: buffer, %str: buffer, %kb: buffer, %nk: buffer, %nq: buffer, %sc: buffer) {{
  %t = index.constant {T_e} : index
  %s = index.constant {S_e} : index
  %c = index.constant {c_sel} : index
  %h = index.constant {H_e} : index
  %inv = scalar.constant {inv_sh} : f32
  %m0 = scalar.constant 120002 : i32
  %m1 = scalar.constant 120120 : i32
  %m2 = scalar.constant 120124 : i32
  template.apply<@runtime.engram_gate_add_masked>(%t, %s, %c, %h, %inv, %m0, %m1, %m2, %toks, %k, %v, %str, %kb, %nk, %nq, %sc) : (index, index, index, index, f32, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @test_moe_red_bf16() {{
  %gx = index.constant {H_r // 256} : index
  %t = index.constant {T_r} : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %t, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%desc: buffer, %dn: buffer, %rw: buffer, %out: buffer) {{
  %t = index.constant {T_r} : index
  %h = index.constant {H_r} : index
  %r = index.constant {R_r} : index
  template.apply<@moe.weighted_reduce_bf16_live>(%t, %h, %r, %desc, %dn, %rw, %out) : (index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_wave6_parity {{
  %res = check.file.read.npy path("{work / 'w6_eg_res.npy'}") : tensor<{res_in.size}xf32>
  %kv = check.file.read.npy path("{work / 'w6_eg_kv.npy'}") : tensor<{kv_in.size}xf32>
  %qw = check.file.read.npy path("{work / 'w6_eg_qw.npy'}") : tensor<{qw_in.size}xf32>
  %kw = check.file.read.npy path("{work / 'w6_eg_kw.npy'}") : tensor<{kw_in.size}xf32>
  kernel.launch @test_engram_f32(%res, %kv, %qw, %kw) : (tensor<{res_in.size}xf32>, tensor<{kv_in.size}xf32>, tensor<{qw_in.size}xf32>, tensor<{kw_in.size}xf32>)
  check.file.write.npy value(%res) path("w6_eg_res_out.npy") mode(always) : tensor<{res_in.size}xf32>

  %toks = check.file.read.npy path("{work / 'w6_m_toks.npy'}") : tensor<{T_e}xi32>
  %mk = check.file.read.npy path("{work / 'w6_m_k.npy'}") : tensor<{eg_k_m.size}xf32>
  %mv = check.file.read.npy path("{work / 'w6_m_v.npy'}") : tensor<{eg_v_m.size}xf32>
  %ms = check.file.read.npy path("{work / 'w6_m_str.npy'}") : tensor<{str_m.size}xf32>
  %kb = check.file.read.npy path("{work / 'w6_m_kb.npy'}") : tensor<{kb_m.nbytes}xi8>
  %nk = check.file.read.npy path("{work / 'w6_m_nk.npy'}") : tensor<{nk_m.nbytes}xi8>
  %nq = check.file.read.npy path("{work / 'w6_m_nq.npy'}") : tensor<{nq_m.nbytes}xi8>
  %sc = check.file.read.npy path("{work / 'w6_m_sc.npy'}") : tensor<{sc_m.nbytes}xi8>
  kernel.launch @test_engram_masked(%toks, %mk, %mv, %ms, %kb, %nk, %nq, %sc) : (tensor<{T_e}xi32>, tensor<{eg_k_m.size}xf32>, tensor<{eg_v_m.size}xf32>, tensor<{str_m.size}xf32>, tensor<{kb_m.nbytes}xi8>, tensor<{nk_m.nbytes}xi8>, tensor<{nq_m.nbytes}xi8>, tensor<{sc_m.nbytes}xi8>)
  check.file.write.npy value(%ms) path("w6_m_str_out.npy") mode(always) : tensor<{str_m.size}xf32>

  %desc = check.file.read.npy path("{work / 'w6_r_desc.npy'}") : tensor<{desc_r.size}xi32>
  %dn = check.file.read.npy path("{work / 'w6_r_dn.npy'}") : tensor<{dn_bf16.nbytes}xi8>
  %rw = check.file.read.npy path("{work / 'w6_r_rw.npy'}") : tensor<{rw_r.size}xf32>
  %ro = check.generate.fill value(0.0) : tensor<{T_r * H_r}xf32>
  kernel.launch @test_moe_red_bf16(%desc, %dn, %rw, %ro) : (tensor<{desc_r.size}xi32>, tensor<{dn_bf16.nbytes}xi8>, tensor<{rw_r.size}xf32>, tensor<{T_r * H_r}xf32>)
  check.file.write.npy value(%ro) path("w6_r_out.npy") mode(always) : tensor<{T_r * H_r}xf32>
  check.return
}}
"""
    p = work / "test_wave6.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_f32 = float(np.max(np.abs(np.load(work / "w6_eg_res_out.npy").reshape(T_e, S_e, H_e) - ref_res)))
        got_m = np.load(work / "w6_m_str_out.npy").reshape(T_e, S_e, H_e)
        # Masked token 2 must be untouched bitwise!
        assert np.array_equal(got_m[2], str_m[2]), "masked token 2 was modified!"
        e_msk = float(np.max(np.abs(got_m - ref_str)))
        got_r = np.load(work / "w6_r_out.npy").reshape(T_r, H_r)
        assert np.all(got_r[2] == 0.0), "dead token 2 was written!"
        e_red = float(np.max(np.abs(got_r - ref_red)))
        assert e_f32 < 2e-2 and e_msk < 2e-2 and e_red < 1e-3, (
            f"wave6 mismatch: eg_f32={e_f32}, eg_masked={e_msk}, moe_red_bf16={e_red}"
        )
        return f"engram_f32={e_f32:.2e}, engram_masked={e_msk:.2e}, moe_reduce_bf16_live={e_red:.2e}"

    return {
        "name": "wave6 (engram_f32 + engram_masked + moe_reduce_bf16_live)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/runtime/engram.loom",
            REPO_ROOT / "kernels/moe/reduce.loom",
        ],
        "test_cases": ["@test_wave6_parity"],
        "verify": verify,
    }


def gen_wave7_case(work: Path) -> dict:
    rng = np.random.default_rng(701)

    def make_q6k(N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
        n_blk = K // 256
        q6_raw = np.zeros((N, n_blk, 210), dtype=np.uint8)
        ql = rng.integers(0, 256, size=(N, n_blk, 128), dtype=np.uint8)
        qh = rng.integers(0, 256, size=(N, n_blk, 64), dtype=np.uint8)
        q6_sc = rng.integers(-16, 17, size=(N, n_blk, 16), dtype=np.int8)
        q6_d = rng.uniform(0.005, 0.02, size=(N, n_blk)).astype(np.float16)
        q6_raw[:, :, 0:128] = ql
        q6_raw[:, :, 128:192] = qh
        q6_raw[:, :, 192:208] = q6_sc.view(np.uint8)
        q6_raw[:, :, 208:210] = q6_d.view(np.uint8).reshape(N, n_blk, 2)
        w_deq = np.zeros((N, n_blk, 256), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, :, half * 64 : half * 64 + 64]
            qh_h = qh[:, :, half * 32 : half * 32 + 32]
            sc_h = q6_sc[:, :, half * 8 : half * 8 + 8].astype(np.float32)
            d_f = q6_d.astype(np.float32)[:, :, None]
            for l in range(32):
                is_ = l // 16
                q1 = ((ql_h[:, :, l] & 0xF) | (((qh_h[:, :, l] >> 0) & 3) << 4)).astype(np.int32) - 32
                q2 = ((ql_h[:, :, l + 32] & 0xF) | (((qh_h[:, :, l] >> 2) & 3) << 4)).astype(np.int32) - 32
                q3 = ((ql_h[:, :, l] >> 4) | (((qh_h[:, :, l] >> 4) & 3) << 4)).astype(np.int32) - 32
                q4 = ((ql_h[:, :, l + 32] >> 4) | (((qh_h[:, :, l] >> 6) & 3) << 4)).astype(np.int32) - 32
                base = half * 128
                w_deq[:, :, base + l + 0] = d_f[:, :, 0] * sc_h[:, :, is_ + 0] * q1
                w_deq[:, :, base + l + 32] = d_f[:, :, 0] * sc_h[:, :, is_ + 2] * q2
                w_deq[:, :, base + l + 64] = d_f[:, :, 0] * sc_h[:, :, is_ + 4] * q3
                w_deq[:, :, base + l + 96] = d_f[:, :, 0] * sc_h[:, :, is_ + 6] * q4
        return q6_raw, w_deq.reshape(N, K)

    def make_paged_kv(n_heads: int, n_kv: int, tokens: int, seq_len: int, pos_offset: int = 0):
        pool = 64
        page_map = np.array([2, 0, 3, 1], dtype=np.int32)
        origins = np.zeros(80, dtype=np.uint8)
        origins[:40].view(np.int64)[4] = 64
        origins[64:80].view(np.int32)[:] = page_map
        k_log = rng.normal(0.0, 0.4, size=(seq_len, n_kv, 128)).astype(np.float16)
        v_log = rng.normal(0.0, 0.4, size=(seq_len, n_kv, 128)).astype(np.float16)
        arena = np.zeros((2, pool, n_kv, 128), dtype=np.float16)
        for pos in range(seq_len):
            slot = int(page_map[pos // 16]) * 16 + (pos % 16)
            arena[0, slot] = k_log[pos]
            arena[1, slot] = v_log[pos]
        q = rng.normal(0.0, 0.4, size=(tokens, n_heads, 128)).astype(np.float32)
        info = np.zeros((tokens, 4), dtype=np.int32)
        for t in range(tokens):
            info[t] = [0, pos_offset + t, 1, 0]
        gqa = n_heads // n_kv
        scale = 1.0 / np.sqrt(128.0)
        kf, vf = k_log.astype(np.float32), v_log.astype(np.float32)
        ref = np.zeros((tokens, n_heads, 128), dtype=np.float32)
        for t in range(tokens):
            p = pos_offset + t
            for h in range(n_heads):
                kv = h // gqa
                scores = (q[t, h] @ kf[: p + 1, kv].T) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                ref[t, h] = probs @ vf[: p + 1, kv]
        return q, info, origins, arena, ref.reshape(tokens, n_heads * 128)

    # 1. Dual-target GQA FlashAttention-2: non-Apertus gqa=4 (16/4), gqa=8 (64/8), and partial tile (32/8)
    q4, info4, orig4, arena4, ref4 = make_paged_kv(16, 4, tokens=32, seq_len=32, pos_offset=0)
    tiles4 = np.zeros(32, dtype=np.int32)
    tiles4[0], tiles4[1], tiles4[2] = 2, 0, 16

    q8, info8, orig8, arena8, ref8 = make_paged_kv(64, 8, tokens=32, seq_len=32, pos_offset=0)
    tiles8 = tiles4.copy()

    qp, infop, origp, arenap, refp_all = make_paged_kv(32, 8, tokens=32, seq_len=32, pos_offset=5)
    infop[9:] = 0
    tilesp = np.zeros(32, dtype=np.int32)
    tilesp[16], tilesp[17] = 1, 0

    for sfx, qq, ii, tt, oo, aa in [
        ("4", q4, info4, tiles4, orig4, arena4),
        ("8", q8, info8, tiles8, orig8, arena8),
        ("p", qp, infop, tilesp, origp, arenap),
    ]:
        np.save(work / f"w7_q{sfx}.npy", qq.reshape(-1))
        np.save(work / f"w7_i{sfx}.npy", ii.reshape(-1))
        np.save(work / f"w7_t{sfx}.npy", tt)
        np.save(work / f"w7_o{sfx}.npy", oo.view(np.int8))
        np.save(work / f"w7_a{sfx}.npy", aa.view(np.int8).reshape(-1))

    # 2. Universal dot4i Q4_K x Q8_1 & Q6_K x Q8_1 GEMV + LM-head (K=4096)
    K = 4096
    G = K // 32
    T4 = 4
    N_gemv = 64
    x_f32 = rng.normal(0.0, 0.35, size=(T4, K)).astype(np.float32)
    x_g = x_f32.reshape(T4, G, 32)
    x_max = np.max(np.abs(x_g), axis=-1, keepdims=True)
    x_d = np.where(x_max > 0, x_max / 127.0, 0.0).astype(np.float16).astype(np.float32)
    x_q = np.where(x_max > 0, np.clip(np.rint(x_g / np.where(x_max > 0, x_max / 127.0, 1.0)), -127, 127), 0.0)
    x_deq = (x_q * x_d).reshape(T4, K).astype(np.float32)

    w4_f32 = rng.normal(0.0, 0.25, size=(N_gemv, K)).astype(np.float32)
    w4_raw = q4k_encode_matrix(w4_f32)
    w4_deq = q4k_decode_matrix(w4_raw, N_gemv, K)
    ref_q4_t4 = (x_deq @ w4_deq.T).astype(np.float32)

    w6_raw, w6_deq = make_q6k(N_gemv, K)
    ref_q6_t4 = (x_deq @ w6_deq.T).astype(np.float32)

    # LM-head Q6_K x Q8_1 with non-Apertus K=2048 (cW=2, groups=64) and vocab=190, chunks=2
    K_h = 2048
    G_h = K_h // 32
    V_head, C_head = 190, 2
    xh_f32 = rng.normal(0.0, 0.35, size=(T4, K_h)).astype(np.float32)
    xh_g = xh_f32.reshape(T4, G_h, 32)
    xh_max = np.max(np.abs(xh_g), axis=-1, keepdims=True)
    xh_d = np.where(xh_max > 0, xh_max / 127.0, 0.0).astype(np.float16).astype(np.float32)
    xh_q = np.where(xh_max > 0, np.clip(np.rint(xh_g / np.where(xh_max > 0, xh_max / 127.0, 1.0)), -127, 127), 0.0)
    xh_deq = (xh_q * xh_d).reshape(T4, K_h).astype(np.float32)

    wh_raw, wh_deq = make_q6k(V_head, K_h)
    wh_pad = np.zeros((C_head * 128, K_h // 256, 210), dtype=np.uint8)
    wh_pad[:V_head] = wh_raw
    meta_h = np.zeros(4 + 2 * 9, dtype=np.int32)
    meta_h[0] = 2
    recs_h = meta_h[4:].reshape(2, 9)
    recs_h[0, 0], recs_h[0, 4], recs_h[0, 6] = 2, 0, 1
    recs_h[1, 0], recs_h[1, 4], recs_h[1, 6] = 2, 2, 1
    ref_h_logits = np.full((2, C_head * 128), -np.inf, dtype=np.float32)
    ref_h_logits[0, :V_head] = xh_deq[1] @ wh_deq.T
    ref_h_logits[1, :V_head] = xh_deq[3] @ wh_deq.T
    ref_h_best_id = np.array([
        [int(np.argmax(ref_h_logits[0, 0:128])), 128 + int(np.argmax(ref_h_logits[0, 128:V_head]))],
        [int(np.argmax(ref_h_logits[1, 0:128])), 128 + int(np.argmax(ref_h_logits[1, 128:V_head]))],
    ], dtype=np.int32)

    N_bench = 4096
    w4_bench_raw = np.broadcast_to(w4_raw, (N_bench // N_gemv, N_gemv, w4_raw.shape[1])).reshape(N_bench, -1).copy()

    np.save(work / "w7_x.npy", x_f32.reshape(-1))
    np.save(work / "w7_x1.npy", x_f32[0].reshape(-1))
    np.save(work / "w7_xh.npy", xh_f32.reshape(-1))
    np.save(work / "w7_w4.npy", w4_raw.view(np.int8).reshape(-1))
    np.save(work / "w7_w6.npy", w6_raw.view(np.int8).reshape(-1))
    np.save(work / "w7_wh.npy", wh_pad.view(np.int8).reshape(-1))
    np.save(work / "w7_meta_h.npy", meta_h)
    np.save(work / "w7_w4_bench.npy", w4_bench_raw.view(np.int8).reshape(-1))

    xq_bytes = T4 * (K + G * 8)
    xq1_bytes = K + G * 8
    xqh_bytes = T4 * (K_h + G_h * 8)

    loom = f"""
amdgpu.target<gfx11-generic> @test_w7_rdna3

template.decl @attention.gqa_flash2_d128(%n_heads: index, %n_kv: index, %gqa: index, %tokens: index, %layer: index, %sliding: i32, %context: index, %pool: index, %q: buffer, %info: buffer, %tiles: buffer, %origins: buffer, %arena: buffer, %out: buffer)
template.decl @attention.gqa_flash2_partial_d128(%n_heads: index, %n_kv: index, %gqa: index, %tokens: index, %layer: index, %sliding: i32, %context: index, %pool: index, %q: buffer, %info: buffer, %tiles: buffer, %origins: buffer, %arena: buffer, %out: buffer)
template.decl @quant.f32_to_q8_1(%rows: index, %width: index, %x: buffer, %xq: buffer)
template.decl @linear.q4_k_q8_gemv_t1(%n: index, %tokens: index, %rows_per: index, %cW: index, %groups: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer, %parts: buffer)
template.decl @linear.q4_k_q8_gemv_t4(%n: index, %tokens: index, %rows_per: index, %cW: index, %groups: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer, %parts: buffer)
template.decl @linear.q6_k_q8_gemv_t1(%n: index, %tokens: index, %rows_per: index, %cW: index, %groups: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer, %parts: buffer)
template.decl @linear.q6_k_q8_gemv_t4(%n: index, %tokens: index, %rows_per: index, %cW: index, %groups: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer, %parts: buffer)
template.decl @linear.q6_k_q8_head_t1(%spans: index, %tokens: index, %cW: index, %groups: index, %vocab: index, %chunks: index, %metadata: buffer, %h: buffer, %w: buffer, %partials: buffer, %logits: buffer, %parts: buffer)

kernel.def target(@test_w7_rdna3) @k_w7_f2_gqa4() {{
  %gx = index.constant 2 : index
  %gy = index.constant 4 : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %info: buffer, %tiles: buffer, %orig: buffer, %arena: buffer, %out: buffer) {{
  %nh = index.constant 16 : index
  %nkv = index.constant 4 : index
  %gqa = index.constant 4 : index
  %tok = index.constant 32 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant 64 : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_flash2_d128>(%nh, %nkv, %gqa, %tok, %lay, %sl, %ctx, %pool, %q, %info, %tiles, %orig, %arena, %out) : (index, index, index, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w7_rdna3) @k_w7_f2_gqa8() {{
  %gx = index.constant 2 : index
  %gy = index.constant 8 : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %info: buffer, %tiles: buffer, %orig: buffer, %arena: buffer, %out: buffer) {{
  %nh = index.constant 64 : index
  %nkv = index.constant 8 : index
  %gqa = index.constant 8 : index
  %tok = index.constant 32 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant 64 : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_flash2_d128>(%nh, %nkv, %gqa, %tok, %lay, %sl, %ctx, %pool, %q, %info, %tiles, %orig, %arena, %out) : (index, index, index, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_w7_rdna3) @k_w7_f2_partial() {{
  %gx = index.constant 8 : index
  %gy = index.constant 8 : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %info: buffer, %tiles: buffer, %orig: buffer, %arena: buffer, %out: buffer) {{
  %nh = index.constant 32 : index
  %nkv = index.constant 8 : index
  %gqa = index.constant 4 : index
  %tok = index.constant 32 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant 64 : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_flash2_partial_d128>(%nh, %nkv, %gqa, %tok, %lay, %sl, %ctx, %pool, %q, %info, %tiles, %orig, %arena, %out) : (index, index, index, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_quant_q8() {{
  %gx = index.constant {G // 64} : index
  %gy = index.constant {T4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %q: buffer) {{
  %t = index.constant {T4} : index
  %w = index.constant {K} : index
  template.apply<@quant.f32_to_q8_1>(%t, %w, %x, %q) : (index, index, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_quant_q8_1() {{
  %gx = index.constant {G // 64} : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %q: buffer) {{
  %t = index.constant 1 : index
  %w = index.constant {K} : index
  template.apply<@quant.f32_to_q8_1>(%t, %w, %x, %q) : (index, index, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q4_t1() {{
  %gx = index.constant 1 : index
  %gy = index.constant {N_gemv // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %n = index.constant {N_gemv} : index
  %t = index.constant 1 : index
  %r = index.constant 4 : index
  %cw = index.constant 4 : index
  %g = index.constant {G} : index
  %acc = scalar.constant 0 : i32
  %pb = index.constant 64 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q4_k_q8_gemv_t1>(%n, %t, %r, %cw, %g, %acc, %x, %w, %y, %parts) : (index, index, index, index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q4_t4() {{
  %gx = index.constant 1 : index
  %gy = index.constant {N_gemv // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %n = index.constant {N_gemv} : index
  %t = index.constant {T4} : index
  %r = index.constant 4 : index
  %cw = index.constant 4 : index
  %g = index.constant {G} : index
  %acc = scalar.constant 0 : i32
  %pb = index.constant 256 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q4_k_q8_gemv_t4>(%n, %t, %r, %cw, %g, %acc, %x, %w, %y, %parts) : (index, index, index, index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q6_t1() {{
  %gx = index.constant 1 : index
  %gy = index.constant {N_gemv // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %n = index.constant {N_gemv} : index
  %t = index.constant 1 : index
  %r = index.constant 4 : index
  %cw = index.constant 4 : index
  %g = index.constant {G} : index
  %acc = scalar.constant 0 : i32
  %pb = index.constant 64 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q6_k_q8_gemv_t1>(%n, %t, %r, %cw, %g, %acc, %x, %w, %y, %parts) : (index, index, index, index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q6_t4() {{
  %gx = index.constant 1 : index
  %gy = index.constant {N_gemv // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %n = index.constant {N_gemv} : index
  %t = index.constant {T4} : index
  %r = index.constant 4 : index
  %cw = index.constant 4 : index
  %g = index.constant {G} : index
  %acc = scalar.constant 0 : i32
  %pb = index.constant 256 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q6_k_q8_gemv_t4>(%n, %t, %r, %cw, %g, %acc, %x, %w, %y, %parts) : (index, index, index, index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_quant_q8_h() {{
  %gx = index.constant {G_h // 64} : index
  %gy = index.constant {T4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %q: buffer) {{
  %t = index.constant {T4} : index
  %w = index.constant {K_h} : index
  template.apply<@quant.f32_to_q8_1>(%t, %w, %x, %q) : (index, index, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q6_head_t1() {{
  %gx = index.constant 2 : index
  %gy = index.constant {C_head} : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%meta: buffer, %h: buffer, %w: buffer, %partials: buffer, %logits: buffer) {{
  %sp = index.constant 2 : index
  %t = index.constant {T4} : index
  %cw = index.constant 2 : index
  %g = index.constant {G_h} : index
  %v = index.constant {V_head} : index
  %ch = index.constant {C_head} : index
  %pb = index.constant 1024 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q6_k_q8_head_t1>(%sp, %t, %cw, %g, %v, %ch, %meta, %h, %w, %partials, %logits, %parts) : (index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w7_q4_bench_t1() {{
  %gx = index.constant 1 : index
  %gy = index.constant {N_bench // 4} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %y: buffer) {{
  %n = index.constant {N_bench} : index
  %t = index.constant 1 : index
  %r = index.constant 4 : index
  %cw = index.constant 4 : index
  %g = index.constant {G} : index
  %acc = scalar.constant 0 : i32
  %pb = index.constant 64 : offset
  %parts = buffer.alloca<workgroup> align(16) %pb : buffer
  template.apply<@linear.q4_k_q8_gemv_t1>(%n, %t, %r, %cw, %g, %acc, %x, %w, %y, %parts) : (index, index, index, index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_w7_flash2 {{
  %q4 = check.file.read.npy path("{work / 'w7_q4.npy'}") : tensor<{q4.size}xf32>
  %i4 = check.file.read.npy path("{work / 'w7_i4.npy'}") : tensor<{info4.size}xi32>
  %t4 = check.file.read.npy path("{work / 'w7_t4.npy'}") : tensor<{tiles4.size}xi32>
  %o4 = check.file.read.npy path("{work / 'w7_o4.npy'}") : tensor<{orig4.size}xi8>
  %a4 = check.file.read.npy path("{work / 'w7_a4.npy'}") : tensor<{arena4.nbytes}xi8>
  %y4 = check.generate.fill value(0.0) : tensor<{ref4.size}xf32>
  kernel.launch @k_w7_f2_gqa4(%q4, %i4, %t4, %o4, %a4, %y4) : (tensor<{q4.size}xf32>, tensor<{info4.size}xi32>, tensor<{tiles4.size}xi32>, tensor<{orig4.size}xi8>, tensor<{arena4.nbytes}xi8>, tensor<{ref4.size}xf32>)
  check.file.write.npy value(%y4) path("w7_f2_out4.npy") mode(always) : tensor<{ref4.size}xf32>

  %q8 = check.file.read.npy path("{work / 'w7_q8.npy'}") : tensor<{q8.size}xf32>
  %i8 = check.file.read.npy path("{work / 'w7_i8.npy'}") : tensor<{info8.size}xi32>
  %t8 = check.file.read.npy path("{work / 'w7_t8.npy'}") : tensor<{tiles8.size}xi32>
  %o8 = check.file.read.npy path("{work / 'w7_o8.npy'}") : tensor<{orig8.size}xi8>
  %a8 = check.file.read.npy path("{work / 'w7_a8.npy'}") : tensor<{arena8.nbytes}xi8>
  %y8 = check.generate.fill value(0.0) : tensor<{ref8.size}xf32>
  kernel.launch @k_w7_f2_gqa8(%q8, %i8, %t8, %o8, %a8, %y8) : (tensor<{q8.size}xf32>, tensor<{info8.size}xi32>, tensor<{tiles8.size}xi32>, tensor<{orig8.size}xi8>, tensor<{arena8.nbytes}xi8>, tensor<{ref8.size}xf32>)
  check.file.write.npy value(%y8) path("w7_f2_out8.npy") mode(always) : tensor<{ref8.size}xf32>

  %qp = check.file.read.npy path("{work / 'w7_qp.npy'}") : tensor<{qp.size}xf32>
  %ip = check.file.read.npy path("{work / 'w7_ip.npy'}") : tensor<{infop.size}xi32>
  %tp = check.file.read.npy path("{work / 'w7_tp.npy'}") : tensor<{tilesp.size}xi32>
  %op = check.file.read.npy path("{work / 'w7_op.npy'}") : tensor<{origp.size}xi8>
  %ap = check.file.read.npy path("{work / 'w7_ap.npy'}") : tensor<{arenap.nbytes}xi8>
  %yp = check.generate.fill value(0.0) : tensor<{refp_all.size}xf32>
  kernel.launch @k_w7_f2_partial(%qp, %ip, %tp, %op, %ap, %yp) : (tensor<{qp.size}xf32>, tensor<{infop.size}xi32>, tensor<{tilesp.size}xi32>, tensor<{origp.size}xi8>, tensor<{arenap.nbytes}xi8>, tensor<{refp_all.size}xf32>)
  check.file.write.npy value(%yp) path("w7_f2_outp.npy") mode(always) : tensor<{refp_all.size}xf32>
  check.return
}}

check.case public @test_w7_dot4i {{
  %x = check.file.read.npy path("{work / 'w7_x.npy'}") : tensor<{x_f32.size}xf32>
  %xq = check.generate.fill value(0) : tensor<{xq_bytes}xi8>
  kernel.launch @k_w7_quant_q8(%x, %xq) : (tensor<{x_f32.size}xf32>, tensor<{xq_bytes}xi8>)
  %x1 = check.file.read.npy path("{work / 'w7_x1.npy'}") : tensor<{K}xf32>
  %xq1 = check.generate.fill value(0) : tensor<{xq1_bytes}xi8>
  kernel.launch @k_w7_quant_q8_1(%x1, %xq1) : (tensor<{K}xf32>, tensor<{xq1_bytes}xi8>)

  %w4 = check.file.read.npy path("{work / 'w7_w4.npy'}") : tensor<{w4_raw.size}xi8>
  %y4_1 = check.generate.fill value(0.0) : tensor<{N_gemv}xf32>
  %y4_4 = check.generate.fill value(0.0) : tensor<{T4 * N_gemv}xf32>
  kernel.launch @k_w7_q4_t1(%xq1, %w4, %y4_1) : (tensor<{xq1_bytes}xi8>, tensor<{w4_raw.size}xi8>, tensor<{N_gemv}xf32>)
  kernel.launch @k_w7_q4_t4(%xq, %w4, %y4_4) : (tensor<{xq_bytes}xi8>, tensor<{w4_raw.size}xi8>, tensor<{T4 * N_gemv}xf32>)
  check.file.write.npy value(%y4_1) path("w7_y4_1.npy") mode(always) : tensor<{N_gemv}xf32>
  check.file.write.npy value(%y4_4) path("w7_y4_4.npy") mode(always) : tensor<{T4 * N_gemv}xf32>

  %w6 = check.file.read.npy path("{work / 'w7_w6.npy'}") : tensor<{w6_raw.size}xi8>
  %y6_1 = check.generate.fill value(0.0) : tensor<{N_gemv}xf32>
  %y6_4 = check.generate.fill value(0.0) : tensor<{T4 * N_gemv}xf32>
  kernel.launch @k_w7_q6_t1(%xq1, %w6, %y6_1) : (tensor<{xq1_bytes}xi8>, tensor<{w6_raw.size}xi8>, tensor<{N_gemv}xf32>)
  kernel.launch @k_w7_q6_t4(%xq, %w6, %y6_4) : (tensor<{xq_bytes}xi8>, tensor<{w6_raw.size}xi8>, tensor<{T4 * N_gemv}xf32>)
  check.file.write.npy value(%y6_1) path("w7_y6_1.npy") mode(always) : tensor<{N_gemv}xf32>
  check.file.write.npy value(%y6_4) path("w7_y6_4.npy") mode(always) : tensor<{T4 * N_gemv}xf32>

  %xh = check.file.read.npy path("{work / 'w7_xh.npy'}") : tensor<{xh_f32.size}xf32>
  %xqh = check.generate.fill value(0) : tensor<{xqh_bytes}xi8>
  kernel.launch @k_w7_quant_q8_h(%xh, %xqh) : (tensor<{xh_f32.size}xf32>, tensor<{xqh_bytes}xi8>)
  %mh = check.file.read.npy path("{work / 'w7_meta_h.npy'}") : tensor<{meta_h.size}xi32>
  %wh = check.file.read.npy path("{work / 'w7_wh.npy'}") : tensor<{wh_pad.size}xi8>
  %hp = check.generate.fill value(0) : tensor<{2 * C_head * 2}xi32>
  %hl = check.generate.fill value(0.0) : tensor<{2 * C_head * 128}xf32>
  kernel.launch @k_w7_q6_head_t1(%mh, %xqh, %wh, %hp, %hl) : (tensor<{meta_h.size}xi32>, tensor<{xqh_bytes}xi8>, tensor<{wh_pad.size}xi8>, tensor<{2 * C_head * 2}xi32>, tensor<{2 * C_head * 128}xf32>)
  check.file.write.npy value(%hp) path("w7_hp.npy") mode(always) : tensor<{2 * C_head * 2}xi32>
  check.file.write.npy value(%hl) path("w7_hl.npy") mode(always) : tensor<{2 * C_head * 128}xf32>
  check.return
}}

check.case public @bench_w7_q4_q8_case {{
  %xq = check.generate.fill value(1) : tensor<{xq1_bytes}xi8>
  %w4 = check.file.read.npy path("{work / 'w7_w4_bench.npy'}") : tensor<{w4_bench_raw.size}xi8>
  %y = check.generate.fill value(0.0) : tensor<{N_bench}xf32>
  kernel.launch @k_w7_q4_bench_t1(%xq, %w4, %y) : (tensor<{xq1_bytes}xi8>, tensor<{w4_bench_raw.size}xi8>, tensor<{N_bench}xf32>)
  check.return
}}

check.benchmark<@bench_w7_q4_q8_case> @bench_w7_q4_q8 {{}}
"""
    p = work / "test_wave7.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_f4 = float(np.max(np.abs(np.load(work / "w7_f2_out4.npy").reshape(ref4.shape) - ref4)))
        e_f8 = float(np.max(np.abs(np.load(work / "w7_f2_out8.npy").reshape(ref8.shape) - ref8)))
        e_fp = float(np.max(np.abs(np.load(work / "w7_f2_outp.npy").reshape(refp_all.shape)[:9] - refp_all[:9])))
        e_q4_1 = float(np.max(np.abs(np.load(work / "w7_y4_1.npy") - ref_q4_t4[0])))
        e_q4_4 = float(np.max(np.abs(np.load(work / "w7_y4_4.npy").reshape(T4, N_gemv) - ref_q4_t4)))
        e_q6_1 = float(np.max(np.abs(np.load(work / "w7_y6_1.npy") - ref_q6_t4[0])))
        e_q6_4 = float(np.max(np.abs(np.load(work / "w7_y6_4.npy").reshape(T4, N_gemv) - ref_q6_t4)))
        hl = np.load(work / "w7_hl.npy").reshape(2, C_head * 128)
        hp = np.load(work / "w7_hp.npy").reshape(2, C_head, 2)
        e_hl = float(np.max(np.abs(hl[:, :V_head] - ref_h_logits[:, :V_head])))
        assert np.all(hl[:, V_head:] == np.float32(-3.0e38)), f"LM-head tail padding mismatch: {hl[:, V_head:]}"
        assert np.array_equal(hp[:, :, 1], ref_h_best_id), f"LM-head argmax mismatch: {hp[:,:,1]} vs {ref_h_best_id}"
        assert e_f4 < 2e-3 and e_f8 < 2e-3 and e_fp < 2e-3, f"Flash2 mismatch: {e_f4}, {e_f8}, {e_fp}"
        assert e_q4_1 < 2e-3 and e_q4_4 < 2e-3 and e_q6_1 < 2e-3 and e_q6_4 < 2e-3 and e_hl < 2e-3, (
            f"dot4i mismatch: q4=({e_q4_1},{e_q4_4}), q6=({e_q6_1},{e_q6_4}), head={e_hl}"
        )
        return (
            f"f2(gqa4={e_f4:.2e},gqa8={e_f8:.2e},part={e_fp:.2e}), "
            f"q4_q8(t1={e_q4_1:.2e},t4={e_q4_4:.2e}), "
            f"q6_q8(t1={e_q6_1:.2e},t4={e_q6_4:.2e},head={e_hl:.2e}+argmax_EXACT)"
        )

    return {
        "name": "wave7 (gqa_flash2 + q4_k_q8 + q6_k_q8 dot4i + lm_head)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/attention/gqa_flash2.loom",
            REPO_ROOT / "kernels/linear/q4_k_q8.loom",
            REPO_ROOT / "kernels/linear/q6_k_q8.loom",
            REPO_ROOT / "kernels/linear/q8_quant.loom",
        ],
        "test_cases": ["@test_w7_flash2", "@test_w7_dot4i"],
        "verify": verify,
        "bytes": w4_bench_raw.nbytes + xq1_bytes + N_bench * 4,
    }


def gen_wave8_case(work: Path) -> dict:
    rng = np.random.default_rng(801)

    # 1. norm_rope/qk_rope_store_d128 with non-Apertus n_kv=4, n_heads=16 (tokens=4, tok 2 dead, skip_dead=true)
    T_r, NH_r, NKV_r = 4, 16, 4
    pool_r = 64
    pmap = np.array([2, 0, 3, 1], dtype=np.int32)
    # Large 260-page map cycling through the 4 physical pages so pos=4105 exercises the visible>=4096 use_gqa branch too!
    n_pages_long = 260
    pmap_long = np.array([pmap[i % 4] for i in range(n_pages_long)], dtype=np.int32)
    orig = np.zeros(64 + n_pages_long * 4, dtype=np.uint8)
    orig[:40].view(np.int64)[4] = 64
    orig[64:].view(np.int32)[:] = pmap_long

    q_in = rng.normal(0.0, 0.5, size=(T_r, NH_r, 128)).astype(np.float32)
    k_in = rng.normal(0.0, 0.5, size=(T_r, NKV_r, 128)).astype(np.float32)
    v_in = rng.normal(0.0, 0.5, size=(T_r, NKV_r, 128)).astype(np.float32)
    q_nw = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    k_nw = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    info_r = np.array([
        [0, 3, 1, 0],
        [0, 17, 1, 0],
        [0, 29, 0, 0],  # dead token!
        [0, 42, 1, 0],
    ], dtype=np.int32)

    # Reference QK-RMSNorm + Apertus/Llama-3 RoPE + paged F16 KV store
    ln_scale = 0.23752820186069007
    ff = np.ones(64, dtype=np.float32)
    ff[25] = 1.2218132019042969
    ff[26] = 1.7130688428878784
    ff[27] = 2.508384943008423
    ff[28] = 3.957108974456787
    ff[29] = 7.266661643981934
    ff[30] = 21.342998504638672
    ff[31:] = 32.0
    inv_freq = np.exp(-np.arange(64, dtype=np.float32) * ln_scale) / ff

    q_ref = q_in.copy()
    arena_ref = np.zeros((2, pool_r, NKV_r, 128), dtype=np.float16)
    for t in range(T_r):
        if info_r[t, 2] == 0:
            continue
        pos = int(info_r[t, 1])
        ang = pos * inv_freq
        cos, sin = np.cos(ang), np.sin(ang)
        for h in range(NH_r):
            x = q_in[t, h]
            n = x * (1.0 / np.sqrt(np.mean(x * x) + 1e-5)) * q_nw
            q_ref[t, h, :64] = n[:64] * cos - n[64:] * sin
            q_ref[t, h, 64:] = n[64:] * cos + n[:64] * sin
        slot = int(pmap[pos // 16]) * 16 + (pos % 16)
        for h in range(NKV_r):
            x = k_in[t, h]
            n = x * (1.0 / np.sqrt(np.mean(x * x) + 1e-5)) * k_nw
            kr = np.empty(128, dtype=np.float32)
            kr[:64] = n[:64] * cos - n[64:] * sin
            kr[64:] = n[64:] * cos + n[:64] * sin
            arena_ref[0, slot, h] = kr.astype(np.float16)
            arena_ref[1, slot, h] = v_in[t, h].astype(np.float16)

    np.save(work / "w8_q_in.npy", q_in.reshape(-1))
    np.save(work / "w8_k_in.npy", k_in.reshape(-1))
    np.save(work / "w8_v_in.npy", v_in.reshape(-1))
    np.save(work / "w8_q_nw.npy", q_nw)
    np.save(work / "w8_k_nw.npy", k_nw)
    np.save(work / "w8_info_r.npy", info_r.reshape(-1))
    np.save(work / "w8_orig.npy", orig.view(np.int8))

    # 2. attention/gqa_splitk with NON-APERTUS n_kv=4 (gqa4: 16/4, gqa8: 32/4, listed: 16/4)
    #    Testing BOTH short (pos=45 < 4096) AND long (pos=4105 >= 4096 use_gqa unrolled branch)!
    ctx_long = n_pages_long * 16  # 4160
    def make_splitk_fixture(n_heads: int, n_kv: int, positions: list[int]):
        T = len(positions)
        k_log = rng.normal(0.0, 0.35, size=(64, n_kv, 128)).astype(np.float16)
        v_log = rng.normal(0.0, 0.35, size=(64, n_kv, 128)).astype(np.float16)
        arena = np.zeros((2, 64, n_kv, 128), dtype=np.float16)
        for pos in range(64):
            slot = int(pmap[pos // 16]) * 16 + (pos % 16)
            arena[0, slot] = k_log[pos]
            arena[1, slot] = v_log[pos]
        q = rng.normal(0.0, 0.35, size=(T, n_heads, 128)).astype(np.float32)
        info = np.zeros((T, 4), dtype=np.int32)
        for t, p in enumerate(positions):
            info[t] = [0, p, 1, 0]
        gqa = n_heads // n_kv
        scale = 1.0 / np.sqrt(128.0)
        kf, vf = k_log.astype(np.float32), v_log.astype(np.float32)
        ref = np.zeros((T, n_heads, 128), dtype=np.float32)
        for t, p in enumerate(positions):
            # Logical position j maps to physical page pmap_long[j//16] = pmap[(j//16)%4], so logical KV repeats mod 64!
            idx = np.arange(p + 1) % 64
            for h in range(n_heads):
                kv = h // gqa
                sc = (q[t, h] @ kf[idx, kv].T) * scale
                sc = sc - np.max(sc)
                pr = np.exp(sc)
                pr /= np.sum(pr)
                ref[t, h] = pr @ vf[idx, kv]
        return q, info, arena, ref

    q_s4, info_s4, arena_s4, ref_s4 = make_splitk_fixture(16, 4, [45, 4105])
    q_s8, info_s8, arena_s8, ref_s8 = make_splitk_fixture(32, 4, [45, 4105])
    q_sl, info_sl, arena_sl, ref_sl = make_splitk_fixture(16, 4, [12, 41, 25, 60])
    lst = np.array([1, 3, 0, 0], dtype=np.int32)

    for tag, qq, ii, aa in [("s4", q_s4, info_s4, arena_s4), ("s8", q_s8, info_s8, arena_s8), ("sl", q_sl, info_sl, arena_sl)]:
        np.save(work / f"w8_q_{tag}.npy", qq.reshape(-1))
        np.save(work / f"w8_i_{tag}.npy", ii.reshape(-1))
        np.save(work / f"w8_a_{tag}.npy", aa.view(np.int8).reshape(-1))
    np.save(work / "w8_list.npy", lst)

    loom = f"""
template.decl @norm_rope.qk_rope_store_d128(%n_heads: index, %n_kv: index, %skip_dead: i1, %tokens: index, %layer: index, %rope: i32, %context: index, %pool: index, %q: buffer, %k: buffer, %v: buffer, %q_norm: buffer, %k_norm: buffer, %info: buffer, %origins: buffer, %arena: buffer)
template.decl @attention.gqa_splitk_decode_gqa4_d128(%n_heads: index, %n_kv: index, %tokens: index, %layer: index, %sliding: i32, %context: index, %pool: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %part_acc: buffer, %part_ml: buffer)
template.decl @attention.gqa_splitk_decode_gqa8_d128(%n_heads: index, %n_kv: index, %tokens: index, %layer: index, %sliding: i32, %context: index, %pool: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %part_acc: buffer, %part_ml: buffer)
template.decl @attention.gqa_splitk_listed_d128(%n_heads: index, %n_kv: index, %gqa: index, %tokens: index, %list: buffer, %layer: index, %sliding: i32, %context: index, %pool: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %part_acc: buffer, %part_ml: buffer)
template.decl @attention.gqa_splitk_combine_d128(%n_heads: index, %tokens: index, %sliding: i32, %info: buffer, %part_acc: buffer, %part_ml: buffer, %out: buffer)
template.decl @attention.gqa_splitk_combine_listed_d128(%n_heads: index, %tokens: index, %list: buffer, %sliding: i32, %info: buffer, %part_acc: buffer, %part_ml: buffer, %out: buffer)

kernel.def @k_w8_qk_rope() {{
  %gx = index.constant {T_r} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %k: buffer, %v: buffer, %qn: buffer, %kn: buffer, %info: buffer, %orig: buffer, %arena: buffer) {{
  %nh = index.constant {NH_r} : index
  %nkv = index.constant {NKV_r} : index
  %skip = scalar.constant true : i1
  %tok = index.constant {T_r} : index
  %lay = index.constant 0 : index
  %rope = scalar.constant 1 : i32
  %ctx = index.constant 64 : index
  %pool = index.constant 64 : index
  template.apply<@norm_rope.qk_rope_store_d128>(%nh, %nkv, %skip, %tok, %lay, %rope, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena) : (index, index, i1, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_split_gqa4() {{
  %gx = index.constant 2 : index
  %gy = index.constant 4 : index
  %gz = index.constant 64 : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %info: buffer, %orig: buffer, %arena: buffer, %pa: buffer, %pm: buffer) {{
  %nh = index.constant 16 : index
  %nkv = index.constant 4 : index
  %tok = index.constant 2 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant {ctx_long} : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_splitk_decode_gqa4_d128>(%nh, %nkv, %tok, %lay, %sl, %ctx, %pool, %q, %info, %orig, %arena, %pa, %pm) : (index, index, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_comb_gqa4() {{
  %gx = index.constant 2 : index
  %gy = index.constant 16 : index
  %c1 = index.constant 1 : index
  %th = index.constant 32 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%info: buffer, %pa: buffer, %pm: buffer, %out: buffer) {{
  %nh = index.constant 16 : index
  %tok = index.constant 2 : index
  %sl = scalar.constant 0 : i32
  template.apply<@attention.gqa_splitk_combine_d128>(%nh, %tok, %sl, %info, %pa, %pm, %out) : (index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_split_gqa8() {{
  %gx = index.constant 2 : index
  %gy = index.constant 4 : index
  %gz = index.constant 64 : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%th, %c1, %c1) : index
}} launch(%q: buffer, %info: buffer, %orig: buffer, %arena: buffer, %pa: buffer, %pm: buffer) {{
  %nh = index.constant 32 : index
  %nkv = index.constant 4 : index
  %tok = index.constant 2 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant {ctx_long} : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_splitk_decode_gqa8_d128>(%nh, %nkv, %tok, %lay, %sl, %ctx, %pool, %q, %info, %orig, %arena, %pa, %pm) : (index, index, index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_comb_gqa8() {{
  %gx = index.constant 2 : index
  %gy = index.constant 32 : index
  %c1 = index.constant 1 : index
  %th = index.constant 32 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%info: buffer, %pa: buffer, %pm: buffer, %out: buffer) {{
  %nh = index.constant 32 : index
  %tok = index.constant 2 : index
  %sl = scalar.constant 0 : i32
  template.apply<@attention.gqa_splitk_combine_d128>(%nh, %tok, %sl, %info, %pa, %pm, %out) : (index, index, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_split_listed() {{
  %gx = index.constant 2 : index
  %gy = index.constant 4 : index
  %gz = index.constant 16 : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%th, %c1, %c1) : index
}} launch(%lst: buffer, %q: buffer, %info: buffer, %orig: buffer, %arena: buffer, %pa: buffer, %pm: buffer) {{
  %nh = index.constant 16 : index
  %nkv = index.constant 4 : index
  %gqa = index.constant 4 : index
  %tok = index.constant 4 : index
  %lay = index.constant 0 : index
  %sl = scalar.constant 0 : i32
  %ctx = index.constant 64 : index
  %pool = index.constant 64 : index
  template.apply<@attention.gqa_splitk_listed_d128>(%nh, %nkv, %gqa, %tok, %lst, %lay, %sl, %ctx, %pool, %q, %info, %orig, %arena, %pa, %pm) : (index, index, index, index, buffer, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def @k_w8_comb_listed() {{
  %gx = index.constant 2 : index
  %gy = index.constant 16 : index
  %c1 = index.constant 1 : index
  %th = index.constant 32 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%lst: buffer, %info: buffer, %pa: buffer, %pm: buffer, %out: buffer) {{
  %nh = index.constant 16 : index
  %tok = index.constant 4 : index
  %sl = scalar.constant 0 : i32
  template.apply<@attention.gqa_splitk_combine_listed_d128>(%nh, %tok, %lst, %sl, %info, %pa, %pm, %out) : (index, index, buffer, i32, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_w8_parity {{
  %qr = check.file.read.npy path("{work / 'w8_q_in.npy'}") : tensor<{q_in.size}xf32>
  %kr = check.file.read.npy path("{work / 'w8_k_in.npy'}") : tensor<{k_in.size}xf32>
  %vr = check.file.read.npy path("{work / 'w8_v_in.npy'}") : tensor<{v_in.size}xf32>
  %qn = check.file.read.npy path("{work / 'w8_q_nw.npy'}") : tensor<128xf32>
  %kn = check.file.read.npy path("{work / 'w8_k_nw.npy'}") : tensor<128xf32>
  %ir = check.file.read.npy path("{work / 'w8_info_r.npy'}") : tensor<{info_r.size}xi32>
  %or = check.file.read.npy path("{work / 'w8_orig.npy'}") : tensor<{orig.size}xi8>
  %ar = check.generate.fill value(0) : tensor<{arena_ref.nbytes}xi8>
  kernel.launch @k_w8_qk_rope(%qr, %kr, %vr, %qn, %kn, %ir, %or, %ar) : (tensor<{q_in.size}xf32>, tensor<{k_in.size}xf32>, tensor<{v_in.size}xf32>, tensor<128xf32>, tensor<128xf32>, tensor<{info_r.size}xi32>, tensor<{orig.size}xi8>, tensor<{arena_ref.nbytes}xi8>)
  check.file.write.npy value(%qr) path("w8_q_out.npy") mode(always) : tensor<{q_in.size}xf32>
  check.file.write.npy value(%ar) path("w8_ar_out.npy") mode(always) : tensor<{arena_ref.nbytes}xi8>

  %qs4 = check.file.read.npy path("{work / 'w8_q_s4.npy'}") : tensor<{q_s4.size}xf32>
  %is4 = check.file.read.npy path("{work / 'w8_i_s4.npy'}") : tensor<{info_s4.size}xi32>
  %as4 = check.file.read.npy path("{work / 'w8_a_s4.npy'}") : tensor<{arena_s4.nbytes}xi8>
  %pa4 = check.generate.fill value(0.0) : tensor<{2 * 16 * 64 * 128}xf32>
  %pm4 = check.generate.fill value(0.0) : tensor<{2 * 16 * 64 * 2}xf32>
  %o4 = check.generate.fill value(0.0) : tensor<{ref_s4.size}xf32>
  kernel.launch @k_w8_split_gqa4(%qs4, %is4, %or, %as4, %pa4, %pm4) : (tensor<{q_s4.size}xf32>, tensor<{info_s4.size}xi32>, tensor<{orig.size}xi8>, tensor<{arena_s4.nbytes}xi8>, tensor<{2 * 16 * 64 * 128}xf32>, tensor<{2 * 16 * 64 * 2}xf32>)
  kernel.launch @k_w8_comb_gqa4(%is4, %pa4, %pm4, %o4) : (tensor<{info_s4.size}xi32>, tensor<{2 * 16 * 64 * 128}xf32>, tensor<{2 * 16 * 64 * 2}xf32>, tensor<{ref_s4.size}xf32>)
  check.file.write.npy value(%o4) path("w8_o_s4.npy") mode(always) : tensor<{ref_s4.size}xf32>

  %qs8 = check.file.read.npy path("{work / 'w8_q_s8.npy'}") : tensor<{q_s8.size}xf32>
  %is8 = check.file.read.npy path("{work / 'w8_i_s8.npy'}") : tensor<{info_s8.size}xi32>
  %as8 = check.file.read.npy path("{work / 'w8_a_s8.npy'}") : tensor<{arena_s8.nbytes}xi8>
  %pa8 = check.generate.fill value(0.0) : tensor<{2 * 32 * 64 * 128}xf32>
  %pm8 = check.generate.fill value(0.0) : tensor<{2 * 32 * 64 * 2}xf32>
  %o8 = check.generate.fill value(0.0) : tensor<{ref_s8.size}xf32>
  kernel.launch @k_w8_split_gqa8(%qs8, %is8, %or, %as8, %pa8, %pm8) : (tensor<{q_s8.size}xf32>, tensor<{info_s8.size}xi32>, tensor<{orig.size}xi8>, tensor<{arena_s8.nbytes}xi8>, tensor<{2 * 32 * 64 * 128}xf32>, tensor<{2 * 32 * 64 * 2}xf32>)
  kernel.launch @k_w8_comb_gqa8(%is8, %pa8, %pm8, %o8) : (tensor<{info_s8.size}xi32>, tensor<{2 * 32 * 64 * 128}xf32>, tensor<{2 * 32 * 64 * 2}xf32>, tensor<{ref_s8.size}xf32>)
  check.file.write.npy value(%o8) path("w8_o_s8.npy") mode(always) : tensor<{ref_s8.size}xf32>

  %lst = check.file.read.npy path("{work / 'w8_list.npy'}") : tensor<4xi32>
  %qsl = check.file.read.npy path("{work / 'w8_q_sl.npy'}") : tensor<{q_sl.size}xf32>
  %isl = check.file.read.npy path("{work / 'w8_i_sl.npy'}") : tensor<{info_sl.size}xi32>
  %asl = check.file.read.npy path("{work / 'w8_a_sl.npy'}") : tensor<{arena_sl.nbytes}xi8>
  %pal = check.generate.fill value(0.0) : tensor<{4 * 16 * 16 * 128}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{4 * 16 * 16 * 2}xf32>
  %ol = check.generate.fill value(0.0) : tensor<{ref_sl.size}xf32>
  kernel.launch @k_w8_split_listed(%lst, %qsl, %isl, %or, %asl, %pal, %pml) : (tensor<4xi32>, tensor<{q_sl.size}xf32>, tensor<{info_sl.size}xi32>, tensor<{orig.size}xi8>, tensor<{arena_sl.nbytes}xi8>, tensor<{4 * 16 * 16 * 128}xf32>, tensor<{4 * 16 * 16 * 2}xf32>)
  kernel.launch @k_w8_comb_listed(%lst, %isl, %pal, %pml, %ol) : (tensor<4xi32>, tensor<{info_sl.size}xi32>, tensor<{4 * 16 * 16 * 128}xf32>, tensor<{4 * 16 * 16 * 2}xf32>, tensor<{ref_sl.size}xf32>)
  check.file.write.npy value(%ol) path("w8_o_sl.npy") mode(always) : tensor<{ref_sl.size}xf32>
  check.return
}}
"""
    p = work / "test_wave8.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_q = np.load(work / "w8_q_out.npy").reshape(q_ref.shape)
        assert np.array_equal(got_q[2], q_in[2]), "dead token 2 Q was modified!"
        e_q = float(np.max(np.abs(got_q - q_ref)))
        got_ar = np.load(work / "w8_ar_out.npy").view(np.float16).reshape(arena_ref.shape)
        e_ar = float(np.max(np.abs(got_ar.astype(np.float32) - arena_ref.astype(np.float32))))
        e_s4 = float(np.max(np.abs(np.load(work / "w8_o_s4.npy").reshape(ref_s4.shape) - ref_s4)))
        e_s8 = float(np.max(np.abs(np.load(work / "w8_o_s8.npy").reshape(ref_s8.shape) - ref_s8)))
        got_sl = np.load(work / "w8_o_sl.npy").reshape(ref_sl.shape)
        e_sl = float(np.max(np.abs(got_sl[[1, 3]] - ref_sl[[1, 3]])))
        assert e_q < 1e-4 and e_ar < 2e-3 and e_s4 < 1e-4 and e_s8 < 1e-4 and e_sl < 1e-4, (
            f"wave8 mismatch: q={e_q}, kv={e_ar}, s4={e_s4}, s8={e_s8}, listed={e_sl}"
        )
        return f"qk_rope(q={e_q:.2e},kv={e_ar:.2e},dead_EXACT), splitk(gqa4={e_s4:.2e},gqa8={e_s8:.2e},listed={e_sl:.2e})"

    return {
        "name": "wave8 (qk_rope_store + gqa_splitk gqa4/gqa8/listed + combine)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/norm_rope/qk_rope_store.loom",
            REPO_ROOT / "kernels/attention/gqa_splitk.loom",
        ],
        "test_cases": ["@test_w8_parity"],
        "verify": verify,
    }


def gen_pr50_quant_case(work: Path) -> dict:
    # Non-multiple-of-64 M=80 (5 M/16 tiles -> exercises ceil(M/64)=2 WGs & partial wave guard!),
    # K=256 (2 K/128 blocks), T_gemv=1, T_wmma=16, E_moe=3, T_moe=3.
    M, K, T_w = 80, 256, 16
    E_m, T_m = 3, 3
    gx = (M + 63) // 64
    rng = np.random.default_rng(5050)

    # 1. WHT-64 (F32 & F16) with arbitrary per-channel signs_eff (Smooth fused)
    x_wht = rng.normal(0.0, 0.5, size=(4, K)).astype(np.float32)
    signs_eff = make_wht64_signs(K, seed=50) * rng.uniform(0.3, 2.5, size=K).astype(np.float32)
    wht_ref_f32 = wht64_forward(x_wht * signs_eff[None, :]).astype(np.float32)
    wht_ref_f16 = wht_ref_f32.astype(np.float16).astype(np.float32)

    np.save(work / "p50_wht_x.npy", x_wht.reshape(-1))
    np.save(work / "p50_wht_s.npy", signs_eff.reshape(-1))

    # Shared activations for GEMV (T=1) and WMMA16 (T=16)
    x16 = rng.normal(0.0, 0.35, size=(T_w, K)).astype(np.float16)
    x16_f32 = x16.astype(np.float32)
    x1 = x16[:1].copy()
    x1_f32 = x1.astype(np.float32)
    np.save(work / "p50_x1.npy", x1.reshape(-1))
    np.save(work / "p50_x16.npy", x16.reshape(-1))

    W = rng.normal(0.0, 0.4, size=(M, K)).astype(np.float32)

    # Pack every format and compute exact reference matmuls
    formats: list[dict] = []
    def add_fmt(tag: str, tpl: str, codes: np.ndarray, scales: np.ndarray, w_rec: np.ndarray, sc_ty: str) -> None:
        c_path = work / f"p50_{tag}_c.npy"
        s_path = work / f"p50_{tag}_s.npy"
        np.save(c_path, codes.astype(np.int32).reshape(-1))
        if sc_ty == "i8":
            np.save(s_path, scales.view(np.int8).reshape(-1))
        else:
            np.save(s_path, scales.astype(np.float16).reshape(-1))
        formats.append({
            "tag": tag,
            "tpl": tpl,
            "c_path": c_path,
            "c_size": int(codes.size),
            "s_path": s_path,
            "s_size": int(scales.size),
            "sc_ty": sc_ty,
            "ref_g": (x1_f32 @ w_rec.T).astype(np.float32),
            "ref_w": (x16_f32 @ w_rec.T).astype(np.float32),
        })

    for tag, mode, tpl in [
        ("dp4", "dualperm_4b", "selfsynth_dualperm_4b"),
        ("dp3", "dualperm_3b", "selfsynth_dualperm_3b"),
        ("dp2", "dualperm_2b", "selfsynth_dualperm_2b"),
        ("sw15", "swar_1p5b", "selfsynth_swar_1p5b"),
        ("v4_125", "swar_v4_1p25b", "selfsynth_v4_1p25b"),
        ("v4_150", "swar_v4_1p5b", "selfsynth_v4_1p5b"),
    ]:
        c, s = pack_selfsynth(W, mode)
        add_fmt(tag, tpl, c, s, dequantize_selfsynth(c, s, mode), "i8")

    c_nf4, s_nf4 = pack_permnf4(W)
    add_fmt("nf4", "permnf4", c_nf4, s_nf4, dequantize_permnf4(c_nf4, s_nf4), "f16")
    c_bf4, s_bf4 = pack_bitforge_fp4(W)
    add_fmt("bf4", "bitforge_fp4", c_bf4, s_bf4, dequantize_bitforge_fp4(c_bf4, s_bf4), "f16")
    c_sym, s_sym = pack_symperm4d(W)
    add_fmt("sym4d", "symperm4d", c_sym, s_sym, dequantize_symperm4d(c_sym, s_sym), "i8")
    c_sw2, s_sw2 = pack_sp_bitforge_swar_2b(W)
    add_fmt("sw2", "sp_bitforge_swar_2b", c_sw2, s_sw2, dequantize_sp_bitforge_swar_2b(c_sw2, s_sw2), "i8")

    # Indexed MoE GEMV test for SelfSynth-V4 1.31b
    W_moe = rng.normal(0.0, 0.4, size=(E_m, M, K)).astype(np.float32)
    c_moe, s_moe = pack_selfsynth_moe(W_moe, "swar_v4_1p25b")
    x_moe = rng.normal(0.0, 0.35, size=(T_m, K)).astype(np.float16)
    eids = np.array([2, 0, 1], dtype=np.int32)
    moe_ref = np.empty((T_m, M), dtype=np.float32)
    for t in range(T_m):
        w_e = dequantize_selfsynth(c_moe[eids[t]], s_moe[eids[t]], "swar_v4_1p25b")
        moe_ref[t] = x_moe[t].astype(np.float32) @ w_e.T
    np.save(work / "p50_moe_x.npy", x_moe.reshape(-1))
    np.save(work / "p50_moe_eids.npy", eids)
    np.save(work / "p50_moe_c.npy", c_moe.astype(np.int32).reshape(-1))
    np.save(work / "p50_moe_s.npy", s_moe.view(np.int8).reshape(-1))

    decls = [
        "template.decl @transform.wht64_sign(%K: index, %T: index, %x: buffer, %signs: buffer, %out: buffer)",
        "template.decl @transform.wht64_sign_f16(%K: index, %T: index, %x: buffer, %signs: buffer, %out: buffer)",
        "template.decl @linear.selfsynth_v4_1p25b_moe_gemv(%E: index, %M: index, %K: index, %T: index, %round_bf16: i1, %expert_ids: buffer, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)",
    ]
    kdefs = [
        f"""kernel.def target(@test_p50_w32) @test_wht64_f32() {{
  %gx = index.constant {K // 64} : index
  %gy = index.constant 4 : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %s: buffer, %out: buffer) {{
  %K = index.constant {K} : index
  %T = index.constant 4 : index
  template.apply<@transform.wht64_sign>(%K, %T, %x, %s, %out) : (index, index, buffer, buffer, buffer)
  kernel.return
}}""",
        f"""kernel.def target(@test_p50_w32) @test_wht64_f16() {{
  %gx = index.constant {K // 64} : index
  %gy = index.constant 4 : index
  %c1 = index.constant 1 : index
  %th = index.constant 64 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %s: buffer, %out: buffer) {{
  %K = index.constant {K} : index
  %T = index.constant 4 : index
  template.apply<@transform.wht64_sign_f16>(%K, %T, %x, %s, %out) : (index, index, buffer, buffer, buffer)
  kernel.return
}}""",
        f"""kernel.def target(@test_p50_w32) @test_moe_v4_125() {{
  %gx = index.constant {gx} : index
  %gy = index.constant {T_m} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%eids: buffer, %x: buffer, %c: buffer, %s: buffer, %out: buffer) {{
  %E = index.constant {E_m} : index
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T_m} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.selfsynth_v4_1p25b_moe_gemv>(%E, %M, %K, %T, %rb, %eids, %x, %c, %s, %out) : (index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}""",
    ]
    cases_ir = [
        f"""check.case public @test_wht64_parity {{
  %x = check.file.read.npy path("{work / 'p50_wht_x.npy'}") : tensor<{4 * K}xf32>
  %s = check.file.read.npy path("{work / 'p50_wht_s.npy'}") : tensor<{K}xf32>
  %o32 = check.generate.fill value(0.0) : tensor<{4 * K}xf32>
  %o16 = check.generate.fill value(0.0) : tensor<{4 * K}xf16>
  kernel.launch @test_wht64_f32(%x, %s, %o32) : (tensor<{4 * K}xf32>, tensor<{K}xf32>, tensor<{4 * K}xf32>)
  kernel.launch @test_wht64_f16(%x, %s, %o16) : (tensor<{4 * K}xf32>, tensor<{K}xf32>, tensor<{4 * K}xf16>)
  check.file.write.npy value(%o32) path("p50_wht32_out.npy") mode(always) : tensor<{4 * K}xf32>
  check.file.write.npy value(%o16) path("p50_wht16_out.npy") mode(always) : tensor<{4 * K}xf16>
  check.return
}}""",
        f"""check.case public @test_moe_v4_parity {{
  %eids = check.file.read.npy path("{work / 'p50_moe_eids.npy'}") : tensor<{T_m}xi32>
  %x = check.file.read.npy path("{work / 'p50_moe_x.npy'}") : tensor<{T_m * K}xf16>
  %c = check.file.read.npy path("{work / 'p50_moe_c.npy'}") : tensor<{c_moe.size}xi32>
  %s = check.file.read.npy path("{work / 'p50_moe_s.npy'}") : tensor<{s_moe.size}xi8>
  %o = check.generate.fill value(0.0) : tensor<{T_m * M}xf32>
  kernel.launch @test_moe_v4_125(%eids, %x, %c, %s, %o) : (tensor<{T_m}xi32>, tensor<{T_m * K}xf16>, tensor<{c_moe.size}xi32>, tensor<{s_moe.size}xi8>, tensor<{T_m * M}xf32>)
  check.file.write.npy value(%o) path("p50_moe_out.npy") mode(always) : tensor<{T_m * M}xf32>
  check.return
}}""",
    ]
    test_names = ["@test_wht64_parity", "@test_moe_v4_parity"]

    for fm in formats:
        tag, tpl, sc_ty = fm["tag"], fm["tpl"], fm["sc_ty"]
        decls.append(f"template.decl @linear.{tpl}_gemv(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)")
        decls.append(f"template.decl @linear.{tpl}_wmma16(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)")
        kdefs.append(f"""kernel.def target(@test_p50_w32) @test_{tag}_gemv() {{
  %gx = index.constant {gx} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %c: buffer, %s: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.{tpl}_gemv>(%M, %K, %T, %rb, %x, %c, %s, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}""")
        kdefs.append(f"""kernel.def target(@test_p50_w32) @test_{tag}_wmma() {{
  %gx = index.constant {gx} : index
  %gy = index.constant {T_w // 16} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %c: buffer, %s: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T_w} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.{tpl}_wmma16>(%M, %K, %T, %rb, %x, %c, %s, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}""")
        cases_ir.append(f"""check.case public @test_{tag}_parity {{
  %x1 = check.file.read.npy path("{work / 'p50_x1.npy'}") : tensor<{K}xf16>
  %x16 = check.file.read.npy path("{work / 'p50_x16.npy'}") : tensor<{T_w * K}xf16>
  %c = check.file.read.npy path("{fm['c_path']}") : tensor<{fm['c_size']}xi32>
  %s = check.file.read.npy path("{fm['s_path']}") : tensor<{fm['s_size']}x{sc_ty}>
  %og = check.generate.fill value(0.0) : tensor<{M}xf32>
  %ow = check.generate.fill value(0.0) : tensor<{T_w * M}xf32>
  kernel.launch @test_{tag}_gemv(%x1, %c, %s, %og) : (tensor<{K}xf16>, tensor<{fm['c_size']}xi32>, tensor<{fm['s_size']}x{sc_ty}>, tensor<{M}xf32>)
  kernel.launch @test_{tag}_wmma(%x16, %c, %s, %ow) : (tensor<{T_w * K}xf16>, tensor<{fm['c_size']}xi32>, tensor<{fm['s_size']}x{sc_ty}>, tensor<{T_w * M}xf32>)
  check.file.write.npy value(%og) path("p50_{tag}_g.npy") mode(always) : tensor<{M}xf32>
  check.file.write.npy value(%ow) path("p50_{tag}_w.npy") mode(always) : tensor<{T_w * M}xf32>
  check.return
}}""")
        test_names.append(f"@test_{tag}_parity")

    loom = (
        "amdgpu.target<gfx11-generic> @test_p50_w32 {subgroup_size = 32}\n\n"
        + "\n".join(decls)
        + "\n\n"
        + "\n\n".join(kdefs)
        + "\n\n"
        + "\n\n".join(cases_ir)
        + "\n"
    )
    p = work / "test_pr50_quant.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        e_w32 = float(np.max(np.abs(np.load(work / "p50_wht32_out.npy").reshape(4, K) - wht_ref_f32)))
        e_w16 = float(np.max(np.abs(np.load(work / "p50_wht16_out.npy").reshape(4, K).astype(np.float32) - wht_ref_f16)))
        e_moe = float(np.max(np.abs(np.load(work / "p50_moe_out.npy").reshape(T_m, M) - moe_ref)))
        assert e_w32 < 1e-5 and e_w16 < 2e-3 and e_moe < 2e-2, f"wht/moe err: w32={e_w32}, w16={e_w16}, moe={e_moe}"
        errs = [f"wht32={e_w32:.1e}", f"wht16={e_w16:.1e}", f"moe={e_moe:.1e}"]
        for fm in formats:
            tag = fm["tag"]
            eg = float(np.max(np.abs(np.load(work / f"p50_{tag}_g.npy").reshape(1, M) - fm["ref_g"])))
            ew = float(np.max(np.abs(np.load(work / f"p50_{tag}_w.npy").reshape(T_w, M) - fm["ref_w"])))
            assert eg < 3e-2 and ew < 1e-2, f"{tag} mismatch: gemv={eg}, wmma={ew}"
            errs.append(f"{tag}=({eg:.1e}/{ew:.1e})")
        return ", ".join(errs)

    return {
        "name": "pr50 quant (wht64 + selfsynth 4b/3b/2b/1.5b/1.31b/moe + permnf4/bitforge + symperm4d/swar2b)",
        "file": p,
        "libraries": [
            REPO_ROOT / "kernels/norm_rope/wht64.loom",
            REPO_ROOT / "kernels/linear/selfsynth_dualperm.loom",
            REPO_ROOT / "kernels/linear/selfsynth_v2.loom",
            REPO_ROOT / "kernels/linear/selfsynth_v4.loom",
            REPO_ROOT / "kernels/linear/fp4_direct.loom",
            REPO_ROOT / "kernels/linear/zero_lds_2b.loom",
        ],
        "test_cases": test_names,
        "verify": verify,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loom-bin", default="/arboretum/zaya-loom.*", help="Path or glob to Loom bin dir")
    ap.add_argument("--mode", choices=["opt", "test", "bench", "all"], default="all")
    ap.add_argument("--target", default="amdgpu:gfx1151")
    ap.add_argument("--filter", default="", help="Only run cases whose name contains this substring")
    args = ap.parse_args()

    loom_bin = resolve_loom_bin(args.loom_bin)
    loom_opt = str(loom_bin / "loom-opt")
    loom_test = str(loom_bin / "loom-test")
    loom_bench = str(loom_bin / "loom-benchmark")

    # Always verify each canonical kernel file parses & optimizes cleanly on its own.
    if args.mode in ("opt", "all"):
        for rel in sorted((REPO_ROOT / "kernels").rglob("*.loom")):
            subprocess.run([loom_opt, str(rel), "--output=/dev/null"], check=True)
        print("All canonical kernels/**/*.loom passed standalone loom-opt.")

    with tempfile.TemporaryDirectory(prefix="kernel_kit_suite_") as td:
        work = Path(td)
        cases = [
            gen_bf16_wmma_case(work),
            gen_q4_0_case(work),
            gen_q4_k_case(work),
            gen_lds12_ht5_wht_case(work),
            gen_mhc4_and_fork_case(work),
            gen_moe_route_sort_case(work),
            gen_wave2_batch_and_fp8_case(work),
            gen_wave2_systems_case(work),
            gen_wave3_case(work),
            gen_wave4_case(work),
            gen_wave5_case(work),
            gen_wave6_case(work),
            gen_wave7_case(work),
            gen_wave8_case(work),
            gen_pr50_quant_case(work),
        ]

        for meta in cases:
            if args.filter and args.filter not in meta["name"]:
                continue
            print(f"\n=== {meta['name']} ===")
            lib_flags = [f"--library={p}" for p in meta["libraries"]]
            if args.mode in ("opt", "all"):
                subprocess.run([loom_opt, str(meta["file"]), "--output=/dev/null"], check=True)
                print("  loom-opt (harness): PASS")
            if args.mode in ("test", "all"):
                for tc in meta["test_cases"]:
                    subprocess.run(
                        [
                            loom_test,
                            str(meta["file"]),
                            *lib_flags,
                            f"--case={tc}",
                            "--device=amdgpu",
                            f"--target={args.target}",
                            f"--file-output-root={work}",
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                summary = meta["verify"]()
                print(f"  loom-test (--device=amdgpu): PASS ({summary})")
            if args.mode in ("bench", "all") and "bytes" in meta:
                out_json = work / f"{meta['file'].stem}.bench.json"
                bench_loom = merge_for_benchmark(
                    meta["file"], meta["libraries"], work / f"{meta['file'].stem}.merged.loom"
                )
                subprocess.run(
                    [
                        loom_bench,
                        str(bench_loom),
                        "--device=amdgpu",
                        f"--target={args.target}",
                        "--measure=dispatch_complete",
                        "--batch-size=16",
                        "--input-ring-count=3",
                        f"--output={out_json}",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                data = json.loads(out_json.read_text(encoding="utf-8"))
                for item in data.get("work_items", []):
                    name = item.get("name", "?")
                    p50_us = item["measurement"]["batch_timing_ns"]["p50"] / 1000.0 / 16.0
                    bw_gbs = (meta["bytes"] / 1e9) / (p50_us / 1e6)
                    extra = ""
                    if "flops" in meta:
                        tflops = (meta["flops"] / 1e12) / (p50_us / 1e6)
                        extra = f", {tflops:.2f} TF/s"
                    print(f"  bench {name}: p50={p50_us:.2f} us ({bw_gbs:.1f} GB/s{extra})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
