#!/usr/bin/env python3
"""Offline unit tests for coupled format packers in kernels/packers/."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kernels.packers.bf16_n16 import bf16_u16_to_f32, f32_to_bf16_u16, tile_bf16_n16, untile_bf16_n16
from kernels.packers.fp8_blk import dequantize_fp8_e4m3_blk128, quantize_fp8_e4m3_blk128
from kernels.packers.lds12_ht5 import decode_ht12_np, make_ht12_codebook, make_ht12_shared_signs, pack_ht_msb_u32, wht_block_np
from kernels.packers.q4_0 import dequantize_q4_0_aligned, quantize_q4_0_aligned
from kernels.packers.q4_k import q4k_decode_matrix, q4k_encode_matrix
from kernels.packers.vq12 import dequantize_vq12_expert, pack_vq12_idx8, unpack_vq12_idx8
from kernels.packers.vq13 import dequantize_vq13, pack_vq13_indices, unpack_vq13_indices
from kernels.packers.wht import (
    block_gptq_quantize,
    e4m3fn_decode_pos,
    e4m3fn_encode_pos,
    make_wht64_signs,
    pack_symbols_lsb_u32,
    smooth_wht64_transform,
    unpack_symbols_lsb_u32,
    wht64_forward,
)
from kernels.packers.selfsynth import (
    SELFSYNTH_SPECS,
    dequantize_selfsynth,
    pack_selfsynth,
    pack_selfsynth_moe,
)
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


class TestPackers(unittest.TestCase):
    def test_bf16_n16_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.standard_normal((64, 128), dtype=np.float32)
        tiled = tile_bf16_n16(w)
        self.assertEqual(tiled.shape, (4, 8, 16, 16))
        self.assertEqual(tiled.dtype, np.uint16)
        back = untile_bf16_n16(tiled)
        expected = bf16_u16_to_f32(f32_to_bf16_u16(w))
        np.testing.assert_array_equal(back, expected)

    def test_q4_0_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(2)
        w = rng.standard_normal((32, 1024), dtype=np.float32)
        codes, scales = quantize_q4_0_aligned(w)
        self.assertEqual(codes.shape, (32, 2, 32, 8))
        self.assertEqual(scales.shape, (32, 2, 8, 2))
        rec = dequantize_q4_0_aligned(codes, scales)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 17.0)

    def test_q4_k_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(3)
        w = rng.standard_normal((32, 1024), dtype=np.float32)
        raw = q4k_encode_matrix(w)
        self.assertEqual(raw.shape, (32, 4 * 144))
        rec = q4k_decode_matrix(raw, 32, 1024)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 20.0)

    def test_q4_k_constant_groups(self) -> None:
        ones = np.ones((2, 256), dtype=np.float32)
        rec_ones = q4k_decode_matrix(q4k_encode_matrix(ones), 2, 256)
        np.testing.assert_allclose(rec_ones, 1.0, atol=1e-2)

        negs = np.full((2, 256), -2.5, dtype=np.float32)
        rec_negs = q4k_decode_matrix(q4k_encode_matrix(negs), 2, 256)
        np.testing.assert_allclose(rec_negs, -2.5, atol=2e-2)

        zeros = np.zeros((2, 256), dtype=np.float32)
        rec_zeros = q4k_decode_matrix(q4k_encode_matrix(zeros), 2, 256)
        np.testing.assert_array_equal(rec_zeros, 0.0)

    def test_lds12_ht5_wht_orthogonality_and_packing(self) -> None:
        cb_f32, cb_f16 = make_ht12_codebook()
        self.assertEqual(cb_f32.shape, (4096,))
        self.assertEqual(cb_f16.shape, (4096,))
        su128, su64 = make_ht12_shared_signs()
        self.assertTrue(np.all(np.isin(su128, [-1.0, 1.0])))
        self.assertTrue(np.all(np.isin(su64, [-1.0, 1.0])))

        # WHT is its own inverse (orthonormal)
        rng = np.random.default_rng(4)
        x = rng.standard_normal((4, 256), dtype=np.float32)
        y = wht_block_np(wht_block_np(x, 128), 128)
        np.testing.assert_allclose(y, x, atol=1e-5, rtol=1e-5)

        # MSB-first 5-bit packing shape & decoder sanity
        codes_u8 = rng.integers(0, 32, size=(8, 256), dtype=np.uint8)
        packed = pack_ht_msb_u32(codes_u8, bits=5)
        self.assertEqual(packed.shape, (8, 40))
        dec = decode_ht12_np(codes_u8, cb_f32, bits=5)
        self.assertEqual(dec.shape, (8, 256))
        self.assertTrue(np.all(np.isfinite(dec)))

    def test_fp8_blk128_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(5)
        w = rng.standard_normal((256, 256), dtype=np.float32)
        codes, scales = quantize_fp8_e4m3_blk128(w)
        self.assertEqual(codes.shape, (256, 256))
        self.assertEqual(scales.shape, (2, 2))
        rec = dequantize_fp8_e4m3_blk128(codes, scales)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 28.0)

    def test_vq12_pack_unpack_and_decode(self) -> None:
        rng = np.random.default_rng(6)
        idx = rng.integers(0, 4096, size=(16, 4, 8), dtype=np.uint16)
        words = pack_vq12_idx8(idx)
        self.assertEqual(words.shape, (16, 4, 3))
        back = unpack_vq12_idx8(words)
        np.testing.assert_array_equal(back, idx)
        cb = rng.normal(0.0, 0.5, size=(4096, 8)).astype(np.float16)
        gains = rng.uniform(0.1, 1.0, size=(16,)).astype(np.float16)
        dec = dequantize_vq12_expert(words, gains, cb)
        self.assertEqual(dec.shape, (16, 256))
        self.assertTrue(np.all(np.isfinite(dec)))

    def test_vq13_pack_unpack_and_decode(self) -> None:
        rng = np.random.default_rng(7)
        idx = rng.integers(0, 8192, size=(2, 16, 4, 8), dtype=np.int32)
        d_idx = pack_vq13_indices(idx)
        self.assertEqual(d_idx.shape, (2, 16, 1, 13))
        back = unpack_vq13_indices(d_idx)
        np.testing.assert_array_equal(back, idx)
        cb = rng.integers(-127, 128, size=(8192, 8), dtype=np.int8)
        gains = rng.uniform(0.01, 0.2, size=(2, 16)).astype(np.float16)
        dec = dequantize_vq13(d_idx, cb, gains)
        self.assertEqual(dec.shape, (2, 16, 256))
        self.assertTrue(np.all(np.isfinite(dec)))

    def test_wht64_smooth_e4m3_and_lsb_bitpack(self) -> None:
        rng = np.random.default_rng(10)
        W = rng.standard_normal((16, 256), dtype=np.float32)
        x = rng.standard_normal((4, 256), dtype=np.float32)
        act_rms = np.exp(rng.uniform(-1.5, 1.5, size=256)).astype(np.float32)
        signs = make_wht64_signs(256, seed=7)
        # Orthonormal involution
        np.testing.assert_allclose(wht64_forward(wht64_forward(x)), x, atol=1e-5, rtol=1e-5)
        # Smooth + WHT64 linear identity: W_rot @ WHT64(x * signs_eff) == W @ x
        W_rot, signs_eff = smooth_wht64_transform(W, signs, act_rms=act_rms, gamma=0.5)
        x_rot = wht64_forward(x * signs_eff[None, :])
        np.testing.assert_allclose(x_rot @ W_rot.T, x @ W.T, atol=1e-3, rtol=1e-4)

        # Positive E4M3FN codec exact subnormals + normals matching Loom bit formula
        all_b = np.arange(127, dtype=np.uint8)
        dec = e4m3fn_decode_pos(all_b)
        self.assertEqual(float(dec[0]), 0.0)
        self.assertEqual(float(dec[1]), 2.0 ** -9)
        self.assertEqual(float(dec[8]), 2.0 ** -6)
        self.assertEqual(float(dec[126]), 448.0)
        np.testing.assert_array_equal(e4m3fn_encode_pos(dec), all_b)

        # LSB bitpack exact roundtrip across R in {3, 4, 5, 6}
        for R, steps in [(3, 32), (4, 8), (5, 32), (6, 16)]:
            syms = rng.integers(0, 1 << R, size=(5, steps), dtype=np.uint32)
            packed = pack_symbols_lsb_u32(syms, R)
            back = unpack_symbols_lsb_u32(packed, R, steps)
            np.testing.assert_array_equal(back, syms)

    def test_selfsynth_all_modes_moe_and_hv_viterbi(self) -> None:
        rng = np.random.default_rng(11)
        W = rng.standard_normal((16, 128), dtype=np.float32)
        min_snr = {
            "dualperm_4b": 20.0,
            "dualperm_3b": 15.0,
            "dualperm_2b": 10.0,
            "swar_1p5b": 7.5,
            "swar_v4_1p25b": 5.8,
            "swar_v4_1p5b": 7.2,
        }
        for mode, thresh in min_snr.items():
            spec = SELFSYNTH_SPECS[mode]
            codes, scales = pack_selfsynth(W, mode)
            self.assertEqual(codes.shape, (1, 1, spec.nw, 16))
            self.assertEqual(scales.shape, (1, 1, 16))
            rec = dequantize_selfsynth(codes, scales, mode)
            snr = 10.0 * np.log10(np.mean(W ** 2) / np.mean((W - rec) ** 2))
            self.assertGreater(snr, thresh, f"{mode} SNR {snr:.2f} dB <= {thresh}")

        # HV-Viterbi must strictly improve Hessian-weighted output SNR under skewed channels
        h_diag = np.ones(128, dtype=np.float32)
        h_diag[:16] = 50.0
        c_u, s_u = pack_selfsynth(W, "swar_v4_1p25b")
        c_h, s_h = pack_selfsynth(W, "swar_v4_1p25b", h_diag=h_diag)
        rec_u = dequantize_selfsynth(c_u, s_u, "swar_v4_1p25b")
        rec_h = dequantize_selfsynth(c_h, s_h, "swar_v4_1p25b")
        err_u = float(np.mean(((W - rec_u) ** 2) * h_diag[None, :]))
        err_h = float(np.mean(((W - rec_h) ** 2) * h_diag[None, :]))
        self.assertLess(err_h, err_u)

        # MoE packing shape check
        W_moe = rng.standard_normal((3, 16, 128), dtype=np.float32)
        c_m, s_m = pack_selfsynth_moe(W_moe, "swar_v4_1p25b")
        self.assertEqual(c_m.shape, (3, 1, 1, 5, 16))
        self.assertEqual(s_m.shape, (3, 1, 1, 16))

        # Block-GPTQ wrapper check
        W2 = rng.standard_normal((16, 256), dtype=np.float32)
        X_cal = rng.standard_normal((512, 256), dtype=np.float32)
        H = (X_cal.T @ X_cal) / 512.0
        def _q_blk(wb: np.ndarray, hd: np.ndarray) -> np.ndarray:
            c, s = pack_permnf4(wb)
            return dequantize_permnf4(c, s)
        W_gptq = block_gptq_quantize(W2, H, _q_blk, block_size=128)
        self.assertEqual(W_gptq.shape, (16, 256))
        self.assertTrue(np.all(np.isfinite(W_gptq)))

    def test_fp4_direct_and_zero_lds_2b_roundtrip(self) -> None:
        rng = np.random.default_rng(12)
        W = rng.standard_normal((32, 256), dtype=np.float32)

        c_nf4, s_nf4 = pack_permnf4(W)
        self.assertEqual(c_nf4.shape, (2, 2, 16, 16))
        self.assertEqual(s_nf4.shape, (2, 2, 16))
        rec_nf4 = dequantize_permnf4(c_nf4, s_nf4)
        snr_nf4 = 10.0 * np.log10(np.mean(W ** 2) / np.mean((W - rec_nf4) ** 2))
        self.assertGreater(snr_nf4, 19.3)

        c_bf4, s_bf4 = pack_bitforge_fp4(W)
        self.assertEqual(c_bf4.shape, (2, 2, 16, 16))
        self.assertEqual(s_bf4.shape, (2, 2, 16))
        rec_bf4 = dequantize_bitforge_fp4(c_bf4, s_bf4)
        snr_bf4 = 10.0 * np.log10(np.mean(W ** 2) / np.mean((W - rec_bf4) ** 2))
        self.assertGreater(snr_bf4, 19.3)

        c_sym, s_sym = pack_symperm4d(W)
        self.assertEqual(c_sym.shape, (2, 2, 8, 16))
        self.assertEqual(s_sym.shape, (2, 2, 16))
        rec_sym = dequantize_symperm4d(c_sym, s_sym)
        snr_sym = 10.0 * np.log10(np.mean(W ** 2) / np.mean((W - rec_sym) ** 2))
        self.assertGreater(snr_sym, 9.4)

        W_small = W[:16, :128]
        c_swar, s_swar = pack_sp_bitforge_swar_2b(W_small)
        self.assertEqual(c_swar.shape, (1, 1, 8, 16))
        self.assertEqual(s_swar.shape, (1, 1, 16))
        rec_swar = dequantize_sp_bitforge_swar_2b(c_swar, s_swar)
        snr_swar = 10.0 * np.log10(np.mean(W_small ** 2) / np.mean((W_small - rec_swar) ** 2))
        self.assertGreater(snr_swar, 10.0)


if __name__ == "__main__":
    unittest.main()
