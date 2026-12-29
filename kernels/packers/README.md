# Coupled Weight-Format Packers (`kernels/packers/`)

Canonical offline weight-layout packers paired 1:1 with quantized and pre-tiled
kernel modules in `kernels/`.

## Format Modules

Each packer module owns a versioned binary tensor layout, a converter + exact
reference dequantizer, and unit tests in `tools/test-packers.py`:

- `bf16_n16` — Pre-tiled `n16` BF16 weights for `64x128` WMMA prefill (`hy41-flash`, `nemochonk`).
- `q4_0` — Block-32 4-bit symmetric/affine packing for `T=1`/`T<=4`/`WMMA16` decode.
- `q4_k` — Superblock-256 K-quant layout (`deepseek-v41-flash`, `apertus-1-5-*`).
- `fp8_blk` — E4M3FN block-128 and 32x32 scale layouts (`hy41-flash`, `deepseek-v41-flash`).
- `lds12_ht5` — 12-bit Viterbi Gaussian codebook + shared `su128`/`su64` WHT signs + L2-optimal F32 row scales.
- `vq12` / `vq13` — Split-13 / 1MAD13 & VQ12 `40x1024 clpr=4` MoE layouts (`deepseek-v41-flash`).
- `wht` — Shared Smooth ($\gamma=0.5$) + WHT-64 transform, bit-exact positive IEEE E4M3FN micro-scale codec, LSB-first bit-packing, L=12 HV-Viterbi encoder, and exact Cholesky Block-GPTQ wrapper (`kernels/norm_rope/wht64.loom`).
- `selfsynth` — Unified 64B-coalesced `[M/16, K/128, NW, 16]` SelfSynth-LDS zero-disk trellis packers (`dualperm_4b`, `dualperm_3b`, `dualperm_2b`, `swar_1p5b`, `swar_v4_1p25b`, `swar_v4_1p5b`, and indexed MoE `pack_selfsynth_moe`) coupled to `kernels/linear/selfsynth_{dualperm,v2,v4}.loom`.
- `fp4_direct` — Unified 64B-coalesced Zero-LDS Zero-Trellis 4.125 bpw `PermNF4` (`v_perm_b32` 1-LUT) and `BitForge-FP4` (0-LUT SWAR) packers coupled to `kernels/linear/fp4_direct.loom`.
- `zero_lds_2b` — Unified 64B-coalesced Zero-LDS 2.0625 bpw `SymPerm4D` (0-trellis 4D register LUT) and `SP-BitForge-SWAR 2.06b` (0-LUT SWAR trellis) packers coupled to `kernels/linear/zero_lds_2b.loom`.

A program that adopts a quantized kernel module imports both the matching
packer from here (during offline weight prep) and the `.loom` template via
`tools/sync-kernels.py`.
