# Packing Agnes-3.1-Pro for Halogen Loom 0.3.0

This directory contains the IR generator (`gen_llm.py`), modular Loom 0.3.0 kernel sources (`kernels/`), the GPU-accelerated target weight packer (`pack_agnes.py`), the hybrid `W4-N16K16`/`FP8-blk64` DFlash2 drafter packer (`pack_dflash.py`), the dual-source Qwen3.8 vision projector packer (`pack_vision.py`), and the optional ROCm HIP packer kernel (`pack_w4n16_hip.cpp`) for `Quat3rnion/agnes-3-1-pro`.

## Quantization & Deduplication Recipe

Empirically chosen on AMD Strix Halo (`gfx1151`, 128 GB UMA, stock `halogen-flash-server:0.27.1` 110 GB GPU pool) via 56-layer end-to-end ablations. Layers `24..31` are byte-identical copies of layers `20..23` in the upstream checkpoint; `pack_agnes.py` skips `24 <= l <= 31` (`-10.73 GB` on disk and in RAM) and `gen_llm.py` binds layers `24..31` directly to `l20..l23` parameters at runtime. `pack_dflash.py` quantizes the 5-layer DFlash2 drafter from `1,206 MB` BF16 to `536 MB` (`-670 MB` RAM) while preserving warm-prefill parity:

| Parameter Group | Format | Bits/Weight | Resident Size |
|---|---|---:|---:|
| Routed MoE (`48 unique L x 512E`, `gate_up` `G=256`, `down` `G=128`) | NemoChonk `W4-N16K16` (`Sylvester H_128` + 5-pt MSE INT4 `[-7, 7]`, dynamic `dot8i4` decode/verify / `iu4` WMMA prefill) | 4.0625 / 4.125 | 61.66 GB |
| Dense Input Projections (`GDN.qkv/z`, `QSA.q/k/v`, `shared.gate_up`) | NemoChonk `W4-N16K16` (`G=256`, `dot8i4` decode / dynamic zero-LDS `t4_dyn` verify / `iu4` WMMA prefill) | 4.0625 | 1.19 GB |
| Residual Outputs + Mixers + Indexer + LM Head (`GDN.out`, `QSA.o`, `QSA.iqk`, `shared.down`, `mHC4`, `L1 PLE` proj, `lm_head`) | 1D row-wise block-64 `FP8 E4M3FN` (`F16` scales; dynamic exact-FP32 `t4_dyn` & GEMV / FP16 WMMA) | 8.25 | 2.13 GB |
| Embeddings & small sensitive matrices (`embed_tokens`, routers, `in_proj_a/b`, `block_inject`, `sh_gate`, norms, conv1d, `A_log`, `dt_bias`) | Lossless `BF16` / `F32` | 16 / 32 | 1.39 GB |
| DFlash2 Speculative Drafter (`parameter/dflash.safetensors`, remapped taps `[5, 15, 33, 43, 53]`) | Hybrid `W4-N16K16` (`q/o/gate/up/down`, zero-LDS `t8` propose) + `FP8-blk64` (`fc/k/v/conv/hidden_proj`) + `BF16` codebooks/norms | ~7.11 avg | 0.54 GB |
| Qwen3.8 Vision Projector (`parameter/vision.safetensors`, 27 ViT blocks + 2x2 merger) | Lossless `BF16` weights + `F32` patch/pos/norms/biases (`334` tensors) | 16 / 32 | 0.91 GB |
| Layer-1 PLE n-gram table (`320,001,536 x 160`) | Disk-backed `BF16` across 4 shards (`ple_ngram_{0..3}.safetensors`) streamed via 4-way `experimental.hal.file.read_indirect` | 16 (disk) | 0.00 GB (102.40 GB NVMe) |
| **Total Resident in Stock 110 GB GPU Pool** | | | **67.81 GB (63.16 GiB)** |

## Regenerating `program/llm.loom`

```bash
python3 packing/gen_llm.py                    # default: --dflash-format w4 (536 MB hybrid W4/FP8)
# Optional ablation formats:
# python3 packing/gen_llm.py --dflash-format fp8
# python3 packing/gen_llm.py --dflash-format bf16
```

## Optional Dyluhn drafter

Run from this revision of the Agnes package with Python 3.11+, NumPy, PyTorch, safetensors and the `hf` CLI. The script verifies [Dyluhn's pinned BF16 checkpoint](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2/tree/192efa07c2bf435f97929196131a57e446f7c0c6) by SHA-256 and packs it on CPU. For offline use add `--checkpoint /path/to/model.safetensors`.

```bash
python3 packing/prepare_dyluhn.py --parameters /path/to/agnes/parameter --out /path/to/agnes-dyluhn
```

Choose a new directory on the same filesystem as the pinned prepared weights. The two packages share 15 read-only target and vision files via hard links. The new package has its own 536 MB drafter, generated graph and `draft_depth=7`. With an installed package you can omit `--parameters`.

Point Halogen 0.27.1 at the new directory. This example uses four slots and no persistent cache. If you enable disk caching, give each package a separate cache directory.

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v /path/to/agnes-dyluhn:/models/package:ro -e HALOGEN_CHECKPOINT=/models/package \
  -e HALOGEN_LOOM_MODE=native -e HALOGEN_LOOM_PRESET=chat -e HALOGEN_KV_SLOTS=4 \
  -e HALOGEN_API_PORT=8731 ghcr.io/peonist-ai/halogen-flash-server:0.27.1
```

Check `/health` for `loom.draft_depth=7`. Switch back by mounting the original package. Its default graph, three-proposal policy and draft weights stay intact.

## Repacking Weights from Upstream Checkpoints

1. Download `Agnes-AI/Agnes-3.1-Pro` at pinned revision `dee00f89ec797912d6edc350e737b75887aa23d1` and `incoai/Qwen3.8-Flash-Next-DFlash2` at pinned revision `99c1a314258760758f7a3a0a40172da1029d7289`.
2. Optionally compile the fast ROCm HIP packer on `gfx1151` (packs all 48 unique layers in ~1.2 min; `pack_agnes.py` also includes a bit-exact pure-NumPy fallback):

```bash
hipcc -O3 -shared -fPIC --offload-arch=gfx1151 packing/pack_w4n16_hip.cpp -o libw4n16_pack_hip.so
```

3. Run the target packer (zero calibration data required; skips duplicate layers `24..31`; zero-RAM byte streaming for the 102.4 GB PLE tables):

```bash
python3 packing/pack_agnes.py \
  --src /path/to/agnes-3.1-pro-source \
  --out /path/to/agnes-3.1-pro-prepared \
  --hip-lib ./libw4n16_pack_hip.so \
  --resume
```

4. Pack the hybrid `W4-N16K16` + `FP8-blk64` DFlash2 speculative drafter (~17 s on CPU):

```bash
python3 packing/pack_dflash.py \
  --src /path/to/dflash2/model.safetensors \
  --out /path/to/agnes-3.1-pro-prepared/parameter/dflash.safetensors
```

5. Pack the lossless BF16/F32 Qwen3.8 vision projector (`865.51 MiB`, 334 tensors) from `Agnes-AI/Agnes-3.1-Pro` (default) or optionally from `peonist-ai/halogen-qwen3.8-flash-next/qwen38-flash-next-vision.hgn`:

```bash
# Default: from Agnes-AI/Agnes-3.1-Pro safetensors (fine-tuned merger weights)
python3 packing/pack_vision.py \
  --src /path/to/agnes-3.1-pro-source \
  --out /path/to/agnes-3.1-pro-prepared/parameter/vision.safetensors

# Optional: from peonist-ai/halogen-qwen3.8-flash-next HGN package
python3 packing/pack_vision.py \
  --hgn /path/to/qwen38-flash-next-vision.hgn \
  --out /path/to/agnes-3.1-pro-prepared/parameter/vision.safetensors
```
