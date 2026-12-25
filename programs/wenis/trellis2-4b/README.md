# `wenis/trellis2-4b` — Microsoft TRELLIS.2-4B Native Loom Image-to-3D

Native AMD Loom (`kind: "mesh"` ABI v1) implementation of **Microsoft TRELLIS.2-4B** for **AMD Strix Halo (`gfx1151`, 124 GiB unified memory)** with zero-copy safetensors loading, MIT **BiRefNet** foreground matting (explicitly replacing non-commercial `briaai/RMBG-2.0`), deterministic Philox4x32-10 RNG, and native C++ O-Voxel dual-grid `.glb` export (zero Python at runtime).

## Architecture & Pipeline
1. **Stage 0A — BiRefNet (MIT):** Dual-scale Swin-L foreground matting (`1024×1024` + `512×512`) with 1-pass register FlashAttention (`@biref_swin_attn`) and 4-wave vectorized convolutions (`2.92 s` on `gfx1151`, `cos=1.000000`, `fg_iou=1.000000` vs PyTorch). Bypassed automatically if the input PNG already provides an alpha mask (`skip_birefnet`).
2. **Stage 0B — DINOv3-ViT-L/16:** Zero-copy F32 image encoder (`1029` tokens @ 512, `4101` tokens @ 1024, 2D axial half-split RoPE, `cos >= 0.9996` vs PyTorch).
3. **Stage 1 — Sparse Structure Flow DiT + 3D Conv Decoder:** 30-block BF16 Flow-Matching DiT (8-wave 128×128 K64 BF16 WMMA GEMM + 8-wave BF16 WMMA FlashAttention + vec8 GELU) + 64×64 4-wave K32 F16 WMMA 3D Conv decoder (`64^3` occupancy grid).
4. **Stage 2/3 — Shape SLAT Flow DiT + 4-Stage Shape SC-VAE Decoder:** Supports both `512` single-pass and `1024` cascade (`512` coarse → `64^3` unique quantization → `1024` refine) with GPU sparse hash-table neighbor gather + implicit GEMM.
5. **Stage 4 — Texture/PBR SLAT Flow DiT + 4-Stage Texture SC-VAE Decoder:** Guided subdivision matching Stage 3 fine voxels 1-for-1, outputting linear PBR `base_color`, `metallic`, `roughness`, and `alpha`.
6. **Stage 5 — O-Voxel Dual-Grid `.glb` Export:** Native C++ dual-grid mesh extraction inside `loom-serve` / `flash_serve-loom` (`0.75 s` @ 512, `2.86 s` @ 1024; zero Python at runtime).

## Benchmarks on AMD Strix Halo (`gfx1151`, `sh2`)

Measured on `prop_helmet.png` (`512×512` FLUX concept art, `steps=12`, `seed=42`, BiRefNet active):

| Resolution | PyTorch ROCm BF16 | Loom Native (3-run warm med) | Speedup | `sclk` / Power / Peak GPU Mem | Output Mesh | Determinism |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| **512** | 199.44 s | **78.94 s** (`glb_ms=0.75 s`) | **2.53×** | 2837 MHz / 118.9 W / 31.36 GiB | 2.77M V / 5.61M F (`200 MB`) | **3/3 Bit-Identical** |
| **1024** | 2737.84 s (45.6 m) | **613.90 s (10.2 m)** (`glb_ms=2.86 s`) | **4.46×** | 2684 MHz / 119.8 W / 32.12 GiB | 11.17M V / 22.37M F (`805 MB`) | **3/3 Bit-Identical** |

Live HTTP serving via `flash_serve-loom` + `tools/serve_api.py` (`POST /v1/3d/generations`): cold ready in **1.4 s**, **79.34 s** @ 512 with **bit-identical `.glb` SHA-256** (`15688e545d18...`) vs `trellis3d_eval`.

## Prepare weights & run on halogen

Weights are never committed to this repository. Copy the package folder outside the repo and run the bundled one-command `prepare_weights.py` (downloads all pinned upstream files and builds the small channels-last `parameter/*.safetensors` files; the ~15 GB of BF16 DiTs, DINOv3, and F16 SC-VAE decoders load **zero-copy** untouched):

```bash
cp -r programs/wenis/trellis2-4b "$HOME/models/trellis2-4b-pkg"
HF_TOKEN=<your_hf_token> python3 "$HOME/models/trellis2-4b-pkg/prepare_weights.py" \
  --pkg-dir "$HOME/models/trellis2-4b-pkg"
```

*(Accept the gated Meta DINOv3 license on Hugging Face for `facebook/dinov3-vitl16-pretrain-lvd1689m`, or pass `--dinov3-repo <mirror>`.)*

Serve on halogen (`POST /v1/3d/generations`):

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -F "image=@prop.png" -F "resolution=512" -F "steps=12" -F "seed=42" \
  -o out.glb
```
