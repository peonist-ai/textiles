# `wenis/pixal3d` — TencentARC Pixal3D Native Loom Image-to-3D

Native AMD Loom (`kind: "mesh"` ABI v1) implementation of **TencentARC Pixal3D** (`master` branch, TRELLIS.2 backbone) for **AMD Strix Halo (`gfx1151`, 124 GiB unified memory)** with zero-copy safetensors loading, MIT **BiRefNet** foreground matting, MIT **MoGe v1** monocular camera FOV estimation (explicitly replacing non-commercial `Ruicheng/moge-2-vitl`), Apache-2.0 **NAF** guided feature upsampling, deterministic Philox4x32-10 RNG, and native C++ O-Voxel dual-grid `.glb` export (zero Python at runtime).

## Architecture & Pipeline
1. **Stage 0A — BiRefNet (MIT):** Dual-scale Swin-L foreground matting (`2.92 s` on `gfx1151`, `cos=1.000000`, `fg_iou=1.000000` vs PyTorch). Bypassed automatically if input PNG provides alpha.
2. **Stage 0B — DINOv3-ViT-L/16:** Shared zero-copy F32 image encoder (`1029` tokens @ 512, `4101` tokens @ 1024, `cos >= 0.9996` vs PyTorch).
3. **Stage 0C — MoGe v1 (MIT) + NAF (Apache-2.0) + 2D→3D ProjGrid:** Monocular camera FOV solver (`39.05°` vs ref `38.03°`, optional `fov_deg` override), NAF guided 9×9 neighborhood cross-attention feature upsampler (`1.26 s` @ 512, `cos=0.99983` vs PyTorch), and pixel-aligned 2D→3D back-projection onto sparse 3D voxel grids (`16^3`, `32^3`, `64^3`).
4. **Stage 1–4 — Pixal3D Flow DiTs + Shared SC-VAE Decoders:** 30-block BF16 Flow DiTs with 5-token global DINOv3 cross-attention + `proj_linear` pixel-aligned conditioning (8-wave BF16 WMMA GEMM + FlashAttention), feeding the shared F16 WMMA SS Decoder and 4-stage sparse SC-VAE Shape/Texture decoders (`512` and `1024` cascade).
5. **Stage 5 — O-Voxel Dual-Grid `.glb` Export:** Native C++ dual-grid mesh extraction (`0.36 s` @ 512, `1.52 s` @ 1024; zero Python at runtime).

## Benchmarks on AMD Strix Halo (`gfx1151`, `sh2`)

Measured on `prop_helmet.png` (`512×512` FLUX concept art, `steps=12`, `seed=42`, BiRefNet active):

| Resolution | PyTorch ROCm BF16 | Loom Native (3-run warm med) | Speedup | `sclk` / Power / Peak GPU Mem | Output Mesh | Determinism |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| **512** | 103.65 s | **49.84 s** (`glb_ms=0.36 s`) | **2.08×** | 2788 MHz / 118.4 W / 31.06 GiB | 1.38M V / 3.00M F (`102 MB`) | **3/3 Bit-Identical** |
| **1024** | 766.51 s (12.8 m) | **254.79 s (4.25 m)** (`glb_ms=1.52 s`) | **3.01×** | 2782 MHz / 117.1 W / 31.88 GiB | 5.71M V / 12.31M F (`422 MB`) | **3/3 Bit-Identical** |

Live HTTP serving via `flash_serve-loom` + `tools/serve_api.py` (`POST /v1/3d/generations`): cold ready in **1.5 s**, **50.38 s** multipart `.glb` / **49.98 s** JSON `b64_json` @ 512 with **bit-identical `.glb` SHA-256** (`9adde6f50f1f...`) vs `trellis3d_eval`.

## Prepare weights & run on halogen

Weights are never committed to this repository. Copy the package folder outside the repo and run the bundled one-command `prepare_weights.py` (downloads all pinned upstream MIT/Apache-2.0/DINOv3 files and builds the small channels-last `parameter/*.safetensors` files; the ~14 GB of Pixal3D BF16 DiTs, DINOv3, and F16 SC-VAE decoders load **zero-copy** untouched):

```bash
cp -r programs/wenis/pixal3d "$HOME/models/pixal3d-pkg"
HF_TOKEN=<your_hf_token> python3 "$HOME/models/pixal3d-pkg/prepare_weights.py" \
  --pkg-dir "$HOME/models/pixal3d-pkg"
```

*(Accept the gated Meta DINOv3 license on Hugging Face for `facebook/dinov3-vitl16-pretrain-lvd1689m`, or pass `--dinov3-repo <mirror>`.)*

Serve on halogen (`POST /v1/3d/generations`; auto-estimated MoGe v1 FOV is clamped to `[25°, 65°]` to prevent wide-angle depth flattening on studio props, and explicit `fov_deg` overrides remain unconstrained):

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -F "image=@prop.png" -F "resolution=1024" -F "steps=12" -F "seed=42" \
  -o out.glb
```
