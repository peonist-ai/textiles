# `wenis/pixal3d` — TencentARC Pixal3D Native Loom Image-to-3D

Native AMD Loom (`kind: "mesh"` ABI v1) implementation of [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) (`master` branch, TRELLIS.2 backbone) for **AMD Strix Halo (`gfx1151`, 124 GiB unified memory)** with zero-copy safetensors loading, MIT **BiRefNet** foreground matting, MIT **MoGe v1** monocular camera FOV estimation (replacing non-commercial `Ruicheng/moge-2-vitl`), Apache-2.0 **NAF** guided feature upsampling, deterministic Philox4x32-10 RNG, and native C++ watertight PBR `.glb` post-processing (zero Python at runtime).

Review the [Meta DINOv3 License](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) before downloading the DINOv3 weights. All other model weights (`Comfy-Org/Pixal3D`, `microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large`, `Ruicheng/moge-vitl`, `valeoai/NAF`, `ZhengPeng7/BiRefNet`) are MIT or Apache-2.0 licensed.

## Architecture & Pipeline
1. **Stage 0A — BiRefNet (MIT):** Dual-scale Swin-L foreground matting (`2.92 s` on `gfx1151`, `cos=1.000000`, `fg_iou=1.000000` vs PyTorch). Bypassed automatically if input PNG provides alpha (`skip_birefnet=true`).
2. **Stage 0B — DINOv3-ViT-L/16:** Shared zero-copy F32 image encoder (`1029` tokens @ 512, `4101` tokens @ 1024, `cos >= 0.9996` vs PyTorch).
3. **Stage 0C — MoGe v1 (MIT) + NAF (Apache-2.0) + 2D→3D ProjGrid:** Monocular camera FOV solver (`39.05°` vs ref `38.03°`, auto-estimated FOV clamped to `[25°, 65°]` to prevent wide-angle depth flattening on studio props; explicit `fov_deg` override unconstrained), NAF guided 9×9 neighborhood cross-attention feature upsampler (`1.26 s` @ 512, `cos=0.99983` vs PyTorch), and pixel-aligned 2D→3D back-projection onto sparse 3D voxel grids (`16^3`, `32^3`, `64^3`).
4. **Stage 1–4 — Pixal3D Flow DiTs + Shared SC-VAE Decoders:** 30-block BF16 Flow DiTs with 5-token global DINOv3 cross-attention + `proj_linear` pixel-aligned conditioning (8-wave BF16 WMMA GEMM + FlashAttention), feeding the shared F16 WMMA SS Decoder and 4-stage sparse SC-VAE Shape/Texture decoders (`512` and `1024` cascade).
5. **Stage 5 — Native C++ O-Voxel Extraction & PBR Bake:** By default produces a compact, watertight, UV-mapped glTF 2.0 `.glb` (`~8 MiB`, 50,000 faces, 0 open / 0 non-manifold edges, baked `baseColorTexture`, `metallicRoughnessTexture`, and tangent-space `normalTexture` PNGs). Pass `raw=true` (or `target_faces=0`) for the untouched high-poly vertex-colored dual-grid `.glb`.

## Prepare weights

Weights are never committed to this repository. Copy the package folder outside the repo and run `prepare_weights.py` (downloads all pinned upstream MIT/Apache-2.0/DINOv3 files, verifies SHA-256 on `naf_release.pth`, and builds the small channels-last `parameter/*.safetensors` helper files; the ~14 GB of Pixal3D BF16 DiTs, DINOv3, and F16 SC-VAE decoders load **zero-copy** untouched):

```bash
cp -r programs/wenis/pixal3d "$HOME/models/pixal3d-pkg"
HF_TOKEN=<your_hf_token> python3 "$HOME/models/pixal3d-pkg/prepare_weights.py" \
  --pkg-dir "$HOME/models/pixal3d-pkg"
```

*(Accept the gated Meta DINOv3 license on Hugging Face for `facebook/dinov3-vitl16-pretrain-lvd1689m`, or pass `--dinov3-repo <mirror>`.)*

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (pass `--ipc=host` or set `HALOGEN_MESH_TMP_DIR` if you plan to request large 1024 `raw=true` meshes >64 MiB):

```bash
podman run --rm --ipc=host --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/pixal3d-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

Generate a ready-to-use watertight PBR `.glb` (`POST /v1/3d/generations`):

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -F "image=@prop.png" -F "resolution=1024" -F "steps=12" -F "seed=42" \
  -o out.glb
```

## Request parameters (`POST /v1/3d/generations`)

Accepts either `multipart/form-data` (file upload `image`) or `application/json` (base64 `image`):

| Field | Default | Notes |
| :--- | :--- | :--- |
| `image` | *(required)* | Input PNG/JPEG (RGBA alpha skips BiRefNet when `skip_birefnet=true`) |
| `resolution` | `512` | `512` or `1024` (cascade) |
| `steps` | `12` | Flow-matching Euler steps (`1..50`) |
| `seed` | `42` | Deterministic 64-bit Philox4x32-10 RNG seed |
| `fov_deg` | auto (MoGe v1) | Optional manual vertical FOV in degrees `(0, 179)` bypassing auto `[25°, 65°]` clamp |
| `skip_birefnet` | `false` | Skip foreground matting when input already has clean alpha |
| `raw` | `false` | `false` = watertight UV-mapped PBR `.glb`; `true` = untouched high-poly O-Voxel `.glb` |
| `target_faces` | `50000` | QEM decimation target (`1000..500000`, or `0` for raw) |
| `texture_size` | `1024` | Square PBR atlas resolution (`512`, `1024`, `2048`, `4096`) |
| `remesh` | `true` | Narrow-band SDF watertight remesh before decimation |
| `response_format` | `"glb"` | `"glb"` (binary `model/gltf-binary`) or `"b64_json"` |

## Measured performance (AMD Strix Halo, `gfx1151`, ~115–120 W)

Measured on a `512×512` concept-art prop (`steps=12`, `seed=42`, BiRefNet active):

| Resolution | PyTorch ROCm BF16 (raw) | Loom Native (live HTTP, watertight PBR) | Speedup | Peak GPU Mem | Output Mesh (default / raw) | Determinism |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| **512** | 103.65 s | **52.9 s** (`49.8 s` raw) | **~2.0×** | 31.1 GiB | ~8 MiB, 50k F, 0 open (`102 MiB` raw) | **Bit-Identical** |
| **1024** | 766.51 s (12.8 m) | **260.8 s (4.3 m)** (`254.8 s` raw) | **~2.9×** | 31.9 GiB | ~8 MiB, 50k F, 0 open (`422 MiB` raw) | **Bit-Identical** |
