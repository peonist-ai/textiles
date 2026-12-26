# `wenis/trellis2-4b` — Microsoft TRELLIS.2-4B Native Loom Image-to-3D

Native AMD Loom (`kind: "mesh"` ABI v1) implementation of [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) for **AMD Strix Halo (`gfx1151`, 124 GiB unified memory)** with zero-copy safetensors loading, MIT **BiRefNet** foreground matting (replacing non-commercial `briaai/RMBG-2.0`), deterministic Philox4x32-10 RNG, and native C++ watertight PBR `.glb` post-processing (zero Python at runtime).

Review the [Meta DINOv3 License](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) before downloading the DINOv3 weights. All other model weights (`microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large`, `ZhengPeng7/BiRefNet`) are MIT-licensed.

## Architecture & Pipeline
1. **Stage 0A — BiRefNet (MIT):** Dual-scale Swin-L foreground matting (`1024×1024` + `512×512`) with 1-pass register FlashAttention (`@biref_swin_attn`) and 4-wave vectorized convolutions (`2.92 s` on `gfx1151`, `cos=1.000000`, `fg_iou=1.000000` vs PyTorch). Bypassed automatically if the input PNG already provides an alpha mask (`skip_birefnet=true`).
2. **Stage 0B — DINOv3-ViT-L/16:** Zero-copy F32 image encoder (`1029` tokens @ 512, `4101` tokens @ 1024, 2D axial half-split RoPE, `cos >= 0.9996` vs PyTorch).
3. **Stage 1 — Sparse Structure Flow DiT + 3D Conv Decoder:** 30-block BF16 Flow-Matching DiT (8-wave 128×128 K64 BF16 WMMA GEMM + 8-wave BF16 WMMA FlashAttention + vec8 GELU) + 64×64 4-wave K32 F16 WMMA 3D Conv decoder (`64^3` occupancy grid).
4. **Stage 2/3 — Shape SLAT Flow DiT + 4-Stage Shape SC-VAE Decoder:** Supports both `512` single-pass and `1024` cascade (`512` coarse → `64^3` unique quantization → `1024` refine) with GPU sparse hash-table neighbor gather + implicit GEMM.
5. **Stage 4 — Texture/PBR SLAT Flow DiT + 4-Stage Texture SC-VAE Decoder:** Guided subdivision matching Stage 3 fine voxels 1-for-1, outputting linear PBR `base_color`, `metallic`, `roughness`, and `alpha`.
6. **Stage 5 — Native C++ O-Voxel Extraction & PBR Bake:** By default produces a compact, watertight, UV-mapped glTF 2.0 `.glb` (`~8 MiB`, 50,000 faces, 0 open / 0 non-manifold edges, baked `baseColorTexture`, `metallicRoughnessTexture`, and tangent-space `normalTexture` PNGs). Pass `raw=true` (or `target_faces=0`) for the untouched high-poly vertex-colored dual-grid `.glb`.

## Prepare weights

Weights are never committed to this repository. Copy the package folder outside the repo and run `prepare_weights.py` (downloads all pinned upstream files and builds the small channels-last `parameter/*.safetensors` helper files; the ~15 GB of BF16 DiTs, DINOv3, and F16 SC-VAE decoders load **zero-copy** untouched):

```bash
cp -r programs/wenis/trellis2-4b "$HOME/models/trellis2-4b-pkg"
HF_TOKEN=<your_hf_token> python3 "$HOME/models/trellis2-4b-pkg/prepare_weights.py" \
  --pkg-dir "$HOME/models/trellis2-4b-pkg"
```

*(Accept the gated Meta DINOv3 license on Hugging Face for `facebook/dinov3-vitl16-pretrain-lvd1689m`, or pass `--dinov3-repo <mirror>`.)*

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (pass `--ipc=host` or set `HALOGEN_MESH_TMP_DIR` if you plan to request large 1024 `raw=true` meshes >64 MiB):

```bash
podman run --rm --ipc=host --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/trellis2-4b-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

Generate a ready-to-use watertight PBR `.glb` (`POST /v1/3d/generations`):

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -F "image=@prop.png" -F "resolution=512" -F "steps=12" -F "seed=42" \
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
| **512** | 199.44 s | **82.9 s** (`78.9 s` raw) | **~2.4×** | 31.4 GiB | ~8 MiB, 50k F, 0 open (`200 MiB` raw) | **Bit-Identical** |
| **1024** | 2737.84 s (45.6 m) | **624.4 s (10.4 m)** (`613.9 s` raw) | **~4.4×** | 32.1 GiB | ~8 MiB, 50k F, 0 open (`805 MiB` raw) | **Bit-Identical** |
