#!/usr/bin/env python3
"""One-command weight downloader and channels-last preparer for wenis/trellis2-4b.

Usage:
    cp -r programs/wenis/trellis2-4b "$HOME/models/trellis2-4b-pkg"
    HF_TOKEN=<your_hf_token> python3 "$HOME/models/trellis2-4b-pkg/prepare_weights.py" \
        --pkg-dir "$HOME/models/trellis2-4b-pkg"

Zero-copy policy:
- All 5 x 1.3B BF16 Flow DiTs, both 948 MB F16 SC-VAE decoders, and DINOv3-ViT-L/16
  (1.21 GB F32) are placed directly in <pkg-dir>/weights/ and loaded zero-copy by Loom.
- Only 3 small helper parameter files are generated in <pkg-dir>/parameter/:
  1. t3d_meta.safetensors (~1 KB): SLAT normalization mean/std from pipeline.json
  2. ss_dec_cl.safetensors (~148 MB): SS 3D Conv decoder transposed to [27, Co, Ci] F16
  3. birefnet_cl.safetensors (~890 MB): MIT BiRefNet BN-folded F32 [K, Co, Ci]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as exc:
    sys.exit(
        f"Missing dependency ({exc}). Install PyTorch (CPU is sufficient) and safetensors:\n"
        "  pip install torch safetensors"
    )

PINNED_FILES = [
    # Microsoft TRELLIS.2-4B (MIT)
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "pipeline.json", "trellis2/pipeline.json"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors", "trellis2/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors", "trellis2/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors", "trellis2/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors", "trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors", "trellis2/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", "trellis2/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", "trellis2/ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"),
    # Microsoft TRELLIS SS Decoder (MIT)
    ("microsoft/TRELLIS-image-large", "25e0d31ffbebe4b5a97464dd851910efc3002d96",
     "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "trellis2/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"),
    # ZhengPeng7 BiRefNet (MIT — replaces non-commercial briaai/RMBG-2.0)
    ("ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06",
     "model.safetensors", "birefnet/model.safetensors"),
]


def download_hf(repo: str, rev: str, remote: str, dst: Path, token: str | None) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{remote}"
    print(f"  [download] {repo}@{rev[:10]}:{remote} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "halogen-loom-prepare/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
        tmp.replace(dst)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise SystemExit(
                f"HTTP {exc.code} downloading {repo} ({remote}).\n"
                f"If this is a gated repository (such as facebook/dinov3-vitl16-pretrain-lvd1689m),\n"
                f"accept its license on https://huggingface.co/{repo} and export HF_TOKEN=<your_token>\n"
                f"(or pass --dinov3-repo <mirror>)."
            ) from None
        raise SystemExit(f"HTTP {exc.code} downloading {url}: {exc.reason}") from None
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def save_file_atomic(tensors: Dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        save_file(tensors, str(tmp))
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_st(path: Path) -> Dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def prepare_meta(wroot: Path, out_dir: Path, force: bool) -> None:
    dst = out_dir / "t3d_meta.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    pjson = json.loads((wroot / "trellis2/pipeline.json").read_text())["args"]
    tensors = {
        "shape_mean": torch.tensor(pjson["shape_slat_normalization"]["mean"], dtype=torch.float32),
        "shape_std": torch.tensor(pjson["shape_slat_normalization"]["std"], dtype=torch.float32),
        "tex_mean": torch.tensor(pjson["tex_slat_normalization"]["mean"], dtype=torch.float32),
        "tex_std": torch.tensor(pjson["tex_slat_normalization"]["std"], dtype=torch.float32),
    }
    save_file_atomic(tensors, dst)
    print(f"  wrote {dst} ({dst.stat().st_size} B)")


def prepare_ss_dec(wroot: Path, out_dir: Path, force: bool) -> None:
    dst = out_dir / "ss_dec_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    sd = load_st(wroot / "trellis2/ckpts/ss_dec_conv3d_16l8_fp16.safetensors")
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if v.ndim == 5:
            co, ci, d, h, w = v.shape
            out[k] = v.permute(2, 3, 4, 0, 1).reshape(d * h * w, co, ci).contiguous()
        else:
            out[k] = v.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def prepare_birefnet(wroot: Path, out_dir: Path, force: bool) -> None:
    dst = out_dir / "birefnet_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    sd = load_st(wroot / "birefnet/model.safetensors")
    out: Dict[str, torch.Tensor] = {}
    bn_prefixes = sorted(set(k.rsplit(".", 1)[0] for k in sd if k.endswith(".running_mean")))
    bn_skip = set()
    for p in bn_prefixes:
        w = sd[f"{p}.weight"].float()
        b = sd[f"{p}.bias"].float()
        rm = sd[f"{p}.running_mean"].float()
        rv = sd[f"{p}.running_var"].float()
        scale = w * torch.rsqrt(rv + 1e-5)
        shift = b - rm * scale
        out[f"{p}.scale"] = scale.contiguous()
        out[f"{p}.shift"] = shift.contiguous()
        for sfx in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            bn_skip.add(f"{p}.{sfx}")
    for k, v in sd.items():
        if k in bn_skip or k.endswith(".num_batches_tracked"):
            continue
        vf = v.float() if v.is_floating_point() else v
        if vf.ndim == 4:
            co, ci, kh, kw = vf.shape
            out[k] = vf.permute(2, 3, 0, 1).reshape(kh * kw, co, ci).contiguous()
        else:
            out[k] = vf.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def verify_package_files(pkg_dir: Path) -> None:
    card_path = pkg_dir / "model.json"
    if not card_path.is_file():
        return
    card = json.loads(card_path.read_text())
    missing = []
    for variant in card.get("variants", {}).values():
        for svc in variant.get("services", {}).values():
            for grp in svc.get("parameters", {}).values():
                for item in grp.get("files", []):
                    p = pkg_dir / item["path"]
                    if not p.is_file() or p.stat().st_size == 0:
                        missing.append(item["path"])
    if missing:
        raise SystemExit(
            "Package is incomplete; missing required weight files:\n  " + "\n  ".join(missing)
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and prepare weights for wenis/trellis2-4b")
    ap.add_argument("--pkg-dir", type=Path, default=Path(__file__).resolve().parent,
                    help="Target package directory containing model.json")
    ap.add_argument("--dinov3-repo", default="facebook/dinov3-vitl16-pretrain-lvd1689m",
                    help="Hugging Face repo for DINOv3-ViT-L/16 (gated; requires HF_TOKEN)")
    ap.add_argument("--dinov3-rev", default="ea8dc2863c51be0a264bab82070e3e8836b02d51")
    ap.add_argument("--offline", action="store_true", help="Skip downloads; convert existing weights/ only")
    ap.add_argument("--force", action="store_true", help="Rebuild derived parameter/*.safetensors even if present")
    args = ap.parse_args()

    wroot = args.pkg_dir / "weights"
    proot = args.pkg_dir / "parameter"
    proot.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not args.offline:
        print(f"Downloading pinned upstream weights into {wroot} ...")
        for repo, rev, remote, rel in PINNED_FILES:
            download_hf(repo, rev, remote, wroot / rel, token)
        download_hf(args.dinov3_repo, args.dinov3_rev, "model.safetensors",
                    wroot / "dinov3/model.safetensors", token)

    print(f"Preparing channels-last helper parameters in {proot} ...")
    prepare_meta(wroot, proot, args.force)
    prepare_ss_dec(wroot, proot, args.force)
    prepare_birefnet(wroot, proot, args.force)
    verify_package_files(args.pkg_dir)
    print(f"Ready: {args.pkg_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
