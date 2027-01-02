#!/usr/bin/env python3
"""Build a separate Agnes package using Dyluhn's draft head. Keep the base read-only."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from shutil import copy2, copytree

from gen_llm import generate
from pack_dflash import pack

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SHA256 = "498cb60b03ea25aa7a89d9c7dd819e44a13ee4acd661585983fe94995bbae246"


def prepare(dest: Path, parameters: Path, checkpoint: Path | None):
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new package directory outside the source package")
    card = json.loads((ROOT / "model.json").read_text())
    service = card["variants"]["native"]["services"]["chat"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "package"
        (stage / "parameter").mkdir(parents=True)
        # Link only immutable target and vision shards. Never link or overwrite the old head.
        for group in ("model", "vision"):
            for item in service["parameters"][group]["files"]:
                path = Path(item["path"])
                source = parameters / path.name
                if source.is_symlink() or not source.is_file() or not source.stat().st_size:
                    raise ValueError(f"Expected a prepared file at {source}")
                (stage / path).hardlink_to(source)

        if checkpoint is None:
            pin = card["origins"]["dyluhn"]
            subprocess.run(["hf", "download", pin["repository"], "model.safetensors",
                            "--revision", pin["revision"], "--local-dir", tmp], check=True)
            checkpoint = Path(tmp) / "model.safetensors"
        with checkpoint.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Expected the pinned Dyluhn Agnes DFlash2 model.safetensors")
        pack(checkpoint, stage / "parameter/dflash.safetensors")

        for name in ("program", "motif"):
            copytree(ROOT / name, stage / name)
        for name in ("llm_config.json", "weights.loom", "tokenizer.json", "kernels.json",
                     "LOOM-KIT-LICENSE", "ROCM-LOOM-LICENSE", "QWEN-COMMUNITY-LICENSE-1.0"):
            copy2(ROOT / name, stage / name)
        graph = generate("w4", dyluhn=True)
        (stage / "program/llm.loom").write_bytes(graph.encode("utf-8"))
        card["presets"]["chat"]["execution"]["draft_depth"] = 7
        (stage / "model.json").write_text(json.dumps(card, indent=2) + "\n")
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory on the same filesystem as the weights")
    parser.add_argument("--parameters", type=Path, default=ROOT / "parameter", help="Prepared Agnes parameter directory")
    parser.add_argument("--checkpoint", type=Path, help="Local pinned model.safetensors instead of an hf download")
    args = parser.parse_args()
    prepare(args.out, args.parameters, args.checkpoint)
    print(f"Prepared {args.out}")
