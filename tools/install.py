"""Select a textiles Loom program and install its prepared weights for Halogen."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NEMO = "Quat3rnion/nemochonk"
DS41 = "Quat3rnion/deepseek-v41-flash"
LEGACY = "a909b3601fb0acfe103c8e49c1dcc5a907a5197b"
HALOGEN_02311_DIGEST = "@sha256:51ed7f47a4fa630d5f6ac5b196d3ea1a3c19a198ea8616fa06e2ef21535de3ba"
HALOGEN_0242_DIGEST = "@sha256:5ae3e6ddc246bc04defd8dd66355b4efb27ad9f33f4a71b79fa793316bf1250c"


def git_default(*args):
    if (ROOT / ".git").exists():
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True,
                              text=True).stdout.strip()


def catalog(repo, ref, checkout):
    subprocess.run(["git", "clone", "-q", "--depth=1", "--filter=blob:none",
                    "--no-checkout", "--branch", ref, "--", repo, checkout], check=True)
    paths = subprocess.check_output(
        ["git", "-C", checkout, "ls-tree", "-r", "--name-only", "HEAD", "programs"],
        text=True)
    return sorted("/".join(path.split("/")[1:3]) for path in paths.splitlines()
                  if re.fullmatch(r"programs/[\w-][\w.-]*/[\w-][\w.-]*/model\.json", path))


def weight_variants(card):
    """Return ordered {variant_name: origin_dict} declared in card['origins'].

    Single-origin cards return {'default': origins['prepared']}.
    Cards declaring additional `prepared_<name>` origins return
    {'stock': origins['prepared'], '<name>': origins['prepared_<name>'], ...}.
    """
    origins = card.get("origins") or {}
    if "prepared" not in origins:
        raise ValueError("Expected origins.prepared in model.json")
    extras = {}
    for key in sorted(origins):
        if key.startswith("prepared_"):
            name = key[len("prepared_"):]
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in ("stock", "default"):
                raise ValueError(f"Invalid prepared variant origin key: {key}")
            extras[name] = origins[key]
    if not extras:
        return {"default": origins["prepared"]}
    return {"stock": origins["prepared"], **extras}


def select(models):
    for i, model in enumerate(models, 1):
        print(f"{i}) {model}")
    while True:
        answer = input("Select a number or User/Model (q to quit): ").strip()
        if answer == "q":
            sys.exit()
        if answer in models:
            return answer
        if answer.isdecimal() and 1 <= int(answer) <= len(models):
            return models[int(answer) - 1]


def select_variant(variants, requested, interactive):
    names = list(variants)
    default_name = names[0]
    if requested:
        if requested in variants:
            return requested
        if requested in ("stock", "default") and len(names) == 1:
            return default_name
        raise ValueError(f"Unknown variant '{requested}'. Available: {', '.join(names)}")
    if len(names) == 1 or not interactive:
        return default_name
    choices = ", ".join(
        f"{i}={name} (default)" if i == 1 else f"{i}={name}"
        for i, name in enumerate(names, 1)
    )
    while True:
        answer = input(f"Select weights variant [{choices}] (q to quit): ").strip()
        if answer == "q":
            sys.exit()
        if not answer:
            return default_name
        if answer in variants:
            return answer
        if answer.isdecimal() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]


def weights(card, origin, override):
    preset = card["presets"]["chat"]
    service = card["variants"][preset["variant"]]["services"][preset["service"]]
    groups = service["parameters"]
    params = [groups["model"]]
    for name in ("vision", "dflash"):
        if name in groups:
            params.append(groups[name])
    if any(group.get("origin", "@prepared/") != "@prepared/" for group in params):
        raise ValueError("Expected @prepared/ model, image and draft parameters")
    if override:
        repo, _, revision = override.partition("@")
    else:
        if origin["kind"] != "hf":
            raise ValueError("Expected a Hugging Face prepared origin")
        repo, revision = origin["repository"], origin["revision"]
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo) or not re.fullmatch(
            r"[0-9a-f]{40}", revision):
        raise ValueError("Expected prepared weights as User/Repo@40-character-commit")
    if card["model"]["id"] == NEMO and revision == LEGACY:
        raise ValueError("This NemoChonk snapshot needs conversion. Specify --weights "
                         "User/Repo@SHA with coalesced text weights and vision.safetensors.")
    paths = [item["path"] for group in params for item in group["files"]]
    if not paths or any(not re.fullmatch(r"[\w][\w./-]*", p) or ".." in Path(p).parts
                        for p in paths):
        raise ValueError("Missing or unsafe parameter file paths")
    return repo, revision, paths


def launch(model, dest, cache_dir=None, *, dflash=False, slots=4):
    image = "ghcr.io/peonist-ai/halogen-flash-server"
    tag = ":latest"
    env = ["HALOGEN_CHECKPOINT=/models/package", "HALOGEN_LOOM_PRESET=chat"]
    if model == NEMO:
        if slots not in (2, 4, 8, 16):
            raise ValueError(f"Unsupported NemoChonk slot count: {slots} (expected 2, 4, 8, or 16)")
        tag = HALOGEN_0242_DIGEST
        env += ["HALOGEN_LOOM_MODE=native", f"HALOGEN_KV_SLOTS={slots}",
                "HALOGEN_MAX_TOKENS_DEFAULT=8192", "HALOGEN_MAX_TOKENS_CAP=65536"]
    elif model == DS41:
        if slots not in (2, 4):
            raise ValueError(f"Unsupported DeepSeek-V4.1-Flash slot count: {slots} (expected 2 or 4)")
        tag = HALOGEN_0242_DIGEST
        env += ["HALOGEN_LOOM_MODE=native", f"HALOGEN_KV_SLOTS={slots}"]
    cmd = ["podman", "run", "--rm", "--device", "/dev/kfd", "--device", "/dev/dri",
           "--group-add", "keep-groups", "--security-opt", "seccomp=unconfined",
           "-p", "127.0.0.1:8731:8731", "-v", f"{dest}:/models/package:ro"]
    if cache_dir is not None:
        cmd.extend(["-v", f"{cache_dir}:/cache:rw"])
        env += ["HALOGEN_CACHE_DIR=/cache", "HALOGEN_CACHE_DISK_GIB=64"]
    for setting in env:
        cmd.extend(["-e", setting])
    if model == NEMO and dflash:
        import nemochonk_sampling
        return cmd + nemochonk_sampling.mounts(dest) + [nemochonk_sampling.IMAGE]
    return cmd + [image + tag]


def install(checkout, model, args, interactive=False):
    folder = f"programs/{model}"
    subprocess.run(["git", "-C", checkout, "restore", "--source=HEAD", "--worktree",
                    "--", folder], check=True)
    src = Path(checkout) / folder
    if any(p.is_symlink() for p in src.rglob("*")):
        raise ValueError("Program links are not supported")
    card = json.loads((src / "model.json").read_text())
    if card["model"]["id"] != model:
        raise ValueError("Card ID does not match program folder")

    variants = weight_variants(card)
    default_variant = next(iter(variants))
    override = args.weights
    if override and args.variant:
        raise ValueError("Specify either --variant or --weights, not both")
    if override:
        variant = default_variant
        origin = variants[variant]
    else:
        variant = select_variant(variants, args.variant, interactive)
        origin = variants[variant]

    readme = src / "README.md"
    if not args.dflash and not override and variant == default_variant and readme.is_file():
        # Do not guess from example commands or links to source checkpoints.
        pin = re.search(r"^Prepared weights: (\S+)$", readme.read_text(), re.MULTILINE)
        if pin:
            override = pin[1]

    dest_rel = model if variant == default_variant else f"{model}-{variant}"
    if args.dflash_checkpoint and not args.dflash:
        raise ValueError("--dflash-checkpoint requires --dflash")
    if args.dflash:
        if model != NEMO or variant not in ("stock", "abliterated") or override:
            raise ValueError("--dflash requires stock or abliterated Quat3rnion/nemochonk without --weights")
        if sys.version_info < (3, 11):
            raise ValueError("--dflash requires Python 3.11 or newer")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
        os.environ.setdefault("OMP_NUM_THREADS", "6")
        try:
            import nemochonk_dflash
            import nemochonk_sampling
        except ImportError as exc:
            raise ValueError("Run this branch's tools/install.py with NumPy installed "
                             "(python3 -m pip install numpy)") from exc
        dest_rel += "-dflash"
    dest = (args.dest / dest_rel).resolve()
    if dest.is_relative_to(ROOT) or dest.exists() or ":" in str(dest):
        raise ValueError(f"Choose a new location outside the repository: {dest}")

    slots = getattr(args, "slots", None)
    if slots is not None:
        if model not in (NEMO, DS41):
            raise ValueError("--slots is only supported for Quat3rnion/nemochonk and Quat3rnion/deepseek-v41-flash")
        max_sessions = card["presets"]["chat"].get("execution", {}).get("max_sessions", 4)
        if slots > max_sessions:
            raise ValueError(f"--slots {slots} exceeds package max_sessions ({max_sessions})")
    else:
        slots = 4

    cache_dir = None
    if args.cache_dir is not None:
        execution = card["presets"]["chat"].get("execution", {})
        if model not in (NEMO, DS41) or not execution.get("prefix_cache_capacity"):
            raise ValueError("--cache-dir requires a cache-enabled NemoChonk or DeepSeek-V4.1-Flash package")
        cache_dir = args.cache_dir.expanduser().resolve()
        if (cache_dir.exists() or args.cache_dir.expanduser().is_symlink()
                or cache_dir.is_relative_to(ROOT) or cache_dir.is_relative_to(dest)
                or dest.is_relative_to(cache_dir) or ":" in str(cache_dir)):
            raise ValueError("Choose a new private cache directory outside the package and repository")

    repo, revision, paths = weights(card, origin, override)
    label = f"{model} ({variant})" if len(variants) > 1 and not override else model
    print(f"{label}: {len(paths)} files from {repo}@{revision}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        package = Path(tmp) / "package"
        shutil.copytree(src, package)
        if any((package / path).exists() for path in paths):
            raise ValueError("Weights conflict with program files")
        if args.dflash:
            nemochonk_sampling.prepare(package)
            checkpoint = nemochonk_dflash.prepare(package, card, origin, args.dflash_checkpoint)
        subprocess.run(["hf", "download", repo, *paths, "--revision", revision,
                        "--local-dir", package], check=True)
        for path in paths:
            file = package / path
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Missing weight: {path}")
        if args.dflash or override or variant != default_variant:
            card.setdefault("origins", {})["prepared"] = {
                "kind": "hf", "repository": repo, "revision": revision}
            if variant != default_variant:
                ckpt_key = f"checkpoint_{variant}"
                if ckpt_key in card["origins"]:
                    card["origins"]["checkpoint"] = card["origins"][ckpt_key]
                name = card.get("model", {}).get("name")
                if name and f"({variant})" not in name:
                    card["model"]["name"] = f"{name} ({variant})"
            if args.dflash:
                nemochonk_dflash.build(package, card, checkpoint)
                nemochonk_sampling.build(package)
            (package / "model.json").write_text(json.dumps(card, indent=2) + "\n")
        runner = package / "run.sh"
        command = launch(model, dest, cache_dir, dflash=args.dflash, slots=slots)
        runner.write_text("#!/bin/sh\nexec " + shlex.join(command) + "\n")
        runner.chmod(0o755)
        if cache_dir is not None:
            cache_dir.mkdir(mode=0o700, parents=True)
        package.rename(dest)
    print("Start Halogen:", shlex.quote(str(dest / "run.sh")), flush=True)
    if args.run:
        subprocess.run([dest / "run.sh"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=git_default("remote", "get-url", "origin")
                        or "https://github.com/peonist-ai/textiles.git")
    parser.add_argument("--ref", default=git_default("branch", "--show-current") or "main",
                        help="textiles branch or tag")
    parser.add_argument("--dest", type=Path, default=Path.home() / "models/textiles")
    parser.add_argument("--list", action="store_true", help="print available User/Model IDs")
    parser.add_argument("model", nargs="?", help="User/Model (default: interactive menu)")
    parser.add_argument("--variant", help="prepared weight variant (e.g. stock, abliterated)")
    parser.add_argument("--weights", help="prepared User/Repo@SHA from the program README")
    parser.add_argument("--dflash", action="store_true",
                        help="build adaptive DFlash2 drafts for stock or abliterated NemoChonk (requires NumPy and Podman)")
    parser.add_argument("--dflash-checkpoint", type=Path, metavar="FILE",
                        help="use a local pinned DFlash2 model.safetensors instead of downloading it")
    parser.add_argument("--cache-dir", type=Path,
                        help="NemoChonk / DeepSeek-V4.1-Flash: create a private 64 GiB disk cache for conversation state")
    parser.add_argument("--slots", type=int, choices=(2, 4, 8, 16),
                        help="NemoChonk (2, 4, 8, 16) / DeepSeek-V4.1-Flash (2, 4): concurrent KV session slots (default: 4)")
    parser.add_argument("--run", action="store_true", help="start Halogen after installation")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as checkout:
        models = catalog(args.repo, args.ref, checkout)
        if not models:
            parser.error(f"No programs on {args.ref}")
        if args.list:
            for model in models:
                print(model)
            return
        interactive = args.model is None
        model = args.model or select(models)
        if model not in models:
            parser.error(f"Unknown program: {model}. Use --list.")
        install(checkout, model, args, interactive=interactive)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, EOFError) as exc:
        sys.exit(f"Install failed: {exc}")
