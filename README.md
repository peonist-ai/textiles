# textiles

Community [Loom](https://github.com/ROCm/hrx-system) programs that run on
[halogen](https://peonist.ai/halogen/), the local inference engine for AMD
Strix Halo (Ryzen AI Max, gfx1151) made by Peonist.

textiles is the program library for Halogen Arena. Each folder under
`programs/` is one Loom text package that halogen can serve as is.

## Install and run a program

Use Python 3.11 or later, Git, the Hugging Face CLI (`hf`), and Podman.
For private weights, run `hf auth login` first. Check the program README
for license terms and disk and memory requirements.

```bash
python3 tools/install.py --list
python3 tools/install.py --run
```

The installer reads the catalog from this checkout's `origin` and current
branch. Use `--repo URL` and `--ref BRANCH` to change them. Select a
`User/Model` by number, or pass the ID directly:

```bash
python3 tools/install.py User/Model --dest "$HOME/models"
python3 tools/install.py Quat3rnion/nemochonk --variant stock
python3 tools/install.py Quat3rnion/nemochonk --variant abliterated
```

Without `--run`, the installer prints the path to `run.sh`. Run that file
to start Halogen on `127.0.0.1:8731`. The default install directory is
`~/models/textiles/User/Model` (or `~/models/textiles/User/Model-<variant>`
for a non-default weight variant, so variants can be installed side by side).
Choose a new directory outside the checkout. The installer does not replace an
existing installation.

The installer uses the `chat` preset and downloads the model and optional vision parameter
files from `@prepared/`. It does not convert source checkpoints. By default,
`model.json` supplies the Hugging Face repository and revision in
`origins.prepared`. Programs that offer multiple prepared weight flavors
declare additional `origins.prepared_<variant>` entries (for example,
`stock` and `abliterated`), selectable interactively or via `--variant`. To
specify a replacement default pin in a program README, put
`Prepared weights: User/Repo@SHA` on its own line with the full 40-character
commit ID. `--weights User/Repo@SHA` overrides both. Use only trusted
programs and weights that match the program's layout.

NemoChonk requires 31 text files with in-place coalesced expert weights and
`parameter/vision.safetensors`. The default is the public stock package.
Use `--variant abliterated` for the public abliterated package, and `--slots 8`
(default `4`, supports `2`, `4`, or `8`) for up to 8 concurrent sessions on
Halogen 0.24.2. You can also
[convert the source checkpoint](programs/Quat3rnion/nemochonk/README.md#prepare-a-local-package).

NemoChonk keeps two prompt prefixes in memory by default. To keep text
checkpoints across restarts, add `--cache-dir "$HOME/.cache/nemochonk"`
to the install command. Specify a **new** directory outside the checkout
and the model package. The installer creates it with mode `0700` and sets
a 64 GiB disk budget. The cache can contain sensitive conversation data.
See [cache retention](programs/Quat3rnion/nemochonk/README.md#cache-retention)
for memory requirements, limits and verification.

## Run a prepared program manually

A program folder is a Loom package: a `model.json` and the files it names.
Mount the folder and name it as the checkpoint:

```
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v "$PWD/programs/<author>/<program>:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

halogen compiles the program at start and serves it on port 8731 behind its
own API. What works on a Loom program, what is refused and the Loom version
the image carries are on halogen's
[Loom page](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/loom.md).

## Layout

```
programs/<author>/<program>/   one Loom package per folder
  model.json                   the package card
  program/*.loom               the program source
  provenance.json              authors, license, sources, weights
template/                      starting files for a new program
docs/program-guide.md          how to set up and test a program
tools/check.sh                 the checks every pull request runs
tools/install.py               interactive installer and Halogen launcher
tools/build-index.py           the program index Halogen Arena reads
```

Weights are never stored here. A package names its weights by their upstream
repository, pinned to a revision, and they are fetched from there under their
own license.

## Contributing

Start with the [program guide](docs/program-guide.md): how to set up a package
so that it works on halogen, how to test it, and a [template](template) to copy.
Then read [CONTRIBUTING.md](CONTRIBUTING.md). In short: open a pull request that
adds one program folder with its `provenance.json` and pass the checks.

## License

This repository is licensed under [Apache-2.0](LICENSE). Contributions come
in under the same license, so that programs can ship inside halogen with
credit to their authors. Authors keep the copyright in their work.

Model weights and the third-party files a program declares in its
`provenance.json` (a model's tokenizer, for example) keep their own licenses.

halogen is a separate product with its own license. halogen and Peonist are
trademarks of Peonist, LLC; see [NOTICE](NOTICE).
