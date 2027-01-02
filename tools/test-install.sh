#!/usr/bin/env bash
set -euo pipefail
script=$(realpath "$(dirname "$0")/install.py")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q -b main repo
mkdir -p repo/programs/User/Model/program
echo source >repo/programs/User/Model/program/main.loom
cat >repo/programs/User/Model/model.json <<'EOF'
{
  "model": {"id":"User/Model", "name":"Example Model"},
  "origins": {
    "prepared":{"kind":"hf","repository":"User/Ready","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "checkpoint":{"kind":"hf","repository":"User/Source","revision":"1111111111111111111111111111111111111111"}
  },
  "presets":{"chat":{"variant":"native","service":"chat"}},
  "variants":{"native":{"services":{"chat":{"parameters":{"model":{
    "origin":"@prepared/","files":[{"path":"parameter/a.safetensors"}]
  }}}}}}
}
EOF
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm fixture
cli=(python3 "$script" --repo "$tmp/repo" --ref main --dest "$tmp/models")
[[ $("${cli[@]}" --list) == User/Model ]]
export PATH="$tmp:$PATH"
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$*" == "download User/Ready parameter/a.safetensors --revision aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --local-dir $7" ]]
mkdir -p "$7/parameter"
echo weights >"$7/parameter/a.safetensors"
EOF
chmod +x hf
printf '1\n' | "${cli[@]}" >menu
grep -F '1) User/Model' menu
test -f models/User/Model/program/main.loom
test -s models/User/Model/parameter/a.safetensors
grep -F 'HALOGEN_CHECKPOINT=/models/package' models/User/Model/run.sh

# Multi-variant model (stock + abliterated) installs side-by-side and supports interactive & CLI selection.
mkdir -p repo/programs/User/Multi/program
echo source >repo/programs/User/Multi/program/main.loom
cat >repo/programs/User/Multi/model.json <<'EOF'
{
  "model": {"id":"User/Multi", "name":"Multi Model"},
  "origins": {
    "prepared":{"kind":"hf","repository":"User/Multi-Stock","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "checkpoint":{"kind":"hf","repository":"User/Multi-Source","revision":"1111111111111111111111111111111111111111"},
    "prepared_abliterated":{"kind":"hf","repository":"User/Multi-Abl","revision":"cccccccccccccccccccccccccccccccccccccccc"},
    "checkpoint_abliterated":{"kind":"hf","repository":"User/Multi-Abl-Source","revision":"2222222222222222222222222222222222222222"}
  },
  "presets":{"chat":{"variant":"native","service":"chat"}},
  "variants":{"native":{"services":{"chat":{"parameters":{"model":{
    "origin":"@prepared/","files":[{"path":"parameter/a.safetensors"}]
  },"vision":{
    "origin":"@prepared/","files":[{"path":"parameter/vision.safetensors"}]
  },"dflash":{
    "origin":"@prepared/","files":[{"path":"parameter/dflash.safetensors"}]
  }}}}}}
}
EOF
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'multi variant'
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$3 $4 $5" == "parameter/a.safetensors parameter/vision.safetensors parameter/dflash.safetensors" ]]
echo "$2@$7" >"$PWD/last_hf"
mkdir -p "$9/parameter"
for f in "$3" "$4" "$5"; do echo weights >"$9/$f"; done
EOF
chmod +x hf
# Default (non-interactive) selects stock into User/Multi
"${cli[@]}" User/Multi --dest multi
grep -Fx 'User/Multi-Stock@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' last_hf
test -s multi/User/Multi/parameter/a.safetensors
test -s multi/User/Multi/parameter/vision.safetensors
test -s multi/User/Multi/parameter/dflash.safetensors
# --variant abliterated installs side-by-side into User/Multi-abliterated and rewrites origins
"${cli[@]}" User/Multi --dest multi --variant abliterated
grep -Fx 'User/Multi-Abl@cccccccccccccccccccccccccccccccccccccccc' last_hf
test -s multi/User/Multi-abliterated/parameter/a.safetensors
grep -F 'User/Multi-Abl' multi/User/Multi-abliterated/model.json
grep -F 'Multi Model (abliterated)' multi/User/Multi-abliterated/model.json
# Interactive selection of variant 2 (abliterated)
printf '2\n2\n' | "${cli[@]}" --dest multi-interactive >menu2
grep -F '1=stock (default), 2=abliterated' menu2
test -s multi-interactive/User/Multi-abliterated/parameter/a.safetensors
# Unknown variant fails cleanly
if "${cli[@]}" User/Multi --dest multi-bad --variant bogus 2>verr; then
    exit 1
fi
grep -F "Unknown variant 'bogus'" verr

# A README can supply a replacement prepared pin. Do not publish a partial install.
cat >hf <<'EOF'
#!/usr/bin/env bash
set -eu
[[ "$2" == User/New && "$5" == bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb ]]
echo called >"$PWD/called"
EOF
if "${cli[@]}" User/Model --dest incomplete --weights User/New@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb 2>error; then
    exit 1
fi
test -f called
grep -F 'Missing weight: parameter/a.safetensors' error
test ! -e incomplete/User/Model

echo 'Prepared weights: User/New@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb' >repo/programs/User/Model/README.md
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'new prepared pin'
cat >>hf <<'EOF'
mkdir -p "$7/parameter"
echo weights >"$7/parameter/a.safetensors"
EOF
cat >podman <<'EOF'
#!/usr/bin/env bash
echo "$*" >invoked
EOF
chmod +x podman
"${cli[@]}" User/Model --dest updated --run
grep -F '127.0.0.1:8731:8731' invoked
grep -F 'User/New' updated/User/Model/model.json

# A NemoChonk install never persists prompts unless the operator asks for it.
mkdir -p repo/programs/Quat3rnion
cp -R repo/programs/User/Model repo/programs/Quat3rnion/nemochonk
sed -i 's|User/Model|Quat3rnion/nemochonk|;s|"variant":"native"|"execution":{"prefix_cache_capacity":2},"variant":"native"|' \
    repo/programs/Quat3rnion/nemochonk/model.json
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'cache fixture'
"${cli[@]}" Quat3rnion/nemochonk --dest ram --run
grep -F 'HALOGEN_KV_SLOTS=4' invoked
grep -F 'sha256:5ae3e6ddc246bc04defd8dd66355b4efb27ad9f33f4a71b79fa793316bf1250c' invoked
if grep -Eq 'HALOGEN_(CACHE|ROPE_YARN|CTX)' invoked; then exit 1; fi
cache="$tmp/private cache"
"${cli[@]}" Quat3rnion/nemochonk --dest disk --cache-dir "$cache" --run
[[ $(stat -c %a "$cache") == 700 ]]
grep -F -- "-v $cache:/cache:rw" invoked
grep -F 'HALOGEN_CACHE_DIR=/cache' invoked
grep -F 'HALOGEN_CACHE_DISK_GIB=64' invoked
for path in "$cache" "$tmp/bad:volume" "$tmp/no/Quat3rnion/nemochonk/cache"; do
    if "${cli[@]}" Quat3rnion/nemochonk --dest no --cache-dir "$path"; then exit 1; fi
done
test ! -e no/Quat3rnion/nemochonk
if "${cli[@]}" User/Model --dest no --cache-dir "$tmp/other"; then exit 1; fi
test ! -e "$tmp/other"

# DeepSeek-V4.1-Flash uses Halogen 0.24.2 native mode, 2/4 KV slots, and optional disk cache.
cp -R repo/programs/User/Model repo/programs/Quat3rnion/deepseek-v41-flash
sed -i 's|User/Model|Quat3rnion/deepseek-v41-flash|;s|"variant":"native"|"execution":{"max_sessions":4,"prefix_cache_capacity":2},"variant":"native"|' \
    repo/programs/Quat3rnion/deepseek-v41-flash/model.json
git -C repo add programs
git -C repo -c user.name=test -c user.email=test@example.org commit -qm 'ds41 fixture'
"${cli[@]}" Quat3rnion/deepseek-v41-flash --dest ds41-ram --run
grep -F 'HALOGEN_LOOM_MODE=native' invoked
grep -F 'HALOGEN_KV_SLOTS=4' invoked
grep -F 'sha256:5ae3e6ddc246bc04defd8dd66355b4efb27ad9f33f4a71b79fa793316bf1250c' invoked
"${cli[@]}" Quat3rnion/deepseek-v41-flash --dest ds41-s2 --slots 2 --run
grep -F 'HALOGEN_KV_SLOTS=2' invoked
if "${cli[@]}" Quat3rnion/deepseek-v41-flash --dest ds41-s8 --slots 8 2>ds41err; then exit 1; fi
grep -F 'max_sessions' ds41err
ds41cache="$tmp/ds41 cache"
"${cli[@]}" Quat3rnion/deepseek-v41-flash --dest ds41-disk --cache-dir "$ds41cache" --run
[[ $(stat -c %a "$ds41cache") == 700 ]]
grep -F -- "-v $ds41cache:/cache:rw" invoked
grep -F 'HALOGEN_CACHE_DIR=/cache' invoked

# This fixture has no pinned pair of NemoChonk variants. Reject it,
# other models and explicit weight overrides before any download.
for options in "User/Model --dflash" "Quat3rnion/nemochonk --dflash" \
               "Quat3rnion/nemochonk --dflash --weights User/Ready@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" \
               "Quat3rnion/nemochonk --dflash-checkpoint missing.safetensors"; do
    read -r -a arguments <<< "$options"
    if "${cli[@]}" "${arguments[@]}" --dest invalid-dflash >rejected 2>&1; then exit 1; fi
    grep -F -- '--dflash' rejected
done
test ! -e invalid-dflash

# Image weights must be requested from the same prepared revision as the text model.
python3 - "$script" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
from install import weights
import json
card = json.loads(Path("repo/programs/User/Model/model.json").read_text())
params = card["variants"]["native"]["services"]["chat"]["parameters"]
params["vision"] = {"origin": "@prepared/", "files": [{"path": "parameter/vision.safetensors"}]}
assert weights(card, card["origins"]["prepared"], None)[2] == [
    "parameter/a.safetensors", "parameter/vision.safetensors"]
PY
