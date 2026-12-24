# NemoChonk Nano 95B-A7B Preview

This Loom 0.3.0 package for AMD Strix Halo (gfx1151) uses an
optimized **mixed-precision WMMA + FP16-attention conversion** of the
[stock checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)
or the [abliterated checkpoint](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated/tree/945f590642a107e70afecc58303282876cf4a112)
with **4 concurrent lanes × 1,048,576-token (1M) context via block-32 Q8_0 KV +
indexer caches (`rows = 4`, `context_capacity = 1048576`)**, **hybrid 6-gram +
MTP speculative drafting (`draft_depth = 7`)**, and **in-place coalesced MXFP4
MoE packing (31 text files, 65.5 GiB)**. The Pixtral image component uses
one additional BF16 file (3.11 GiB) for the 30-layer encoder, 2 × 2 patch
merger, and language adapter.
The abliterated variant can reduce safeguards and affect accuracy. Review the
[Mistral license](MISTRAL-LICENSE.md) before use.

The conversion retains BF16 weights for dense prefill and the original MXFP4
codes and scales for routed experts, packing all 116 routed-expert `w1` and `w2`
weight and scale tensors (28 trunk layers + MTP layer 0) **in-place** inside
`layers_*.safetensors` and `mtp.safetensors` into the coalesced
`[512, ntiles, kblocks, 128, elem]` layout. This removes the separate 22.3 GiB
`ppw2.safetensors` sidecar completely (`87.83 GiB -> 65.5 GiB`, 31 files). It
also creates **lossy Q4_0 copies** of selected BF16 matrices for target decode
and verification (including the output head) and aligned Q4_0 copies of target
and MTP draft projections (keeping the 512-way MTP router in BF16). Tiling BF16
weights, packing MXFP4 expert panels in-place, and aligning Q4_0 codes and
scales change their layout, not their values.

The default graph uses:
- **1M-context block-32 Q8_0 KV + indexer caches (`rows = 4`,
  `context_capacity = 1,048,576`)**: Each sparse attention layer stores
  symmetric block-32 Q8_0 planes (`i8` data + `f16` scales: 272 B/tok K,
  272 B/tok V, 136 B/tok indexer = 680 B/tok/layer vs 2,560 B/tok FP32, a
  3.76× compression). The planes live in Loom's paged cache, 64 positions to a
  page. A lane uses 6,120 bytes per token it holds, drafter included, so four
  full 1M lanes need 23.9 GiB and short prompts need little. Lanes that share
  a prefix share its pages. All 8 decode/verify score kernels (`dsa*_score*`)
  use dynamic-bound strided loops (`blk_lim =
  min((max_pos >> 2) + 1, 262144)` with `max_pos >= 2048` zero-iteration short-
  circuit), paired with exact 4-pass streaming 8-bit MSB radix top-2048
  selection (`dsa*_select_k`) over up to 1M keys. Linear-attention states and
  attention accumulators remain FP32.
- **Prefill (4,096-token chunks, multi-span aware)**: Register-B BF16 WMMA
  routed experts (`pp_moe_w1` / `pp_moe_w2`) reading in-place coalesced MXFP4
  weights. A parallel histogram, prefix scan and scatter group routes by
  expert. Each workgroup reuses decoded weights for up to 128 routes.
  Both projections load activations only for live routes. The final mix
  sums the ten contributions in router order. The sparse indexer
  (`dsa128_score_m`) shares 32 Q8_0 keys across 16 waves for 128 queries.
  `dsa128_select_k` keeps FP32 scores and uses three radix passes to
  select the top 2,048 keys. Both prefill paths use 512 score and selection
  launches per chunk, down from 1,024. The maximum score buffer size
  increased from 256 to 512 MiB. Prefill also uses
  4,096-token FP16-WMMA sparse attention with
  Q8_0 dequantizing pack (`dsa2048_wmma_pack_m`), FP16 GDP Q/K/V intermediates with
  64-row/WG multi-span depthwise conv (`batch_gdp_conv_{q,k,v}_m`), 2-Stage
  FP16-WMMA Chunkwise Parallel WY linear attention (`wy_wmma_stage{1,2}_m`),
  DRAM-fusing prefill kernels, and un-sliced zero-LDS WMMA GEMMs.
  The 512×3072 and 768×3072 projections use 64×64 tiles through 1,024
  rows. The 3072×12288 projection uses 128×64 tiles through 2,048 rows.
  Above these limits, each workgroup computes a 128×128 tile. Pairs of
  lanes exchange even and odd columns to store eight values at a time.
  WY stage 2 processes up to 32 tokens per loop. It keeps two ordered
  16-token state updates to preserve FP32 recurrence and FP16 rounding.
  Three waves multiply keys by the state and one multiplies queries by it.
  Normalization runs separately, with one wave per head and four heads
  per workgroup. Each dual residual pack now uses a 24 MiB secondary
  buffer instead of 48 MiB.
- **Hybrid 6-gram + MTP speculative drafting (`draft_depth = 7`, `rows = 4`)**:
  Per-lane 65,536-token rolling ring history buffer in `%carry`
  (`hist_append_multi`, `hist[pos & 65535]`) feeds a 512-thread GPU
  longest-match suffix matcher (`ngram_propose_{1,2,4}`) before the MTP pass:
  on an exact 6-gram+ hit it drafts up to 7 continuation tokens (`sc == 1`) or
  3 per lane (`sc == 2`) and skips the S=1 MTP neural pass via gated kernels
  (`*_g` + `mtp_short_head_{1,2,4}` early exit); on a miss it falls back to
  1-token MTP drafting with zero prose regression.
- **Compacted dynamic verification & warm (`v8c`, `warm_c32`, gap-free `vpf`)**:
  All 1/2/4-lane verification (`2 < tokens <= 32`) compacts live tokens into
  `0..nlive-1` (`<= 8`) via `map_tokens_c8`, runs dynamic-`nlive` (`<= 2 / <= 4 / <= 8`)
  Q4_0 GEMVs (`v8c_q4_linear_*`, `v8c_fuse_*`), exact 128-thread `v8c_fuse_tiny`,
  compensated-softplus `v8c_gdp_prep`, multi-snapshot rollback (`v8c_gdp_step` +
  `spec_commit_c`, 7 snapshots), `nlive`-gated per-token early exits across all
  16 per-token kernels, and exact Nemotron-3 `bf16(relu(tanh(bf16(x)*0.0625)*16)^2)`
  activations across every lane. Drafter catch-up (`4 < width <= 32`) uses
  compacted dynamic Q4 `warm_c32` (`10.6 MB` vs `37.7 MB` BF16). Mixed
  prefill+decode epochs exceeding 8 live tokens route cleanly through gap-free
  `vpf_pack_meta` / `vpf_pack_tokens` / `vpf_scatter_export`.

It supports up to **4 concurrent requests**, a **1,048,576-token (1M)** context
per lane and 4,096-token prefill chunks. The preset sets `max_sessions` to 4, so
further requests wait. Do not set `HALOGEN_KV_SLOTS` above 4: it replaces that
limit, and the kernels serve at most four lanes. The installer sets a default
output limit of 8,192 tokens and a cap of 65,536 tokens.

### Named conversations

The `chat` preset reserves four named checkpoints (`checkpoint_capacity: 4`).
These are separate from the four live lanes and the two automatic prefix
checkpoints. `session_cache_capacity` stays at 0.

Send `X-Halogen-Keep: NAME` with a chat request. Let the reply finish naturally.
A reply cut off by `max_tokens` may not be kept. Check `/halogen/handles` for
the name. To resume, send `X-Halogen-From: NAME` with the exact history,
including the assistant's reasoning, followed by your new message.
Check the `X-Halogen-From` response header: `used` means the server reused
the checkpoint. For `unmatched` or `unknown`, it serves an ordinary request.

Kept histories can hold memory until released. Four checkpoints do not
guarantee space for four full 1M-token histories plus four live conversations.
Delete unused names with `DELETE /halogen/handles/NAME`. Names are shared
across clients and do not survive a restart in Loom mode. Keep the server
private. See [Halogen's session guide](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/sessions.md).

On a fresh, isolated server with no disk cache, run
`python3 tools/test-nemochonk-handles.py --port 8731` from the repository
root to check four keeps, serial and concurrent resumes, and cleanup.

### Cache retention

The `chat` preset keeps **two prefix checkpoints** in memory in addition
to four live lanes. It does not reserve extra named session entries.
The engine can reuse a live conversation without a prefix checkpoint.
Send the complete message history, including the assistant's returned
`reasoning_content` when present. A changed or incomplete history can
require prefill again. Two checkpoints cannot cover every branch of four
busy conversations.

Use the matching `model.json` and `program/llm.loom` together. Older graphs
used the lane number to locate recurrent state. After a checkpoint restore,
Loom can assign a different state slot. Do not enable prefix caching on
those graphs. To disable it on this version, set `prefix_cache_capacity`
to `0` in the installed card before startup and omit the disk mount.

A checkpoint holds about 40 MB of recurrent state and drafter history, plus
6,120 bytes per token of the prompt. That is about 65 MB for 4,096 tokens,
396 MB for 58,000 and 6.5 GB for a full 1M context (calculated, not
measured). In memory, a checkpoint and the lanes that use it share pages.
Disk caching is **off by default**. To enable it with
Halogen 0.23.11, use the installer's `--cache-dir` option, or add these
options to the manual launch command before the image name:

```bash
-v "$CACHE:/cache:rw" -e HALOGEN_CACHE_DIR=/cache -e HALOGEN_CACHE_DISK_GIB=64
```

For a manual launch, create `$CACHE` as a private directory (mode `0700`)
outside the package. Use the same directory on restart. Keep it on trusted
local storage. Do not share it between users. Halogen evicts older records. Images are not saved
to disk. Prompts must exceed 4,096 tokens to create a prefix checkpoint.
Changing the image, preset or package can select a new cache directory.
See [Halogen's Loom cache documentation](https://github.com/peonist-ai/halogen-flash-server/blob/main/docs/loom.md#keeping-the-cache-across-restarts).

Check `/cache` for `entries`, `prompt_tokens_saved`, `disk.persisted`,
`disk.hits` and `disk.restore_failed`. `disk.on` alone does not prove that
a checkpoint was written. For each reply, check
`usage.prompt_tokens_details.cached_tokens`. Disk restore can delay other
requests and can cost more than prefill for a short prompt.

To test on an isolated server with an empty test cache, run
`python3 tools/test-nemochonk-cache.py --port 18731` from the repository
root. With disk caching on, it also checks the size of the saved records.
Restart with the same cache and repeat with `--restore DIGEST`, using the
response digest printed on the first run. Use `--lanes` instead of
`--restore` to check four independent conversations.

With numpy and `hrx-loom==0.3.0` installed, run
`python3 tools/test-nemochonk-paged-kv.py` from the repository root to check
the cache kernels and page layout without a GPU. On an idle gfx1151 machine,
`python3 tools/bench-nemochonk-paged-scan.py` compares the paged index scan
with the earlier flat one.

## Sampling

The package applies `temperature`, `top_p`, `top_k` and `seed`. The default
is greedy: `temperature` 0 takes the best token and ignores the rest.
Sampling uses the Gumbel-max method over the whole vocabulary. `top_k`, or
`top_p` below 1, limits the draw to at most 64 candidates. The noise depends
on the seed and the token's position, so drafted tokens follow the same
settings and draws as plain decoding. The drafter uses the same noise, so
sampling does not reject a draft only because it was not the likeliest token.
`min_p` and the penalties are parsed but not applied.

With numpy and `hrx-loom==0.3.0` installed, run
`python3 tools/test-nemochonk-draw.py` from the repository root to check the
kernels without a GPU. To check an idle server, run
`python3 tools/test-nemochonk-sampling.py --port 18731`, then again with
`--lanes`.

## Prepare a local package

For ready-to-use weights, follow the [installer instructions](../../../README.md#install-and-run-a-program).
The default is [stock](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-Halogen-Loom).
Use `--variant abliterated` for the [abliterated conversion](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom).
Both packages use the same Pixtral weights.

Run the commands from this folder with Python 3.11 or later and the Hugging
Face CLI (`hf`). Keep the checkpoint and output **outside the repository**.
The package needs about **68.6 GiB** of prepared weights (32 files, no
`ppw2.safetensors`). Use a fresh output directory. Choose one of the two routes
below.

### Convert from a source checkpoint

This route needs NumPy and space for the full source checkpoint. Allow about
150 GiB for the source and prepared output together. The
[packing guide](packing/README.md) describes the file groups and checks.

```bash
python3 -m pip install numpy
export CHECKPOINT="$HOME/models/nemochonk-source"
export PACKAGE="$HOME/models/nemochonk-loom"
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 --local-dir "$CHECKPOINT"
python3 variants/export.py "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

`packing/prep.py` writes all 116 MXFP4 routed-expert `w1`/`w2` weight and scale
tensors directly in their in-place coalesced layout inside `layers_*.safetensors`
and `mtp.safetensors`. The card pins the source checkpoint for provenance;
Halogen does not convert the checkpoint at startup.

### Migrate an older prebuilt package

The [legacy Halogen Loom conversion](https://huggingface.co/Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom/tree/a909b3601fb0acfe103c8e49c1dcc5a907a5197b)
stores `layers_*.safetensors` and `mtp.safetensors` in raw
`[512, N, K]` expert order. Download the parameter
files, and use the abliterated source to build the aligned and Pixtral
weights. Run
`variants/pack_wmma.py` once to repack all 116 MoE tensors in-place and remove
any obsolete `ppw2.safetensors` sidecar:

```bash
export PACKAGE="$HOME/models/nemochonk-loom"
export CHECKPOINT="$HOME/models/nemochonk-abliterated-source"
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated \
  --revision 945f590642a107e70afecc58303282876cf4a112 --local-dir "$CHECKPOINT"
python3 variants/export.py "$PACKAGE" --variant abliterated
hf download Quat3rnion/NemoChonk-Nano-95B-A7B-Preview-abliterated-Halogen-Loom \
  --revision a909b3601fb0acfe103c8e49c1dcc5a907a5197b \
  --include 'parameter/*' --local-dir "$PACKAGE"
python3 packing/prep.py --checkpoint "$CHECKPOINT" --package "$PACKAGE" --only aq --only vision --force
python3 variants/pack_wmma.py "$PACKAGE"
python3 variants/pack_wmma.py "$PACKAGE" --verify-only
```

## Run on Halogen

Use a host with the AMD GPU available. Allow memory for the 68.6 GiB of
weights, the image encoder workspace, and the Q8_0 caches. The memory
measurements below apply only to text inference before the Pixtral change.
These settings target Halogen 0.23.11.
Use package-native mode and the root tokenizer. The package renders Mistral
v15 tool calls and separates reasoning from the answer. For image input,
use `image_url` parts with base64 `data:` URLs, not remote URLs. A request
can contain up to 32 image occurrences across all turns. Repeated images
count each time. The 64 MiB compressed data limit and 4096 × 4096 image
dimension limits still apply. Halogen
0.23.8 can report `loom.images: false` even when image input works. With
the abliterated package, `/v1/chat/completions` identified blue, red, and
green 448 × 448 PNGs with the same prompt.

### Numeric prompts

Native chat groups ASCII digits in threes from the right, as Tekken does.
For example, `1771` becomes `1 | 771`, not `177 | 1`. The program adjusts
the input token IDs after encoding each text segment. It does not change
the token count, image positions, or generated text.

Keep the root `tokenizer.json` in place. The Loom regex parser in Halogen
0.23.10 rejects the positive lookahead in the upstream digit rule
([Halogen #335](https://github.com/peonist-ai/halogen-flash-server/issues/335)).
The API's `/tokenize` and `/v1/completions` routes do not use the native
chat adjustment. They still group digits from the left with the root file.

The program leaves non-ASCII numbers unchanged. It also skips ASCII runs
next to non-ASCII numeric characters or tokens that could contain one.
These inputs can differ from Tekken. To check the tables, text prompts and
image boundaries, run `python3 tools/test-nemochonk-digits.py` from the
repository root with Loom 0.3.0 on `PATH` and `tokenizers` installed.

The Loom policy supports `low`, `high` (default), and `max`.
Halogen 0.23.8 does not forward `reasoning_effort` for Mistral, so the policy
uses `high`. Its native API accepts only `auto` and `none` for `tool_choice`.
If you previously installed the token-mode package, update the package files
and replace the old `run.sh` with the command below. Remove any external
tokenizer, template, and thinking overrides. Leave `HALOGEN_CTX` and
`HALOGEN_ROPE_YARN` unset. Halogen 0.23.11 reads the native 1,048,576-token
context from the Loom preset. Check `slot_ctx` and `slots` in `/health`.

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$PACKAGE:/models/nemochonk:ro" \
  -e HALOGEN_CHECKPOINT=/models/nemochonk \
  -e HALOGEN_LOOM_PRESET=chat -e HALOGEN_LOOM_MODE=native \
  -e HALOGEN_KV_SLOTS=4 \
  -e HALOGEN_MAX_TOKENS_DEFAULT=8192 -e HALOGEN_MAX_TOKENS_CAP=65536 \
  ghcr.io/peonist-ai/halogen-flash-server:0.23.11
```

Check that `/health` reports native mode and `mistral_v15` in `loom`.
Then check that the response has a structured `tool_calls` entry for `capital`
instead of a call in the answer text:

```bash
curl -fsS http://127.0.0.1:8731/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Quat3rnion/nemochonk","messages":[{"role":"user","content":"Look up the capital of France."}],
       "tools":[{"type":"function","function":{"name":"capital","parameters":{"type":"object","properties":{"country":{"type":"string"}},"required":["country"]}}}],
       "tool_choice":"auto","temperature":0,"max_tokens":1024}'
```

## Evidence

### Native chat: routed MoE prefill

On Halogen 0.23.11 (stock, gfx1151, four 1M lanes, draft depth 7), one
client sent five uncached greedy requests per prompt length. The table
shows median client rates in tokens/s. Prefill includes time to first
text. Decode counts subsequent tokens through the finish event.

| Prompt tokens | Prefill before (`e5d62ae`) | Prefill after | Decode before | Decode after |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,523 | 2,550 | 77.42 | 77.57 |
| 16,384 | 2,545 | 2,570 | 82.77 | 83.04 |
| 32,768 | 2,543 | 2,568 | 93.22 | 93.32 |

All 15 retrieval answers matched the requested keys. The response hashes
matched the baseline for those requests and four code and math requests.
Run `python3 tools/test-prefill-moe.py --help` from the repository root
for the isolated layer comparison.

### Earlier token-mode measurements

These measurements use the previous token-mode setup, not the native chat policy.
Halogen 0.23.8, Radeon 8060S (gfx1151, 125 GiB UMA), greedy
decoding, uncached requests, `rows = 4`,
`context_capacity = 1,048,576`, `draft_depth = 7` (hybrid 6-gram + MTP),
31-file in-place coalesced weights (`65.5 GiB`, **79 GiB total memory used /
45 GiB available** after load).

### 1M Q8_0 Hybrid 6-gram + MTP vs 32K FP32 (`draft_depth = 1` & `7`)

| Workload | 32K FP32 `draft_depth = 1` | 32K FP32 `draft_depth = 7` | Current 1M Q8_0 `draft_depth = 7` |
| --- | ---: | ---: | ---: |
| 1-lane novel prose (172 tok) | 66.11 tok/s | 66.63 tok/s | **66.83 tok/s** |
| 1-lane JSON config edit (222 tok) | 88.54 tok/s | 147.35 tok/s | **146.24 tok/s** |
| 1-lane verbatim quote copy (95 tok) | 87.87 tok/s | 166.21 tok/s | **165.55 tok/s** |
| 2-lane concurrent prose (320 tok agg, wall) | — | 95.90 tok/s | **87.77 tok/s** |
| 4-lane concurrent prose (640 tok agg, wall) | — | 121.87 tok/s | **113.63 tok/s** |

### Single-lane long-context needle retrieval (8K to 619K tokens)

Each cell is **prefill / decode** in tokens/s on Halogen 0.23.8 (`rows = 4`,
`context_capacity = 1,048,576`).

| Prompt tokens | Current 1M Q8_0 (`draft_depth = 7`, 65.5 GiB) | Previous 32K FP32 (`draft_depth = 7`) | Needle retrieval |
| ---: | ---: | ---: | --- |
| 8,192 | **2,520.2** / **72.38** | 2,427.8 / 68.62 | PASS (`ORCHID-BDC2BDA0`) |
| 16,384 | **2,524.4** / **66.13** | 2,547.6 / 75.29 | PASS (`ORCHID-0E504089`) |
| 32,768 | **2,494.4** / **74.96** | 2,489.9 / 72.05 | PASS (`ORCHID-5E4E4D49`) |
| 154,798 (~151K) | **2,183.3** / **76.29** | N/A (>32K) | PASS (`COBALT-64K-9182`) |
| 309,706 (~302K) | **1,787.4** / **78.27** | N/A (>32K) | PASS (`AMBER-128K-4729`) |
| 619,497 (~605K) | **1,314.5** / **58.86** | N/A (>32K) | PASS (`QUARTZ-256K-8351`) |

### Multi-lane concurrent & seam verification

- **4-lane concurrent needles (2× 8,192 + 2× 16,384 tokens):** 4/4 exact
  passkeys retrieved simultaneously in 21.0 s total wall time with zero
  cross-lane interference.
- **1,024-token prefill chunk seam:** 4/4 passkeys retrieved cleanly across
  multi-chunk boundaries (`1,466–1,496` tokens).
- **Sampling:** Requests at `temperature = 0` and `temperature = 0.7`
  completed. This version ignored the temperature, so all of its results are
  greedy.

See [provenance](provenance.json) and
[attention credits](variants/wmma_attention_src/CREDITS.md).

With `hrx-loom==0.3.0` installed, run `python3 variants/check.py` and
`python3 packing/selftest.py` to verify the card, runtime files, packing
transforms, and program hash without a GPU or weights.
