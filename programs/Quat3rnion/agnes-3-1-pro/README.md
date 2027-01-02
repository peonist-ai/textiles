# Agnes-3.1-Pro for Halogen Loom (`Quat3rnion/agnes-3-1-pro`)

<!-- progression:start -->
![Agnes-3.1-Pro single-stream decode went from 13.45 to 29.61 tokens per second, Dec 31, 2026.](../../../docs/progression/Quat3rnion/agnes-3-1-pro-decode-c1.svg)

![Agnes-3.1-Pro aggregate decode went from 23.15 to 48.41 tokens per second, Dec 31, 2026 – Jan 1, 2027.](../../../docs/progression/Quat3rnion/agnes-3-1-pro-decode.svg)

![Agnes-3.1-Pro prefill at 32k went from 149.71 to 1,032.2 tokens per second, Dec 31, 2026 – Jan 1, 2027.](../../../docs/progression/Quat3rnion/agnes-3-1-pro-prefill.svg)
<!-- progression:end -->

AMD Loom 0.3.0 program package for [`Agnes-AI/Agnes-3.1-Pro`](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) on AMD Strix Halo (`gfx1151`, 128 GB UMA) running under stock `ghcr.io/peonist-ai/halogen-flash-server:0.27.1` with no memory wrapper.

## Architecture Summary

- **56 layers (`48` unique weight layers):** `42` Gated DeltaNet + `14` Query-Sparse Attention layers at indices `3, 7, ..., 55`, hidden size `2560`, 4-stream gated Manifold Hyper-Connections (`mHC4`). Middle-loop layers `24..27` and `28..31` are byte-identical copies of layers `20..23`, so all 276 duplicate tensors are stripped on disk (`-10.73 GB`) and reused directly at runtime in Loom IR.
- **Fine-grained MoE:** `512` routed experts, top-`10` active, `intermediate = 640`, plus 1 sigmoid-gated shared expert per layer.
- **Disk-backed Layer-1 PLE n-gram table** (`ple_layer_ids = [2]` -> layer 1): `16` heads (8 bigram + 8 trigram), `320,001,536 x 160` BF16 (`102.40 GB`) split across 4 safetensors files (`ple_ngram_{0..3}.safetensors`) and streamed directly from NVMe via 4-way `experimental.hal.file.read_indirect` with `0 GB` GPU RAM residency.
- **Native 6-gram + hybrid W4/FP8 DFlash2 + DSpark confidence-gated speculative decoding (`draft_depth = 3`, configurable `0..7`):** Quantizes [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (`1.21 GB` BF16 -> **`536 MB`** `parameter/dflash.safetensors`, `-670 MB` RAM) using `W4-N16K16` (`q/o/gate/up/down` with zero-LDS 8-token `@agnes_df_w4_gemm_t8`) + `FP8-blk64` (`fc/k/v/conv/hidden_proj`) + `BF16` codebooks/norms, with tap layers remapped from `[5, 15, 25, 35, 45]` to `[5, 15, 33, 43, 53]` to skip past the repeated `20..23` block loop. DSpark-style cumulative top-16 softmax confidence gating (`tau_c1 = 0.25`, `tau_c2 = 0.45`, `tau_c4 = 0.75`) trims low-confidence tail draft tokens before verification, and buffer-indirect dynamic verify kernels (`@agnes_w4_gemm_t4_dyn`, `@agnes_fp8_blk64_gemm_t4_dyn`, `@agnes_moe_w4_gemv_dyn`) skip pruned tokens in both dense and MoE paths.
- **Native Qwen3.8 Vision Projector (`services.chat.components.image` v1) + 3D Interleaved mRoPE `[11, 11, 10]`:** Runs GPU bicubic resize, 27-block ViT (`1152` hidden, `16` heads, patch `16`, `2x2` spatial merger -> `2560`) in lossless BF16/F32 (`parameter/vision.safetensors`, `865.51 MiB` / `0.91 GB`) up to `4096x4096` (`1,024` merged visual tokens per image). Text prefill/decode injects projected image embeddings directly into the 4-stream `mHC4` residual and caches `(pos_t, pos_h, pos_w)` in shared paged Region 2 (`16 B/pos`) so QSA Indexer retrieval and RAM/disk prefix caching preserve exact 3D spatial positions across long contexts.
- **Native Qwen3-style chat template, reasoning effort (`none`/`low`/`medium`/`high`/`xhigh`/`max`), and XML tool calling** via host `tools.parse_xml`.

## Quantization Recipe (67.81 GB Total Resident)

Uses NemoChonk **`W4-N16K16`** (`Sylvester H_128` + 5-point MSE INT4 `[-7, 7]`) driving 1-wave 64-bit `vector.dot8i4<s4s4>` decode GEMV, zero-LDS 4-token register-tiled dynamic verify GEMM (`2 <= T < 16`), and `v_wmma_i32_16x16x16_iu4` (`W4A4` / `W4A8`) prefill GEMM from a single weight layout, paired with surgical `FP8-blk64` on residual-injecting output projections and `lm_head`:

| Component | Format | Bits/Weight | Prefill / Verify / Decode Path | Resident Size |
|---|---|---:|---|---:|
| Routed MoE (`48 unique L x 512E`; `l24..31` loop `l20..23`) | NemoChonk `W4-N16K16` (`gu` `G=256`, `dn` `G=128`) | 4.0625 / 4.125 | `iu4` WMMA (`T>=64`) / dynamic unpadded `dot8i4` GEMV (`T<64`) | 61.66 GB |
| Dense Inputs (`GDN.qkv/z`, `QSA.q/k/v`, `shared.gu`) | NemoChonk `W4-N16K16` (`G=256`) | 4.0625 | `iu4` WMMA (`T>=16`) / dynamic zero-LDS `t4_dyn` (`2..15`) / `dot8i4` (`T=1`) | 1.19 GB |
| Residual Outputs, `mHC4`, `QSA.iqk`, `L1 PLE`, `lm_head` | 1D row-wise block-64 `FP8 E4M3FN` (`F16` scales) | 8.25 | FP16 WMMA (`T>=16`) / dynamic exact-FP32 `t4_dyn` (`2..15`) / GEMV (`T=1`) | 2.13 GB |
| Embeddings, routers, gates, norms, conv1d | Lossless `BF16` / `F32` | 16 / 32 | Native BF16 WMMA / zero-LDS `t4` / 16B-load GEMV | 1.39 GB |
| Speculative Drafter (`parameter/dflash.safetensors`) | Hybrid `W4-N16K16` (`q/o/mlp`) + `FP8-blk64` (`fc/kv/conv`) + `BF16` | ~7.11 avg | Zero-LDS 8-tok `t8` W4 propose + FP8 WMMA warm + DSpark gating | 0.54 GB |
| Vision Projector (`parameter/vision.safetensors`, 27 ViT blocks + 2x2 merger) | Lossless `BF16` weights + `F32` patch/pos/norms/biases | 16 / 32 | GPU bicubic resize + ViT WMMA + 2x2 merger (`max 1,024 tok/img`) | 0.91 GB |
| Layer-1 PLE n-gram table (`51.20B`) | Disk-backed `BF16` (`4 x 25.60 GB` shards) | 16 (disk) | 4-way `experimental.hal.file.read_indirect` | 0.00 GB |
| **Total Resident in Stock 110 GB Pool** | | | | **67.81 GB (63.16 GiB)** |

Leaves **+42.19 GB** free in stock Halogen's `110,000,000,000`-byte pool from a single Hugging Face repository for 4 concurrent sessions, 2 prefix-cache pins (`179.9 MB` recurrent + DFlash2 carry state per pin), scratch, and elastic paged Q8_0 KV + BF16 Indexer key + Region 2 3D mRoPE cache (`18,832 B/pos` -> >2M KV tokens capacity).

## Measured Performance & Live Quality Gate (`gfx1151`, `halogen-flash-server:0.27.1`)

On a 70 W ROG Flow Z13, [PR #73](https://github.com/peonist-ai/textiles/pull/73) with the optional seven-proposal Dyluhn drafter reached **1,791.3 tok/s** over three uncached 32K prompts. BetterBench measured **39.41 tok/s** weighted single-stream decode over 20 passes and **42.49 tok/s** total with four streams. The results below cover the earlier 4K path.

- **Live GPU Quality Gate vs Exact 56-Layer PyTorch BF16 Reference (`HALOGEN_LOOM_LOGPROBS=1`, opt-in; default `llm.logits = false`):**
  - Held-out prose/code/math (`413` steps): `PPL 2.4858 -> 2.4748` (**`ΔPPL = -0.443%`**), **Top-1 `92.74%`**, **Top-5 `99.52%`**, top-16 KL median **`0.01270`** / mean **`0.07716`** / p95 **`0.32300`**.
  - Chat prompts (`328` steps): `PPL 5.5247 -> 5.0832` (**`ΔPPL = -7.992%`**), **Top-1 `91.46%`**, **Top-5 `98.17%`**, top-16 KL median **`0.01107`** / mean **`0.13353`** / p95 **`0.64371`**.
  - Paired Class-C StrideKV (`s = 4`, `pos >= 2048` only) vs exact `s = 1` on `4,310`-token prompts: **`4/4` first-token Top-1** (mean KL `0.0359`), `92.73%` Top-1, **`100.0%` Top-5**, median KL **`0.00148`**, `4/4` needles exact up to 32K.
  - End-to-end tool-calling evals: **Tool Eval `98%`** (`69/69`, `0` errors), **Hard Mode `89%`** (`28/28`, `0` errors).
- **Decode Throughput (`HALOGEN_KV_SLOTS=4`, `context_capacity=131072`, `prefill_capacity=4096`, `draft_depth=3`, stock `110 GB` pool, `0` AMDGPU kernel page faults):**
  - **20-pass BetterBench `26.12.1.1` (`160/160` decode + `192/192` concurrency, `0` errors):** weighted single-stream **`31.12 tok/s`** (`32.07` 160-run median; `code 31.83`, `file_edit 34.65`, `json 36.34`, `math 36.23`, `summarization 32.24`, `reasoning 27.57`, `chat 26.23`, `prose 26.13`); concurrency aggregate **`29.70`** (1c), **`41.05`** (2c), **`44.76`** (4c), **`45.20 tok/s`** (8c).
  - Verify-suite decode (`d=3`): `C=1` dense prose **`30.07 tok/s`** (`+123.6%` vs DualPerm-4b `13.45 tok/s`); `C=4` aggregate (`4 x 192 = 768` tok) **`48.41 tok/s`** (`+109.1%` vs DualPerm-4b `23.15 tok/s`).
- **Cold Prefill + Long-Context Needle Retrieval (5-Tier Prefill Pipeline: WMMA QSA, Chunked WY GDN, Fast FP8 + Fused mHC4, `BM=64` MoE + Fused Inject/Norm + 4K Chunks, StrideKV `s=4`):**
  - Verify suite (`cached = 0`, 4/4 needles exact): `5,592` tok (`4K`) **`945.4 tok/s`** (`SAPPHIRE-4091`), `10,862` tok (`8K`) **`960.4 tok/s`** (`COBALT-8274`), `21,464` tok (`16K`) **`1,039.7 tok/s`** (`GRANITE-1635`), `42,607` tok (`32K`) **`1,032.2 tok/s`** (**`+107.1%` / `2.07x`** vs PR #70 `498.5`, `6.89x` vs DualPerm-4b `149.7`; `41.61 s` vs `85.5 s`; `OBSIDIAN-3298`).
  - BetterBench `26.12.1.1` prefill sweep (cold-adjusted excluding the 277-tok default system prompt): `2K` `752.5`, `8K` **`1,013.1`**, `16K` **`1,056.5`**, `32K` **`1,049.4`**, `64K` (`47,342` tok) **`1,061.3 tok/s`** (`1,047.83` median).
- **Multimodal Vision Verification & Weight-Source A/B (`halogen-flash-server:0.27.1`, `HALOGEN_KV_SLOTS=4` and `2`, `0` AMDGPU page faults):**
  - Comparing `Agnes-AI/Agnes-3.1-Pro` native visual weights against `peonist-ai/halogen-qwen3.8-flash-next/qwen38-flash-next-vision.hgn` (`956cc8e9`) showed `329/334` packed tensors are byte-identical and only 5 `visual.merger.*` tensors differ slightly (Agnes fine-tuning). Both arms passed all 9 live GPU checks (shape/color, multi-shape layout, OCR `QUARTZ-7492`, bar chart, multi-image arithmetic `14 + 28 = 42`, multi-turn RAM prefix-cached image follow-up `414/452` cached, `4,485`-tok long-context Region 2 3D mRoPE indexer retrieval, benchmark chart inspection, and XML tool calling); `Agnes-3.1-Pro` native visual weights are published in `parameter/vision.safetensors` (`packing/pack_vision.py` supports both `--src` and `--hgn`).
- **Prefix & Disk Cache Parity (`HALOGEN_CACHE_DIR=/cache`):**
  - `11,978`-token prompt with vision + Region 2 mRoPE enabled: cold `11.54 s` (`1,038 tok/s`, SHA-256 `0ef962215cc05578`) -> warm RAM hit `0.28 s` (`11,971/11,978` cached, exact SHA-256) -> full container restart disk restore `5.11 s` (`11,971/11,978` cached, exact SHA-256 parity).
  - Baseline `7,582`-token prompt on `2005cbd`: cold `7.98 s` -> warm RAM hit **`0.46 s`** (`7,575/7,582` cached, exact SHA-256 `6b07ea8a7fc196cd`) -> 2-lane concurrent replay PASS -> full container restart disk restore **`57 ms`** (`308.2 MiB`, exact SHA-256 parity).

## Prepared Weights

- **Single weights-only repo (target + quantized DFlash2 + vision projector):** [`Quat3rnion/Agnes-3.1-Pro-Halogen-Loom`](https://huggingface.co/Quat3rnion/Agnes-3.1-Pro-Halogen-Loom) (`87bc58b379be48aae7072ecf9f6c41ca7cd52a12`, `170.22 GB` total across 16 `parameter/*.safetensors` / `67.81 GB` resident)
- **Upstream target checkpoint:** [`Agnes-AI/Agnes-3.1-Pro`](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) (`dee00f89ec797912d6edc350e737b75887aa23d1`, Qwen Community License 1.0)
- **Upstream DFlash2 drafter:** [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (`99c1a314258760758f7a3a0a40172da1029d7289`, Apache-2.0)

## Reproduction

For single-stream decoding, the [optional Dyluhn recipe](packing/README.md#optional-dyluhn-drafter) builds a separate package with up to seven proposals. The prepared three-proposal default was faster with four simultaneous requests on our test machine.

See [`packing/README.md`](packing/README.md) to regenerate `program/llm.loom` and repack target + DFlash2 weights from the pinned upstream checkpoints.
