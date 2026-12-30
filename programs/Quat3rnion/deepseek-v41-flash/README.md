# DeepSeek-V4.1-Flash-1214 (SelfSynth-V4 + W4-N16K16 v2 + DSpark)

<!-- progression:start -->
![DeepSeek-V4.1-Flash single-stream decode went from 20.0 to 34.28 tokens per second, Dec 23–26, 2026.](../../../docs/progression/Quat3rnion/deepseek-v41-flash-decode.svg)

![DeepSeek-V4.1-Flash 4-client aggregate decode went from 31.94 to 46.69 tokens per second, Dec 25–26, 2026.](../../../docs/progression/Quat3rnion/deepseek-v41-flash-concurrency.svg)

![DeepSeek-V4.1-Flash prefill at 16k went from 313.5 to 1,173 tokens per second, Dec 24–26, 2026.](../../../docs/progression/Quat3rnion/deepseek-v41-flash-prefill.svg)
<!-- progression:end -->

Loom 0.3.0 program package targeting [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
on AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GiB unified RAM), consuming the prepared mixed-precision checkpoint [`Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom/tree/a5dd142ff2147f9f6be6c46712a6d1ba30030b89).

> **Note:** Earlier VQ13-INT8 + VQ12 weights remain available at `Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom`. The earlier `Q4_K`-dense SelfSynth layout remains at commit `513032609101685571c42d0013234e27f24f2fd8` in the SelfSynth HF repo history.

## Architecture

- **Target trunk (40 layers, `hidden=5120`, 4-stream Hyper-Connections with 20-iter Sinkhorn):**
  - **Layers `0..39` routed MoE (`384` experts, top-6, `inter=2304`, SwiGLU clamp 10):** **SelfSynth-V4** 4D phi_4 procedural bitshift trellis (`0 B` disk codebook, zero WHT launches), calibrated with RAW Block-128 GPTQ (`damp=1.0`) + diagonal-Hessian-weighted Viterbi (`HV-Viterbi`) on 2,048 real 40-layer activations.
    - `L0-19`, `L28-39`: **1.50b-V4** (`R=6`).
    - `L20-27`: **1.25b-V4** (`R=5`).
  - **Attention (`64` Q heads, `head_dim=512`, Q-LoRA `1280`, 8-group Out-A/B `1024`, sliding window `128`, C2/C1 compressed KV in FP4-E4M3, 32-head top-512 DSA indexer in FP4-E8M0 + layer-20 top-2048x8 candidate blocks, sinks, forward + inverse YaRN RoPE) & shared MoE:**
    - `attn_q_b` and `ffn_{gate,up,down}_shexp`: **1st-gen FP8 `W4-N16K16-MSE`** (`19.61 dB` true SNR) with **`W4A4-HiLo`** WMMA execution (`-170 MB` vs `Q4_K`).
    - `attn_output_a/b` and remaining dense projections, embedding, and LM head: **`Q4_K`**. Keeping `attn_output_a/b` in `Q4_K` eliminated all greedy `<think>` repetition loops seen in v1 (`tools` `87 -> 91`).
  - **Router:** wave32 `sqrtsoftplus` + bias (scale `1.5`).
- **DSpark / MTP drafter (`draft_depth=5`, 3 towers, 5-token draft block, noise token `128799`, `128` experts top-3):**
  - Merged `parameter/mtp_dspark_merged.safetensors` (`2.55 GB`, Q4_K + VQ12 + BF16), rank-256 Markov bigram chain + `5376`-dim confidence head, GPU-native confidence-gated dynamic draft pruning, exact 6-gram carry-ring fast path, and default full 129,280 vocabulary (`llm.logits=false`).
- **Disk-backed Engram (layers `1` & `14`):**
  - On-demand file-indirect reads (`experimental.hal.file.read_indirect`) from `parameter/engram_1.safetensors` and `parameter/engram_14.safetensors` (`2 x 94.4 GiB` on disk, **not** loaded resident in RAM), 2-way overlapped `stage_rows_pair` I/O, `Q4_K` `engram_wkv`, and RMS-normalized Q/K gated residual add.
- **Official DeepSeek-V4.1-Flash chat & DSML protocol (`program/control.loom`):**
  - Package-native chat rendering matching the upstream `chat_template.jinja`: `<｜System｜>Reasoning Effort: {50|75|100}` thinking toggle (`reasoning_effort: "none"` / `enable_thinking: false` for chat mode), streaming `<think>...</think>` separation, consecutive `user`/`tool` turn merging, and `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool calling and parsing.

## Memory & Runtime Notes

- **Resident GPU weights (`~106.1 GB`):** `98.83 GB` SelfSynth-V4 MoE (`L0..39`, 100% RAM-resident with zero NVMe MoE streaming) + `3.95 GB` dense + `0.75 GB` IO + `2.55 GB` merged DSpark MTP. Fits inside stock `halogen-flash-server:0.26.0`'s default `110,000,000,000`-byte pool with **no launcher wrapper or memory override**.
- **On-demand disk-backed tables:** The two `94.4 GiB` Engram tables (`parameter/engram_1.safetensors`, `parameter/engram_14.safetensors`) stay disk-backed via 2-way concurrent `read_indirect`.
- **Default preset (`chat`):** `rows=4`, `max_sessions=4`, `context_capacity=65536`, `prefill_capacity=2048`, `prefix_cache_capacity=2`, `session_cache_capacity=0`, `draft_depth=5`, `llm.logits=false`.
- **Startup & caching (verified on stock `halogen-flash-server:0.26.0`):**
  - Ready in `4.4 s` (`rows 4, context 65536, prefix cache on, sessions 4; compiled for 4`).
  - RAM prefix cache hit (`5241/5243` tokens, `5.35s -> 0.36s`, exact SHA-256 parity).
  - 2-lane concurrent replay (`5241/5243` cached both lanes, `0.60s`, exact SHA-256 parity).
  - Full container restart disk restore (`HALOGEN_CACHE_DIR=/cache`, `5241/5243` tokens / `28.5 MiB` restored in `5 ms`, `cache_hits_total=1`, `cache_misses_total=0`, `83,447,204 B` disk tier, exact SHA-256 parity).
- **Package-native mode:** Omit `tokenizer_config.json` from the served checkpoint directory (keep `tokenizer.json` from this folder) so `halogen-flash-server` delegates chat, reasoning, and DSML tool formatting to `program/control.loom`.

## Measured Performance (`gfx1151`, 128 GiB, stock `halogen-flash-server:0.26.0`)

| Metric | Value | Notes |
|---|---:|---|
| Prefill (`2K / 4K / 8K / 12K`) | **894.3 / 1,008.3 / 1,117.1 / 1,166.8 tok/s** | `d=5`, `p2048`, `W4-N16K16-MSE` + `W4A4-HiLo` on `q_b+shexp` |
| Decode (`d=5` DSpark) | **28.74 tok/s mean** (`32.44` coding / `25.81` reasoning / `27.98` prose) | Full 129,280 vocab, `1K` PF `837.4 tok/s` |
| Quality vs `Q4_K` dense (80-step Top-20) | `GT_PPL = 16.050` (`-2.06%`), Top-1 `88.8%`, Top-5 `100.0%` | `KL med = 0.0284 / mean = 0.0407 / p95 = 0.1279` |
| `bench.quaternion.sh` Phase 1 (`HALOGEN_KV_SLOTS=4`) | **`tools = 91`** (`+9` vs `ds41-vq13` `82`, 0 loops), **`hard = 84`** (tied #1) | `completion_rate >= 98.6%`, `0` errors |

## Weight Preparation

Pre-packed weights are published at [`Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom/tree/a5dd142ff2147f9f6be6c46712a6d1ba30030b89) (weights, `LICENSE`, and `README.md` only).

Format specifications and study data live under [`formats/`](../../../formats/) (`DEEPSEEK_V41_STUDY.md`, `w4-n16k16.md`, `dualperm-selfsynth.md`). Live evaluation scorecards are tracked at [bench.quaternion.sh/deepseek-v41-flash](https://bench.quaternion.sh/deepseek-v41-flash).
