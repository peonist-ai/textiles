# DeepSeek-V4.1-Flash-1214 (VQ13-INT8 + VQ12 + DSpark)

Loom 0.3.0 program package targeting [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
on AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GiB unified RAM), consuming the prepared mixed-precision checkpoint [`Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom).

## Architecture

- **Target trunk (40 layers, `hidden=5120`, 4-stream Hyper-Connections with 20-iter Sinkhorn):**
  - **Layers `0..13` routed MoE (`384` experts, top-6, `inter=2304`, SwiGLU clamp 10):** **VQ13-INT8** (`8192×8` shared INT8 codebook + 13-bit split-stream indices + F16 row gains, `ds41_vq13_i8_lds_{gate_up,down}_{dec,mt,wmma*}`).
  - **Layers `14..39` routed MoE (`384` experts, top-6):** **VQ12** (`4096×8` shared F16 codebook + 12-bit packed indices + F16 row gains, `ds41_vq12_{gate_up,down}_{dec,mt,wmma*}`).
  - **Attention (`64` Q heads, `head_dim=512`, Q-LoRA `1280`, 8-group Out-A/B `1024`, sliding window `128`, C2/C1 compressed KV in FP4-E4M3, 32-head top-512 DSA indexer in FP4-E8M0 + layer-20 top-2048×8 candidate blocks, sinks, forward + inverse YaRN RoPE), shared MoE, embedding, and LM head:** **Q4_K** (`ds41_gemv_q4k*`, `ds41_gemm_q4k_wmma*`, `ds41_embed_q4k_hc4`).
  - **Router:** wave32 `sqrtsoftplus` + bias (`ds41_router_sqrtsoftplus`, scale `1.5`).
  - **Prefill & decode optimizations:** Wave32 WMMA (`f16`/`bf16`), compact routed MoE buckets, Split-13 VQ13 unpack, multi-token decode/verify kernels (`T <= 4`), and Bounded Decoder Replay for chunked prefill up to `prefill_capacity=2048`.
- **DSpark / MTP drafter (`draft_depth=3`, 3 towers, 5-token draft block, noise token `128799`, `128` experts top-3):**
  - **Q4_K** attention, shared MoE, and `main_proj` (converted from upstream `FP8_32X32` GGUF tensors by `packing/pack_v41.py`), **VQ12** routed MoE, non-causal raw-KV attention, rank-256 Markov bigram chain + `5376`-dim confidence head.
- **Disk-backed Engram (layers `1` & `14`):**
  - On-demand file-indirect reads (`experimental.hal.file.read_indirect`) from `parameter/engram_1.safetensors` and `parameter/engram_14.safetensors` (`2 × 94.4 GiB` on disk, **not** loaded resident in RAM), 2-way overlapped `stage_rows_pair` I/O, **Q4_K** `engram_wkv` (converted from upstream `FP8_32X32` by `packing/pack_v41.py`), and RMS-normalized Q/K gated residual add.
- **Official DeepSeek-V4.1-Flash chat & DSML protocol (`program/control.loom`):**
  - Package-native chat rendering matching the upstream `chat_template.jinja`: `<｜System｜>Reasoning Effort: {50|75|100}` thinking toggle (`reasoning_effort: "none"` / `enable_thinking: false` for chat mode), streaming `<think>...</think>` separation, consecutive `user`/`tool` turn merging, and `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool calling and parsing.

## Memory & Runtime Notes

- **Resident GPU weights (`105.44 GB` / `98.20 GiB`):** `105,436,349,064` bytes across `io`, `dense`, `routed_1mad13_{00_06,07_13}`, `routed_vq12_{14_26,27_39}` (layers `14..36`), and `mtp` (`102.42 GB` without `mtp`), leaving **`4.56 GB`** of elastic headroom inside stock `halogen-flash-server:0.24.2`'s default `110,000,000,000`-byte (`102.45 GiB`) `--memory_bytes` pool — **no launcher wrapper or memory override required**.
- **On-demand streamed tensors:**
  - `blk.{37,38,39}.moe.{gate,up,down}.indices` (`7.644 GB`) are read on demand per active expert (<=64-expert micro-batches) via 3-way concurrent `experimental.hal.file.read_indirect` into reusable `host_storage` staging buffers (`3 × 141.6 MB`).
  - The two `94.4 GiB` Engram tables (`blk.{1,14}.engram_rows`) stay disk-backed via 2-way concurrent `read_indirect`.
- **Default preset (`chat`):** `rows=4`, `max_sessions=4`, `context_capacity=65536`, `prefill_capacity=2048`, `prefix_cache_capacity=2`, `draft_depth=3`. Also verified with `HALOGEN_KV_SLOTS=2`.
- **Package-native mode:** Omit `tokenizer_config.json` from the served checkpoint directory (keep `tokenizer.json` from this folder) so `halogen-flash-server` delegates chat, reasoning, and DSML tool formatting to `program/control.loom`.

## Measured Performance (`gfx1151`, 128 GiB, stock `halogen-flash-server:0.24.2`)

| Context / Workload | Preset | Prefill | Decode | Notes |
|---|---|---:|---:|---|
| Short (prose / code / math) | `d=0, p2048` | — | **22.48–22.56 tok/s** (avg **22.52 tok/s**) | Stock `110 GB` pool, streamed L37–39 |
| 12.8K (12,761 tok) | `d=0, p2048` | **1,117.8 tok/s** (11.42 s end-to-end) | — | NIAH PASS (`NEBULA-8842`) |
| DSpark `d=3` (prose / code / math) | `d=3, p2048` | — | **23.26–36.12 tok/s** (avg **30.36 tok/s**) | Stock `110 GB` pool, sampling + prefix/disk cache + DSML tools PASS |

## Weight Preparation

Pre-packed weights are published at [`Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-VQ13-VQ12-Halogen-Loom).
To rebuild locally from the pinned 40-part VQ GGUF ([`Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF`](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF/tree/bf762e520282a34c64be67432441b00fc9a6ed16)) and upstream Engram shards ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)), first assemble and verify the GGUF checksum, then copy this package folder into a fresh destination directory so `model.json`, `llm_config.json`, `weights.loom`, `tokenizer.json`, and `program/` are present alongside `parameter/`:

```sh
# 1. Assemble the 40 split parts and verify the SHA-256 checksum
cat /path/to/DeepSeek-V4.1-Flash-1214-VQ-GGUF/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf.part* \
  > /path/to/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf
echo "31d308793d7cc31f5f9ea7c65cd9c1014cd18cd065461dced917b4f87255bc82  /path/to/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf" \
  | sha256sum -c -

# 2. Pack into a fresh copy of this program folder (converts FP8_32X32 projections to Q4_K)
cp -a programs/Quat3rnion/deepseek-v41-flash /path/to/served-copy
python3 /path/to/served-copy/packing/pack_v41.py \
  /path/to/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf \
  /path/to/served-copy --engram-source /path/to/deepseek-v4.1-flash-1214
```

Live evaluation scorecards are tracked at [bench.quaternion.sh/deepseek-v41-flash](https://bench.quaternion.sh/deepseek-v41-flash).
