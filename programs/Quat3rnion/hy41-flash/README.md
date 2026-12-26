# Hy4.1-Flash (INT4-g128 + Q4_0 + LDS12-HT5 + Pre-Tiled BF16 + DFly2.1 + Engram)

Loom 0.3.0 program package targeting `tencent/Hy4.1-flash`
(`0db369642c550cab91645d0c4a6bc1739da2ac0c`) and its official calibrated
`tencent/Hy4.1-flash-INT4` quantization (`2e1120e7a523a05f1092f066e565e0b55c6e887b`),
including a hybrid **6-gram + Q4_0 DFly2.1** block-parallel speculative drafter
(`draft_depth=7`, NemoChonk-style `P_cum` softmax gating + compacted dynamic-`nlive` verify), optimized for AMD Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs,
~215 GB/s unified memory, 54.3 TF/s sustained / 58.1 TF/s boost BF16/FP16 WMMA peak).

## Architecture & Quantization

- **Language backbone (42 layers, `hidden=3072`, `vocab=120832`, 4-stream BF16 iHC):**
  - **12 DSA layers** (`0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41`): 32 heads,
    MLA (`q_lora=1024`, `kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`),
    learnable attention sinks, RoPE base `10,000,000`, and gated compressed IndexPool
    (ratio-4 pooling retiring to `slot0+3` for speculation safety, 128-point WHT + E4M3FN
    quantization, top-511 group recall = 2,048 tokens) in Loom's 64-position paged KV cache
    (`1,408 B/pos/layer`).
  - **30 SWA layers**: 64 heads, MLA with 512-token causal sliding window (`window_size=[511, 0]`),
    RoPE base `10,000`, stored in speculation-safe 528-slot per-row recurrent rings
    (512 window + 16 rollback headroom).
  - **Dual-representation dense & attention weights (`dense.safetensors` `3.6 GiB` decode + `dense_pf.safetensors` `12.0 GiB` prefill):**
    - **Decode / verify (`T <= 16`)**: Quality-verified **`Q4_0` + `LDS12-HT5`** mix (`-2.99 GB/tok` vs FP8):
      - `Q4_0` (group-32, F16 scales) on `blk.1..41` `attn_q_b`, `attn_gate`, `attn_o`, `sh_gate`/`sh_up`/`sh_down`, and `lm_head` (`io.safetensors`, `909 MiB`).
      - **Exact-Viterbi 12-bit LDS-LUT Hadamard-Transform Trellis (`LDS12-HT5`, `5.0 bpw`, `28.19 dB` overall SNR, `-507.2 MB/tok` vs FP8)** replacing ALL 5 remaining 8-bit (`FP8`) hot decode weight families (`attn_kv_b` split into `kv_b_k` WHT64 + `kv_b_v` WHT128, `routed_down`/`routed_up`, `blk.0.*`, `attn_q_a`, `idx_q`, and Engram `v`/`k` projections), using a shared 4,096-entry exact inverse-CDF `N(0,1)` Gaussian codebook in LDS (`16 KB` f32 for GEMV/MLA, `8 KB` f16 for WMMA16), shared `su128`/`su64` WHT signs, and L2-optimal per-row `F32` scales.
      - BF16/F32 on `attn_kv_a`, `router_w`, `idx_k`, `idx_head_w`, iHC gates, and RMSNorm weights.
    - **Prefill (`T >= 17`, `prefill_capacity=8192`)**: Pre-tiled `n16` BF16 weights (`dense_pf.safetensors`)
      with fused zero-roundtrip BF16/F16 pipelines (`46.2 TF/s` 8-wave double-buffered LDS BF16 GEMMs,
      direct BF16/F16 outputs, fused iHC/RMSNorm/SwiGLU/MoE-reduce `%xp_buf` packers, fused post-norm +
      next-sublayer iHC gate updates, runtime `hdr[0]==1` WMMA DSA indexer, and zero-shuffle `v8a_hm_qbf`
      head-major BF16 MLA) hitting **`>1,000 tok/s` across 4K, 8K, 16K, and 24K contexts**.
  - **Layers 1..41 LatentMoE (512 routed experts, top-16, latent/inter `1536`, sigmoid + bias router, scale `3.998`, SwiGLU clamp `10.0`)**:
    Coalesced tile-major symmetric group-128 **INT4** packed weights + BF16 scales (`74 GiB` across 4 shards, `4.125 BPW`).
  - **4 File-Backed Engram Layers (`1, 11, 21, 31`)**:
    Bigram + trigram 16-head hash lookup (`96` BF16 dims = `192 B/row`) read directly from
    local safetensors via Loom `experimental.hal.file.read_indirect` (`118.02 GiB` on disk,
    `0 GiB` resident RAM), with speculative prefix history commit inside `@llm_verify`.
  - **Hybrid 6-gram + Q4_0 DFly2.1 Speculative Drafter (`dfly.safetensors`, `683 MiB`, default `draft_depth=7`)**:
    - 65,536-token rolling history ring inside per-row carry state (`274,432 B/row`, prefix-cache safe).
    - **6-gram-only proposer (`@hy41_ngram_propose_s6`)**: proposes up to 7 tokens on `p1` (and lane-capped on `p2`/`p4`) in `<20 µs`, eliminating noisy 4-gram false positives and skipping DFly2 weights entirely on hits.
    - **Calibrated Q4_0 DFly2.1 (`@hy41_dfly_select_slot_s6`)**: 5 Gated-MLA + SwiGLU layers reusing target DSA KV layers `[25, 29, 33, 37, 41]`, `fuse012` MTP fusion, Q4_0 `dfly.lm_head`, rank-128 INT4-g128 `logit_correction`, lane-aware draft depth (`p1: K=4`, `p2/p4: K=2`), exact full-vocab softmax `P_cum >= 0.80` cumulative confidence gating, and pre-verify pruning (`p0_thresh=0.45`, `emit_thresh=0.65`) so low-probability guesses are dropped before invoking 512-expert MoE verification.
  - **Total resident weights**: `91.2 GiB` (including `12.0 GiB` pre-tiled BF16 prefill shard and `683 MiB` Q4_0 DFly2.1 draft head; `~6.45 GB/tok` active decode traffic at `T=1`).

## Kernel Optimizations (`gfx1151`, 40 CUs, ~215 GB/s DRAM, 54.3 TF/s BF16 Peak)

- **Prefill (`T = 17..8192`, `prefill_capacity=8192`):**
  - `hy41_gemm_bf16_lds_8w_k32_{bf16,f16,hm_bf16,hm_f16}`: 8-wave `K=32` double-buffered LDS BF16 GEMM hitting **`46.2 TF/s`** (**85% of `gfx1151` sustained BF16 silicon peak**), writing direct BF16 outputs (halving activation traffic across 253 GEMMs), head-major `[H, T, 256]` BF16 for `attn_q_b` (eliminating `gated_buf` in prefill, `-1.07 GB` RAM at 8K), and F16 `lat_buf` (`25.2 MB`, fitting inside `32 MB` MALL at 8K) for `routed_down`.
  - `hy41_gemm_bf16_lds_rm64`: 8-wave double-buffered LDS row-major BF16 GEMM for `attn_kv_a`, `router_w`, `idx_k` (5.77× faster, zero repacking).
  - **Runtime `hdr[0]==1` WMMA DSA Indexer**: `@hy41_dsa_pack_k_pf` -> `@hy41_dsa_score_wmma_pf` -> `@hy41_dsa_topk511_pf` (radix top-511) with `@hy41_dsa_select_multi` fallback (`26.1×` faster at 16K: `2,034 -> 77.8 ms`/4K chunk).
  - **0-ULP Head-Major BF16 MLA (`v8a_hm_qbf`)**: 1-WG/tok LDS-cached cos/sin `@hy41_mla_rope_hm_bf16` (`4.64×` faster, in-place BF16 RoPE) -> `@hy41_mla_absorb_bf16_hm_{64,32}` -> zero-spill `28 KB` LDS-Q `O^T = V^T @ P^T` `@hy41_mla_attn_{swa,dsa}_wmma_v8a_hm_qbf` (`%all_in_cur` hoisted + last-tile peel) -> fused `@hy41_mla_expand_pack_bf16_hm_{64,32}`.
  - **Fused Zero-Roundtrip BF16/F16 Pipeline**: `@hy41_hc_reduce_rmsnorm_pack_bf16` (eliminates 84 `pack_x` + 74 `x_buf` writes), `@hy41_rms_norm_pack_1024_bf16` (-42 `pack_x`), `@hy41_swiglu_pack_bf16` (-42 `pack_x`), `@hy41_moe_weighted_reduce_pack_bf16` (-41 `pack_x`), and `@hy41_post_norm_hc_post_next_gates_bf16` (updates BF16 streams and computes next sub-layer's 8 iHC gates in registers, eliminating 79 `hc_gates` launches & `31.6 GB` of `streams` re-reads at 16K).
  - **Coalesced F16-Input INT4 MoE WMMA**: `@hy41_moe_gu_wmma128_perm_f16` + `@hy41_moe_dn_wmma128_perm` (**38.4 TF/s** including INT4 dequant + SwiGLU, MALL-resident F16 `lat_buf`, zero `fptrunc`) + `command.concurrent` overlap with shared expert down-projection.
- **Decode & Speculative Verify (`T = 1..16`):**
  - `T=1..4` (`d=0` / `p4`): `16/16` `hy41_q4_gemv_mt{1,2_live,4_live}` (**`226.1 GB/s`** cold on `lm_head`), **LDS12-HT5** 8-row/WG 16 KB f32 LDS-LUT GEMV (`hy41_ht5_lds12_mt{1,2_live,4_live}` hitting `185–207 GB/s` cold, **1.51–1.61× faster than FP8**), **LDS12-HT5 MLA** (`hy41_mla_absorb_k_ht5_lds12_{v1,mt2,mt4,mt8}` **2.26× faster than FP8**, `hy41_mla_expand_v_gate_ht5_lds12_{v1,mt2,mt4,mt8}` **1.22× faster**), **4 fused WHT128/WHT64 producers** (`hy41_hc_reduce_rmsnorm_wht128_bf16`, `hy41_mla_rope_wht64`, `hy41_mla_splitk_merge_wht128`, `hy41_moe_merge_v2_wht128`) eliminating **209 of 227** WHT launches/token, coalesced zero-LDS INT4 MoE `hy41_moe_{gu,dn}_c_v4` (**`224 GB/s`**), and **Split-K Flash-Decoding** (`hy41_mla_attn_swa_splitk_dec` 8 splits = **2.15×**, `hy41_mla_attn_dsa_splitk_dec` 16 splits = **4.44×** at long context).
  - `T=1..32` (`d=7` compacted dynamic-`nlive` verify inside `@llm_verify`):
    - `@hy41_compact_verify` packs all live tokens across active spans contiguously into `[0..nlive-1]` (preserving per-span order for SWA), keeping `p4 d=7` (`T=32`) on the fast decode/verify path instead of falling back to BF16 prefill.
    - Per-16-token-tile hybrid dispatch based on compacted `desc[t_base + 4, 3]`:
      - **`nlive = 1..4` in tile**: zero-LDS 16/16 `hy41_q4_gemv_adapt4_only` and 16 KB f32 LUT `hy41_ht5_lds12_adapt4_only` (true 1/2/4-token FP32 speed without WMMA overhead) + Split-K=8 SWA (`_le4`) and Split-K=16 DSA (`_le4`).
      - **`nlive = 5..16` in tile**: 100%-coalesced 64B-cacheline `f16` WMMA16 (`hy41_q4_gemm_wmma16_coal_hi5` / `_r16_hi5` and `hy41_ht5_lds12_wmma16_coal_hi5`) reading weights ONCE across up to 16 live tokens (fitting all 12 `p4 K=2` tokens in a single tile!) + `swa_wmma_v3_dec_hi5` and Split-K=4 DSA (`_hi5`).
    - Compacted `lm_head` (`@hy41_verify_build_preds_comp` + `@hy41_logit_chunks_live` + `@hy41_scatter_preds`), widened `T<=32` MoE route sorter (`@hy41_moe_route_sort4_live_t32`) + coalesced grouped MoE `hy41_moe_gu_c_grp8` (`221.7 GB/s`) / `hy41_moe_dn_c_grp4` (`218.2 GB/s`), and adaptive 1/2/4/8-token MLA/BF16 kernels (`*_adapt8`).

## Quantization Quality vs Stock `tencent/Hy4.1-flash-INT4` (`bb8879e`)

Evaluated end-to-end in `halogen-flash-server:0.24.1` across 16 diverse passages (512 exact full-vocab PPL positions, 256 exact Top-1 positions, 32 top-16 KL positions) forcing true decode-path weights (`Q4_0` `blk.1..41` + `Q4_0` `lm_head` + candidate `FP8`/`HT5`/`HT4`/`HT3`):

| Variant | Active Decode Δ | Perplexity | ΔPPL | ΔNLL | Top-1 Agreement | Top-5 Agreement | KL(`stock ‖ cand`) med / mean / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock (`bb8879e`, BF16 dense/kv_b/lm_head) | — | 76.1618 | — | — | — | — | — |
| Stage-5.3 (`d869e90`, FP8 hot layers + Q4_0) | 0 MB | 74.2471 | -2.514% | -0.02546 | 88.28% (226/256) | 96.9% (31/32) | 0.0447 / 0.5260 / 2.483 |
| **Stage-6 All-HT5 LDS12 (shipped, live GPU kernels)** | **-507.2 MB** | **75.8571** | **-0.400%** | **-0.00401** | **87.50%** (224/256) | **100.0%** (32/32) | **0.0496 / 0.4491 / 2.249** (98.13% mass) |
| Stage-6 `kv_b` HT4 + rest HT5 (LDS12, A/B rejected) | -573.3 MB | 80.3250 | +5.466% | +0.05322 | 87.50% (224/256) | 96.9% (31/32) | 0.0806 / 0.5257 / 1.876 |
| `kv_b` HT3 / `routed` HT3 (sweep rejected) | -330 / -242 MB | — | — | — | 81.25% / 84.77% | — | too lossy |

## Weight Preparation

Pre-packed Halogen Loom weights are published at
[Quat3rnion/Hy4.1-Flash-INT4-Halogen-Loom](https://huggingface.co/Quat3rnion/Hy4.1-Flash-INT4-Halogen-Loom/tree/375f37c806db3d0dad8208e1ed58a68f6361c963)
(`375f37c806db3d0dad8208e1ed58a68f6361c963`, pinned in `model.json`).

To repack locally from `tencent/Hy4.1-flash-INT4` (produces `io.safetensors`, `dense.safetensors`, `dense_pf.safetensors`, `dfly.safetensors`, coalesced tile-major `experts_*.safetensors`, and hardlinks the 4 single-tensor Engram tables), first copy this package folder into a fresh destination directory so `model.json`, `llm_config.json`, `weights.loom`, `tokenizer.json`, and `program/` are present alongside `parameter/`:

```bash
cp -a programs/Quat3rnion/hy41-flash /path/to/hy41-flash-served
python3 /path/to/hy41-flash-served/packing/pack_hy41.py \
  /path/to/Hy4.1-flash-INT4 /path/to/hy41-flash-served
```

Keep `/path/to/hy41-flash-served` on local NVMe storage so the 4 file-backed Engram shards (`engram_{1,11,21,31}.safetensors`, 126.7 GB total) have fast random reads.

## Serving with Halogen

The default `chat` preset configures `rows=4`, `max_sessions=4`, `context_capacity=65536`,
`prefill_capacity=8192`, `prefix_cache_capacity=2`, and `draft_depth=7` (hybrid 6-gram + Q4_0 DFly2.1).
Supports `HALOGEN_KV_SLOTS` in `1..4`, `reasoning_effort` (`"none"` / `"high"`), OpenAI sampling
(`temperature`, `top_p`, `top_k`, `seed`), and Hy4.1 XML tool calls.

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v /path/to/hy41-flash-served:/models/hy41-flash:ro \
  -e HALOGEN_CHECKPOINT=/models/hy41-flash \
  -e HALOGEN_LOOM_PRESET=chat -e HALOGEN_LOOM_MODE=native \
  ghcr.io/peonist-ai/halogen-flash-server:0.24.1
```

### Prefix Caching & Disk Persistence

The `chat` preset enables **two in-memory prefix checkpoints** (`prefix_cache_capacity=2`) across the 4 live lanes. Each checkpoint stores `~18.6 MB` of per-row recurrent + drafter state (`30` SWA 528-slot rings + Engram 3-token history + DFly2 DSA snapshot + `274 KB` carry) plus `16,896 B/token` of 12-layer paged DSA KV + IndexPool keys (`~118 MB` for a 5.8K prompt).

Disk caching is off by default. To persist prefix checkpoints across server restarts, create a private local directory (`mkdir -m 0700 "$CACHE"`) outside the package and pass:

```bash
-v "$CACHE:/cache:rw" -e HALOGEN_CACHE_DIR=/cache -e HALOGEN_CACHE_DISK_GIB=64
```

Check `/cache` for `entries`, `prompt_tokens_saved`, `disk.persisted`, `disk.hits`, and `disk.restore_failed`. Prompts must exceed 4,096 tokens to create a prefix checkpoint.

## Verification (`halogen-flash-server:0.24.1`, AMD Strix Halo `gfx1151`)

- **Native startup**: `rows=4`, `context=65536`, `prefill_capacity=8192`, `prefix_cache_capacity=2`, `draft_depth=7`, `call_format=hy4_xml`, `thinking=toggle` (`none`/`high`), ready in `7.4–8.0 s`. Verified with both default `HALOGEN_KV_SLOTS=4` and `HALOGEN_KV_SLOTS=2`.
- **Functional (`verify_hy41_halogen.py` — ALL 6 SUITES PASSED on live `d=7`, `prefill_capacity=8192` server)**: `reasoning_effort` `none`/`high` split (`42`), OpenAI sampling (greedy parity, 5/5 distinct seeds + repeatability, `top_k=1`), XML tool calling (`none` and `high` + multi-turn tool response), 8-client concurrency (`30..44`), mid-stream cancellation recovery, prefix-cached 1,449-token passkey retrieval (`cached_tokens=1443`, `2.03s -> 0.19s`), and exact 4K / 8K / 16K / 24K passkey retrieval (`PASSKEY-51829`).
- **Prefix & Disk Cache Retention (`HALOGEN_CACHE_DIR=/cache`, `HALOGEN_CACHE_DISK_GIB=16`)**:
  - Cold `5,832`-token passkey prompt persisted `1` disk record (`118.1 MB`, `restore_failed=0`), repeated RAM hit reused `5,826/5,832` tokens (`99.9%`) in `0.21 s` with exact SHA-256 response parity.
  - Full container restart restored from disk in **`11.58 ms`** (`118.0 MB`, `disk.hits=1`, `restore_failed=0`, `5,826/5,832` cached) with **exact bitwise SHA-256 response parity** against the cold run.
  - 4-lane concurrent prefix + disk cache (`initial`, `follow`, `mixed` with dropped reasoning on lane 3 triggering a `9.22 ms` disk restore, `intact`): **16/16 PASS** (`77,930` prompt tokens saved, `75.9%` draft acceptance, `restore_failed=0`, zero container log errors).
- **BetterBench `--quick` (`BetterBench 26.12.1.1`, `halogen-flash-server:0.24.1`, `temp=0.7`, cold nonce, `draft_depth=7`, `prefill_capacity=8192`, 0 GPU/Loom errors across all 290 requests)**:
  - **Single-stream combined**: **`31.7 tok/s`** median (`file_edit 36.0`, `json 33.6`, `code 32.5`, `math 32.2`, `summarization 31.0`, `reasoning 30.3`, `chat 29.4`, `prose 27.2`), TTFT p50 **`348 ms`**, update p50 **`61.2–62.3 ms`**, **`1.72–2.50 tok/update`**.
  - **Concurrency sweep (48/48 OK per level)**: **C1 `29.8`**, **C2 `39.4`**, **C4 `52.8`**, **C8 `53.0` agg tok/s**.
  - **Cold prefill sweep**: `1,512t` **`797.3`**, `5,942t` **`858.1`**, `11,806t` **`966.4`** (99% high `976.5`), `23,516t` **`967.2`** (99% high `972.5`), `47,110t` **`940.6 tok/s`** (99% high `951.8`).
- **Measured End-to-End Throughput & Acceptance Rates (`bb8879e` baseline -> Stage-6.3 -> Stage-7.6 shipped, `halogen-flash-server:0.24.1`):**

| Workload | Baseline (`bb8879e`) | Shipped `d=0` | Prior Stage-6.3 `d=7` (`f540944`) | **Shipped `d=7` (Stage-7.6)** | Speedup vs `d=0` |
|---|---:|---:|---:|---:|---:|
| `p1` prose (128–256 tok) | 8.43 tok/s | 22.88 tok/s | 26.05 tok/s (56.1% acc) | **26.16 tok/s** | **1.14×** |
| `p1` code (256 tok) | 8.43 tok/s | 22.88 tok/s | 36.35 tok/s (75.9% acc) | **33.68–36.35 tok/s** | **1.59×** |
| `p1` json (256 tok) | — | 22.95 tok/s | 35.70 tok/s (79.9% acc) | **35.70 tok/s** | **1.56×** |
| `p1` repeat_edit | 8.43 tok/s | 22.16 tok/s | 53.65 tok/s (95.5% acc) | **53.65 tok/s** | **2.42×** |
| `p1` long_copy (256 tok) | — | 22.10 tok/s | 54.92 tok/s (98.2% acc) | **54.92 tok/s** | **2.48×** |
| `p1` sampled `T=0.7` (256 tok) | — | 22.85 tok/s | 24.61 tok/s (52.2% acc) | **24.61 tok/s** | **1.08×** |
| `p2` concurrent (2×192 tok) | — | 35.61 agg | 39.98 agg (66.3% acc) | **39.98 agg** | **1.12×** |
| `p4` concurrent (4×128–192 tok) | 19.26 agg | 50.09 agg | 56.68–60.40 agg (63.7% acc) | **61.77 agg** | **1.23×** |
| Prefill 4K (`3,956` tok, needle OK) | 42.3 (2.4K) | **1,023.6 tok/s** (`3.87s`) | 897.5 tok/s (`4.41s`) | **942.7–1,023.6 tok/s** | — |
| Prefill 8K (`8,031` tok, needle OK) | — | **1,020.5 tok/s** (`7.87s`) | — | **1,005.5–1,020.5 tok/s** | — |
| **Prefill 16K (`16,181` tok, needle OK)** | — | **1,014.0 cold / 1,017.2 warm** (`15.91s`) | 749.4 tok/s (`21.59s`) | **995.4–1,017.2 tok/s** | **+35.7%** |
| **Prefill 24K (`24,331` tok, needle OK)** | — | **1,008.6 cold / 1,001.1 warm** (`24.13s`) | ~620 tok/s | **942.7–1,008.6 tok/s** | **+62%** |

- **Hardware Roofline Notes (`gfx1151`, 215 GB/s DRAM, 54.3 TF/s sustained BF16):**
  - *Compute*: `hy41_gemm_bf16_lds_8w_k32*` reaches `46.2 TF/s` (85% of the `54.3 TF/s` sustained silicon ceiling; INT8 WMMA is unsupported by Loom on `gfx1151`).
  - *Prefill*: Stage-7.6 (`prefill_capacity=8192`) sustains **`>1,000 tok/s`** from 4K through 24K (`1,023.6 t/s` @ 4K, `1,020.5 t/s` @ 8K, `1,014.0–1,017.2 t/s` @ 16K, `1,001.1–1,008.6 t/s` @ 24K — `15.91 s` for 16,181 tokens including reading ~87 GB/chunk of MoE+BF16 weights and 4-way file-backed Engram NVMe I/O).
  - *No-draft decode (`d=0`)*: `~6.45 GB/tok` at `215 GB/s` gives a `30.0 ms` (`33.3 tok/s`) raw DRAM roofline; E2E `22.9 tok/s` (`43.7 ms`) achieves 69% of raw DRAM roofline including 64 Engram file preads/tok, ~1,100 GPU dispatches, and HTTP/tokenization (while individual Q4/HT5/MoE decode kernels run at `185–226 GB/s`).
  - *Drafted decode (`d=7`)*: At `nlive=8`, ~110 unique active MoE experts (`16.5 GB` across 41 layers) alone require `~76.6 ms` DRAM time (`~104 ms` verify floor for 8 tokens -> `~77 tok/s` peak); Stage-6.3 reaches `54.9 tok/s` on `long_copy` (`98.2%` acc), `53.7 tok/s` on `repeat_edit` (`95.5%` acc), `36.4 tok/s` on `code` (`75.9%` acc), `35.7 tok/s` on `json` (`79.9%` acc), `26.1 tok/s` on `prose` (`56.1%` acc), and `56.7–60.4 agg tok/s` on `p4` (`63.7%` acc).
