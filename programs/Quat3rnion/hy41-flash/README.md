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
    - **Prefill (`T >= 17`, `prefill_capacity=4096`)**: Pre-tiled `n16` BF16 weights (`dense_pf.safetensors`)
      for 46.2 TF/s 8-wave double-buffered LDS BF16 GEMMs and head-major BF16 MLA (`kv_b_k`/`kv_b_v`).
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

- **Prefill (`T = 17..4096`):**
  - `hy41_gemm_bf16_lds_8w_k32` (+ `_hm_f16`): 8-wave `K=32` double-buffered LDS BF16 GEMM hitting **`46.2 TF/s`** (**85% of `gfx1151` sustained BF16 silicon peak**; INT8 WMMA is unsupported by Loom on `gfx1151`).
  - `hy41_gemm_bf16_lds_rm64`: 8-wave double-buffered LDS row-major BF16 GEMM for `attn_kv_a`, `router_w`, `idx_k` (5.77× faster, zero repacking).
  - Head-major `[H, T, D]` BF16 MLA pipeline: `hy41_mla_rope_pack_hm` -> `hy41_mla_absorb_bf16_hm_{64,32}` (`2.92 ms` = 98% roofline) -> zero-shuffle `V^T @ P` `hy41_mla_attn_{swa,dsa}_wmma_v3_hm` -> fused `hy41_mla_expand_pack_bf16_hm_{64,32}`.
  - Coalesced tile-major 128-route Register-B INT4 MoE WMMA (`hy41_moe_{gu,dn}_wmma128_perm`, **38–40 TF/s** including INT4 dequant + SwiGLU) + `command.concurrent` overlap with shared expert down-projection.
  - Lossless BF16 4-stream iHC (`hy41_hc_gates_bf16_{8,4}`, `hy41_hc_reduce_rmsnorm_bf16`, `hy41_post_norm_hc_post_bf16`, `hy41_engram_gate_add_bf16`, 2.0–3.0× faster).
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

Pack directly from `tencent/Hy4.1-flash-INT4` (produces `io.safetensors`, `dense.safetensors`, `dense_pf.safetensors`, `dfly.safetensors`, coalesced tile-major `experts_*.safetensors`, and hardlinks the 4 single-tensor Engram tables):

```bash
python3 packing/pack_hy41.py /path/to/Hy4.1-flash-INT4 /path/to/hy41-flash-served
```

Keep the served directory on local NVMe storage so the 4 file-backed Engram shards (`engram_{1,11,21,31}.safetensors`, 126.7 GB total) have fast random reads.

## Serving with Halogen

The default `chat` preset configures `rows=4`, `max_sessions=4`, `context_capacity=65536`,
`prefill_capacity=4096`, `prefix_cache_capacity=2`, and `draft_depth=7` (hybrid 6-gram + Q4_0 DFly2.1).
Supports `HALOGEN_KV_SLOTS` in `1..4`, `reasoning_effort` (`"none"` / `"high"`), OpenAI sampling
(`temperature`, `top_p`, `top_k`, `seed`), and Hy4.1 XML tool calls.

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v /path/to/hy41-flash-served:/models/hy41-flash:ro \
  -e HALOGEN_CHECKPOINT=/models/hy41-flash \
  ghcr.io/peonist-ai/halogen-flash-server:0.24.1
```

## Verification (`halogen-flash-server:0.24.1`, AMD Strix Halo `gfx1151`)

- **Native startup**: `rows=4`, `context=65536`, `prefill_capacity=4096`, `prefix_cache=on`, `draft_depth=7`, `call_format=hy4_xml`, `thinking=toggle` (`none`/`high`), ready in `7.2–7.7 s`.
- **Functional (`verify_hy41_halogen.py` — ALL 6 SUITES PASSED on live `d=7` server)**: `reasoning_effort` `none`/`high` split (`42`), OpenAI sampling (greedy parity, 5/5 distinct seeds + repeatability, `top_k=1`), XML tool calling (`none` and `high` + multi-turn tool response), 8-client concurrency (`30..44`), mid-stream cancellation recovery, prefix-cached 1,449-token passkey retrieval (`cached_tokens=1443`, `3.31s -> 0.20s`), and 2.4K / 3.9K / 4.5K passkey retrieval (`PASSKEY-84219` exact).
- **Measured End-to-End Throughput & Acceptance Rates (`bb8879e` baseline -> Stage-6 `236deea` -> Stage-6.3 shipped, `halogen-flash-server:0.24.1`):**

| Workload | Baseline (`bb8879e`) | Shipped `d=0` | Prior Stage-6 `d=7` (`236deea`) | **Shipped `d=7` (Stage-6.3)** | Speedup vs `d=0` |
|---|---:|---:|---:|---:|---:|
| `p1` prose (256 tok) | 8.43 tok/s | 22.88 tok/s | 21.03 tok/s (34.5% acc) | **26.05 tok/s (56.1% acc)** | **1.14×** |
| `p1` code (256 tok) | 8.43 tok/s | 22.88 tok/s | 31.55 tok/s (63.5% acc) | **36.35 tok/s (75.9% acc)** | **1.59×** |
| `p1` json (256 tok) | — | 22.95 tok/s | 29.29 tok/s (53.5% acc) | **35.70 tok/s (79.9% acc)** | **1.56×** |
| `p1` repeat_edit (172 tok) | 8.43 tok/s | 22.16 tok/s | 51.57 tok/s (90.7% acc) | **53.65 tok/s (95.5% acc)** | **2.42×** |
| `p1` long_copy (256 tok) | — | 22.10 tok/s | 54.25 tok/s (94.8% acc) | **54.92 tok/s (98.2% acc)** | **2.48×** |
| `p1` sampled `T=0.7` (256 tok) | — | 22.85 tok/s | 19.28 tok/s (27.9% acc) | **24.61 tok/s (52.2% acc)** | **1.08×** |
| `p2` concurrent (2×192 tok) | — | 35.61 agg | — | **39.98 agg (66.3% acc)** | **1.12×** |
| `p4` concurrent (4×192 tok) | 19.26 agg | 50.09 agg | 39.17 agg (47.5% acc) | **56.68–60.40 agg (63.7% acc)** | **1.13×** |
| Prefill 3.9K (3,924 tok) | 42.3 (2.4K) | **872.0–890.8 tok/s** | 881.0 tok/s | **872.0–890.8 tok/s** | — |

- **Hardware Roofline Notes (`gfx1151`, 215 GB/s DRAM, 54.3 TF/s sustained BF16):**
  - *Compute*: `hy41_gemm_bf16_lds_8w_k32` reaches `46.2 TF/s` (85% of the `54.3 TF/s` sustained silicon ceiling; INT8 WMMA is unsupported by Loom on `gfx1151`).
  - *Prefill*: Marginal prefill throughput across `2.4K -> 3.9K` is **`1,528 tok/s`** (`+1,375 tok` in `+0.90 s`); total `3.9K` E2E (`887.8–906.6 tok/s`) includes reading ~87 GB of MoE+BF16 weights plus 4-way file-backed Engram I/O.
  - *No-draft decode (`d=0`)*: `~6.45 GB/tok` at `215 GB/s` gives a `30.0 ms` (`33.3 tok/s`) raw DRAM roofline; E2E `22.9 tok/s` (`43.7 ms`) achieves 69% of raw DRAM roofline including 64 Engram file preads/tok, ~1,100 GPU dispatches, and HTTP/tokenization (while individual Q4/HT5/MoE decode kernels run at `185–226 GB/s`).
  - *Drafted decode (`d=7`)*: At `nlive=8`, ~110 unique active MoE experts (`16.5 GB` across 41 layers) alone require `~76.6 ms` DRAM time (`~104 ms` verify floor for 8 tokens -> `~77 tok/s` peak); Stage-6.3 reaches `54.9 tok/s` on `long_copy` (`98.2%` acc), `53.7 tok/s` on `repeat_edit` (`95.5%` acc), `36.4 tok/s` on `code` (`75.9%` acc), `35.7 tok/s` on `json` (`79.9%` acc), `26.1 tok/s` on `prose` (`56.1%` acc), and `56.7–60.4 agg tok/s` on `p4` (`63.7%` acc).
