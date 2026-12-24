# Hy4.1-Flash (INT4-g128 + Q4_0 + LDS12-HT5 + Pre-Tiled BF16 + DFly2.1 + Engram)

Loom 0.3.0 program package targeting `tencent/Hy4.1-flash`
(`0db369642c550cab91645d0c4a6bc1739da2ac0c`) and its official calibrated
`tencent/Hy4.1-flash-INT4` quantization (`2e1120e7a523a05f1092f066e565e0b55c6e887b`),
including a hybrid **6-gram/4-gram + Q4_0 DFly2.1** block-parallel speculative drafter
(`draft_depth=7`), optimized for AMD Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs,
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
  - **Hybrid 6-gram/4-gram + Q4_0 DFly2.1 Speculative Drafter (`dfly.safetensors`, `683 MiB`, default `draft_depth=7`)**:
    - 65,536-token rolling history ring inside per-row carry state (`274,432 B/row`, prefix-cache safe).
    - **6-gram hit** proposes up to 7 tokens and **4-gram hit** proposes up to 6 tokens in `<20 µs`, skipping DFly2 weights entirely (including dead-token-skipping `kv_a`/`kv_b` kernels).
    - **N-gram miss** runs Q4_0 DFly2.1 (5 Gated-MLA + SwiGLU layers reusing target DSA KV layers `[25, 29, 33, 37, 41]`, `fuse012` MTP fusion, Q4_0 `dfly.lm_head`, rank-128 INT4-g128 `logit_correction`, `confidence_head` gating at `0.50`, `DFLY_MAX_K=3`, and shared-noise Gumbel verification).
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
  - `T=5..16` (`d=7` verify): 100%-coalesced 64B-cacheline `f16` WMMA16 kernels reading weights ONCE across tokens:
    - `hy41_q4_gemm_wmma16_coal` (`13 KB` LDS, 4 WGs/CU; `lm_head` **`3.67 ms -> 1.22 ms`, 3.00× faster**, `181 GB/s` cold) and `_r16` (`8.7 KB` LDS, 7 WGs/CU for `M <= 3072`).
    - `hy41_ht5_lds12_wmma16_coal` (`21.2 KB` LDS including `8 KB` f16 codebook = 3 WGs/CU, zero hash multiplies: **`325 -> 196 µs`, 1.66× faster than FP8 WMMA16**).
    - Coalesced grouped MoE `hy41_moe_gu_c_grp8` (`221.7 GB/s`) + `hy41_moe_dn_c_grp4` (`218.2 GB/s`), Split-K=4 DSA verify, and multi-token live-skipping `gemv_bf16_mt8_live`.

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
`prefill_capacity=4096`, `prefix_cache_capacity=2`, and `draft_depth=7` (hybrid 6-gram/4-gram + Q4_0 DFly2.1).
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

- **Native startup**: `rows=4`, `context=65536`, `prefill_capacity=4096`, `prefix_cache=on`, `draft_depth=7`, `call_format=hy4_xml`, `thinking=toggle` (`none`/`high`), ready in `5.2–7.8 s`.
- **Functional (`verify_hy41_halogen.py` — ALL PASSED on live `d=7` server)**: `reasoning_effort` `none`/`high` split (`42`), OpenAI sampling (greedy parity, 5/5 distinct seeds + repeatability, `top_k=1`), XML tool calling (`none` and `high` + multi-turn tool response), 8-client concurrency (`30..44`), mid-stream cancellation recovery, prefix-cached 1,449-token passkey retrieval (`cached_tokens=1443`, `2.36s -> 0.29s`), and 2.4K / 3.9K / 4.5K passkey retrieval (`PASSKEY-84219` exact on both `d=0` and `d=7`).
- **Measured End-to-End Throughput (`bb8879e` baseline -> Stage-5.3 FP8 -> Stage-6 LDS12-HT5 shipped):**

| Workload | Baseline (`bb8879e`) | Stage-5.3 FP8 (`d=0`) | Stage-6 LDS12-HT5 (`d=0`) | Stage-5.3 FP8 (`d=7`) | Stage-6 LDS12-HT5 (`d=7`, shipped) |
|---|---:|---:|---:|---:|---:|
| `p1` prose (256 tok) | 8.43 tok/s | 22.19 tok/s | **22.82–22.94 tok/s** | 18.81 tok/s | 19.88 tok/s |
| `p1` code (256 tok) | 8.43 tok/s | 22.20 tok/s | **22.90–23.13 tok/s** | 31.40 tok/s | **32.60 tok/s** |
| `p1` json (256 tok) | — | 22.19 tok/s | — | 29.15 tok/s | **31.18 tok/s** |
| `p1` repeat_edit (256 tok) | 8.43 tok/s | 21.31 tok/s | — | 49.64 tok/s (175t) | **38.44 tok/s** (256t) |
| `p1` long_copy (256 tok) | — | 21.22 tok/s | — | 47.15 tok/s | **55.65 tok/s** |
| `p4` concurrent (4×192 tok) | 19.26 agg | 47.16 agg (11.79/s) | **49.73–50.05 agg** (12.51/s) | 40.56–43.27 agg | 40.45–43.70 agg |
| Prefill 2.4K (2,549 tok) | 42.3 tok/s | 722.8 tok/s | **606.6–623.6 tok/s** | 708.3 tok/s | 623.6 tok/s |
| Prefill 3.9K (3,924 tok) | — | 887.8–906.6 tok/s | **872.0–890.8 tok/s** | 881.0 tok/s | — |

- **Hardware Roofline Notes (`gfx1151`, 215 GB/s DRAM, 54.3 TF/s sustained BF16):**
  - *Compute*: `hy41_gemm_bf16_lds_8w_k32` reaches `46.2 TF/s` (85% of the `54.3 TF/s` sustained silicon ceiling; INT8 WMMA is unsupported by Loom on `gfx1151`).
  - *Prefill*: Marginal prefill throughput across `2.4K -> 3.9K` is **`1,528 tok/s`** (`+1,375 tok` in `+0.90 s`); total `3.9K` E2E (`887.8–906.6 tok/s`) includes reading ~87 GB of MoE+BF16 weights plus 4-way file-backed Engram I/O.
  - *No-draft decode (`d=0`)*: `7.16 GB/tok` at `215 GB/s` gives a `33.3 ms` (`30.0 tok/s`) raw DRAM roofline; E2E `22.2 tok/s` (`45.0 ms`) achieves 74% of raw DRAM roofline including 64 Engram file preads/tok, 1,100+ GPU dispatches, and HTTP/tokenization (while individual Q4/MoE decode kernels run at `218–226 GB/s`).
  - *Drafted decode (`d=7`)*: At `T=8`, ~110 unique active MoE experts (`16.5 GB` across 41 layers) alone require `~76.6 ms` DRAM time (`~104 ms` total verify floor for 8 tokens -> `~77 tok/s` peak); Stage-5.3 reaches `49.6 tok/s` on `repeat_edit` (91.2% acc) and `31.4 tok/s` on `code` (64.4% acc).
