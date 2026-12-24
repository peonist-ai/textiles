# Hy4.1-Flash (INT4-g128 + FP8-128 + FP8-g128 + DFly2.1 + Engram)

Loom 0.3.0 program package targeting `tencent/Hy4.1-flash`
(`0db369642c550cab91645d0c4a6bc1739da2ac0c`) and its official calibrated
`tencent/Hy4.1-flash-INT4` quantization (`2e1120e7a523a05f1092f066e565e0b55c6e887b`),
including its built-in **DFly2.1** block-parallel speculative draft head, optimized
for AMD Strix Halo (`gfx1151`, Radeon 8060S).

## Architecture & Quantization

- **Language backbone (42 layers, `hidden=3072`, `vocab=120832`, 4-stream iHC):**
  - **12 DSA layers** (`0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41`): 32 heads,
    MLA (`q_lora=1024`, `kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`),
    learnable attention sinks, RoPE base `10,000,000`, and gated compressed IndexPool
    (ratio-4 pooling retiring to `slot0+3` for speculation safety, 128-point WHT + E4M3FN
    quantization, top-511 group recall = 2,048 tokens) in Loom's 64-position paged KV cache
    (`1,408 B/pos/layer`).
  - **30 SWA layers**: 64 heads, MLA with 512-token causal sliding window (`window_size=[511, 0]`),
    RoPE base `10,000`, stored in speculation-safe 528-slot per-row recurrent rings
    (512 window + 16 rollback headroom) with branchless 2-loop attention.
  - **Dense & Attention weights**: Block-128×128 `FP8_E4M3` + BF16 scales (`dense.safetensors`,
    `6.0 GiB`, `8.001 BPW`) for `q_a_proj`, `q_b_proj`, `linear_gate`, `o_proj`, `idx_q`,
    Layer 0 dense MLP (`intermediate=13824`), Layers `1..41` shared experts (`intermediate=1536`),
    routed projections, Engram `v`/`k` projections, and `lm_head` (`io.safetensors`, `1.1 GiB`);
    per-group-128 `FP8_E4M3` + BF16 scales for `attn_kv_b` (`2×` lower MLA bandwidth);
    BF16/F32 for `attn_kv_a`, `router_w`, `idx_k`, `idx_head_w`, iHC gates, and RMSNorm weights.
  - **Layers 1..41 LatentMoE (512 routed experts, top-16, latent/inter `1536`, sigmoid + bias router, scale `3.998`, SwiGLU clamp `10.0`)**:
    Symmetric group-128 **INT4** packed weights + BF16 scales (`71.35 GiB`, `4.125 BPW` across 4 shards).
  - **4 File-Backed Engram Layers (`1, 11, 21, 31`)**:
    Bigram + trigram 16-head hash lookup (`96` BF16 dims = `192 B/row`) read directly from
    local safetensors via Loom `experimental.hal.file.read_indirect` (`118.02 GiB` on disk,
    `0 GiB` resident RAM), with speculative prefix history commit inside `@llm_verify`.
  - **Built-in DFly2.1 Speculative Draft Head (`dfly.safetensors`, `1.2 GiB`, default `draft_depth=1`, supports `1..7`)**:
    5 Gated-MLA + SwiGLU FP8 decoder layers reusing target DSA KV cache layers `[25, 29, 33, 37, 41]`
    via per-row DSA index snapshots (`18,289,152 B/slot` recurrent state), `fuse012` MTP anchor fusion,
    separate FP8 `dfly.lm_head`, rank-128 INT4-g128 `logit_correction` across all slots `0..K-1`,
    `confidence_head`, and exact shared-noise Gumbel coupling in `@llm_verify`.
  - **Total resident weights**: `79.6 GiB` (including `1.2 GiB` DFly2.1 draft head) across `156.9B` resident
    parameters (`~4.36 BPW` resident; `197.6 GiB` including `63.36B` file-backed BF16 Engram tables).

## Kernel Optimizations (`gfx1151`, 40 CUs, ~212 GB/s Unified Memory)

- **16/16 (100%) Wavefront Occupancy across all hot decode, verify, and draft kernels:**
  - `T=1` FP8 ALU GEMV: `hy41_gemv_fp8_128_alu` (`71 VGPRs`, `0 B LDS`, `16/16`, `212.0 GB/s`) and
    `hy41_fp8_k4_1row_alu16` (`69 VGPRs`, `16 B LDS`, `16/16`, `195.8 GB/s`).
  - `T=2` (`draft_depth=1`) FP8 ALU GEMV: `hy41_gemv_fp8_128_alu_mt2_live` (`72 VGPRs`, `0 B LDS`, `16/16`, `208.7 GB/s`)
    and `hy41_fp8_k4_1row_alu16_mt2_live` (`69 VGPRs`, `32 B LDS`, `16/16`, `195.6 GB/s`, `0.3 µs` overhead vs `T=1`).
  - `T=3..8` tile-skipping FP8 `mt4_live` + `16/16` FP32-accumulated `hy41_gemv_bf16` for small-M BF16 projections (`router_w`, `attn_kv_a`, `idx_k`).
  - `T=1` & `T=2..8` INT4-g128 F16-LUT MoE: `hy41_moe_{gu,dn}_v3` (`87/72 VGPRs`, `16/16`) and grouped-4
    `hy41_moe_{gu,dn}_grp4` (`64/44 VGPRs`, `0 B LDS`, `16/16`, `224 GB/s` with dead/confidence-skipped token filtering).
  - `16/16` DFly2 `logit_correction` (`hy41_dfly_lc_gu_swiglu` `94 VGPRs`, `hy41_dfly_lc_out_chunks` `70 VGPRs`) and FP8 MLA (`v2` & `wmma`).
  - Prefill (`prefill_capacity=2048`): 4-T-tile MALL-swizzled coalesced-K FP8 WMMA128, expert-grouped INT4 MoE WMMA32, FP8 MLA WMMA, and `command.concurrent` overlap on decode.

## Quantization Quality vs Stock `tencent/Hy4.1-flash-INT4` (`bb8879e`)

Evaluated in `halogen-flash-server:0.24.1` across 16 diverse passages (512 exact full-vocab PPL positions, 256 exact Top-1 positions, 32 top-16 KL positions):

| Variant | Perplexity | ΔPPL | ΔNLL | Top-1 Agreement | Top-5 Agreement | KL(`stock ‖ cand`) mean / median |
|---|---:|---:|---:|---:|---:|---:|
| Stock (`bb8879e`, BF16 dense/kv_b/lm_head) | 75.5746 | — | — | — | — | — |
| **FP8 dense + FP8-g128 `kv_b` (shipped)** | **75.3272** | **-0.327%** | **-0.00328 nats** | **92.19%** (236/256) | **100.00%** (32/32) | **0.1169 / 0.0145 nats** (98.5% mass) |

*(An aggressive INT4-g32 dense variant was also tested and rejected after measuring 9× higher mean KL divergence `1.054 nats`, lower Top-1 `87.5%` / Top-5 `90.6%`, and lower `p4`/prefill/DFly2 throughput.)*

## Weight Preparation

Pack directly from `tencent/Hy4.1-flash-INT4` (repacks dense/kv_b/lm_head to FP8 + DFly2 draft head, hardlinks the 4 single-tensor Engram tables):

```bash
python3 packing/pack_hy41.py /path/to/Hy4.1-flash-INT4 /path/to/hy41-flash-served
```

Keep the served directory on local NVMe storage so the 4 file-backed Engram shards (`engram_{1,11,21,31}.safetensors`, 126.7 GB total) have fast random reads.

## Serving with Halogen

The default `chat` preset configures `rows=4`, `max_sessions=4`, `context_capacity=65536`,
`prefill_capacity=2048`, `prefix_cache_capacity=2`, and `draft_depth=1` (DFly2.1). Supports
`HALOGEN_KV_SLOTS` in `1..4`, `reasoning_effort` (`"none"` / `"high"`), OpenAI sampling
(`temperature`, `top_p`, `top_k`, `seed`), and Hy4.1 XML tool calls.

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v /path/to/hy41-flash-served:/models/hy41-flash:ro \
  -e HALOGEN_CHECKPOINT=/models/hy41-flash \
  ghcr.io/peonist-ai/halogen-flash-server:0.24.1
```

## Verification (`halogen-flash-server:0.24.1`, AMD Strix Halo `gfx1151`)

- **Native startup**: `rows=4` (default, `ready in 1.8 s`) and `HALOGEN_KV_SLOTS=2` (`ready in 1.8 s`), `context=65536`, `prefix_cache=on`, `draft_depth=1`, `call_format=hy4_xml`, `thinking=toggle` (`none`/`high`).
- **Functional**: `reasoning_effort` `none`/`high` clean split (`42`), OpenAI sampling (greedy parity, 5/5 distinct seeds + repeatability, `top_k=1`), XML tool calling (`none` and `high` + multi-turn tool response), 8-client concurrency (`30..44`), mid-stream cancellation recovery, prefix-cached 1,449-token passkey retrieval (`cached_tokens=1443`, `5.78s -> 0.40s`), and long-context 2,857-token DSA + DFly2 passkey retrieval (`PASSKEY-79314`, exact parity with `draft_depth=0`, cached in `0.41s`).
- **Measured throughput (baseline `bb8879e` -> optimized FP8 + DFly2 `draft_depth=1`)**:
  - `p1` decode (standard suite, 128 tok): `8.43` -> **`21.37 tok/s`** (**2.54×**)
    - `prose_greedy`: **`21.55 tok/s`** (`49.4%` acc, `69.9 ms/step`)
    - `prose_sampled` (`T=0.7`): **`20.69 tok/s`** (`46.0%` acc)
    - `code_greedy`: **`24.98 tok/s`** (`78.9%` acc, **2.96×**)
    - `repeat_greedy`: **`27.48 tok/s`** (`100.0%` acc, **3.26×**)
    - *(No-draft `d=0`: `19.4–19.5 tok/s`; `d=3` reaches `27.3 tok/s` code / `34.6 tok/s` repetition.)*
  - `p4` decode (4 concurrent, 512 total tok): `19.26` -> **`38.56 agg tok/s`** (`9.64 tok/s/stream`, **2.00×**)
  - Prefill (~2.4K tok): `42.3` -> **`315.4 tok/s`** (**7.46×**)
