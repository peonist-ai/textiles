# Hy4.1-Flash (INT4-g128 + FP8-128 + BF16 + Engram)

Loom 0.3.0 program package targeting `tencent/Hy4.1-flash`
(`0db369642c550cab91645d0c4a6bc1739da2ac0c`) and its official calibrated
`tencent/Hy4.1-flash-INT4` quantization (`2e1120e7a523a05f1092f066e565e0b55c6e887b`)
on AMD Strix Halo (`gfx1151`, Radeon 8060S).

## Architecture & Quantization

- **Language backbone (42 layers, `hidden=3072`, `vocab=120832`, 4-stream iHC):**
  - **12 DSA layers** (`0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41`): 32 heads,
    MLA (`q_lora=1024`, `kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`),
    learnable attention sinks, RoPE base `10,000,000`, and gated compressed IndexPool
    (ratio-4 pooling, 128-point WHT + E4M3FN quantization, top-511 group recall = 2,048 tokens)
    in Loom's 64-position paged KV cache (`1,408 B/pos/layer`).
  - **30 SWA layers**: 64 heads, MLA with 512-token causal sliding window (`window_size=[511, 0]`),
    RoPE base `10,000`, stored in per-row recurrent rings (`16.88 MiB/slot`).
  - **Attention weights**: Layer 0 in BF16; layers `1..41` `q_b_proj`, `linear_gate`, `o_proj`
    in block-128×128 `FP8_E4M3` + BF16 scales (`3.88 GiB`, `8.001 BPW`); `q_a_proj`, `kv_a_proj_with_mqa`,
    `kv_b_proj`, and indexer projections in BF16/F32.
  - **Layer 0 Dense MLP (`intermediate=13824`)** and **Layers 1..41 Shared Experts (`intermediate=1536`)**:
    BF16 unclamped SwiGLU.
  - **Layers 1..41 LatentMoE (512 routed experts, top-16, latent/inter `1536`, sigmoid + bias router, scale `3.998`, SwiGLU clamp `10.0`)**:
    Symmetric group-128 **INT4** packed weights + BF16 scales (`71.35 GiB`, `4.125 BPW` across 4 shards).
  - **4 File-Backed Engram Layers (`1, 11, 21, 31`)**:
    Bigram + trigram 16-head hash lookup (`96` BF16 dims = `192 B/row`) read directly from
    local safetensors via Loom `experimental.hal.file.read_indirect` (`118.02 GiB` on disk,
    `0 GiB` resident RAM), followed by per-head RMSNorm, value projection, and 4-stream gated residual add.
  - **Total resident weights**: `80.52 GiB` across `155.58B` resident parameters (**`4.446 BPW`** resident; `198.54 GiB` / `7.790 BPW` including the `63.36B` file-backed BF16 Engram tables). Fits within Halogen's `110 GiB` memory budget on 128 GiB Strix Halo with headroom for multi-session KV cache and prefix caching.

## Weight Preparation

Pack directly from `tencent/Hy4.1-flash-INT4` (fast lossless repack, hardlinks the 4 single-tensor Engram tables) or quantize from BF16 `tencent/Hy4.1-flash`:

```bash
python3 packing/pack_hy41.py /path/to/Hy4.1-flash-INT4 /path/to/hy41-flash-served
```

Keep the served directory on local NVMe storage so the 4 file-backed Engram shards (`engram_{1,11,21,31}.safetensors`, 126.7 GB total) have fast random reads.

## Serving with Halogen

The default `chat` preset configures `rows=4`, `max_sessions=4`, `context_capacity=65536`,
`prefill_capacity=512`, and `prefix_cache_capacity=2`. Supports `HALOGEN_KV_SLOTS` in `1..4`,
`reasoning_effort` (`"none"` / `"high"`), OpenAI sampling (`temperature`, `top_p`, `top_k`, `seed`),
and Hy4.1 XML tool calls.

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined -p 8731:8731 \
  -v /path/to/hy41-flash-served:/models/hy41-flash:ro \
  -e HALOGEN_CHECKPOINT=/models/hy41-flash \
  ghcr.io/peonist-ai/halogen-flash-server:0.24.1
```

## Verification (`halogen-flash-server:0.24.1`, AMD Strix Halo `gfx1151`)

- **Native startup**: `rows=4` (default) and `HALOGEN_KV_SLOTS=2`, `context=65536`, `prefix_cache=on`, `call_format=hy4_xml`, `thinking=toggle` (`none`/`high`).
- **Functional**: `reasoning_effort` `none`/`high` clean split, OpenAI sampling (greedy parity, 5/5 distinct seeds + repeatability, `top_k=1`), XML tool calling (`none` and `high` + multi-turn tool response), 8-client concurrency, mid-stream cancellation recovery, and prefix-cached 1,449-token passkey retrieval (`cached_tokens=1443`, `33.9s -> 0.96s`).
- **Measured throughput**: `8.43 tok/s` (`p1` decode, 128 tok), `19.26 agg tok/s` (`p4` decode, 4.82 tok/s/stream), `42.3 tok/s` (~2.4K prefill).
