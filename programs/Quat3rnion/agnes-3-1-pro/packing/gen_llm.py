#!/usr/bin/env python3
"""Generate programs/Quat3rnion/agnes-3-1-pro/program/llm.loom.

56L Agnes-3.1-Pro (42 GDN + 14 QSA + L1 disk-backed PLE + mHC4 + NemoChonk W4-N16K16 + Surgical-FP8)
with runtime weight deduplication for byte-identical layers 24..31 -> 20..23 (-10.72 GB RAM)
and native 6-gram + DFlash2 speculative decoding. The default Qwen and optional
Dyluhn profiles use taps [5, 15, 33, 43, 53]. Build the latter with prepare_dyluhn.py.
"""

import argparse
from pathlib import Path
from string import Template

OUT_PATH = Path(__file__).resolve().parent.parent / "program" / "llm.loom"

NUM_LAYERS = 56
QSA_LAYERS = {i for i in range(NUM_LAYERS) if i % 4 == 3}  # 3,7,11,...,55 (14 layers)
PLE_LAYER = 1  # 0-indexed layer 1 (ple_layer_ids = [2])
DFLASH_TAP_LAYERS = {5: 0, 15: 1, 33: 2, 43: 3, 53: 4}  # remapped from [5,15,25,35,45]


def emit_fp8_lin(lines, name_prefix: str, M: int, K: int, x_var: str, out_var: str, rows_var: str, use_wmma_var: str, t_t64_var: str, tag: str, do_silu4: bool = False, use_t4_var: str = "%use_t4", t_t4_var: str = "%T_t4", is_verify_dyn: bool = False):
    """Emit FP8-blk64 adaptive GEMV (T==1) / zero-LDS t4 GEMM (2<=T<16) / WMMA (T>=16) dispatch."""
    c_bytes = M * K
    s_bytes = M * (K // 64) * 2
    cw = f"%{tag}_c"
    sw = f"%{tag}_s"
    silu_flag = "%b_true" if do_silu4 else "%b_false"
    lines.append(f'  {cw} = command.parameter %weights, "{name_prefix}.codes" : view<{c_bytes}xi8>')
    lines.append(f'  {sw} = command.parameter %weights, "{name_prefix}.scales" : view<{s_bytes}xi8>')
    m_wg = M // 4
    m_t64 = M // 64
    lines.append(f"  scf.if {use_wmma_var} {{")
    if (not is_verify_dyn) and (not do_silu4) and (M % 128 == 0):
        m_t128 = M // 128
        large_projection = M == 2560 and K == 6144 and name_prefix != "l55.qsa.o"
        if large_projection:
            # At this point the residual/gate and attention consumers have
            # finished with tmp_b and tmp_c. Reuse their storage. For T >=
            # 1024, tmp_b holds at least 40 MiB (weights need 30 MiB), and
            # tmp_c has 2x the space needed by the padded FP16 input.
            assert rows_var == "%T" and x_var == "%tmp_a" and out_var == "%blk_out"
            lines.append("    scf.if %use_large_projection {")
            lines.append(f"      kernel.launch @agnes_tile_w[%c_24, %c_160](%c_2560, %c_6144, {cw}, {sw}, %tmp_b) : [index, index](index, index, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)")
            x_block = "%tmp_a"
            if not name_prefix.endswith(".gdn.out"):
                x_block = "%tmp_c"
                lines.append(f"      kernel.launch @agnes_tile_x[%c_24, %T_t16](%T, %c_6144, %tmp_a, {sw}, %tmp_c) : [index, index](index, index, buffer, view<{s_bytes}xi8>, buffer)")
            lines.append(f"      kernel.launch @agnes_block_gemm[%c_40, %T_t64](%c_2560, %c_6144, %T, {x_block}, %tmp_b, {sw}, %blk_out) : [index, index](index, index, index, buffer, buffer, view<{s_bytes}xi8>, buffer)")
            lines.append("    } else {")
        lines.append(
            f"    kernel.launch @agnes_fp8_blk64_wmma_fast[%c_{m_t128}, {t_t64_var}](%c_{M}, %c_{K}, {rows_var}, {x_var}, {cw}, {sw}, {out_var}) : [index, index](index, index, index, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
        if large_projection:
            lines.append("    }")

    else:
        lines.append(
            f"    kernel.launch @agnes_fp8_blk64_wmma[%c_{m_t64}, {t_t64_var}](%c_{M}, %c_{K}, {rows_var}, {silu_flag}, {x_var}, {cw}, {sw}, {out_var}) : [index, index](index, index, index, i1, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
    lines.append("  } else {")
    lines.append(f"    scf.if {use_t4_var} {{")
    if is_verify_dyn:
        lines.append(
            f"      kernel.launch @agnes_fp8_blk64_gemm_t4_dyn[%c_{m_wg}, %n_act_tok](%c_{M}, %c_{K}, {rows_var}, {silu_flag}, %act_tok_ids, %n_act_tok, {x_var}, {cw}, {sw}, {out_var}) : [index, buffer](index, index, index, i1, buffer, buffer, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
    else:
        lines.append(
            f"      kernel.launch @agnes_fp8_blk64_gemm_t4[%c_{m_wg}, {t_t4_var}](%c_{M}, %c_{K}, {rows_var}, {silu_flag}, {x_var}, {cw}, {sw}, {out_var}) : [index, index](index, index, index, i1, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
    lines.append("    } else {")
    if K >= 4096:
        lines.append(
            f"      kernel.launch @agnes_fp8_blk64_gemv_1row[%c_{M}, {rows_var}](%c_{M}, %c_{K}, {rows_var}, {silu_flag}, {x_var}, {cw}, {sw}, {out_var}) : [index, index](index, index, index, i1, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
    else:
        assert not do_silu4
        lines.append(
            f"      kernel.launch @agnes_fp8_blk64_gemv[%c_{m_wg}, {rows_var}](%c_{M}, %c_{K}, {rows_var}, {x_var}, {cw}, {sw}, {out_var}) : [index, index](index, index, index, buffer, view<{c_bytes}xi8>, view<{s_bytes}xi8>, buffer)"
        )
    lines.append("    }")
    lines.append("  }")


def emit_w4_quant_g256(lines, x_var: str, prefill_is_a8: bool):
    """Quantize [T, 2560] with Sylvester H_128: tiled WMMA for T>=16, flat W4A8 for T<16 (no T_pad waste!)."""
    a8_flag = "%b_true" if prefill_is_a8 else "%b_false"
    lines.append("  scf.if %use_wmma {")
    lines.append(
        f"    kernel.launch @agnes_wht128_quant_g256[%c_10, %T_pad](%c_2560, %T, %T_pad, {a8_flag}, %b_true, {x_var}, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)"
    )
    lines.append("  } else {")
    lines.append(
        f"    kernel.launch @agnes_wht128_quant_g256[%c_10, %T](%c_2560, %T, %T, %b_true, %b_false, {x_var}, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)"
    )
    lines.append("  }")


def emit_w4_lin_prequant(lines, name_prefix: str, M: int, K: int, G: int, out_var: str, prefill_is_a8: bool, tag: str, is_verify_dyn: bool = False):
    """Emit NemoChonk W4-N16K16 dense linear: WMMA (T>=16), zero-LDS t4 GEMM (2<=T<16), GEMV (T==1)."""
    assert M % 128 == 0 and K % G == 0 and G in (128, 256)
    wq_bytes = (M * K) // 2
    wsc_bytes = M * (K // G) * 2
    nkg = K // G
    ksteps = G // 16
    m_t16 = M // 16
    m_t128 = M // 128
    a8_flag = "%b_true" if prefill_is_a8 else "%b_false"
    wq = f"%{tag}_wq"
    wsc = f"%{tag}_wsc"
    lines.append(f'  {wq} = command.parameter %weights, "{name_prefix}.wq" : view<{wq_bytes}xi8>')
    lines.append(f'  {wsc} = command.parameter %weights, "{name_prefix}.wsc" : view<{wsc_bytes}xi8>')
    lines.append("  scf.if %use_wmma {")
    assert (K, G) == (2560, 256)
    w4_suffix = "_q8" if prefill_is_a8 else ""
    lines.append(
        f"    kernel.launch @agnes_w4_wmma{w4_suffix}[%c_{m_t128}, %T_t64](%c_{M}, %c_{nkg}, %c_{ksteps}, %T, %T_pad, {a8_flag}, %w4_xqh, %w4_xql, %w4_xsc, {wq}, {wsc}, {out_var}) : [index, index](index, index, index, index, index, i1, buffer, buffer, buffer, view<{wq_bytes}xi8>, view<{wsc_bytes}xi8>, buffer)"
    )
    lines.append("  } else {")
    lines.append("    scf.if %use_t4 {")
    if is_verify_dyn:
        lines.append(
            f"      kernel.launch @agnes_w4_gemm_t4_dyn[%c_{m_t16}, %n_act_tok](%c_{M}, %T, %act_tok_ids, %n_act_tok, %w4_xqh, %w4_xql, %w4_xsc, {wq}, {wsc}, {out_var}) : [index, buffer](index, index, buffer, buffer, buffer, buffer, buffer, view<{wq_bytes}xi8>, view<{wsc_bytes}xi8>, buffer)"
        )
    else:
        lines.append(
            f"      kernel.launch @agnes_w4_gemm_t4[%c_{m_t16}, %T_t4](%c_{M}, %c_{nkg}, %c_{ksteps}, %T, %w4_xqh, %w4_xql, %w4_xsc, {wq}, {wsc}, {out_var}) : [index, index](index, index, index, index, buffer, buffer, buffer, view<{wq_bytes}xi8>, view<{wsc_bytes}xi8>, buffer)"
        )
    lines.append("    } else {")
    lines.append(
        f"      kernel.launch @agnes_w4_gemv[%c_{m_t16}, %T](%c_{M}, %c_{nkg}, %c_{ksteps}, %T, %b_true, %w4_xqh, %w4_xql, %w4_xsc, {wq}, {wsc}, {out_var}) : [index, index](index, index, index, index, i1, buffer, buffer, buffer, view<{wq_bytes}xi8>, view<{wsc_bytes}xi8>, buffer)"
    )
    lines.append("    }")
    lines.append("  }")


def emit_bf16_lin(lines, key: str, M: int, K: int, x_var: str, out_var: str, rows_var: str, tag: str, grouped_gate: bool = False, tile_router: bool = False, shared_weight: str = ""):
    b_bytes = M * K * 2
    w = f"%{tag}_w"
    lines.append(f'  {w} = command.parameter %weights, "{key}" : view<{b_bytes}xi8>')
    if M % 64 == 0:
        m_t64 = M // 64
        lines.append("  scf.if %use_wmma {")
        if tile_router:
            assert (M, K) == (512, 2560)
            lines.append("    scf.if %use_large_projection {")
            # The indexer is finished. Its scratch holds the shared expert
            # layout (1280 bytes plus 40 bytes per row, rounded to 16 rows).
            lines.append(f"      kernel.launch @agnes_moe_inputs[%c_10, %T_pad](%c_2560, %T, %T_pad, %b_false, %b_true, {x_var}, %qsa_iqk, %w4_xql, %qsa_iq, %tmp_a, %w4_xqh, %w4_xsc, {shared_weight}, %gdn_a) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<5120xi8>, buffer)")
            lines.append(f"      kernel.launch @agnes_route_tile_w[%c_10, %c_32](%c_512, %c_2560, {w}, %tmp_b) : [index, index](index, index, view<{b_bytes}xi8>, buffer)")
            lines.append(f"      kernel.launch @agnes_bf16_router[%c_8, %T_t64](%c_512, %c_2560, %T, %tmp_a, %tmp_b, {out_var}) : [index, index](index, index, index, buffer, buffer, buffer)")
            lines.append("    } else {")
        lines.append(
            f"    kernel.launch @agnes_bf16_wmma[%c_{m_t64}, %T_t64](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
        )
        if tile_router:
            lines.append("    }")
        lines.append("  } else {")
        lines.append("    scf.if %use_t4 {")
        lines.append(
            f"      kernel.launch @agnes_bf16_gemm_t4[%c_{M}, %T_t4](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
        )
        lines.append("    } else {")
        lines.append(
            f"      kernel.launch @agnes_bf16_gemv[%c_{M}, {rows_var}](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
        )
        lines.append("    }")
        lines.append("  }")
    else:
        lines.append("  scf.if %use_t4 {")
        if grouped_gate:
            assert M == 48 and K == 2560
            lines.append(
                f"    kernel.launch @agnes_bf16_gate_t4[%c_8, %T_t4](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
            )
        else:
            lines.append(
                f"    kernel.launch @agnes_bf16_gemm_t4[%c_{M}, %T_t4](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
            )
        lines.append("  } else {")
        lines.append(
            f"    kernel.launch @agnes_bf16_gemv[%c_{M}, {rows_var}](%c_{M}, %c_{K}, {rows_var}, {x_var}, {w}, {out_var}) : [index, index](index, index, index, buffer, view<{b_bytes}xi8>, buffer)"
        )
        lines.append("  }")


def emit_mhc4_pre(lines, prefix: str, has_inject: bool, tag: str, is_verify_dyn: bool = False, prebound_nw: str | None = None, norm_skip_cond: str | None = None):
    """mHC4 input mix: fused FP16-norm/down+inj/up+combine for prefill (T>=16), decode/verify path untouched.

    When prebound_nw is set (and not is_verify_dyn):
      - norm_skip_cond is None: %hc_norm (F16) was already written by fused @agnes_hc_inject_norm_f16; skip norm under %use_wmma!
      - norm_skip_cond is a bool var (e.g. "%not_moe_wmma"): run norm under %use_wmma only when norm_skip_cond is true!
    """
    nw = prebound_nw if prebound_nw is not None else f"%{tag}_nw"
    if prebound_nw is None:
        lines.append(f'  {nw} = command.parameter %weights, "{prefix}.hc_norm" : view<40960xi8>')
    if not is_verify_dyn:
        dnc = f"%{tag}_dn_c"
        dns = f"%{tag}_dn_s"
        upc = f"%{tag}_up_c"
        ups = f"%{tag}_up_s"
        lines.append(f'  {dnc} = command.parameter %weights, "{prefix}.down.codes" : view<3276800xi8>')
        lines.append(f'  {dns} = command.parameter %weights, "{prefix}.down.scales" : view<102400xi8>')
        lines.append(f'  {upc} = command.parameter %weights, "{prefix}.up.codes" : view<3276800xi8>')
        lines.append(f'  {ups} = command.parameter %weights, "{prefix}.up.scales" : view<102400xi8>')
        if has_inject:
            injw = f"%{tag}_inj_w"
            lines.append(f'  {injw} = command.parameter %weights, "{prefix}.inject" : view<81920xi8>')
            inj_arg, inj_ty, inj_flag = injw, "view<81920xi8>", "%b_true"
        else:
            inj_arg, inj_ty, inj_flag = "%hc_up", "buffer", "%b_false"
        lines.append("  scf.if %use_wmma {")
        if prebound_nw is None:
            lines.append(f"    kernel.launch @agnes_hc_norm_4x2560_f16[%T](%T, %x4, {nw}, %hc_norm) : [index](index, buffer, view<40960xi8>, buffer)")
        elif norm_skip_cond is not None:
            lines.append(f"    scf.if {norm_skip_cond} {{")
            lines.append(f"      kernel.launch @agnes_hc_norm_4x2560_f16[%T](%T, %x4, {nw}, %hc_norm) : [index](index, buffer, view<40960xi8>, buffer)")
            lines.append("    }")
        # Use the otherwise dead FP32 mHC scratch for packed half weights.
        lines.append(f"    kernel.launch @agnes_tile_w[%c_40, %c_20](%c_320, %c_10240, {dnc}, {dns}, %hc_up) : [index, index](index, index, view<3276800xi8>, view<102400xi8>, buffer)")
        if has_inject:
            lines.append(f"    kernel.launch @agnes_tile_inj[]({inj_arg}, %hc_up) : []({inj_ty}, buffer)")
        lines.append(f"    kernel.launch @agnes_hc_down_inj_wmma[%T_t64](%T, {inj_flag}, %hc_norm, %hc_up, {dns}, {inj_arg}, %hc_down, %hc_inj) : [index](index, i1, buffer, buffer, view<102400xi8>, {inj_ty}, buffer, buffer)")
        # Both preceding mHC inputs have been consumed. Reuse the packed
        # weight buffer and stage at most ceil(T/16)*16*320 halfs in tmp_b.
        lines.append("    scf.if %use_large_projection {")
        lines.append(f"      kernel.launch @agnes_up_w[%c_5, %c_640](%c_10240, %c_320, {upc}, {ups}, %hc_up) : [index, index](index, index, view<3276800xi8>, view<102400xi8>, buffer)")
        lines.append(f"      kernel.launch @agnes_up_x[%c_5, %T_t16](%T, %c_320, %hc_down, {ups}, %tmp_b) : [index, index](index, index, buffer, view<102400xi8>, buffer)")
        lines.append("      kernel.launch @agnes_hc_up_local[%T_t32](%T, %tmp_b, %hc_up, %hc_norm, %blk_in) : [index](index, buffer, buffer, buffer, buffer)")
        lines.append("    } else {")
        lines.append(f"    kernel.launch @agnes_hc_up_combine_wmma[%T_t64](%T, %hc_down, {upc}, {ups}, %hc_norm, %blk_in) : [index](index, buffer, view<3276800xi8>, view<102400xi8>, buffer, buffer)")
        lines.append("    }")
        lines.append("  } else {")
        lines.append(f"    kernel.launch @agnes_hc_norm_4x2560[%T](%T, %x4, {nw}, %hc_norm) : [index](index, buffer, view<40960xi8>, buffer)")
        lines.append("    scf.if %use_t4 {")
        lines.append(f"      kernel.launch @agnes_fp8_blk64_gemm_t4[%c_80, %T_t4](%c_320, %c_10240, %T, %b_true, %hc_norm, {dnc}, {dns}, %hc_down) : [index, index](index, index, index, i1, buffer, view<3276800xi8>, view<102400xi8>, buffer)")
        lines.append(f"      kernel.launch @agnes_fp8_blk64_gemm_t4[%c_2560, %T_t4](%c_10240, %c_320, %T, %b_false, %hc_down, {upc}, {ups}, %hc_up) : [index, index](index, index, index, i1, buffer, view<3276800xi8>, view<102400xi8>, buffer)")
        lines.append("      kernel.launch @agnes_hc_mix_combine[%T](%T, %hc_up, %hc_norm, %blk_in) : [index](index, buffer, buffer, buffer)")
        if has_inject:
            lines.append(f"      kernel.launch @agnes_bf16_gemm_t4[%c_4, %T_t4](%c_4, %c_10240, %T, %hc_norm, {injw}, %hc_inj) : [index, index](index, index, index, buffer, view<81920xi8>, buffer)")
        lines.append("    } else {")
        lines.append(f"      kernel.launch @agnes_fp8_blk64_gemv_1row[%c_320, %T](%c_320, %c_10240, %T, %b_true, %hc_norm, {dnc}, {dns}, %hc_down) : [index, index](index, index, index, i1, buffer, view<3276800xi8>, view<102400xi8>, buffer)")
        lines.append(f"      kernel.launch @agnes_hc_up_combine_gemv[%T](%T, %hc_down, {upc}, {ups}, %hc_norm, %blk_in) : [index](index, buffer, view<3276800xi8>, view<102400xi8>, buffer, buffer)")
        if has_inject:
            lines.append(f"      kernel.launch @agnes_bf16_gemv[%c_4, %T](%c_4, %c_10240, %T, %hc_norm, {injw}, %hc_inj) : [index, index](index, index, index, buffer, view<81920xi8>, buffer)")
        lines.append("    }")
        lines.append("  }")
        return
    lines.append(f"  kernel.launch @agnes_hc_norm_4x2560[%T](%T, %x4, {nw}, %hc_norm) : [index](index, buffer, view<40960xi8>, buffer)")
    emit_fp8_lin(lines, f"{prefix}.down", 320, 10240, "%hc_norm", "%hc_down", "%T", "%use_wmma", "%T_t64", f"{tag}_dn", do_silu4=True, is_verify_dyn=is_verify_dyn)
    upc = f"%{tag}_up_c"
    ups = f"%{tag}_up_s"
    lines.append(f'  {upc} = command.parameter %weights, "{prefix}.up.codes" : view<3276800xi8>')
    lines.append(f'  {ups} = command.parameter %weights, "{prefix}.up.scales" : view<102400xi8>')
    lines.append("  scf.if %use_wmma {")
    lines.append(
        f"    kernel.launch @agnes_fp8_blk64_wmma[%c_160, %T_t64](%c_10240, %c_320, %T, %b_false, %hc_down, {upc}, {ups}, %hc_up) : [index, index](index, index, index, i1, buffer, view<3276800xi8>, view<102400xi8>, buffer)"
    )
    lines.append("    kernel.launch @agnes_hc_mix_combine[%T](%T, %hc_up, %hc_norm, %blk_in) : [index](index, buffer, buffer, buffer)")
    lines.append("  } else {")
    lines.append("    scf.if %use_t4 {")
    lines.append(
        f"      kernel.launch @agnes_fp8_blk64_gemm_t4_dyn[%c_2560, %n_act_tok](%c_10240, %c_320, %T, %b_false, %act_tok_ids, %n_act_tok, %hc_down, {upc}, {ups}, %hc_up) : [index, buffer](index, index, index, i1, buffer, buffer, buffer, view<3276800xi8>, view<102400xi8>, buffer)"
    )
    lines.append("      kernel.launch @agnes_hc_mix_combine[%T](%T, %hc_up, %hc_norm, %blk_in) : [index](index, buffer, buffer, buffer)")
    lines.append("    } else {")
    lines.append(
        f"      kernel.launch @agnes_hc_up_combine_gemv[%T](%T, %hc_down, {upc}, {ups}, %hc_norm, %blk_in) : [index](index, buffer, view<3276800xi8>, view<102400xi8>, buffer, buffer)"
    )
    lines.append("    }")
    lines.append("  }")
    if has_inject:
        emit_bf16_lin(lines, f"{prefix}.inject", 4, 10240, "%hc_norm", "%hc_inj", "%T", f"{tag}_inj")


def emit_target_body(lines, is_verify: bool, *, dyluhn: bool = False):
    """Emit shared 56-layer target trunk for @llm_advance (is_verify=False) or @llm_verify (is_verify=True)."""
    up_suffix, down_suffix = ("_up", "_down") if dyluhn else ("", "")
    lines.append("  %T = config.get @llm.tokens : index")
    lines.append("  %S = config.get @llm.spans : index")
    lines.append("  %ctx = config.get @llm.context : index")
    lines.append("  %pool = config.get @llm.pool : index")
    if not is_verify:
        lines.append("  %emit_logits = config.get @llm.logits : i1")
        lines.append("  %logit_slots = config.get @llm.logit_slots : index")
    lines.append("")

    consts = sorted({
        0, 1, 3, 4, 5, 8, 10, 12, 15, 16, 20, 31, 32, 40, 48, 63, 64, 80, 96, 128, 160, 192,
        255, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 6144, 10240, 12288, 3880, 62080, 248320,
        *range(42), *range(4096, 32768, 1024),
    })
    for c in consts:
        lines.append(f"  %c_{c} = index.constant {c} : index")
    lines.append("  %b_false = scalar.constant false : i1")
    lines.append("  %b_true = scalar.constant true : i1")
    lines.append("")

    lines.append("  %P = index.mul %T, %c_10 : index")
    lines.append("  %use_t4 = index.cmp uge, %T, %c_2 : index")
    lines.append("  %use_wmma = index.cmp uge, %T, %c_16 : index")
    if not is_verify:
        lines.append("  %use_large_projection = index.cmp uge, %T, %c_1024 : index")
        lines.append("  %single_span = index.cmp eq, %S, %c_1 : index")
        lines.append("  %cv_rem = index.rem %T, %c_64 : index")
        lines.append("  %cv_aligned = index.cmp eq, %cv_rem, %c_0 : index")
        lines.append("  %cv_eligible = scalar.andi %single_span, %cv_aligned : i1")
        lines.append("  %local_conv = scalar.andi %use_large_projection, %cv_eligible : i1")
        lines.append("  %small_prefill = index.cmp ult, %T, %c_1024 : index")
    lines.append("  %use_moe_wmma = index.cmp uge, %T, %c_64 : index")
    lines.append("  %T_p3 = index.add %T, %c_3 : index")
    lines.append("  %T_t4 = index.div %T_p3, %c_4 : index")
    lines.append("  %T_p15 = index.add %T, %c_15 : index")
    lines.append("  %T_t16 = index.div %T_p15, %c_16 : index")
    lines.append("  %T_pad = index.mul %T_t16, %c_16 : index")
    lines.append("  %T_w4 = index.max %T, %T_pad : index")
    lines.append("  %T_p63 = index.add %T, %c_63 : index")
    lines.append("  %T_t64 = index.div %T_p63, %c_64 : index")
    if is_verify:
        lines.append("  %R_cap = index.min %T, %c_32 : index")
    else:
        lines.append("  %use_t4_s = index.cmp uge, %S, %c_2 : index")
        lines.append("  %use_wmma_s = index.cmp uge, %S, %c_16 : index")
        lines.append("  %S_p3 = index.add %S, %c_3 : index")
        lines.append("  %S_t4 = index.div %S_p3, %c_4 : index")
        lines.append("  %S_p63 = index.add %S, %c_63 : index")
        lines.append("  %S_t64 = index.div %S_p63, %c_64 : index")
        lines.append("  %head_n = index.min %S, %c_4096 : index")
        lines.append("  %head_groups = index.min %S_t64, %c_64 : index")
        for start in range(4096, 32768, 4096):
            lines.append(f"  %more_heads_{start} = index.cmp ugt, %S, %c_{start} : index")
    lines.append("  %P_p15 = index.add %P, %c_15 : index")
    lines.append("  %P_d16 = index.div %P_p15, %c_16 : index")
    lines.append("  %ng_cap = index.add %c_512, %P_d16 : index")
    if not is_verify:
        lines.append("  %not_moe_wmma = index.cmp ult, %T, %c_64 : index")
        lines.append("  %gu_rows = scf.select %use_moe_wmma, %T_t16, %T : index")
        lines.append("  %P_p63 = index.add %P, %c_63 : index")
        lines.append("  %P_d64 = index.div %P_p63, %c_64 : index")
        lines.append("  %ng_cap_64 = index.add %c_512, %P_d64 : index")
        lines.append("  %band_tokens = index.constant 30720 : index")
        lines.append("  %band_pairs = index.constant 153600 : index")
        lines.append("  %band_groups = index.constant 2912 : index")
        lines.append("  %band_recs = index.constant 15360 : index")
        lines.append("  %band_take = index.constant 15360 : index")
        lines.append("  %band_start0 = index.constant 0 : index")
        lines.append("  %band_mid0 = index.constant 7680 : index")
        lines.append("  %band_pid0 = index.constant 0 : index")
        lines.append("  %band_start1 = index.constant 15360 : index")
        lines.append("  %band_mid1 = index.constant 23040 : index")
        lines.append("  %band_pid1 = index.constant 153600 : index")
        lines.append("  %whole_route = index.cmp ne, %T, %band_tokens : index")
        lines.append("  %split_route = index.cmp eq, %T, %band_tokens : index")
        lines.append("  %T_p31 = index.add %T, %c_31 : index")
        lines.append("  %T_t32 = index.div %T_p31, %c_32 : index")
        lines.append("  %S_le64 = index.cmp ule, %S, %c_64 : index")
        lines.append("  %short = scalar.andi %use_large_projection, %S_le64 : i1")
        lines.append("  %last_T = scf.select %short, %c_64, %T : index")
        lines.append("  %last_T_pad = scf.select %short, %c_64, %T_pad : index")
        lines.append("  %last_T_t4 = scf.select %short, %c_16, %T_t4 : index")
        lines.append("  %last_T_t16 = scf.select %short, %c_4, %T_t16 : index")
        lines.append("  %last_T_t32 = scf.select %short, %c_2, %T_t32 : index")
        lines.append("  %last_T_t64 = scf.select %short, %c_1, %T_t64 : index")
        lines.append("  %last_P = index.mul %last_T, %c_10 : index")
        # The compacted last layer must route its own rows, even on a 30720-row tail.
        lines.append("  %last_whole_route = index.cmp ne, %last_T, %band_tokens : index")
        lines.append("  %last_split_route = index.cmp eq, %last_T, %band_tokens : index")
        lines.append("  %use_gdn_chunk = scalar.andi %use_wmma, %S_le64 : i1")
        lines.append("  %gdn_nc_raw = index.add %T_t32, %S : index")
        lines.append("  %gdn_nc_cap = scf.select %use_gdn_chunk, %gdn_nc_raw, %c_1 : index")
        lines.append("  %gdn_t_alloc = scf.select %use_gdn_chunk, %T, %c_1 : index")
        lines.append("  %ctx_p255 = index.add %ctx, %c_255 : index")
        lines.append("  %max_cblk64 = index.div %ctx_p255, %c_256 : index")
        lines.append("  %max_cblk = index.mul %max_cblk64, %c_64 : index")
        lines.append("  %idx_alloc_n = scf.select %use_wmma, %max_cblk, %c_64 : index")
        for ch in range(1024, 32768, 1024):
            lines.append(f"  %has_tc_{ch} = index.cmp ugt, %T, %c_{ch} : index")
    lines.append("")

    if not is_verify:
        # 384 x 10240 halfs for T >= 16; never enlarge this allocation for decode.
        lines.append("  %hc_packed = index.max %T, %c_192 : index")
        # PLE and mHC finish using hc_up before the MoE down projection.
        # Each reduction consumes moe_dn before the next mHC or PLE launch.
        # At 77+ rows 102400*T covers max(T, 192)*40960 including tile pack.
        lines.append("  %hc_min_share = index.constant 77 : index")
        lines.append("  %hc_share = index.cmp uge, %T, %hc_min_share : index")
        lines.append("  %hc_rows = scf.select %use_wmma, %hc_packed, %T : index")
        lines.append("  %hc_up_alloc = scf.select %hc_share, %c_1, %hc_rows : index")
        lines.append("  %tmp_d_rows = scf.select %hc_share, %c_1, %T : index")
        lines.append("  %vn_rows = scf.select %hc_share, %c_1, %gdn_t_alloc : index")

    allocs = [
        ("desc", "%T", 16),
        ("mrope", "%T", 16),
        ("x4", "%T", 40960),
        ("hc_norm", "%T", 40960),
        ("hc_down", "%T", 1280),
        ("hc_up" if is_verify else "hc_small", "%T" if is_verify else "%hc_up_alloc", 40960),
        ("hc_inj", "%T", 16),
        ("mlp_inj", "%T", 16),
        ("blk_in", "%T", 10240),
        ("blk_out", "%T", 10240),
        ("tmp_a", "%T", 49152),
        ("tmp_b", "%T", 40960),
        ("tmp_c", "%T", 24576),
        ("tmp_d", "%T", 24576) if is_verify else ("tmp_d_small", "%tmp_d_rows", 24576),
        ("gdn_a", "%T", 192),
        ("gdn_b", "%T", 192),
        ("qsa_k", "%T", 2048),
        ("qsa_v", "%T", 2048),
        ("qsa_iqk", "%T", 2560),
        ("qsa_iq", "%T", 2048),
        ("qsa_sel", "%T", 2048),
        ("route_ids", "%T", 40),
        ("route_ws", "%T", 40),
        ("w4_xqh", "%T_w4", 3200),
        ("w4_xql", "%T_w4", 3200),
        ("w4_xsc", "%T_w4", 200),
        ("moe_gu", "%T" if is_verify else "%gu_rows", 51200),
        ("moe_dn", "%T", 102400),
        ("moe_groups", "%ng_cap", 12),
        ("moe_rlist", "%P", 4),
    ]
    if is_verify:
        allocs.extend([
            ("span_spec_base", "%S", 4),
            ("act_tok_ids", "%T", 4),
            ("spec_ple_gvn", "%R_cap", 40960),
            ("spec_gdn_raw", "%R_cap", 42 * 40960),
            ("spec_gdn_qkv", "%R_cap", 42 * 40960),
            ("spec_gdn_ab", "%R_cap", 42 * 384),
            ("pred_h", "%R_cap", 10240),
            ("pred_row_map", "%R_cap", 4),
            ("preds", "%R_cap", 4),
            ("logits", "%R_cap", 993280),
            ("partials", "%R_cap", 7760),
        ])
    else:
        allocs.extend([
            ("idx_bk", "%idx_alloc_n", 256),
            ("idx_sc", "%idx_alloc_n", 512),
            ("gdn_qn", "%gdn_t_alloc", 4096),
            ("gdn_kn", "%gdn_t_alloc", 4096),
            ("vn_small", "%vn_rows", 12288),
            ("gdn_wy_a", "%gdn_nc_cap", 98304),
            ("gdn_wy_l", "%gdn_nc_cap", 98304),
            ("gdn_wy_g", "%gdn_nc_cap", 24576),
            ("gdn_q_tiles", "%gdn_nc_cap", 131072),
            ("gdn_k_tiles", "%gdn_nc_cap", 131072),
            ("gdn_kt", "%gdn_nc_cap", 131072),
            ("logits", "%head_n", 993280),
            ("partials", "%head_n", 7760),
        ])
    for name, count_var, stride in allocs:
        lines.append(f"  %sz_{name}_s = index.constant {stride} : offset")
        lines.append(f"  %sz_{name} = index.scale {count_var}, %sz_{name}_s : index, offset -> offset")
        lines.append(f"  %{name} = buffer.alloca<global> align(256) %sz_{name} : buffer")
    if not is_verify:
        lines.append("  %hc_up = scf.select %hc_share, %moe_dn, %hc_small : buffer")
        # GDN consumes V between the two mixers, also before any MoE output.
        # Attention and shared-expert temporaries are dead by the time the
        # injection or expert reduction writes the next residual norm.
        lines.append("  %gdn_vn = scf.select %hc_share, %moe_dn, %vn_small : buffer")
        lines.append("  %tmp_d = scf.select %hc_share, %hc_norm, %tmp_d_small : buffer")
    if is_verify:
        lines.append("  %sz_spec_p = index.constant 16128 : offset")
        lines.append("  %spec_gdn_params = buffer.alloca<global> align(256) %sz_spec_p : buffer")
        lines.append("  %sz_nact = index.constant 16 : offset")
        lines.append("  %pred_nact = buffer.alloca<global> align(256) %sz_nact : buffer")
        lines.append("  %n_act_tok = buffer.alloca<global> align(256) %sz_nact : buffer")
        lines.append("  %n_act_pairs = buffer.alloca<global> align(256) %sz_nact : buffer")
        lines.append("  %sz_pm_r = index.constant 36 : offset")
        lines.append("  %sz_pm_b = index.scale %R_cap, %sz_pm_r : index, offset -> offset")
        lines.append("  %sz_pm_h = index.constant 16 : offset")
        lines.append("  %sz_pm = index.add %sz_pm_h, %sz_pm_b : offset")
        lines.append("  %pred_meta = buffer.alloca<global> align(256) %sz_pm : buffer")
    lines.append("  %sz_moe_gc = index.constant 256 : offset")
    lines.append("  %moe_gc = buffer.alloca<global> align(256) %sz_moe_gc : buffer")
    lines.append("  %sz_qsa_spml = index.constant 24576 : offset")
    lines.append("  %qsa_spm = buffer.alloca<global> align(256) %sz_qsa_spml : buffer")
    lines.append("  %qsa_spl = buffer.alloca<global> align(256) %sz_qsa_spml : buffer")
    lines.append("  %sz_qsa_spo = index.constant 6291456 : offset")
    lines.append("  %qsa_spo = buffer.alloca<global> align(256) %sz_qsa_spo : buffer")
    if not is_verify:
        lines.append("  %sz_idx_meta = index.constant 32 : offset")
        lines.append("  %idx_meta = buffer.alloca<global> align(256) %sz_idx_meta : buffer")
        lines.append("  %sz_idx_cnt = index.constant 16 : offset")
        lines.append("  %idx_ncblk = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
        lines.append("  %idx_nbk64 = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
        lines.append("  %idx_nfb = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
        lines.append("  %idx_ns4 = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
        lines.append("  %idx_npack = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
        lines.append("  %idx_nuse = buffer.alloca<global> align(256) %sz_idx_cnt : buffer")
    lines.append("")

    lines.append('  %emb_w = command.parameter %weights, "embed_tokens.weight" : view<1271398400xi8>')
    lines.append('  %lmh_c = command.parameter %weights, "lm_head.codes" : view<635699200xi8>')
    lines.append('  %lmh_s = command.parameter %weights, "lm_head.scales" : view<19865600xi8>')
    lines.append('  %yarn_invf = command.parameter %weights, "yarn_inv_freq" : view<128xi8>')
    lines.append("")

    lines.append("  kernel.launch @agnes_fork[%S](%S, %metadata, %origins, %arena) : [index](index, buffer, buffer, buffer)")
    if is_verify:
        lines.append("  kernel.launch @agnes_build_spec_map[](%S, %R_cap, %metadata, %span_spec_base) : [](index, index, buffer, buffer)")
        lines.append("  kernel.launch @agnes_verify_build_active[](%T, %S, %metadata, %act_tok_ids, %n_act_tok, %n_act_pairs) : [](index, index, buffer, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_build_desc[%T](%T, %S, %metadata, %tokens, %desc, %mrope) : [index](index, index, buffer, buffer, buffer, buffer)")
    if not is_verify:
        lines.append("  scf.if %use_wmma {")
        lines.append("    kernel.launch @agnes_qsa_idx_plan_s4[](%T, %S, %metadata, %idx_meta, %idx_ncblk, %idx_nbk64, %idx_nfb, %idx_ns4, %idx_npack, %idx_nuse) : [](index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
        lines.append("  }")
    lines.append("  kernel.launch @agnes_embed_hc4[%T](%T, %metadata, %tokens, %desc, %mrope, %emb_w, %x4) : [index](index, buffer, buffer, buffer, buffer, view<1271398400xi8>, buffer)")
    lines.append("")

    gdn_idx = 0
    qsa_idx = 0
    for l in range(NUM_LAYERS):
        lp = f"l{l}"
        wp = f"l{20 + (l % 4)}" if 24 <= l <= 31 else f"l{l}"
        dedup_note = f" [weights={wp}]" if wp != lp else ""
        lines.append(f"  // ================= Layer {l} ({'QSA' if l in QSA_LAYERS else 'GDN'}{', +PLE' if l == PLE_LAYER else ''}{dedup_note}) =================")

        if l == PLE_LAYER:
            lines.append("  %ple_mapped = index.cmp uge, %T, %c_256 : index")
            lines.append("  scf.if %ple_mapped {")
            lines.append("  kernel.launch @agnes_ple_mapped[%T](%T, %residual, %blk_in) : [index](index, buffer, buffer)")
            lines.append("  } else {")
            lines.append("  kernel.launch @agnes_bf16_to_f32[%T](%T, %residual, %blk_in) : [index](index, buffer, buffer)")
            lines.append("  }")
            emit_fp8_lin(lines, "l1.ple.key_proj", 10240, 2560, "%blk_in", "%tmp_a", "%T", "%use_wmma", "%T_t64", "ple_kp", is_verify_dyn=is_verify)
            emit_fp8_lin(lines, "l1.ple.value_proj", 2560, 2560, "%blk_in", "%blk_out", "%T", "%use_wmma", "%T_t64", "ple_vp", is_verify_dyn=is_verify)
            lines.append('  %ple_nk = command.parameter %weights, "l1.ple.norm_key" : view<40960xi8>')
            lines.append('  %ple_nq = command.parameter %weights, "l1.ple.norm_query" : view<40960xi8>')
            lines.append('  %ple_nc = command.parameter %weights, "l1.ple.norm_conv" : view<40960xi8>')
            lines.append('  %ple_cw = command.parameter %weights, "l1.ple.conv1d" : view<163840xi8>')
            lines.append("  kernel.launch @agnes_ple_gate_norm[%T](%T, %x4, %tmp_a, %blk_out, %ple_nk, %ple_nq, %ple_nc, %hc_norm, %hc_up) : [index](index, buffer, buffer, buffer, view<40960xi8>, view<40960xi8>, view<40960xi8>, buffer, buffer)")
            if is_verify:
                lines.append("  kernel.launch @agnes_ple_dilated_conv_add_ro[%S](%T, %S, %R_cap, %metadata, %origins, %arena, %span_spec_base, %hc_norm, %hc_up, %ple_cw, %x4, %spec_ple_gvn) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<163840xi8>, buffer, buffer)")
            else:
                lines.append("  kernel.launch @agnes_ple_dilated_conv_add[%S](%T, %S, %metadata, %origins, %arena, %hc_norm, %hc_up, %ple_cw, %x4) : [index](index, index, buffer, buffer, buffer, buffer, buffer, view<163840xi8>, buffer)")

        if (not is_verify) and l >= 2:
            emit_mhc4_pre(lines, f"{wp}.attn_hc", True, f"{lp}_ahc", is_verify_dyn=False, prebound_nw=f"%{lp}_ahc_nw", norm_skip_cond="%not_moe_wmma")
        else:
            emit_mhc4_pre(lines, f"{wp}.attn_hc", True, f"{lp}_ahc", is_verify_dyn=is_verify)

        if l not in QSA_LAYERS:
            emit_w4_quant_g256(lines, "%blk_in", prefill_is_a8=False)
            lines.append(f'  %{lp}_gcw = command.parameter %weights, "{wp}.gdn.conv1d" : view<163840xi8>')
            qkv_start = len(lines)
            emit_w4_lin_prequant(lines, f"{wp}.gdn.qkv", 10240, 2560, 256, "%tmp_a", prefill_is_a8=False, tag=f"{lp}_gqkv", is_verify_dyn=is_verify)
            if not is_verify:
                # Retain the original projection for short, unaligned or mixed batches.
                assert all("command.parameter" in x for x in lines[qkv_start:qkv_start+2])
                lines[qkv_start+2:qkv_start+2] = [
                    "  scf.if %local_conv {",
                    f"    kernel.launch @agnes_gdn_qkv_local[%c_80, %T_t64](%c_10240, %c_10, %c_16, %T, %T_pad, %b_false, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_gqkv_wq, %{lp}_gqkv_wsc, %tmp_a, %metadata, %{lp}_gcw, %gdn_qn, %gdn_kn, %gdn_vn) : [index, index](index, index, index, index, index, i1, buffer, buffer, buffer, view<13107200xi8>, view<204800xi8>, buffer, buffer, view<163840xi8>, buffer, buffer, buffer)",
                    "  } else {",
                ]
                lines.append("  }")
            z_start = len(lines)
            emit_w4_lin_prequant(lines, f"{wp}.gdn.z", 6144, 2560, 256, "%tmp_c", prefill_is_a8=False, tag=f"{lp}_gz", is_verify_dyn=is_verify)
            if not is_verify:
                # Bind both weights for both branches. For large prefill the W4
                # inputs stay live through recurrence and Z is computed below.
                assert all("command.parameter" in x for x in lines[z_start:z_start+2])
                lines.insert(z_start+2, "  scf.if %small_prefill {")
                lines.append("  }")
            emit_bf16_lin(lines, f"{wp}.gdn.a", 48, 2560, "%blk_in", "%gdn_a", "%T", f"{lp}_ga", grouped_gate=not is_verify)
            emit_bf16_lin(lines, f"{wp}.gdn.b", 48, 2560, "%blk_in", "%gdn_b", "%T", f"{lp}_gb", grouped_gate=not is_verify)
            lines.append(f'  %{lp}_gal = command.parameter %weights, "{wp}.gdn.A_log" : view<192xi8>')
            lines.append(f'  %{lp}_gdt = command.parameter %weights, "{wp}.gdn.dt_bias" : view<192xi8>')
            lines.append(f'  %{lp}_gnw = command.parameter %weights, "{wp}.gdn.norm" : view<512xi8>')
            if is_verify:
                lines.append(f"  kernel.launch @agnes_gdn_conv1d_silu_ro[%S](%T, %S, %R_cap, %c_{gdn_idx}, %metadata, %origins, %arena, %span_spec_base, %tmp_a, %{lp}_gcw, %gdn_a, %gdn_b, %{lp}_gal, %{lp}_gdt, %tmp_b, %spec_gdn_raw, %spec_gdn_qkv, %spec_gdn_ab, %spec_gdn_params) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<163840xi8>, buffer, buffer, view<192xi8>, view<192xi8>, buffer, buffer, buffer, buffer, buffer)")
                lines.append(f"  kernel.launch @agnes_gdn_delta_span_ro[%S](%T, %S, %c_{gdn_idx}, %metadata, %origins, %arena, %span_spec_base, %tmp_b, %gdn_a, %gdn_b, %{lp}_gal, %{lp}_gdt, %tmp_d) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<192xi8>, view<192xi8>, buffer)")
            else:
                lines.append("  scf.if %use_gdn_chunk {")
                lines.append("    scf.if %local_conv {")
                lines.append(f"    kernel.launch @agnes_gdn_conv_boundary[%T_t32, %S](%T, %S, %c_{gdn_idx}, %metadata, %origins, %arena, %tmp_a, %{lp}_gcw, %gdn_qn, %gdn_kn, %gdn_vn) : [index, index](index, index, index, buffer, buffer, buffer, buffer, view<163840xi8>, buffer, buffer, buffer)")
                lines.append("    } else {")
                lines.append(f"    kernel.launch @agnes_gdn_conv1d_norm_prefill[%T_t32, %S](%T, %S, %c_{gdn_idx}, %metadata, %origins, %arena, %tmp_a, %{lp}_gcw, %gdn_qn, %gdn_kn, %gdn_vn) : [index, index](index, index, index, buffer, buffer, buffer, buffer, view<163840xi8>, buffer, buffer, buffer)")
                lines.append("    }")
                lines.append(f"    kernel.launch @agnes_gdn_wy_prep32[%T_t32, %S](%T, %S, %gdn_nc_cap, %metadata, %gdn_qn, %gdn_kn, %gdn_a, %gdn_b, %{lp}_gal, %{lp}_gdt, %gdn_wy_a, %gdn_wy_l, %gdn_wy_g, %gdn_q_tiles, %gdn_k_tiles, %gdn_kt) : [index, index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<192xi8>, view<192xi8>, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append(f"    kernel.launch @agnes_gdn_recur32_wmma[%S](%T, %S, %gdn_nc_cap, %c_{gdn_idx}, %metadata, %origins, %arena, %gdn_q_tiles, %gdn_k_tiles, %gdn_vn, %gdn_wy_a, %gdn_wy_l, %gdn_wy_g, %tmp_d, %gdn_kt) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  } else {")
                lines.append(f"    kernel.launch @agnes_gdn_conv1d_silu[%S](%T, %S, %c_{gdn_idx}, %metadata, %origins, %arena, %tmp_a, %{lp}_gcw, %tmp_b) : [index](index, index, index, buffer, buffer, buffer, buffer, view<163840xi8>, buffer)")
                lines.append(f"    kernel.launch @agnes_gdn_delta_span[%S](%T, %S, %c_{gdn_idx}, %metadata, %origins, %arena, %tmp_b, %gdn_a, %gdn_b, %{lp}_gal, %{lp}_gdt, %tmp_d) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<192xi8>, view<192xi8>, buffer)")
                lines.append("  }")
            if not is_verify:
                lines.append("  scf.if %use_large_projection {")
                lines.append(f"    kernel.launch @agnes_gdn_z_activated[%c_48, %T_t64](%c_6144, %c_10, %c_16, %T, %T_pad, %b_false, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_gz_wq, %{lp}_gz_wsc, %tmp_a, %tmp_d, %{lp}_gnw, %desc) : [index, index](index, index, index, index, index, i1, buffer, buffer, buffer, view<7864320xi8>, view<122880xi8>, buffer, buffer, view<512xi8>, buffer)")
                lines.append("  } else {")
            lines.append(f"  kernel.launch @agnes_gdn_rmsnorm_gated[%T](%T, %desc, %tmp_d, %tmp_c, %{lp}_gnw, %tmp_a) : [index](index, buffer, buffer, buffer, view<512xi8>, buffer)")
            if not is_verify:
                lines.append("  }")
            emit_fp8_lin(lines, f"{wp}.gdn.out", 2560, 6144, "%tmp_a", "%blk_out", "%T", "%use_wmma", "%T_t64", f"{lp}_gout", is_verify_dyn=is_verify)
            gdn_idx += 1
        else:
            emit_w4_quant_g256(lines, "%blk_in", prefill_is_a8=True)
            emit_w4_lin_prequant(lines, f"{wp}.qsa.q", 12288, 2560, 256, "%tmp_a", prefill_is_a8=True, tag=f"{lp}_qq", is_verify_dyn=is_verify)
            emit_w4_lin_prequant(lines, f"{wp}.qsa.k", 512, 2560, 256, "%qsa_k", prefill_is_a8=True, tag=f"{lp}_qk", is_verify_dyn=is_verify)
            emit_w4_lin_prequant(lines, f"{wp}.qsa.v", 512, 2560, 256, "%qsa_v", prefill_is_a8=True, tag=f"{lp}_qv", is_verify_dyn=is_verify)
            emit_fp8_lin(lines, f"{wp}.qsa.iqk", 640, 2560, "%blk_in", "%qsa_iqk", "%T", "%use_wmma", "%T_t64", f"{lp}_qiqk", is_verify_dyn=is_verify)
            lines.append(f'  %{lp}_qn = command.parameter %weights, "{wp}.qsa.q_norm" : view<1024xi8>')
            lines.append(f'  %{lp}_kn = command.parameter %weights, "{wp}.qsa.k_norm" : view<1024xi8>')
            lines.append(f'  %{lp}_iqn = command.parameter %weights, "{wp}.qsa.iq_norm" : view<512xi8>')
            lines.append(f'  %{lp}_ikn = command.parameter %weights, "{wp}.qsa.ik_norm" : view<512xi8>')
            lines.append(f"  kernel.launch @agnes_qsa_prep_store[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %mrope, %origins, %arena, %tmp_a, %qsa_k, %qsa_v, %qsa_iqk, %{lp}_qn, %{lp}_kn, %{lp}_iqn, %yarn_invf, %tmp_c, %tmp_d, %qsa_iq) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<1024xi8>, view<1024xi8>, view<512xi8>, view<128xi8>, buffer, buffer, buffer)")
            if not is_verify:
                lines.append("  scf.if %use_wmma {")
                lines.append(f"    kernel.launch @agnes_qsa_idx_build_bk[%idx_ncblk](%c_{qsa_idx}, %pool, %ctx, %max_cblk, %idx_meta, %origins, %arena, %{lp}_ikn, %yarn_invf, %idx_bk) : [buffer](index, index, index, index, buffer, buffer, buffer, view<512xi8>, view<128xi8>, buffer)")
                lines.append("    kernel.launch @agnes_qsa_idx_score_wmma_s4[%idx_nbk64](%T, %max_cblk, %c_0, %idx_meta, %qsa_iq, %idx_bk, %idx_sc) : [buffer](index, index, index, buffer, buffer, buffer, buffer)")
                lines.append("    kernel.launch @agnes_qsa_idx_radix_top512_s4[%idx_nbk64](%T, %max_cblk, %c_0, %idx_meta, %desc, %idx_sc, %qsa_sel) : [buffer](index, index, index, buffer, buffer, buffer, buffer)")
                for ch in range(1024, 32768, 1024):
                    lines.append(f"    scf.if %has_tc_{ch} {{")
                    lines.append(f"      kernel.launch @agnes_qsa_idx_score_wmma_s4[%idx_nbk64](%T, %max_cblk, %c_{ch}, %idx_meta, %qsa_iq, %idx_bk, %idx_sc) : [buffer](index, index, index, buffer, buffer, buffer, buffer)")
                    lines.append(f"      kernel.launch @agnes_qsa_idx_radix_top512_s4[%idx_nbk64](%T, %max_cblk, %c_{ch}, %idx_meta, %desc, %idx_sc, %qsa_sel) : [buffer](index, index, index, buffer, buffer, buffer, buffer)")
                    lines.append("    }")
                lines.append(f"    kernel.launch @agnes_qsa_idx_fallback[%idx_nfb](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %qsa_iq, %{lp}_ikn, %yarn_invf, %qsa_sel) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, view<512xi8>, view<128xi8>, buffer)")
                # No overlap with the original stride-4 or multi-span paths.
                lines.append(f"    kernel.launch @agnes_qsa_expand[%idx_npack](%T, %c_{qsa_idx}, %pool, %ctx, %idx_meta, %origins, %arena, %tmp_b) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer)")
                limit_queries = "%short" if l == NUM_LAYERS - 1 else "%b_false"
                lines.append(f"    kernel.launch @agnes_qsa_cached[%idx_nuse](%T, %c_{qsa_idx}, %pool, %ctx, %idx_meta, %origins, %tmp_b, %tmp_c, %tmp_d, %qsa_sel, %tmp_a, {limit_queries}) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, i1)")
                lines.append(f"    kernel.launch @agnes_qsa_flash_stride4_wmma[%idx_ns4](%T, %c_{qsa_idx}, %pool, %ctx, %idx_meta, %origins, %arena, %tmp_c, %tmp_d, %qsa_sel, %tmp_a) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append(f"    kernel.launch @agnes_qsa_flash_wmma[%idx_nfb](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %tmp_c, %tmp_d, %qsa_sel, %tmp_a) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  } else {")
                lines.append(f"    kernel.launch @agnes_qsa_indexer_select[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %qsa_iq, %{lp}_ikn, %yarn_invf, %qsa_sel) : [index](index, index, index, index, buffer, buffer, buffer, buffer, view<512xi8>, view<128xi8>, buffer)")
                lines.append(f"    kernel.launch @agnes_qsa_gqa_splitk[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %tmp_c, %qsa_sel, %qsa_spm, %qsa_spl, %qsa_spo) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append(f"    kernel.launch @agnes_qsa_gqa_combine[%T](%T, %desc, %tmp_d, %qsa_spm, %qsa_spl, %qsa_spo, %tmp_a) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  }")
            else:
                lines.append(f"  kernel.launch @agnes_qsa_indexer_select[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %qsa_iq, %{lp}_ikn, %yarn_invf, %qsa_sel) : [index](index, index, index, index, buffer, buffer, buffer, buffer, view<512xi8>, view<128xi8>, buffer)")
                lines.append("  scf.if %use_wmma {")
                lines.append(f"    kernel.launch @agnes_qsa_gqa_paged[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %tmp_c, %tmp_d, %qsa_sel, %tmp_a) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  } else {")
                lines.append(f"    kernel.launch @agnes_qsa_gqa_splitk[%T](%T, %c_{qsa_idx}, %pool, %ctx, %desc, %origins, %arena, %tmp_c, %qsa_sel, %qsa_spm, %qsa_spl, %qsa_spo) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append(f"    kernel.launch @agnes_qsa_gqa_combine[%T](%T, %desc, %tmp_d, %qsa_spm, %qsa_spl, %qsa_spo, %tmp_a) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  }")
            if not is_verify and l == NUM_LAYERS - 1:
                # At this point all KV rows have been stored and all DFlash
                # taps are complete. Copy each requested span's last position
                # to a disjoint scratch region and pad by repeating row zero.
                # All remaining operations are row-local. Keep the WMMA route,
                # including its numerical accumulation order, for 64 rows.
                assert max(DFLASH_TAP_LAYERS) < l
                lines.append("  scf.if %short {")
                for which in ("pack", "restore"):
                    lines.append(f"    kernel.launch @agnes_last_{which}[](%T, %S, %metadata, %x4, %hc_inj, %tmp_a, %tmp_c) : [](index, index, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  }")
                last_start = len(lines)
            emit_fp8_lin(lines, f"{wp}.qsa.o", 2560, 6144, "%tmp_a", "%blk_out", "%T", "%use_wmma", "%T_t64", f"{lp}_qo", is_verify_dyn=is_verify)
            qsa_idx += 1

        if not is_verify:
            lines.append(f'  %{lp}_mhc_nw = command.parameter %weights, "{wp}.mlp_hc.hc_norm" : view<40960xi8>')
            lines.append("  scf.if %use_wmma {")
            if l:
                # Only the large, FP32 expert reduction can replay the attention add.
                lines.append("    scf.if %use_moe_wmma {")
                lines.append(f"    kernel.launch @agnes_hc_inject_norm_f16_late[%T](%T, %hc_inj, %blk_out, %{lp}_mhc_nw, %x4, %hc_norm) : [index](index, buffer, buffer, view<40960xi8>, buffer, buffer)")
                lines.append("    } else {")
                lines.append(f"    kernel.launch @agnes_hc_inject_norm_f16[%T](%T, %hc_inj, %blk_out, %{lp}_mhc_nw, %x4, %hc_norm) : [index](index, buffer, buffer, view<40960xi8>, buffer, buffer)")
                lines.append("    }")
            else:
                lines.append(f"    kernel.launch @agnes_hc_inject_norm_f16[%T](%T, %hc_inj, %blk_out, %{lp}_mhc_nw, %x4, %hc_norm) : [index](index, buffer, buffer, view<40960xi8>, buffer, buffer)")
            lines.append("  } else {")
            lines.append("    kernel.launch @agnes_hc_inject[%T](%T, %hc_inj, %blk_out, %x4) : [index](index, buffer, buffer, buffer)")
            lines.append("  }")
            mi = len(lines)
            emit_mhc4_pre(lines, f"{wp}.mlp_hc", True, f"{lp}_mhc", is_verify_dyn=False, prebound_nw=f"%{lp}_mhc_nw", norm_skip_cond=None)
            if l:
                # The attention injection and its projection stay live until reduction.
                for ix in range(mi, len(lines)):
                    lines[ix] = lines[ix].replace("%hc_inj", "%mlp_inj")
        else:
            lines.append("  kernel.launch @agnes_hc_inject[%T](%T, %hc_inj, %blk_out, %x4) : [index](index, buffer, buffer, buffer)")
            emit_mhc4_pre(lines, f"{wp}.mlp_hc", True, f"{lp}_mhc", is_verify_dyn=is_verify)
        # The shared gate is evaluated alongside the routed input only for large
        # prompts. The smaller paths keep their existing dot and precision.
        gate_lines = []
        emit_bf16_lin(gate_lines, f"{wp}.sh.gate", 1, 2560, "%blk_in", "%gdn_a", "%T", f"{lp}_shg")
        lines.append(gate_lines[0])
        emit_bf16_lin(lines, f"{wp}.moe.gate", 512, 2560, "%blk_in", "%qsa_k", "%T", f"{lp}_mgate", tile_router=not is_verify, shared_weight=f"%{lp}_shg_w")
        if not is_verify:
            lines.append("  scf.if %use_large_projection {")
            lines.append("  kernel.launch @agnes_moe_router_topk10_pf[%T](%T, %qsa_k, %route_ids, %route_ws) : [index](index, buffer, buffer, buffer)")
            lines.append("  } else {")
        lines.append("  kernel.launch @agnes_moe_router_topk10[%T](%T, %qsa_k, %route_ids, %route_ws) : [index](index, buffer, buffer, buffer)")
        if not is_verify: lines.append("  }")

        lines.append(f'  %{lp}_guc = command.parameter %weights, "{wp}.moe.gu.wq" : view<838860800xi8>')
        lines.append(f'  %{lp}_gus = command.parameter %weights, "{wp}.moe.gu.wsc" : view<13107200xi8>')
        lines.append(f'  %{lp}_dnc = command.parameter %weights, "{wp}.moe.dn.wq" : view<419430400xi8>')
        lines.append(f'  %{lp}_dns = command.parameter %weights, "{wp}.moe.dn.wsc" : view<13107200xi8>')
        lines.append(f'  %{lp}_shguc = command.parameter %weights, "{wp}.sh.gu.wq" : view<1638400xi8>')
        lines.append(f'  %{lp}_shgus = command.parameter %weights, "{wp}.sh.gu.wsc" : view<25600xi8>')
        lines.append("  scf.if %use_moe_wmma {")
        if not is_verify:
            if l: lines.append("    scf.if %whole_route {")
            lines.append("    kernel.launch @agnes_route_sort_64[](%P, %ng_cap_64, %route_ids, %moe_groups, %moe_gc, %moe_rlist) : [](index, index, buffer, buffer, buffer, buffer)")
            if l: lines.append("    }")
            lines.append("    scf.if %small_prefill {")
            lines.append("    kernel.launch @agnes_wht128_quant_g256[%c_10, %T](%c_2560, %T, %T, %b_false, %b_false, %blk_in, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)")
            lines.append("    }")
            # Keep both input layouts live until their respective projections.
            if l: lines.append("    scf.if %whole_route {")
            lines.append(f"    kernel.launch @agnes_fused_gu64[%c_5, %ng_cap_64](%P, %c_1280, %c_10, %c_16, %T, %ng_cap_64, %moe_groups, %moe_gc, %moe_rlist, %w4_xqh, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu, %tmp_b, %tmp_a) : [index, index](index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer, buffer, buffer)")
            if l: lines.append("    }")
        else:
            lines.append("    kernel.launch @agnes_route_sort_16[](%P, %ng_cap, %route_ids, %moe_groups, %moe_gc, %moe_rlist) : [](index, index, buffer, buffer, buffer, buffer)")
            lines.append("    kernel.launch @agnes_wht128_quant_g256[%c_10, %T](%c_2560, %T, %T, %b_false, %b_false, %blk_in, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)")
            lines.append(f"    kernel.launch @agnes_moe_w4_wmma16[%c_10, %ng_cap](%P, %c_1280, %c_10, %c_16, %T, %ng_cap, %b_false, %b_false, %moe_groups, %moe_gc, %moe_rlist, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu) : [index, index](index, index, index, index, index, index, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer)")
        if not is_verify:
            lines.append("    scf.if %use_large_projection {")
            lines.append(f"    kernel.launch @agnes_w4_wmma[%c_10, %T_t64](%c_1280, %c_10, %c_16, %T, %T_pad, %b_false, %qsa_iqk, %w4_xql, %qsa_iq, %{lp}_shguc, %{lp}_shgus, %tmp_c) : [index, index](index, index, index, index, index, i1, buffer, buffer, buffer, view<1638400xi8>, view<25600xi8>, buffer)")
            lines.append("    } else {")
        lines.append("    kernel.launch @agnes_wht128_quant_g256[%c_10, %T_pad](%c_2560, %T, %T_pad, %b_false, %b_true, %blk_in, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)")
        lines.append(f"    kernel.launch @agnes_w4_wmma[%c_10, %T_t64](%c_1280, %c_10, %c_16, %T, %T_pad, %b_false, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_shguc, %{lp}_shgus, %tmp_c) : [index, index](index, index, index, index, index, i1, buffer, buffer, buffer, view<1638400xi8>, view<25600xi8>, buffer)")
        if not is_verify:
            lines.append("    }")
        lines.append("  } else {")
        lines.append("    kernel.launch @agnes_wht128_quant_g256[%c_10, %T](%c_2560, %T, %T, %b_true, %b_false, %blk_in, %w4_xqh, %w4_xql, %w4_xsc) : [index, index](index, index, index, i1, i1, buffer, buffer, buffer, buffer)")
        if is_verify:
            lines.append(f"    kernel.launch @agnes_moe_w4_gemv_dyn{up_suffix}[%c_80, %n_act_pairs](%T, %P, %c_1280, %c_10, %c_16, %T, %b_false, %act_tok_ids, %route_ids, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu) : [index, buffer](index, index, index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer)")
        else:
            lines.append(f"    kernel.launch @agnes_moe_w4_gemv[%c_80, %P](%P, %c_1280, %c_10, %c_16, %T, %b_false, %b_true, %route_ids, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu) : [index, index](index, index, index, index, index, i1, i1, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer)")
        lines.append("    scf.if %use_t4 {")
        if is_verify:
            lines.append(f"      kernel.launch @agnes_w4_gemm_t4_dyn[%c_80, %n_act_tok](%c_1280, %T, %act_tok_ids, %n_act_tok, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_shguc, %{lp}_shgus, %tmp_c) : [index, buffer](index, index, buffer, buffer, buffer, buffer, buffer, view<1638400xi8>, view<25600xi8>, buffer)")
        else:
            lines.append(f"      kernel.launch @agnes_w4_gemm_t4[%c_80, %T_t4](%c_1280, %c_10, %c_16, %T, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_shguc, %{lp}_shgus, %tmp_c) : [index, index](index, index, index, index, buffer, buffer, buffer, view<1638400xi8>, view<25600xi8>, buffer)")
        lines.append("    } else {")
        lines.append(f"      kernel.launch @agnes_w4_gemv[%c_80, %T](%c_1280, %c_10, %c_16, %T, %b_true, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_shguc, %{lp}_shgus, %tmp_c) : [index, index](index, index, index, index, i1, buffer, buffer, buffer, view<1638400xi8>, view<25600xi8>, buffer)")
        lines.append("    }")
        lines.append("  }")

        lines.append("  scf.if %use_moe_wmma {")
        if is_verify:
            lines.append("    kernel.launch @agnes_swiglu_wht128_quant_g128[%P](%P, %moe_gu, %w4_xqh, %w4_xql, %w4_xsc) : [index](index, buffer, buffer, buffer, buffer)")
        if not is_verify:
            if l: lines.append("    scf.if %whole_route {")
            lines.append(f"    kernel.launch @agnes_moe_w4_wmma64[%c_10, %ng_cap_64](%P, %c_2560, %c_5, %c_8, %P, %ng_cap_64, %b_true, %b_true, %b_false, %moe_groups, %moe_gc, %moe_rlist, %moe_gu, %tmp_b, %tmp_a, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, index](index, index, index, index, index, index, i1, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
            if l: lines.append("    }")
        else:
            lines.append(f"    kernel.launch @agnes_moe_w4_wmma16[%c_20, %ng_cap](%P, %c_2560, %c_5, %c_8, %P, %ng_cap, %b_true, %b_true, %moe_groups, %moe_gc, %moe_rlist, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, index](index, index, index, index, index, index, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
        lines.append("  } else {")
        if is_verify:
            lines.append("    kernel.launch @agnes_swiglu_wht128_quant_g128_dyn[%n_act_pairs](%T, %P, %act_tok_ids, %moe_gu, %w4_xqh, %w4_xql, %w4_xsc) : [buffer](index, index, buffer, buffer, buffer, buffer, buffer)")
            lines.append(f"    kernel.launch @agnes_moe_w4_gemv_dyn{down_suffix}[%c_160, %n_act_pairs](%T, %P, %c_2560, %c_5, %c_8, %P, %b_true, %act_tok_ids, %route_ids, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, buffer](index, index, index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
        else:
            lines.append("    kernel.launch @agnes_swiglu_wht128_quant_g128[%P](%P, %moe_gu, %w4_xqh, %w4_xql, %w4_xsc) : [index](index, buffer, buffer, buffer, buffer)")
            lines.append(f"    kernel.launch @agnes_moe_w4_gemv[%c_160, %P](%P, %c_2560, %c_5, %c_8, %P, %b_true, %b_true, %route_ids, %w4_xqh, %w4_xql, %w4_xsc, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, index](index, index, index, index, index, i1, i1, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
        lines.append("  }")

        lines.append("  kernel.launch @agnes_swiglu_640[%T](%T, %tmp_c, %tmp_d) : [index](index, buffer, buffer)")
        emit_fp8_lin(lines, f"{wp}.sh.dn", 2560, 640, "%tmp_d", "%tmp_a", "%T", "%use_wmma", "%T_t64", f"{lp}_shdn", is_verify_dyn=is_verify)
        if not is_verify:
            lines.append("  scf.if %small_prefill {")
        lines.extend(gate_lines[1:])
        if not is_verify:
            lines.append("  }")
        if not is_verify:
            if l == 0:
                lines.append("  scf.if %use_moe_wmma {")
                lines.append("    kernel.launch @agnes_moe_reduce_hc_inject_f32[%T](%T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %hc_inj, %x4) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  } else {")
                lines.append("    kernel.launch @agnes_moe_reduce_hc_inject[%T](%T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %hc_inj, %x4) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  }")
            else:
                if l < NUM_LAYERS - 1:
                    nl = l + 1
                    nwp = f"l{20 + (nl % 4)}" if 24 <= nl <= 31 else f"l{nl}"
                    next_nw_var = f"%l{nl}_ahc_nw"
                    next_nw_key = f"{nwp}.attn_hc.hc_norm"
                else:
                    next_nw_var = "%fhc_nw"
                    next_nw_key = "final_hc.hc_norm"
                lines.append(f'  {next_nw_var} = command.parameter %weights, "{next_nw_key}" : view<40960xi8>')
                lines.append("  scf.if %use_moe_wmma {")
                lines.append("    scf.if %split_route {")
                lines.append("      kernel.launch @agnes_route_band[](%P, %band_groups, %band_pid0, %band_pairs, %route_ids, %moe_groups, %moe_gc, %moe_rlist) : [](index, index, index, index, buffer, buffer, buffer, buffer)")
                lines.append(f"      kernel.launch @agnes_fused_gu64[%c_5, %band_groups](%P, %c_1280, %c_10, %c_16, %T, %band_groups, %moe_groups, %moe_gc, %moe_rlist, %w4_xqh, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu, %tmp_b, %w4_xql) : [index, index](index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer, buffer, buffer)")
                lines.append(f"      kernel.launch @agnes_moe_w4_wmma64[%c_10, %band_groups](%P, %c_2560, %c_5, %c_8, %P, %band_groups, %b_true, %b_true, %b_false, %moe_groups, %moe_gc, %moe_rlist, %moe_gu, %tmp_b, %w4_xql, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, index](index, index, index, index, index, index, i1, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
                lines.append("      kernel.launch @agnes_route_band[](%P, %band_groups, %band_pid1, %band_pairs, %route_ids, %moe_groups, %moe_gc, %moe_rlist) : [](index, index, index, index, buffer, buffer, buffer, buffer)")
                lines.append(f"      kernel.launch @agnes_mixed_g[%band_groups, %band_take](%band_start0, %band_take, %P, %c_1280, %c_10, %c_16, %T, %band_groups, %moe_groups, %moe_gc, %moe_rlist, %w4_xqh, %w4_xsc, %{lp}_guc, %{lp}_gus, %moe_gu, %tmp_b, %w4_xql, %T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %mlp_inj, {next_nw_var}, %x4, %hc_norm, %hc_inj, %blk_out) : [index, index](index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<838860800xi8>, view<13107200xi8>, buffer, buffer, buffer, index, buffer, buffer, buffer, buffer, buffer, view<40960xi8>, buffer, buffer, buffer, buffer)")
                lines.append(f"      kernel.launch @agnes_moe_w4_wmma64[%c_10, %band_groups](%P, %c_2560, %c_5, %c_8, %P, %band_groups, %b_true, %b_true, %b_false, %moe_groups, %moe_gc, %moe_rlist, %moe_gu, %tmp_b, %w4_xql, %{lp}_dnc, %{lp}_dns, %moe_dn) : [index, index](index, index, index, index, index, index, i1, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, view<419430400xi8>, view<13107200xi8>, buffer)")
                lines.append(f"      kernel.launch @agnes_red_slice[%band_recs](%band_start1, %T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %mlp_inj, {next_nw_var}, %x4, %hc_norm, %hc_inj, %blk_out) : [index](index, index, buffer, buffer, buffer, buffer, buffer, view<40960xi8>, buffer, buffer, buffer, buffer)")
                lines.append("    } else {")
                lines.append(f"      kernel.launch @agnes_moe_reduce_inject_norm_f32_late[%T](%T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %mlp_inj, {next_nw_var}, %x4, %hc_norm, %hc_inj, %blk_out) : [index](index, buffer, buffer, buffer, buffer, buffer, view<40960xi8>, buffer, buffer, buffer, buffer)")
                lines.append("    }")
                lines.append("  } else {")
                lines.append("    kernel.launch @agnes_moe_reduce_hc_inject[%T](%T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %mlp_inj, %x4) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")
                lines.append("  }")
        else:
            lines.append("  kernel.launch @agnes_moe_reduce_hc_inject[%T](%T, %moe_dn, %route_ws, %tmp_a, %gdn_a, %hc_inj, %x4) : [index](index, buffer, buffer, buffer, buffer, buffer, buffer)")

        if l in DFLASH_TAP_LAYERS:
            tap_idx = DFLASH_TAP_LAYERS[l]
            lines.append(f"  kernel.launch @agnes_tap_hc_mean[%T](%T, %c_{tap_idx}, %x4, %residual) : [index](index, index, buffer, buffer)")
        lines.append("")

    assert gdn_idx == 42 and qsa_idx == 14

    lines.append("  // ================= Final mHC4 Mixer + LM Head + Sampler =================")
    if not is_verify:
        emit_mhc4_pre(lines, "final_hc", False, "fhc", is_verify_dyn=False, prebound_nw="%fhc_nw", norm_skip_cond="%not_moe_wmma")
    else:
        emit_mhc4_pre(lines, "final_hc", False, "fhc", is_verify_dyn=is_verify)
    if is_verify:
        lines.append("  kernel.launch @agnes_verify_build_preds[](%T, %S, %R_cap, %metadata, %pred_meta, %pred_row_map, %pred_nact) : [](index, index, index, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_compact_rows[%R_cap](%T, %R_cap, %blk_in, %pred_row_map, %pred_nact, %pred_h) : [index](index, index, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_df_fp8_wmma_t16[%c_3880, %pred_nact](%c_248320, %c_2560, %R_cap, %b_false, %b_false, %pred_nact, %pred_h, %lmh_c, %lmh_s, %logits) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<635699200xi8>, view<19865600xi8>, buffer)")
        lines.append("  kernel.launch @agnes_chunk_max_248320[%R_cap](%R_cap, %pred_meta, %logits, %partials) : [index](index, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_sample_spans[%R_cap](%R_cap, %pred_meta, %logits, %partials, %preds) : [index](index, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_spec_accept[](%S, %R_cap, %T, %metadata, %tokens, %preds, %results, %committed) : [](index, index, index, buffer, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_ple_commit_spec[%S](%T, %S, %R_cap, %metadata, %results, %origins, %arena, %span_spec_base, %spec_ple_gvn, %tokens) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_gdn_conv_commit_all[%S](%S, %R_cap, %metadata, %results, %origins, %arena, %span_spec_base, %spec_gdn_raw) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_gdn_delta_commit_all[%S](%S, %R_cap, %metadata, %results, %origins, %arena, %span_spec_base, %spec_gdn_qkv, %spec_gdn_ab, %spec_gdn_params) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
    else:
        gather_start = len(lines)
        lines.append("  kernel.launch @agnes_gather_last[%S](%T, %S, %metadata, %blk_in, %blk_out, %short) : [index](index, index, buffer, buffer, buffer, i1)")
        # Derive both row dimensions and routing from the compacted shape.
        import re
        dims = re.compile(r"%(?:T(?:_pad|_t(?:4|16|32|64))?|P|whole_route|split_route)\b")
        for ix in range(last_start, len(lines)):
            lines[ix] = dims.sub(lambda m: "%last_" + m[0][1:], lines[ix])
        lines.append("  scf.if %use_wmma_s {")
        lines.append("    kernel.launch @agnes_fp8_blk64_wmma[%c_3880, %S_t64](%c_248320, %c_2560, %S, %b_false, %blk_out, %lmh_c, %lmh_s, %logits) : [index, index](index, index, index, i1, buffer, view<635699200xi8>, view<19865600xi8>, buffer)")
        lines.append("  } else {")
        lines.append("    scf.if %use_t4_s {")
        lines.append("      kernel.launch @agnes_fp8_blk64_gemm_t4[%c_62080, %S_t4](%c_248320, %c_2560, %S, %b_false, %blk_out, %lmh_c, %lmh_s, %logits) : [index, index](index, index, index, i1, buffer, view<635699200xi8>, view<19865600xi8>, buffer)")
        lines.append("    } else {")
        lines.append("      kernel.launch @agnes_fp8_blk64_gemv[%c_62080, %S](%c_248320, %c_2560, %S, %blk_out, %lmh_c, %lmh_s, %logits) : [index, index](index, index, index, buffer, view<635699200xi8>, view<19865600xi8>, buffer)")
        lines.append("    }")
        lines.append("  }")
        lines.append("  kernel.launch @agnes_chunk_max_248320[%S](%S, %metadata, %logits, %partials) : [index](index, buffer, buffer, buffer)")
        lines.append("  kernel.launch @agnes_sample_spans[%S](%S, %metadata, %logits, %partials, %outputs) : [index](index, buffer, buffer, buffer, buffer)")
        lines.append("  scf.if %emit_logits {")
        lines.append("    kernel.launch @agnes_logits_export[%S](%S, %logit_slots, %metadata, %logits, %outputs) : [index](index, index, buffer, buffer, buffer)")
        lines.append("  }")
        # Only the first page can export logits. logit_slots <= rows <= 4.
        # A live span carries all nine words including absolute position and seed.
        # The LM projection uses WMMA on every S>4096, including the last page.
        head_lines = lines[gather_start:]
        for i in range(gather_start, len(lines)):
            lines[i] = re.sub(r"%S\b", "%head_n", lines[i].replace("%S_t64", "%head_groups"))
        for start in range(4096, 32768, 4096):
            lines.append(f"  scf.if %more_heads_{start} {{")
            lines.append(f"    kernel.launch @agnes_head_bind[](%S, %c_{start}, %metadata, %tmp_a) : [](index, index, buffer, buffer)")
            for name in ("gather_last", "fp8_blk64_wmma", "chunk_max_248320", "sample_spans"):
                launch = next(l for l in head_lines if "kernel.launch @agnes_" + name + "[" in l)
                launch = launch.replace("%S_t64", "%c_64").replace("%metadata", "%tmp_a").replace("%outputs", "%tmp_b")
                lines.append("    " + re.sub(r"%S\b", "%c_4096", launch).lstrip())
            lines.append(f"    kernel.launch @agnes_head_store[](%S, %c_{start}, %metadata, %tmp_b, %outputs) : [](index, index, buffer, buffer, buffer)")
            lines.append("  }")



def emit_draft_warm(lines, dflash_fmt: str = "bf16"):
    """Emit @llm_draft_warm: 6-gram ring append + DFlash2 fc/hidden_norm/5x(k_proj+v_proj) -> %carry KV ring."""
    lines.append("command.def public @llm_draft_warm() launch(%dflash_kv: buffer, %dflash_fc: buffer, %residual: buffer, %accepted: buffer, %carry: buffer, %origins: buffer, %tokens: buffer) {")
    lines.append("  %source_T = config.get @llm.tokens : index")
    lines.append("  %S = config.get @llm.spans : index")
    for c in (0, 1, 2, 3, 4, 10, 15, 16, 40, 50, 64, 160, 1024, 2048, 2560, 12800):
        lines.append(f"  %c_{c} = index.constant {c} : index")
    lines.append("  %b_true = scalar.constant true : i1")
    lines.append("  %b_false = scalar.constant false : i1")
    lines.append("")
    # Each span contributes at most its last 2048 positions. Only the
    # history update and the residual source index the full input.
    lines.append("  %ring_rows = index.mul %S, %c_2048 : index")
    lines.append("  %T = index.min %source_T, %ring_rows : index")
    lines.append("  %o12 = index.constant 12 : offset")
    lines.append("  %sz_wl = index.scale %T, %o12 : index, offset -> offset")
    lines.append("  %warm_list = buffer.alloca<global> align(256) %sz_wl : buffer")
    lines.append("  %sz_nw = index.constant 16 : offset")
    lines.append("  %n_warm = buffer.alloca<global> align(256) %sz_nw : buffer")
    lines.append("  %o25600 = index.constant 25600 : offset")
    lines.append("  %sz_taps = index.scale %T, %o25600 : index, offset -> offset")
    lines.append("  %warm_taps = buffer.alloca<global> align(256) %sz_taps : buffer")
    lines.append("  %o10240 = index.constant 10240 : offset")
    lines.append("  %sz_ctx = index.scale %T, %o10240 : index, offset -> offset")
    lines.append("  %ctx_raw = buffer.alloca<global> align(256) %sz_ctx : buffer")
    lines.append("  %ctx_h = buffer.alloca<global> align(256) %sz_ctx : buffer")
    lines.append("  %o4096 = index.constant 4096 : offset")
    lines.append("  %sz_kv = index.scale %T, %o4096 : index, offset -> offset")
    lines.append("  %k_tmp = buffer.alloca<global> align(256) %sz_kv : buffer")
    lines.append("  %v_tmp = buffer.alloca<global> align(256) %sz_kv : buffer")
    lines.append("")
    lines.append("  kernel.launch @agnes_warm_hist[%S](%source_T, %S, %accepted, %carry, %tokens) : [index](index, index, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_warm_build_list[](%T, %S, %accepted, %warm_list, %n_warm) : [](index, index, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_warm_gather_taps[%n_warm](%source_T, %T, %residual, %warm_list, %warm_taps) : [buffer](index, index, buffer, buffer, buffer)")
    if dflash_fmt == "bf16":
        lines.append('  %fc_w = command.parameter %dflash_fc, "fc.weight" : view<65536000xi8>')
        lines.append('  %hn_w = command.parameter %dflash_fc, "hidden_norm.weight" : view<5120xi8>')
        lines.append("  kernel.launch @agnes_df_bf16_wmma_t16[%c_40, %n_warm](%c_2560, %c_12800, %T, %b_true, %n_warm, %warm_taps, %fc_w, %ctx_raw) : [index, buffer](index, index, index, i1, buffer, buffer, view<65536000xi8>, buffer)")
        lines.append("  kernel.launch @agnes_df_rmsnorm[%n_warm](%T, %ctx_raw, %hn_w, %ctx_h) : [buffer](index, buffer, view<5120xi8>, buffer)")
        for l in range(5):
            lines.append(f'  %l{l}_kp = command.parameter %dflash_kv, "layers.{l}.self_attn.k_proj.weight" : view<5242880xi8>')
            lines.append(f'  %l{l}_vp = command.parameter %dflash_kv, "layers.{l}.self_attn.v_proj.weight" : view<5242880xi8>')
            lines.append(f'  %l{l}_kn = command.parameter %dflash_kv, "layers.{l}.self_attn.k_norm.weight" : view<256xi8>')
        for l in range(5):
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_16, %n_warm](%c_1024, %c_2560, %T, %b_false, %n_warm, %ctx_h, %l{l}_kp, %k_tmp) : [index, buffer](index, index, index, i1, buffer, buffer, view<5242880xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_16, %n_warm](%c_1024, %c_2560, %T, %b_false, %n_warm, %ctx_h, %l{l}_vp, %v_tmp) : [index, buffer](index, index, index, i1, buffer, buffer, view<5242880xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_warm_kv_store[%n_warm](%T, %c_{l}, %warm_list, %k_tmp, %v_tmp, %l{l}_kn, %carry) : [buffer](index, index, buffer, buffer, buffer, view<256xi8>, buffer)")
    else:
        # Both fp8 and w4 use FP8-blk64 on warm tensors (fc, k_proj, v_proj) for 2x bandwidth savings & 0 prefill regression!
        lines.append('  %fc_c = command.parameter %dflash_fc, "fc.codes" : view<32768000xi8>')
        lines.append('  %fc_s = command.parameter %dflash_fc, "fc.scales" : view<1024000xi8>')
        lines.append('  %hn_w = command.parameter %dflash_fc, "hidden_norm.weight" : view<5120xi8>')
        lines.append("  %df_tile = index.cmp uge, %T, %c_1024 : index")
        lines.append("  %df_wsize = index.constant 65536000 : offset")
        lines.append("  %df_t15 = index.add %T, %c_15 : index")
        lines.append("  %df_n16 = index.div %df_t15, %c_16 : index")
        lines.append("  %df_pad = index.mul %df_n16, %c_16 : index")
        lines.append("  %df_xsize = index.scale %df_pad, %o25600 : index, offset -> offset")
        lines.append("  %df_min = index.constant 256 : offset")
        lines.append("  %df_wc = scf.select %df_tile, %df_wsize, %df_min : offset")
        lines.append("  %df_xc = scf.select %df_tile, %df_xsize, %df_min : offset")
        lines.append("  %df_wtmp = buffer.alloca<global> align(256) %df_wc : buffer")
        lines.append("  %df_xtmp = buffer.alloca<global> align(256) %df_xc : buffer")
        lines.append("  scf.if %df_tile {")
        lines.append("    kernel.launch @agnes_df_tile_w[%c_50, %c_160](%c_2560, %c_12800, %fc_c, %fc_s, %df_wtmp) : [index, index](index, index, view<32768000xi8>, view<1024000xi8>, buffer)")
        lines.append("    kernel.launch @agnes_df_tile_x[%c_50, %n_warm](%T, %c_12800, %warm_taps, %n_warm, %df_xtmp) : [index, buffer](index, index, buffer, buffer, buffer)")
        lines.append("    kernel.launch @agnes_df_warm_wmma64[%c_40, %n_warm](%c_2560, %c_12800, %T, %df_xtmp, %df_wtmp, %n_warm, %ctx_raw) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer)")
        lines.append("  } else {")
        lines.append("  kernel.launch @agnes_df_fp8_wmma_t16[%c_40, %n_warm](%c_2560, %c_12800, %T, %b_true, %b_false, %n_warm, %warm_taps, %fc_c, %fc_s, %ctx_raw) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<32768000xi8>, view<1024000xi8>, buffer)")
        lines.append("  }")
        lines.append("  kernel.launch @agnes_df_rmsnorm[%n_warm](%T, %ctx_raw, %hn_w, %ctx_h) : [buffer](index, buffer, view<5120xi8>, buffer)")
        lines.append("  scf.if %df_tile {")
        lines.append("    kernel.launch @agnes_df_tile_h[%c_10, %n_warm](%T, %c_2560, %ctx_h, %n_warm, %df_xtmp) : [index, buffer](index, index, buffer, buffer, buffer)")
        lines.append("  }")
        for l in range(5):
            lines.append(f'  %l{l}_kpc = command.parameter %dflash_kv, "layers.{l}.self_attn.k_proj.codes" : view<2621440xi8>')
            lines.append(f'  %l{l}_kps = command.parameter %dflash_kv, "layers.{l}.self_attn.k_proj.scales" : view<81920xi8>')
            lines.append(f'  %l{l}_vpc = command.parameter %dflash_kv, "layers.{l}.self_attn.v_proj.codes" : view<2621440xi8>')
            lines.append(f'  %l{l}_vps = command.parameter %dflash_kv, "layers.{l}.self_attn.v_proj.scales" : view<81920xi8>')
            lines.append(f'  %l{l}_kn = command.parameter %dflash_kv, "layers.{l}.self_attn.k_norm.weight" : view<256xi8>')
        for l in range(5):
            lines.append("  scf.if %df_tile {")
            for p in ("k", "v"):
                lines.append(f"    kernel.launch @agnes_df_tile_w[%c_10, %c_64](%c_1024, %c_2560, %l{l}_{p}pc, %l{l}_{p}ps, %df_wtmp) : [index, index](index, index, view<2621440xi8>, view<81920xi8>, buffer)")
                lines.append(f"    kernel.launch @agnes_df_warm_wmma64[%c_16, %n_warm](%c_1024, %c_2560, %T, %df_xtmp, %df_wtmp, %n_warm, %{p}_tmp) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer)")
            lines.append("  } else {")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_warm](%c_1024, %c_2560, %T, %b_false, %b_false, %n_warm, %ctx_h, %l{l}_kpc, %l{l}_kps, %k_tmp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_warm](%c_1024, %c_2560, %T, %b_false, %b_false, %n_warm, %ctx_h, %l{l}_vpc, %l{l}_vps, %v_tmp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append("  }")
            lines.append(f"  kernel.launch @agnes_warm_kv_store[%n_warm](%T, %c_{l}, %warm_list, %k_tmp, %v_tmp, %l{l}_kn, %carry) : [buffer](index, index, buffer, buffer, buffer, view<256xi8>, buffer)")
    lines.append("  command.return")
    lines.append("}")
    lines.append("")


def emit_draft_propose(lines, dflash_fmt: str = "bf16"):
    """Emit @llm_draft_propose: 6-gram fast path -> 5-layer bidirectional DFlash2 -> lm_head top-16 -> codebook selector."""
    lines.append("command.def public @llm_draft_propose() launch(%weights: buffer, %dflash: buffer, %metadata: buffer, %tokens: buffer, %origins: buffer, %arena: buffer, %carry: buffer) {")
    lines.append("  %S_cap = config.get @llm.spans : index")
    lines.append("  %W = config.get @llm.width : index")
    lines.append("  %ep_S = config.get @llm.epoch_spans : index")
    lines.append("  %ep_T = config.get @llm.epoch_tokens : index")
    for c in (0, 1, 2, 3, 4, 10, 16, 30, 40, 64, 120, 160, 256, 480, 640, 1024, 2560, 3880, 4096, 7680, 248320):
        lines.append(f"  %c_{c} = index.constant {c} : index")
    lines.append("  %b_true = scalar.constant true : i1")
    lines.append("  %b_false = scalar.constant false : i1")
    lines.append("  %Wm1 = index.sub %W, %c_1 : index")
    lines.append("  %Bcap = index.mul %S_cap, %W : index")
    lines.append("  %Pcap = index.mul %S_cap, %Wm1 : index")
    lines.append("")

    # Compact scratch allocations (Bcap <= 32, Pcap <= 28)
    lines.append("  %o16 = index.constant 16 : offset")
    lines.append("  %need_df = buffer.alloca<global> align(256) %o16 : buffer")
    lines.append("  %df_span_map = buffer.alloca<global> align(256) %o16 : buffer")
    lines.append("  %n_df_spans = buffer.alloca<global> align(256) %o16 : buffer")
    lines.append("  %n_df_toks = buffer.alloca<global> align(256) %o16 : buffer")
    lines.append("  %n_df_pred = buffer.alloca<global> align(256) %o16 : buffer")

    df_allocs = [
        ("df_h", "%Bcap", 10240),
        ("df_x", "%Bcap", 10240),
        ("df_conv", "%Bcap", 10240),
        ("df_y", "%Bcap", 10240),
        ("df_kp", "%Bcap", 2560),
        ("df_q", "%Bcap", 16384),
        ("df_q_rot", "%Bcap", 16384),
        ("df_attn", "%Bcap", 16384),
        ("df_k", "%Bcap", 4096),
        ("df_v", "%Bcap", 4096),
        ("df_sk", "%Bcap", 2048),
        ("df_sv", "%Bcap", 2048),
        ("df_mlp_g", "%Bcap", 30720),
        ("df_mlp_u", "%Bcap", 30720),
        ("df_mlp_m", "%Bcap", 30720),
        ("df_final", "%Pcap", 10240),
        ("df_sel_q", "%Pcap", 1024),
        ("df_logits", "%Pcap", 993280),
        ("df_partials", "%Pcap", 7760),
        ("df_top_ids", "%Pcap", 64),
        ("df_top_sc", "%Pcap", 64),
    ]
    if dflash_fmt == "w4":
        df_allocs.extend([
            ("df_xqh", "%Bcap", 4096),
            ("df_xql", "%Bcap", 4096),
            ("df_xsc", "%Bcap", 256),
        ])
    for name, cnt, stride in df_allocs:
        lines.append(f"  %sz_{name}_s = index.constant {stride} : offset")
        lines.append(f"  %sz_{name} = index.scale {cnt}, %sz_{name}_s : index, offset -> offset")
        lines.append(f"  %{name} = buffer.alloca<global> align(256) %sz_{name} : buffer")
    lines.append("")

    # 1. 6-gram fast path (on hit across all spans, n_df_toks=0 and all DFlash2 kernels are 0-WG no-ops!)
    lines.append("  kernel.launch @agnes_ngram6_propose[%S_cap](%S_cap, %W, %ep_S, %ep_T, %metadata, %tokens, %carry, %need_df) : [index](index, index, index, index, buffer, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_df_plan_propose[](%S_cap, %W, %need_df, %df_span_map, %n_df_spans, %n_df_toks, %n_df_pred) : [](index, index, buffer, buffer, buffer, buffer, buffer)")
    lines.append("")

    # 2. Bind shared parameter prefixes in exact matching order
    lines.append('  %emb_w = command.parameter %weights, "embed_tokens.weight" : view<1271398400xi8>')
    lines.append('  %lmh_c = command.parameter %weights, "lm_head.codes" : view<635699200xi8>')
    lines.append('  %lmh_s = command.parameter %weights, "lm_head.scales" : view<19865600xi8>')
    if dflash_fmt == "bf16":
        for l in range(5):
            lines.append(f'  %d{l}_kp = command.parameter %dflash, "layers.{l}.self_attn.k_proj.weight" : view<5242880xi8>')
            lines.append(f'  %d{l}_vp = command.parameter %dflash, "layers.{l}.self_attn.v_proj.weight" : view<5242880xi8>')
            lines.append(f'  %d{l}_kn = command.parameter %dflash, "layers.{l}.self_attn.k_norm.weight" : view<256xi8>')
    else:
        for l in range(5):
            lines.append(f'  %d{l}_kpc = command.parameter %dflash, "layers.{l}.self_attn.k_proj.codes" : view<2621440xi8>')
            lines.append(f'  %d{l}_kps = command.parameter %dflash, "layers.{l}.self_attn.k_proj.scales" : view<81920xi8>')
            lines.append(f'  %d{l}_vpc = command.parameter %dflash, "layers.{l}.self_attn.v_proj.codes" : view<2621440xi8>')
            lines.append(f'  %d{l}_vps = command.parameter %dflash, "layers.{l}.self_attn.v_proj.scales" : view<81920xi8>')
            lines.append(f'  %d{l}_kn = command.parameter %dflash, "layers.{l}.self_attn.k_norm.weight" : view<256xi8>')
    lines.append("  kernel.launch @agnes_df_embed_init[%n_df_toks](%S_cap, %W, %ep_S, %ep_T, %metadata, %tokens, %df_span_map, %emb_w, %df_h) : [buffer](index, index, index, index, buffer, buffer, buffer, view<1271398400xi8>, buffer)")
    lines.append("")

    # 3. 5 DFlash2 bidirectional layers
    lines.append('  %l0_in = command.parameter %dflash, "layers.0.input_layernorm.weight" : view<5120xi8>')
    lines.append("  kernel.launch @agnes_df_rmsnorm[%n_df_toks](%Bcap, %df_h, %l0_in, %df_x) : [buffer](index, buffer, view<5120xi8>, buffer)")
    for l in range(5):
        lines.append(f"  // ---- DFlash2 Layer {l} ({dflash_fmt}) ----")
        lines.append(f'  %d{l}_abk = command.parameter %dflash, "layers.{l}.attention_conv.base_kernel" : view<20480xi8>')
        lines.append(f'  %d{l}_qn = command.parameter %dflash, "layers.{l}.self_attn.q_norm.weight" : view<256xi8>')
        lines.append(f'  %d{l}_pan = command.parameter %dflash, "layers.{l}.post_attention_layernorm.weight" : view<5120xi8>')
        lines.append(f'  %d{l}_mbk = command.parameter %dflash, "layers.{l}.mlp_conv.base_kernel" : view<20480xi8>')
        if dflash_fmt == "bf16":
            lines.append(f'  %d{l}_akp = command.parameter %dflash, "layers.{l}.attention_conv.kernel_projection.weight" : view<3276800xi8>')
            lines.append(f'  %d{l}_qp = command.parameter %dflash, "layers.{l}.self_attn.q_proj.weight" : view<20971520xi8>')
            lines.append(f'  %d{l}_op = command.parameter %dflash, "layers.{l}.self_attn.o_proj.weight" : view<20971520xi8>')
            lines.append(f'  %d{l}_mkp = command.parameter %dflash, "layers.{l}.mlp_conv.kernel_projection.weight" : view<3276800xi8>')
            lines.append(f'  %d{l}_gp = command.parameter %dflash, "layers.{l}.mlp.gate_proj.weight" : view<39321600xi8>')
            lines.append(f'  %d{l}_up = command.parameter %dflash, "layers.{l}.mlp.up_proj.weight" : view<39321600xi8>')
            lines.append(f'  %d{l}_dp = command.parameter %dflash, "layers.{l}.mlp.down_proj.weight" : view<39321600xi8>')

            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %n_df_toks, %df_x, %d{l}_akp, %df_kp) : [index, buffer](index, index, index, i1, buffer, buffer, view<3276800xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_abk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_64, %n_df_toks](%c_4096, %c_2560, %Bcap, %b_false, %n_df_toks, %df_conv, %d{l}_qp, %df_q) : [index, buffer](index, index, index, i1, buffer, buffer, view<20971520xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %n_df_toks, %df_conv, %d{l}_kp, %df_k) : [index, buffer](index, index, index, i1, buffer, buffer, view<5242880xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %n_df_toks, %df_conv, %d{l}_vp, %df_v) : [index, buffer](index, index, index, i1, buffer, buffer, view<5242880xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_qkv_prep[%n_df_toks](%S_cap, %W, %ep_S, %metadata, %df_span_map, %df_q, %df_k, %df_v, %d{l}_qn, %d{l}_kn, %df_q_rot, %df_sk, %df_sv) : [buffer](index, index, index, buffer, buffer, buffer, buffer, buffer, view<256xi8>, view<256xi8>, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_attn_bidir[%n_df_toks](%S_cap, %W, %ep_S, %c_{l}, %metadata, %df_span_map, %carry, %df_q_rot, %df_sk, %df_sv, %df_attn) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_40, %n_df_toks](%c_2560, %c_4096, %Bcap, %b_false, %n_df_toks, %df_attn, %d{l}_op, %df_y) : [index, buffer](index, index, index, i1, buffer, buffer, view<20971520xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_add_rms[%n_df_toks](%Bcap, %W, %b_true, %df_y, %df_kp, %d{l}_abk, %d{l}_pan, %df_h, %df_x) : [buffer](index, index, i1, buffer, buffer, view<20480xi8>, view<5120xi8>, buffer, buffer)")

            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %n_df_toks, %df_x, %d{l}_mkp, %df_kp) : [index, buffer](index, index, index, i1, buffer, buffer, view<3276800xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_mbk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_120, %n_df_toks](%c_7680, %c_2560, %Bcap, %b_false, %n_df_toks, %df_conv, %d{l}_gp, %df_mlp_g) : [index, buffer](index, index, index, i1, buffer, buffer, view<39321600xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_120, %n_df_toks](%c_7680, %c_2560, %Bcap, %b_false, %n_df_toks, %df_conv, %d{l}_up, %df_mlp_u) : [index, buffer](index, index, index, i1, buffer, buffer, view<39321600xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_swiglu[%n_df_toks](%Bcap, %df_mlp_g, %df_mlp_u, %df_mlp_m) : [buffer](index, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_bf16_wmma_t16[%c_40, %n_df_toks](%c_2560, %c_7680, %Bcap, %b_false, %n_df_toks, %df_mlp_m, %d{l}_dp, %df_y) : [index, buffer](index, index, index, i1, buffer, buffer, view<39321600xi8>, buffer)")
        elif dflash_fmt == "fp8":
            lines.append(f'  %d{l}_akpc = command.parameter %dflash, "layers.{l}.attention_conv.kernel_projection.codes" : view<1638400xi8>')
            lines.append(f'  %d{l}_akps = command.parameter %dflash, "layers.{l}.attention_conv.kernel_projection.scales" : view<51200xi8>')
            lines.append(f'  %d{l}_qpc = command.parameter %dflash, "layers.{l}.self_attn.q_proj.codes" : view<10485760xi8>')
            lines.append(f'  %d{l}_qps = command.parameter %dflash, "layers.{l}.self_attn.q_proj.scales" : view<327680xi8>')
            lines.append(f'  %d{l}_opc = command.parameter %dflash, "layers.{l}.self_attn.o_proj.codes" : view<10485760xi8>')
            lines.append(f'  %d{l}_ops = command.parameter %dflash, "layers.{l}.self_attn.o_proj.scales" : view<327680xi8>')
            lines.append(f'  %d{l}_mkpc = command.parameter %dflash, "layers.{l}.mlp_conv.kernel_projection.codes" : view<1638400xi8>')
            lines.append(f'  %d{l}_mkps = command.parameter %dflash, "layers.{l}.mlp_conv.kernel_projection.scales" : view<51200xi8>')
            lines.append(f'  %d{l}_gpc = command.parameter %dflash, "layers.{l}.mlp.gate_proj.codes" : view<19660800xi8>')
            lines.append(f'  %d{l}_gps = command.parameter %dflash, "layers.{l}.mlp.gate_proj.scales" : view<614400xi8>')
            lines.append(f'  %d{l}_upc = command.parameter %dflash, "layers.{l}.mlp.up_proj.codes" : view<19660800xi8>')
            lines.append(f'  %d{l}_ups = command.parameter %dflash, "layers.{l}.mlp.up_proj.scales" : view<614400xi8>')
            lines.append(f'  %d{l}_dpc = command.parameter %dflash, "layers.{l}.mlp.down_proj.codes" : view<19660800xi8>')
            lines.append(f'  %d{l}_dps = command.parameter %dflash, "layers.{l}.mlp.down_proj.scales" : view<614400xi8>')

            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_x, %d{l}_akpc, %d{l}_akps, %df_kp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<1638400xi8>, view<51200xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_abk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_64, %n_df_toks](%c_4096, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_qpc, %d{l}_qps, %df_q) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<10485760xi8>, view<327680xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_kpc, %d{l}_kps, %df_k) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_vpc, %d{l}_vps, %df_v) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_qkv_prep[%n_df_toks](%S_cap, %W, %ep_S, %metadata, %df_span_map, %df_q, %df_k, %df_v, %d{l}_qn, %d{l}_kn, %df_q_rot, %df_sk, %df_sv) : [buffer](index, index, index, buffer, buffer, buffer, buffer, buffer, view<256xi8>, view<256xi8>, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_attn_bidir[%n_df_toks](%S_cap, %W, %ep_S, %c_{l}, %metadata, %df_span_map, %carry, %df_q_rot, %df_sk, %df_sv, %df_attn) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_40, %n_df_toks](%c_2560, %c_4096, %Bcap, %b_false, %b_false, %n_df_toks, %df_attn, %d{l}_opc, %d{l}_ops, %df_y) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<10485760xi8>, view<327680xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_add_rms[%n_df_toks](%Bcap, %W, %b_true, %df_y, %df_kp, %d{l}_abk, %d{l}_pan, %df_h, %df_x) : [buffer](index, index, i1, buffer, buffer, view<20480xi8>, view<5120xi8>, buffer, buffer)")

            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_x, %d{l}_mkpc, %d{l}_mkps, %df_kp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<1638400xi8>, view<51200xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_mbk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_120, %n_df_toks](%c_7680, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_gpc, %d{l}_gps, %df_mlp_g) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<19660800xi8>, view<614400xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_120, %n_df_toks](%c_7680, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_upc, %d{l}_ups, %df_mlp_u) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<19660800xi8>, view<614400xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_swiglu[%n_df_toks](%Bcap, %df_mlp_g, %df_mlp_u, %df_mlp_m) : [buffer](index, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_40, %n_df_toks](%c_2560, %c_7680, %Bcap, %b_false, %b_false, %n_df_toks, %df_mlp_m, %d{l}_dpc, %d{l}_dps, %df_y) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<19660800xi8>, view<614400xi8>, buffer)")
        else:
            # w4 hybrid: W4-N16K16 on q/o/gate/up/down (207 MB total, zero-LDS t8!), FP8-blk64 on k/v/conv (36 MB total)
            lines.append(f'  %d{l}_akpc = command.parameter %dflash, "layers.{l}.attention_conv.kernel_projection.codes" : view<1638400xi8>')
            lines.append(f'  %d{l}_akps = command.parameter %dflash, "layers.{l}.attention_conv.kernel_projection.scales" : view<51200xi8>')
            lines.append(f'  %d{l}_qpq = command.parameter %dflash, "layers.{l}.self_attn.q_proj.wq" : view<5242880xi8>')
            lines.append(f'  %d{l}_qps = command.parameter %dflash, "layers.{l}.self_attn.q_proj.wsc" : view<81920xi8>')
            lines.append(f'  %d{l}_opq = command.parameter %dflash, "layers.{l}.self_attn.o_proj.wq" : view<5242880xi8>')
            lines.append(f'  %d{l}_ops = command.parameter %dflash, "layers.{l}.self_attn.o_proj.wsc" : view<81920xi8>')
            lines.append(f'  %d{l}_mkpc = command.parameter %dflash, "layers.{l}.mlp_conv.kernel_projection.codes" : view<1638400xi8>')
            lines.append(f'  %d{l}_mkps = command.parameter %dflash, "layers.{l}.mlp_conv.kernel_projection.scales" : view<51200xi8>')
            lines.append(f'  %d{l}_gpq = command.parameter %dflash, "layers.{l}.mlp.gate_proj.wq" : view<9830400xi8>')
            lines.append(f'  %d{l}_gps = command.parameter %dflash, "layers.{l}.mlp.gate_proj.wsc" : view<153600xi8>')
            lines.append(f'  %d{l}_upq = command.parameter %dflash, "layers.{l}.mlp.up_proj.wq" : view<9830400xi8>')
            lines.append(f'  %d{l}_ups = command.parameter %dflash, "layers.{l}.mlp.up_proj.wsc" : view<153600xi8>')
            lines.append(f'  %d{l}_dpq = command.parameter %dflash, "layers.{l}.mlp.down_proj.wq" : view<9830400xi8>')
            lines.append(f'  %d{l}_dps = command.parameter %dflash, "layers.{l}.mlp.down_proj.wsc" : view<153600xi8>')

            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_x, %d{l}_akpc, %d{l}_akps, %df_kp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<1638400xi8>, view<51200xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_abk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_wht128_quant_g256[%c_10, %n_df_toks](%c_2560, %Bcap, %df_conv, %df_xqh, %df_xql, %df_xsc) : [index, buffer](index, index, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_w4_gemm_t8[%c_256, %n_df_toks](%c_4096, %c_10, %Bcap, %n_df_toks, %df_xqh, %df_xql, %df_xsc, %d{l}_qpq, %d{l}_qps, %df_q) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer, view<5242880xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_kpc, %d{l}_kps, %df_k) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_16, %n_df_toks](%c_1024, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_conv, %d{l}_vpc, %d{l}_vps, %df_v) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<2621440xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_qkv_prep[%n_df_toks](%S_cap, %W, %ep_S, %metadata, %df_span_map, %df_q, %df_k, %df_v, %d{l}_qn, %d{l}_kn, %df_q_rot, %df_sk, %df_sv) : [buffer](index, index, index, buffer, buffer, buffer, buffer, buffer, view<256xi8>, view<256xi8>, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_attn_bidir[%n_df_toks](%S_cap, %W, %ep_S, %c_{l}, %metadata, %df_span_map, %carry, %df_q_rot, %df_sk, %df_sv, %df_attn) : [buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_wht128_quant_g256[%c_16, %n_df_toks](%c_4096, %Bcap, %df_attn, %df_xqh, %df_xql, %df_xsc) : [index, buffer](index, index, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_w4_gemm_t8[%c_160, %n_df_toks](%c_2560, %c_16, %Bcap, %n_df_toks, %df_xqh, %df_xql, %df_xsc, %d{l}_opq, %d{l}_ops, %df_y) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer, view<5242880xi8>, view<81920xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_add_rms[%n_df_toks](%Bcap, %W, %b_true, %df_y, %df_kp, %d{l}_abk, %d{l}_pan, %df_h, %df_x) : [buffer](index, index, i1, buffer, buffer, view<20480xi8>, view<5120xi8>, buffer, buffer)")

            lines.append(f"  kernel.launch @agnes_df_fp8_wmma_t16[%c_10, %n_df_toks](%c_640, %c_2560, %Bcap, %b_false, %b_false, %n_df_toks, %df_x, %d{l}_mkpc, %d{l}_mkps, %df_kp) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<1638400xi8>, view<51200xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_conv_in[%n_df_toks](%Bcap, %W, %df_x, %df_kp, %d{l}_mbk, %df_conv) : [buffer](index, index, buffer, buffer, view<20480xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_wht128_quant_g256[%c_10, %n_df_toks](%c_2560, %Bcap, %df_conv, %df_xqh, %df_xql, %df_xsc) : [index, buffer](index, index, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_w4_gemm_t8[%c_480, %n_df_toks](%c_7680, %c_10, %Bcap, %n_df_toks, %df_xqh, %df_xql, %df_xsc, %d{l}_gpq, %d{l}_gps, %df_mlp_g) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer, view<9830400xi8>, view<153600xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_w4_gemm_t8[%c_480, %n_df_toks](%c_7680, %c_10, %Bcap, %n_df_toks, %df_xqh, %df_xql, %df_xsc, %d{l}_upq, %d{l}_ups, %df_mlp_u) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer, view<9830400xi8>, view<153600xi8>, buffer)")
            lines.append(f"  kernel.launch @agnes_df_swiglu[%n_df_toks](%Bcap, %df_mlp_g, %df_mlp_u, %df_mlp_m) : [buffer](index, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_wht128_quant_g256[%c_30, %n_df_toks](%c_7680, %Bcap, %df_mlp_m, %df_xqh, %df_xql, %df_xsc) : [index, buffer](index, index, buffer, buffer, buffer, buffer)")
            lines.append(f"  kernel.launch @agnes_df_w4_gemm_t8[%c_160, %n_df_toks](%c_2560, %c_30, %Bcap, %n_df_toks, %df_xqh, %df_xql, %df_xsc, %d{l}_dpq, %d{l}_dps, %df_y) : [index, buffer](index, index, index, buffer, buffer, buffer, buffer, view<9830400xi8>, view<153600xi8>, buffer)")

        if l < 4:
            lines.append(f'  %l{l+1}_in = command.parameter %dflash, "layers.{l+1}.input_layernorm.weight" : view<5120xi8>')
            lines.append(f"  kernel.launch @agnes_df_conv_add_rms[%n_df_toks](%Bcap, %W, %b_true, %df_y, %df_kp, %d{l}_mbk, %l{l+1}_in, %df_h, %df_x) : [buffer](index, index, i1, buffer, buffer, view<20480xi8>, view<5120xi8>, buffer, buffer)")
        else:
            lines.append(f"  kernel.launch @agnes_df_conv_add_rms[%n_df_toks](%Bcap, %W, %b_false, %df_y, %df_kp, %d{l}_mbk, %d{l}_pan, %df_h, %df_x) : [buffer](index, index, i1, buffer, buffer, view<20480xi8>, view<5120xi8>, buffer, buffer)")

    # 4. Final norm + exact FP8-blk64 lm_head + top-16 + candidate_selector path -> write %tokens
    lines.append('  %df_fn = command.parameter %dflash, "norm.weight" : view<5120xi8>')
    if dflash_fmt == "bf16":
        lines.append('  %sel_hp = command.parameter %dflash, "candidate_selector.hidden_projection.weight" : view<1310720xi8>')
    else:
        lines.append('  %sel_hpc = command.parameter %dflash, "candidate_selector.hidden_projection.codes" : view<655360xi8>')
        lines.append('  %sel_hps = command.parameter %dflash, "candidate_selector.hidden_projection.scales" : view<20480xi8>')
    lines.append('  %sel_pr = command.parameter %dflash, "candidate_selector.predecessor_codebook" : view<127139840xi8>')
    lines.append('  %sel_su = command.parameter %dflash, "candidate_selector.successor_codebook" : view<127139840xi8>')
    lines.append("  kernel.launch @agnes_df_final_norm[%n_df_pred](%Bcap, %Pcap, %W, %df_h, %df_fn, %df_final) : [buffer](index, index, index, buffer, view<5120xi8>, buffer)")
    # Only this launch reads the proposal tile count from n_df_pred[1].
    lines.append("  %draft_indirect = index.constant 0 : index")
    lines.append("  kernel.launch @agnes_df_fp8_wmma_t16[%draft_indirect, %n_df_pred](%c_248320, %c_2560, %Pcap, %b_false, %b_true, %n_df_pred, %df_final, %lmh_c, %lmh_s, %df_logits) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<635699200xi8>, view<19865600xi8>, buffer)")
    if dflash_fmt == "bf16":
        lines.append("  kernel.launch @agnes_df_bf16_wmma_t16[%c_4, %n_df_pred](%c_256, %c_2560, %Pcap, %b_false, %n_df_pred, %df_final, %sel_hp, %df_sel_q) : [index, buffer](index, index, index, i1, buffer, buffer, view<1310720xi8>, buffer)")
    else:
        lines.append("  kernel.launch @agnes_df_fp8_wmma_t16[%c_4, %n_df_pred](%c_256, %c_2560, %Pcap, %b_false, %b_false, %n_df_pred, %df_final, %sel_hpc, %sel_hps, %df_sel_q) : [index, buffer](index, index, index, i1, i1, buffer, buffer, view<655360xi8>, view<20480xi8>, buffer)")
    lines.append("  kernel.launch @agnes_df_chunk_max[%n_df_pred](%Pcap, %n_df_pred, %df_logits, %df_partials) : [buffer](index, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_df_top16[%n_df_pred](%Pcap, %df_logits, %df_partials, %df_top_ids, %df_top_sc) : [buffer](index, buffer, buffer, buffer, buffer)")
    lines.append("  kernel.launch @agnes_df_selector_commit[%n_df_spans](%S_cap, %Pcap, %W, %ep_S, %ep_T, %metadata, %tokens, %df_span_map, %df_top_ids, %df_top_sc, %df_sel_q, %sel_pr, %sel_su) : [buffer](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<127139840xi8>, view<127139840xi8>)")
    lines.append("  command.return")
    lines.append("}")
    lines.append("")


def prefill_body(file: str, template: str, bounds: dict[str, tuple[int, int]]) -> str:
    """Specialize a kernel-kit body for the larger Agnes prefill shapes.

    Keep the synchronized motif files intact. All arrays here use dynamic
    views, and the shared scratch is sized by expert count or hidden width.
    Match each assumption by operand and old bound so a kit change cannot
    silently invalidate an address calculation.
    """
    text = (OUT_PATH.parents[1] / "motif" / file).read_text(encoding="utf-8")
    start = text.index(f"template.def<@{template}>")
    start = text.index("\n", start) + 1
    body = text[start:text.index("\n  template.return", start)]
    for operand, (limit, maximum) in bounds.items():
        lower = 1 if operand.endswith("_arg") else 0
        old = f"range(%{operand}, {lower}, {limit})"
        if body.count(old) != 1:
            raise ValueError(f"{template} expected one {old}")
        body = body.replace(old, f"range(%{operand}, {lower}, {maximum})")
    return f"  // {template} with Agnes prefill bounds.\n{body}"


def draft_selector(dyluhn: bool) -> dict[str, str]:
    if not dyluhn:
        return dict(c1_gate="0.25",
                    check_confidence="        %pass_tau = scalar.cmpf oge, %pc_new, %tau : f32",
                    trim_prefix="    %kept_final = view.load %prev_lds[2] : view<4xi32> -> i32")

    # Four rows fit one verifier tile, including the anchor. For a single
    # active span open a second tile only if at least two more proposals pass.
    return dict(c1_gate="0.22", check_confidence="""\
        %tile_limit = scalar.constant 3 : i32
        %crosses = scalar.cmpi ugt, %slot_need, %tile_limit : i32
        %expensive = scalar.andi %is_c1, %crosses : i1
        %cost_tau = scalar.constant 0.35 : f32
        %threshold = scf.select %expensive, %cost_tau, %tau : f32
        %pass_tau = scalar.cmpf oge, %pc_new, %threshold : f32""",
                trim_prefix="""\
    %kept_raw = view.load %prev_lds[2] : view<4xi32> -> i32
    %d3 = scalar.constant 3 : i32
    %wide_floor = scalar.constant 5 : i32
    %narrow = scalar.minui %kept_raw, %d3 : i32
    %short = scalar.cmpi ult, %kept_raw, %wide_floor : i32
    %limit = scalar.andi %is_c1, %short : i1
    %kept_final = scf.select %limit, %narrow, %kept_raw : i32""")


def moe_verify(kdir: Path, dyluhn: bool) -> str:
    """Share the active-token indexing, dot products and reduction across both grids."""
    kernel = Template((kdir / "agnes_moe_verify.loom.in").read_text(encoding="utf-8").rstrip())
    dot = Template((kdir / "agnes_moe_verify_dot.loom.in").read_text(encoding="utf-8").rstrip())
    if not dyluhn:
        return kernel.substitute(
            suffix="", stride=16, threads=32, pair_grid="", grid="%M_t16",
            rows="index.assume %M_a [range(%M_a, 64, 4096), multiple_of(%M_a, 64)]",
            groups="index.assume %nkg_a [range(%nkg_a, 1, 32)]",
            steps="index.assume %ksteps_a [range(%ksteps_a, 8, 16), multiple_of(%ksteps_a, 8)]",
            half_steps="index.div %ksteps, %c2", lane="kernel.workitem.id<x>",
            input_row="scf.select %x_per_pair, %p, %tok_i",
            tile_coords="""\
  %tile_r = kernel.workgroup.id<x> : index
  %pa_r = kernel.workgroup.id<y> : index""",
            dot=f"""\
    %ih_v, %il_v = scf.if %is_g256 -> (vector<1xi32>, vector<1xi32>) {{
{dot.substitute(steps=8, values="%a8h, %a8l")}
      scf.yield %a8h, %a8l : vector<1xi32>, vector<1xi32>
    }} else {{
{dot.substitute(steps=4, values="%a4h, %a4l")}
      scf.yield %a4h, %a4l : vector<1xi32>, vector<1xi32>
    }}""")

    # Each wave still owns a 16-column tile. Both Agnes projections are
    # multiples of 32, so neither paired grid needs a partially active wave.
    def paired(suffix, rows, groups, steps, xrow):
        return kernel.substitute(
            suffix=suffix, stride=32, threads=64, grid="%grid",
            rows=f"index.constant {rows}", groups=f"index.constant {groups}",
            steps=f"index.constant {steps}", half_steps=f"index.constant {steps // 2}",
            lane="index.rem %th64, %c32", input_row=f"index.add {xrow}, %c0",
            pair_grid="""\
  %wave_cnt = index.constant 2 : index
  %grid = index.div %M_t16, %wave_cnt : index
""",
            tile_coords="""\
  %tile_pair = kernel.workgroup.id<x> : index
  %pa_r = kernel.workgroup.id<y> : index
  %th64 = kernel.workitem.id<x> : index
  %c32 = index.constant 32 : index
  %wave = index.div %th64, %c32 : index
  %tile_r = index.madd %tile_pair, %c2, %wave : index""",
            dot=dot.substitute(steps=steps // 2, values="%ih_v, %il_v"))

    return paired("_up", 1280, 10, 16, "%tok_i") + "\n\n" + paired("_down", 2560, 5, 8, "%p")


def kernel_source(kdir: Path, name: str, dyluhn: bool) -> str:
    if name == "agnes_dflash.loom":
        args = draft_selector(dyluhn)
    elif name in ("agnes_fp8_blk64.loom", "agnes_w4_n16k16.loom"):
        # Schedule neighboring time tiles together so both can reuse the
        # same weights. The grid and workgroup coordinates must change together.
        rows = "%M_wg" if name == "agnes_fp8_blk64.loom" else "%M_t16"
        args = dict(verify_grid=f"%ny, {rows}" if dyluhn else f"{rows}, %ny",
                    row_axis="y" if dyluhn else "x", time_axis="x" if dyluhn else "y",
                    grid_label="ceil(%n_act_tok / 4), M / 16" if dyluhn else "M / 16, ceil(%n_act_tok / 4)")
        if name == "agnes_w4_n16k16.loom":
            args["moe_verify"] = moe_verify(kdir, dyluhn)
    else:
        return (kdir / name).read_text(encoding="utf-8")
    return Template((kdir / (name + ".in")).read_text(encoding="utf-8")).substitute(args)


def generate(dflash_fmt: str = "bf16", *, dyluhn: bool = False) -> str:
    if dyluhn and dflash_fmt != "w4":
        raise ValueError("The Dyluhn recipe requires --dflash-format w4")
    lines: list[str] = []
    lines.append("// Auto-generated by packing/gen_llm.py — DO NOT HAND-EDIT.")
    lines.append("// Agnes-3.1-Pro (56L: 42 GDN + 14 QSA + L1 disk-backed PLE + mHC4 + NemoChonk W4-N16K16 + Surgical-FP8 + DFlash2 + 6-gram).")
    lines.append("")
    lines.append("amdgpu.target<gfx11-generic> @agnes_llm_w32 {subgroup_size = 32}")
    lines.append("")
    lines.append("// Vendored kernel kit template declarations")
    lines.append("template.decl @runtime.ngram6_search_ring(%hist_len: i32, %query_tok: i32, %do_search: i1, %hist_off: offset, %carry: buffer) -> (i32)")
    lines.append("")

    kdir = Path(__file__).resolve().parent / "kernels"
    for kname in ("agnes_arch.loom", "agnes_qsa_prefill.loom", "agnes_qsa_stridekv.loom", "agnes_gdn_prefill.loom", "agnes_fp8_blk64.loom", "agnes_fp8_mhc_prefill.loom", "agnes_w4_n16k16.loom", "agnes_moe_prefill.loom", "agnes_sample.loom", "agnes_spec.loom", "agnes_dflash.loom"):
        lines.append(f"// ==================== {kname} ====================")
        lines.append(kernel_source(kdir, kname, dyluhn).rstrip())
        lines.append("")

    lines.append("// Kernel wrappers around vendored kernel-kit templates")
    lines.append('kernel.def target(@agnes_llm_w32) export("agnes_fork") @agnes_fork(%spans: index) {')
    lines.append("  %c256 = index.constant 256 : index")
    lines.append("  %c1 = index.constant 1 : index")
    lines.append("  kernel.launch.config workgroups(%c256, %spans, %c1) workgroup_size(%c256, %c1, %c1) : index")
    lines.append("} launch(%spans_arg: index, %meta: buffer, %origins: buffer, %arena: buffer) {")
    lines.append("  %max_rows_arg = index.constant 4 : index")
    lines.append("  %vec4_count_arg = index.constant 8603152 : index")
    lines.append("  %skip_lo = index.constant 8603136 : index")
    lines.append("  %skip_hi = index.constant 8603152 : index")
    lines.append(prefill_body("recurrent_fork.loom", "runtime.recurrent_fork",
                              {"spans_arg": (8192, 32768)}))
    lines.append("  kernel.return")
    lines.append("}")
    lines.append("")
    # Ten pairs per token. At most 512 partial groups plus 327680 / 16
    # complete groups. The wider tile uses the same conservative bound.
    route_sort = prefill_body("moe_route_sort.loom", "moe.route_sort_tiled", {
        "pairs_arg": (131072, 327680), "ng_cap_arg": (16384, 20992),
        "c": (131072, 327680), "gi": (16383, 20991), "slot32": (131071, 327679),
    })
    lines.append('kernel.def target(@agnes_llm_w32) export("agnes_route_sort_16") @agnes_route_sort_16() {')
    lines.append("  %c1 = index.constant 1 : index")
    lines.append("  %c512 = index.constant 512 : index")
    lines.append("  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c512, %c1, %c1) : index")
    lines.append("} launch(%pairs_arg: index, %ng_cap_arg: index, %ids_a: buffer, %groups_a: buffer, %group_count_a: buffer, %route_list_a: buffer) {")
    lines.append("  %n_experts_arg = index.constant 512 : index")
    lines.append("  %tile_m_arg = index.constant 16 : index")
    lines.append(route_sort)
    lines.append("  kernel.return")
    lines.append("}")
    lines.append("")
    lines.append('kernel.def target(@agnes_llm_w32) export("agnes_route_sort_64") @agnes_route_sort_64() {')
    lines.append("  %c1 = index.constant 1 : index")
    lines.append("  %c512 = index.constant 512 : index")
    lines.append("  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c512, %c1, %c1) : index")
    lines.append("} launch(%pairs_arg: index, %ng_cap_arg: index, %ids_a: buffer, %groups_a: buffer, %group_count_a: buffer, %route_list_a: buffer) {")
    lines.append("  %n_experts_arg = index.constant 512 : index")
    lines.append("  %tile_m_arg = index.constant 64 : index")
    lines.append(route_sort)
    lines.append("  kernel.return")
    lines.append("}")
    lines.append("")
    lines.append('kernel.def target(@agnes_llm_w32) export("agnes_compact_rows") @agnes_compact_rows(%R: index) {')
    lines.append("  %c3 = index.constant 3 : index")
    lines.append("  %c1 = index.constant 1 : index")
    lines.append("  %c256 = index.constant 256 : index")
    lines.append("  kernel.launch.config workgroups(%c3, %R, %c1) workgroup_size(%c256, %c1, %c1) : index")
    lines.append("} launch(%T_arg: index, %max_active_arg: index, %hidden_a: buffer, %row_map_a: buffer, %n_active_a: buffer, %out_a: buffer) {")
    lines.append("  %hidden_arg = index.constant 2560 : index")
    lines.append(prefill_body("compact_logits.loom", "runtime.compact_active_rows",
                              {"T_arg": (8192, 32768)}))
    lines.append("  kernel.return")
    lines.append("}")
    lines.append("")
    lines.append("// Opt-in full-vocabulary logits export (card config llm.logits=true, default false).")
    lines.append('kernel.def target(@agnes_llm_w32) export("agnes_logits_export") @agnes_logits_export(%S: index) {')
    lines.append("  %c970 = index.constant 970 : index")
    lines.append("  %c1 = index.constant 1 : index")
    lines.append("  %c256 = index.constant 256 : index")
    lines.append("  kernel.launch.config workgroups(%S, %c970, %c1) workgroup_size(%c256, %c1, %c1) : index")
    lines.append("} launch(%S_a: index, %slots: index, %meta: buffer, %logits_b: buffer, %outputs_b: buffer) {")
    lines.append("  %S = index.assume %S_a [range(%S_a, 1, 32768)] : index")
    lines.append("  %o0 = index.constant 0 : offset")
    lines.append("  %o16 = index.constant 16 : offset")
    lines.append("  %c256 = index.constant 256 : index")
    lines.append("  %c0_i32 = scalar.constant 0 : i32")
    lines.append("  %c1_i32 = scalar.constant 1 : i32")
    lines.append("  %flag = scalar.constant 1073741824 : i32")
    lines.append("  %s_raw = kernel.workgroup.id<x> : index")
    lines.append("  %s = index.assume %s_raw [lt(%s_raw, %S)] : index")
    lines.append("  %ch_raw = kernel.workgroup.id<y> : index")
    lines.append("  %ch = index.assume %ch_raw [range(%ch_raw, 0, 969)] : index")
    lines.append("  %tid = kernel.workitem.id<x> : index")
    lines.append("  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>")
    lines.append("  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32")
    lines.append("  %si32 = index.cast %s : index to i32")
    lines.append("  %live = scalar.cmpi ult, %si32, %cnt32 : i32")
    lines.append("  scf.if %live {")
    lines.append("    %plan = buffer.view %meta[%o16] : buffer -> view<[%S]x9xi32>")
    lines.append("    %fl = view.load %plan[%s, 6] : view<[%S]x9xi32> -> i32")
    lines.append("    %sel_b = scalar.andi %fl, %c1_i32 : i32")
    lines.append("    %sel = scalar.cmpi ne, %sel_b, %c0_i32 : i32")
    lines.append("    %tk = view.load %plan[%s, 7] : view<[%S]x9xi32> -> i32")
    lines.append("    %wb = scalar.andi %tk, %flag : i32")
    lines.append("    %wanted = scalar.cmpi ne, %wb, %c0_i32 : i32")
    lines.append("    %wr = scalar.andi %sel, %wanted : i1")
    lines.append("    %hs = index.cmp ult, %s, %slots : index")
    lines.append("    %go = scalar.andi %wr, %hs : i1")
    lines.append("    scf.if %go {")
    lines.append("      %v0 = index.mul %ch, %c256 : index")
    lines.append("      %v = index.add %v0, %tid : index")
    lines.append("      %lv = buffer.view %logits_b[%o0] : buffer -> view<[%S]x248320xf32>")
    lines.append("      %x = view.load %lv[%s, %v] : view<[%S]x248320xf32> -> f32")
    lines.append("      %reg = index.constant 32768 : offset")
    lines.append("      %ov = buffer.view %outputs_b[%reg] : buffer -> view<[%S]x248320xf32>")
    lines.append("      view.store %x, %ov[%s, %v] : f32, view<[%S]x248320xf32>")
    lines.append("    }")
    lines.append("  }")
    lines.append("  kernel.return")
    lines.append("}")
    lines.append("")
    lines.append("config.decl @llm.context : %value: index where [range(%value, 128, 1048576)]")
    lines.append("config.decl @llm.pool : %value: index where [range(%value, 128, 33554432)]")
    lines.append("config.decl @llm.tokens : %value: index where [range(%value, 1, 32768)]")
    lines.append("config.decl @llm.spans : %value: index where [range(%value, 1, 32768)]")
    lines.append("config.def @llm.width = 1 : index")
    lines.append("config.def @llm.epoch_spans = 1 : index")
    lines.append("config.def @llm.epoch_tokens = 1 : index")
    lines.append("config.def @llm.logits = false : i1")
    lines.append("config.def @llm.logit_slots = 0 : index")
    lines.append("")

    # 1. @llm_advance
    lines.append("command.def public @llm_advance() launch(%weights: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %outputs: buffer) {")
    emit_target_body(lines, is_verify=False)
    lines.append("  command.return")
    lines.append("}")
    lines.append("")

    # 2. @llm_verify
    lines.append("command.def public @llm_verify() launch(%weights: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %committed: buffer, %results: buffer) {")
    emit_target_body(lines, is_verify=True, dyluhn=dyluhn)
    lines.append("  command.return")
    lines.append("}")
    lines.append("")

    # 3. @llm_draft_warm & @llm_draft_propose
    emit_draft_warm(lines, dflash_fmt=dflash_fmt)
    emit_draft_propose(lines, dflash_fmt=dflash_fmt)

    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash-format", choices=("bf16", "fp8", "w4"), default="w4")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--dyluhn", action="store_true", help="Generate the seven-proposal Agnes draft profile")
    args = ap.parse_args()
    if args.dyluhn and args.out.resolve() == OUT_PATH:
        ap.error("Use --out for an isolated Dyluhn graph or build the package with prepare_dyluhn.py")
    ir = generate(dflash_fmt=args.dflash_format, dyluhn=args.dyluhn)
    args.out.write_bytes(ir.encode("utf-8"))
    print(f"Wrote {args.out} [dflash={args.dflash_format}] ({len(ir.splitlines())} lines, {len(ir):,} bytes)")
