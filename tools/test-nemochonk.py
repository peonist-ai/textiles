"""Check the native launch, decoded Mistral wire format, mixed-batch guards, and 8-span routing."""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

from install import HALOGEN_02311_DIGEST, HALOGEN_0242_DIGEST, NEMO, ROOT, launch, weight_variants, weights


def loom_test_bin():
    return str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else "loom-test"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", action="store_true",
                    help="also run gfx1151 kernel checks for @nemo_verify_rows_c16 and 5-8-span @map_tokens_4096")
args = parser.parse_args()

package = ROOT / "programs" / NEMO
tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
response = '[THINK]check[/THINK][TOOL_CALLS]lookup[CALL_ID]abc[ARGS]{"id":1}[TOOL_CALLS]ping[ARGS]{}'
ids = tokenizer.encode(response).ids
assert [i for i in ids if i < 1000] == [34, 35, 9, 33, 32, 9, 32]
assert tokenizer.decode(ids) == response, tokenizer.decode(ids)

config = json.loads((package / "llm_config.json").read_text())
chat = config["chat"]
assert chat["call_format"] == "mistral_v15" and chat["call_marker"] == "[TOOL_CALLS]"
assert chat["thinking"] == "always"
assert tokenizer.encode(chat["think_end"]).ids == [tokenizer.token_to_id(chat["think_close"])]
assert config["eos_id"] == tokenizer.token_to_id(chat["terminal"])
assert chat["reasoning_effort_default"] == "high"
for effort in ("low", "high", "max"):
    assert effort in chat["reasoning_efforts"]
    settings = json.dumps({"reasoning_effort": effort})
    assert chat["reasoning_instructions"][effort] == f"[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS]"

card = json.loads((package / "model.json").read_text())
assert card["presets"]["chat"]["execution"]["rows"] == 8
assert card["presets"]["chat"]["execution"]["max_sessions"] == 8
assert card["services"]["chat"]["components"]["image"]["version"] == 1
assert config["vision"]["family"] == "pixtral"
for marker, token_id in config["vision"]["markers"].items():
    assert tokenizer.token_to_id(f"[{marker.upper()}]") == token_id
variants = weight_variants(card)
assert list(variants) == ["stock", "abliterated"]
for variant, origin in variants.items():
    repo, revision, paths = weights(card, origin, None)
    assert ("-abliterated-" in repo) == (variant == "abliterated")
    assert len(paths) == len(set(paths)) == 32 and "parameter/vision.safetensors" in paths
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / variant
        subprocess.run([sys.executable, package / "variants/export.py", dest,
                        "--variant", variant], check=True)
        exported = json.loads((dest / "model.json").read_text())
        suffix = "_abliterated" if variant == "abliterated" else ""
        assert exported["origins"] == {
            "prepared": origin, "checkpoint": card["origins"]["checkpoint" + suffix]}
        assert (dest / "program/vision_encoder.loom").is_file()

cmd = launch(NEMO, Path("/models/nemochonk"))
assert "HALOGEN_LOOM_MODE=native" in cmd
assert "HALOGEN_KV_SLOTS=4" in cmd and cmd[-1].endswith(HALOGEN_02311_DIGEST)
assert not any(arg.startswith(("HALOGEN_TOKENIZER=", "HALOGEN_TEMPLATE_UNCHECKED=",
                               "HALOGEN_ENABLE_THINKING=0")) for arg in cmd)
cmd8 = launch(NEMO, Path("/models/nemochonk"), slots=8)
assert "HALOGEN_KV_SLOTS=8" in cmd8 and cmd8[-1].endswith(HALOGEN_0242_DIGEST)
cmd2 = launch(NEMO, Path("/models/nemochonk"), slots=2)
assert "HALOGEN_KV_SLOTS=2" in cmd2 and cmd2[-1].endswith(HALOGEN_02311_DIGEST)

# Run the package's own chat & mixed-batch verifier routing exports on the host, without loading the model.
expected = [{"type": "function", "function": {"name": name, "arguments": args}}
            for name, args in [("lookup", '{"id":1}'), ("ping", "{}")]]
calls = response.split("[/THINK]")[1]
module = (package / "program/control.loom").read_text()
for key, text in {"calls": calls, "reply": response, "partial": "ok[TOOL_CA",
                  "expected": json.dumps(expected, separators=(",", ":"))}.items():
    module += f'\nglobal.rodata.def @test_{key} = bytes("{text.encode().hex()}")\n'


def pack_plan(spans):
    words = []
    cur = 0
    for row, (length, credit) in enumerate(spans):
        words.extend([length, 100 + row * 10, 0, row, cur, 0, 1, credit, 0])
        cur += length
    return struct.pack(f"<{len(words)}i", *words)


# Mixed-batch verifier boundaries (control.loom @encode_epoch):
# - [2, 2, 2, 1, 8]: total 15 <= 16 and max plain span 8 <= 8 -> stays on v16c (mx_flag = 0)
# - [2, 2, 2, 1, 9]: total 16 <= 16 but plain span 9 > 8 -> routes to vpf (mx_flag = 1)
# - [2, 2, 2, 2, 2, 2, 2, 3]: total 17 > 16 -> routes to vpf (mx_flag = 1)
for tag, spans in (
    ("mx_ok8", [(2, 1), (2, 1), (2, 1), (1, 0), (8, 0)]),
    ("mx_gt8", [(2, 1), (2, 1), (2, 1), (1, 0), (9, 0)]),
    ("mx_ovf", [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (3, 0)]),
):
    module += f'global.rodata.def @test_{tag} = bytes("{pack_plan(spans).hex()}")\n'
module += f'global.rodata.def @test_mx_in = bytes("{struct.pack("<24i", *range(10, 34)).hex()}")\n'
module += f'global.rodata.def @test_mx_media = bytes("{struct.pack("<8i", *([0] * 8)).hex()}")\n'

module += """
func.def public @test_policy() -> (i32, i64, i64, i64) {
  %reply = global.load @test_reply : buffer
  %tail = global.load @test_calls : buffer
  %want = global.load @test_expected : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %prompt, %state = func.call @chat_end(%zero) : (i64) -> (buffer, i64)
  %k, %b, %e, %s = func.call @output_next(%reply, %zero, %state, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%reply, %e, %s, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %got = func.call @parse_tools(%want, %tail, %zero) : (buffer, buffer, i64) -> (buffer)
  %same = func.call @equal(%got, %want) : (buffer, buffer) -> (i1)
  %ok = scalar.extui %same : i1 to i32
  func.return %ok, %kind, %begin, %end : i32, i64, i64, i64
}

func.def public @test_stream() -> (i64, i64) {
  %partial = global.load @test_partial : buffer
  %calls = global.load @test_calls : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %final = scalar.constant 1 : i32
  %k, %b, %e, %s = func.call @output_next(%partial, %zero, %zero, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%calls, %zero, %zero, %final) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  func.return %e, %end : i64, i64
}

func.def public @eval_mixed(%plan: buffer, %spans: i32, %n_in: i32) -> (i32) {
  %inputs = global.load @test_mx_in : buffer
  %media = global.load @test_mx_media : buffer
  %size = index.constant 2048 : offset
  %state = buffer.alloca<private> align(8) %size : buffer
  %meta = buffer.alloca<private> align(8) %size : buffer
  %tokens = buffer.alloca<private> align(8) %size : buffer
  %o0 = index.constant 0 : offset
  %z32 = scalar.constant 0 : i32
  buffer.fill %z32, %state[%o0], %size : i32
  %cap = scalar.constant 64 : i32
  %eos = scalar.constant 2 : i32
  %n, %tr, %tb, %tl = func.call @encode_epoch(%state, %plan, %inputs, %media, %spans, %z32, %n_in, %z32, %z32, %cap, %z32, %eos, %meta, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %mx_at = index.constant 1680 : offset
  %mx_v = buffer.view %state[%mx_at] : buffer -> view<2xi32>
  %mx_flag = view.load %mx_v[1] : view<2xi32> -> i32
  func.return %mx_flag : i32
}

func.def public @test_mixed_boundaries() -> (i32, i32, i32) {
  %p_ok8 = global.load @test_mx_ok8 : buffer
  %p_gt8 = global.load @test_mx_gt8 : buffer
  %p_ovf = global.load @test_mx_ovf : buffer
  %c5 = scalar.constant 5 : i32
  %c8 = scalar.constant 8 : i32
  %c15 = scalar.constant 15 : i32
  %c16 = scalar.constant 16 : i32
  %c17 = scalar.constant 17 : i32
  %f_ok8 = func.call @eval_mixed(%p_ok8, %c5, %c15) : (buffer, i32, i32) -> (i32)
  %f_gt8 = func.call @eval_mixed(%p_gt8, %c5, %c16) : (buffer, i32, i32) -> (i32)
  %f_ovf = func.call @eval_mixed(%p_ovf, %c8, %c17) : (buffer, i32, i32) -> (i32)
  func.return %f_ok8, %f_gt8, %f_ovf : i32, i32, i32
}

check.case public @native_chat {
  %ok, %kind, %begin, %end = func.call @test_policy() : () -> (i32, i64, i64, i64)
  %one = check.literal value(1) : i32
  %reasoning = check.literal value(2) : i64
  %start = check.literal value(7) : i64
  %stop = check.literal value(12) : i64
  check.expect.equal actual(%ok) expected(%one) : i32
  check.expect.equal actual(%kind) expected(%reasoning) : i64
  check.expect.equal actual(%begin) expected(%start) : i64
  check.expect.equal actual(%end) expected(%stop) : i64
  %visible, %consumed = func.call @test_stream() : () -> (i64, i64)
  %two = check.literal value(2) : i64
  %zero = check.literal value(0) : i64
  check.expect.equal actual(%visible) expected(%two) : i64
  check.expect.equal actual(%consumed) expected(%zero) : i64
  check.return
}

check.case public @mixed_verify_boundaries {
  %f_ok8, %f_gt8, %f_ovf = func.call @test_mixed_boundaries() : () -> (i32, i32, i32)
  %zero = check.literal value(0) : i32
  %one = check.literal value(1) : i32
  check.expect.equal actual(%f_ok8) expected(%zero) : i32
  check.expect.equal actual(%f_gt8) expected(%one) : i32
  check.expect.equal actual(%f_ovf) expected(%one) : i32
  check.return
}
"""
subprocess.run([loom_test_bin(), "-"], input=module, text=True, check=True)


def run_gpu_checks():
    import numpy as np

    src = (package / "program/llm.loom").read_text()

    def extract(name):
        s = src.index(f'kernel.def export("{name}")')
        return src[s:src.index("\n}", src.index("} launch(", s)) + 2]

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        code = [extract("nemo_verify_rows_c16"), extract("map_tokens_4096")]
        types = {}
        cases = []

        def data(case_id, name, arr):
            a = np.ascontiguousarray(arr, dtype="<i4").reshape(-1)
            path = f"{case_id}_{name}.npy"
            np.save(tmp / path, a)
            types[name] = f"tensor<{a.size}xi32>"
            code.append(f'  %{name} = check.file.read.npy path("{path}") : {types[name]}')

        def expect(case_id, name, arr):
            data(case_id, name + "_exp", arr)
            code.append(f"  check.expect.bitwise actual(%{name}) expected(%{name}_exp) : {types[name]}")

        # Case 1: @nemo_verify_rows_c16 on [2, 2, 2, 1, 8] (15 live rows; plain 8-token tail selected at row 14).
        cases.append("verify_rows_c16_ok8")
        code.append("check.case public @verify_rows_c16_ok8 {")
        meta = np.zeros(4 + 8 * 9, "<i4")
        meta[:4] = [5, 2, 0, 15]
        spans_cfg = [(2, 5), (2, 5), (2, 5), (1, 1), (8, 1)]  # flags: 5=spec+sel, 1=plain+sel
        pack_meta = np.zeros(32, "<i4")
        pack_meta[:2] = [15, 5]
        cur = 0
        want_rows = np.zeros(4 + 16 * 9, "<i4")
        want_rows[:4] = [15, 2, 0, 15]
        for s_idx, (ln, fl) in enumerate(spans_cfg):
            rec = [ln, 100 + s_idx * 10, 0, s_idx, cur, 0, fl, 0, 0]
            meta[4 + s_idx * 9 : 4 + (s_idx + 1) * 9] = rec
            pack_meta[2 + s_idx] = cur
            pack_meta[10 + s_idx] = ln
            is_spec = bool(fl & 4)
            for j in range(ln):
                r_rec = list(rec)
                r_rec[0] = (j + 1) if is_spec else ln
                r_rec[6] = (fl | 1) if is_spec else (fl if j + 1 == ln else (fl & ~1))
                want_rows[4 + (cur + j) * 9 : 4 + (cur + j + 1) * 9] = r_rec
            cur += ln
        data("c0", "meta", meta)
        data("c0", "pm", pack_meta)
        data("c0", "rows", np.zeros(4 + 16 * 9, "<i4"))
        code.append(f"  kernel.launch @nemo_verify_rows_c16(%meta, %pm, %rows) : ({types['meta']}, {types['pm']}, {types['rows']})")
        expect("c0", "rows", want_rows)
        code.extend(["  check.return", "}"])

        # Cases 2..5: @map_tokens_4096 across 5, 6, 7, and 8 prefill spans (covering upper spans 4..7).
        for n_spans in (5, 6, 7, 8):
            cname = f"map_tokens_4096_{n_spans}spans"
            cases.append(cname)
            code.append(f"check.case public @{cname} {{")
            m = np.zeros(4 + 8 * 9, "<i4")
            m[0] = n_spans
            want_pos = np.full(4096, -1, "<i4")
            want_row = np.full(4096, -1, "<i4")
            want_span = np.full(4096, -1, "<i4")
            cur = 0
            for si in range(n_spans):
                ln = 37 + si * 13
                st = 2048 + si * 256
                rw = si
                m[4 + si * 9 : 4 + (si + 1) * 9] = [ln, st, 0, rw, cur, 0, 1, 0, 0]
                want_pos[cur : cur + ln] = st + np.arange(ln, dtype="<i4")
                want_row[cur : cur + ln] = rw
                want_span[cur : cur + ln] = si
                cur += ln
            want_tm = np.array([1, 0, 0, 0, cur, 0], "<i4")
            tag = f"s{n_spans}"
            data(tag, "meta", m)
            data(tag, "pos", np.full(4096, -9, "<i4"))
            data(tag, "row", np.full(4096, -9, "<i4"))
            data(tag, "span", np.full(4096, -9, "<i4"))
            data(tag, "tm", np.full(6, -9, "<i4"))
            code.append(
                f"  kernel.launch @map_tokens_4096(%meta, %pos, %row, %span, %tm) : "
                f"({types['meta']}, {types['pos']}, {types['row']}, {types['span']}, {types['tm']})"
            )
            expect(tag, "pos", want_pos)
            expect(tag, "row", want_row)
            expect(tag, "span", want_span)
            expect(tag, "tm", want_tm)
            code.extend(["  check.return", "}"])

        (tmp / "cases.loom").write_text("\n".join(code) + "\n")
        res = subprocess.run(
            [loom_test_bin(), "cases.loom", "--target=amdgpu:gfx1151", "--device=amdgpu"],
            cwd=tmp, text=True, stdout=subprocess.PIPE,
        )
        if res.returncode:
            raise SystemExit(res.stdout[-2000:] or f"loom-test exited {res.returncode}")
        report = json.loads(res.stdout)
        assert report["sample_count"] == len(cases) and all(s["passed"] for s in report["samples"])
        print(f"OK: {len(cases)} gfx1151 checks (@nemo_verify_rows_c16 [2,2,2,1,8] + 5-8-span @map_tokens_4096)")


if args.gpu:
    run_gpu_checks()
