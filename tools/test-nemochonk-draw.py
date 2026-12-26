"""Check NemoChonk's token selection kernels against NumPy, without a GPU or weights.

Needs numpy and loom-test (Loom 0.3.0, on PATH or in LOOM_BIN). By default the packaged
kernels are rewritten as host functions with one lane, where a reduction is the identity:
this checks their logic, not the split across lanes. Pass --device amdgpu to run them as
shipped.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

LLM = Path(__file__).parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"
VOCAB = 262144
KERNELS = ("nemo_row_maxima", "nemo_select", "nemo_verify_rows", "nemo_verify_rows_c8",
           "nemo_seam_row", "map_tokens_c8", "g_spec_accept", "g_spec_accept_c8", "mtp_short_pick_1",
           "mtp_short_pick_2", "mtp_short_pick_4", "mtp_short_pick_1_chain", "vpf_pack_meta", "vpf_restore_committed")
SELECT, SPEC = 1, 4
PREFIX, BANDS = 32768, 14336  # The drafter scores the first ids, then one id from each 16-id band.


def loom_test():
    return Path(os.environ["LOOM_BIN"]) / "loom-test" if "LOOM_BIN" in os.environ else "loom-test"


def bits(value):
    return int(np.array(value, "<f4").view("<i4"))


def record(length, start, cursor, flags, temperature=0.0, top_p=1.0, top_k=0, seed=0, row=0):
    return [length, start, bits(temperature), row, cursor, bits(top_p), flags, top_k, seed]


def meta(records, rows=8, eos=2):
    out = np.zeros(4 + 9 * rows, "<i4")
    out[:2] = len(records), eos
    for i, words in enumerate(records):
        out[4 + 9 * i:13 + 9 * i] = words
    return out


def mix(value):
    with np.errstate(over="ignore"):
        value = np.uint32(value) ^ np.uint32(value) >> np.uint32(16)
        value = value * np.uint32(0x85EBCA6B)
        value = value ^ value >> np.uint32(13)
        value = value * np.uint32(0xC2B2AE35)
        return value ^ value >> np.uint32(16)


def noise(key, ids):
    u = np.minimum((mix(np.uint32(key) ^ ids.astype("<u4")).astype("<f4") + np.float32(0.5)) * np.float32(2.0**-32),
                   np.float32(1 - 2.0**-24))
    return -np.log(-np.log1p(-u))


def reference(logits, words):
    length, start, _, _, _, _, flags, top_k, seed = words
    temperature, top_p = (np.array(words[i], "<i4").view("<f4") for i in (2, 5))
    if not flags & SELECT or temperature <= 0:
        return int(np.argmax(logits))
    key = mix(np.uint32(seed & 0xFFFFFFFF) ^ mix(np.uint32(start + length)))
    top_k &= 0xFFFFFFF
    ids, scores = np.arange(VOCAB), logits
    if top_k or top_p < 1:
        ids = np.lexsort((ids, -logits))[:min(top_k or 64, 64)]
        scores = logits[ids]
        weights = np.exp((scores - scores[0]) / temperature).astype("<f4")
        before = np.cumsum(weights, dtype="<f4") - weights
        ids = ids[before < top_p * weights.sum()]
        scores = logits[ids]
    return int(ids[np.argmax((scores - logits.max()) / temperature + noise(key, ids))])


def base_logits(rows):
    """Values that Loom and NumPy compute exactly alike. Each one occurs four times in a row, so ties are common."""
    at = np.arange(VOCAB, dtype=np.int64) + 7919 * np.arange(rows)[:, None]
    return ((at * 40503 & 0xFFFF) / 8192 - 4).astype("<f4")


def host(body):
    """Rewrite each kernel as a function that loops over its workgroups with one lane."""
    body = re.sub(r"(%lanes(?:_v)?) = index\.constant (256|512) : index", r"\1 = index.constant 1 : index", body)
    # One lane's sum is its own value, which x + x is not.
    body = body.replace("kernel.workgroup.reduce<addf>", "kernel.workgroup.reduce<maxnumf>")
    body = re.sub(r"kernel\.workgroup\.reduce<(\w+)> (%\w+)", r"scalar.\1 \2, \2", body)
    body = re.sub(r"^ *kernel\.barrier.*\n", "", body, flags=re.M)
    body = body.replace("kernel.workitem.id<x> : index", "index.constant 0 : index")
    body = body.replace("kernel.return", "func.return").replace("buffer.alloca<workgroup>", "buffer.alloca<private>")

    def function(match):
        name, args, text = match.groups()
        names, types = (", ".join(re.findall(p, args)) for p in (r"%\w+", r": (\w+)"))
        groups = {"nemo_row_maxima": ("2048", "%rows_arg"), "nemo_select": ("%rows_arg", "1"), "mtp_short_pick_2": ("1", "2"),
                  "mtp_short_pick_4": ("1", "4")}.get(name, ("1", "1"))
        for axis in "xy":
            text = text.replace(f"kernel.workgroup.id<{axis}> : index", f"index.add %group_{axis}, %group_0 : index")
        bounds = "".join(f"  %end_{axis} = index.constant {n} : index\n" for axis, n in zip("xy", groups) if n.isdigit())
        end_x, end_y = (n if n.startswith("%") else f"%end_{axis}" for axis, n in zip("xy", groups))
        return (f"func.def @{name}_group({args}, %group_x: index, %group_y: index) {{\n"
                f"  %group_0 = index.constant 0 : index\n{text}}}\n"
                f"func.def @{name}({args}) {{\n  %from = index.constant 0 : index\n  %by = index.constant 1 : index\n{bounds}"
                f"  scf.for %y = [%from to {end_y} step %by] {{\n    scf.for %x = [%from to {end_x} step %by] {{\n"
                f"      func.call @{name}_group({names}, %x, %y) : ({types}, index, index)\n    }}\n  }}\n  func.return\n}}\n")
    return HOST + re.sub(r'^kernel\.def export\("(\w+)"\).*?^\} launch\((.*?)\) \{\n(.*?)^\}$', function, body,
                         flags=re.M | re.S)


HOST = """
func.def @fill_logits(%x: buffer, %rows: index, %edits: buffer, %edit_count: index) {
  %o0 = index.constant 0 : offset
  %words = index.constant 262144 : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %step = scalar.constant 7919 : i32
  %factor = scalar.constant 40503 : i32
  %mask = scalar.constant 65535 : i32
  %scale = scalar.constant 0.0001220703125 : f32
  %four = scalar.constant 4.0 : f32
  %out = buffer.view %x[%o0] : buffer -> view<[%rows]x262144xf32>
  scf.for %r = [%c0 to %rows step %c1] {
    %r32 = index.cast %r : index to i32
    %shift = scalar.muli %r32, %step : i32
    scf.for %i = [%c0 to %words step %c1] {
      %i32 = index.cast %i : index to i32
      %at = scalar.addi %i32, %shift : i32
      %product = scalar.muli %at, %factor : i32
      %low = scalar.andi %product, %mask : i32
      %f = scalar.uitofp %low : i32 to f32
      %scaled = scalar.mulf %f, %scale : f32
      %value = scalar.subf %scaled, %four : f32
      view.store %value, %out[%r, %i] : f32, view<[%rows]x262144xf32>
    }
  }
  %size = index.mul %rows, %words : index
  %flat = buffer.view %x[%o0] : buffer -> view<[%size]xi32>
  %list = buffer.view %edits[%o0] : buffer -> view<[%edit_count]x2xi32>
  scf.for %e = [%c0 to %edit_count step %c1] {
    %where = view.load %list[%e, 0] : view<[%edit_count]x2xi32> -> i32
    %bits = view.load %list[%e, 1] : view<[%edit_count]x2xi32> -> i32
    %where_b = scalar.assume %where [range(%where, 0, 2097151)] : i32
    %index = index.cast %where_b : i32 to index
    %index_b = index.assume %index [lt(%index, %size)] : index
    view.store %bits, %flat[%index_b] : i32, view<[%size]xi32>
  }
  func.return
}
func.def @differences(%got: buffer, %want: buffer, %words: index) -> (i32, i32, i32) {
  %o0 = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %a = buffer.view %got[%o0] : buffer -> view<[%words]xi32>
  %b = buffer.view %want[%o0] : buffer -> view<[%words]xi32>
  %n, %at, %value = scf.for %i = [%c0 to %words step %c1](%count = %zero : i32, %where = %zero : i32, %seen = %zero : i32) -> (i32, i32, i32) {
    %x = view.load %a[%i] : view<[%words]xi32> -> i32
    %y = view.load %b[%i] : view<[%words]xi32> -> i32
    %bad = scalar.cmpi ne, %x, %y : i32
    %more = scalar.addi %count, %one : i32
    %i32 = index.cast %i : index to i32
    %next = scf.select %bad, %more, %count : i32
    %next_at = scf.select %bad, %i32, %where : i32
    %next_seen = scf.select %bad, %x, %seen : i32
    scf.yield %next, %next_at, %next_seen : i32, i32, i32
  }
  func.return %n, %at, %value : i32, i32, i32
}
"""


class Module:
    def __init__(self, src, device):
        self.gpu, self.cases = device == "amdgpu", []
        body = "\n".join(re.findall(r"^func\.def inline @(?:nemo|packet)_.*?^}$", src, re.M | re.S))
        for name in KERNELS:
            body += "\n" + re.search(rf'^kernel\.def export\("{name}"\).*?^}}$', src, re.M | re.S)[0]
        # The shortlist's context bands sit deep in the drafter's state. Move them to the front of a small buffer.
        body, strides = re.subn(r"%cstride = index\.constant \d+", f"%cstride = index.constant {4 * BANDS}", body)
        body, offsets = re.subn(r"%coff = index\.constant \d+", "%coff = index.constant 0", body)
        assert strides == offsets == 1
        self.body = body if self.gpu else host(body)

    def case(self, name, buffers, launches, want):
        """buffers: name -> array, or a word count for one filled with -1. want: name -> expected words."""
        buffers = {k: v if isinstance(v, int) else np.ascontiguousarray(v) for k, v in buffers.items()}
        self.cases.append((name, buffers, launches, {k: np.asarray(v, "<i4").ravel() for k, v in want.items()}))

    def arguments(self, lines, i, sizes, args, types):
        """Leading index arguments, then named buffers and literal confidence thresholds."""
        values, kinds = [], []
        for j, arg in enumerate([*sizes, *args]):
            if isinstance(arg, str):
                values.append("%" + arg)
                kinds.append(types[arg] if self.gpu else "buffer")
                continue
            var = f"%n{i}_{j}"
            kind = "index" if isinstance(arg, int) else "f32"
            op = "index.constant" if kind == "index" else "scalar.constant"
            literal = f"check.literal value({arg})" if self.gpu else f"{op} {arg}"
            lines.append(f"  {var} = {literal} : {kind}")
            values.append(var)
            kinds.append(kind)
        return ", ".join(values), ", ".join(kinds)

    def gpu_case(self, tmp, name, buffers, launches, want):
        lines, types = [f"check.case public @{name} {{"], {}
        for key, data in buffers.items():
            types[key] = f"tensor<{data if isinstance(data, int) else data.size}xi32>"
            if isinstance(data, int):
                lines.append(f"  %{key} = check.generate.fill value(-1) : {types[key]}")
            else:
                np.save(f"{tmp}/{name}_{key}.npy", data.view("<i4").ravel())
                lines.append(f'  %{key} = check.file.read.npy path("{tmp}/{name}_{key}.npy") : {types[key]}')
        for i, (kernel, sizes, args) in enumerate(launches):
            values, kinds = self.arguments(lines, i, sizes, args, types)
            grid = f"[%n{i}_0]" if kernel in ("nemo_row_maxima", "nemo_select") else ""
            lines.append(f"  kernel.launch @{kernel}{grid}({values}) : {'[index]' if grid else ''}({kinds})")
        lines += [f'  check.file.write.npy value(%{key}) path("got_{name}_{key}.npy") mode(always) : {types[key]}'
                  for key in want]
        return "\n".join(lines + ["  check.return", "}"])

    def host_case(self, name, buffers, launches, want):
        rodata, lines = [], [f"func.def public @run_{name}() -> ({', '.join(['i32'] * 3 * len(want))}) {{",
                             "  %o0 = index.constant 0 : offset", "  %minus = scalar.constant -1 : i32"]

        def constant(key, data):
            rodata.append(f'global.rodata.def @{name}_{key} = bytes("{data.tobytes().hex()}")')
            lines.append(f"  %{key}_data = global.load @{name}_{key} : buffer")
        for key, data in buffers.items():
            size = 4 * (data if isinstance(data, int) else data.size)
            lines += [f"  %{key}_size = index.constant {size} : offset",
                      f"  %{key} = buffer.alloca<private> align(8) %{key}_size : buffer"]
            if isinstance(data, int):
                lines.append(f"  buffer.fill %minus, %{key}[%o0], %{key}_size : i32")
            elif key == "x":
                at = np.flatnonzero(data != base_logits(len(data)))
                constant(key, np.stack([at, data.ravel()[at].view("<i4")], 1).astype("<i4"))
                lines += [f"  %x_rows = index.constant {len(data)} : index", f"  %x_edits = index.constant {len(at)} : index",
                          "  func.call @fill_logits(%x, %x_rows, %x_data, %x_edits) : (buffer, index, buffer, index)"]
            else:
                constant(key, data)
                lines.append(f"  buffer.copy %{key}_data[%o0], %{key}[%o0], %{key}_size")
        for i, (kernel, sizes, args) in enumerate(launches):
            values, kinds = self.arguments(lines, i, sizes, args, None)
            lines.append(f"  func.call @{kernel}({values}) : ({kinds})")
        found = []
        for key, data in want.items():
            constant(f"want_{key}", data)
            found += [f"%{key}_{part}" for part in ("bad", "at", "got")]
            lines += [f"  %{key}_words = index.constant {data.size} : index",
                      f"  {', '.join(found[-3:])} = func.call @differences(%{key}, %want_{key}_data, %{key}_words) : "
                      "(buffer, buffer, index) -> (i32, i32, i32)"]
        kinds = ", ".join(["i32"] * len(found))
        lines += [f"  func.return {', '.join(found)} : {kinds}", "}", f"check.case public @{name} {{",
                  f"  {', '.join(found)} = func.call @run_{name}() : () -> ({kinds})", "  %zero = check.literal value(0) : i32"]
        lines += [f"  check.expect.equal actual({value}) expected(%zero) : i32" for value in found[0::3] + found[1::3] + found[2::3]]
        return "\n".join(rodata + lines + ["  check.return", "}"])

    def run(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = [self.gpu_case(tmp, *case) if self.gpu else self.host_case(*case) for case in self.cases]
            cmd = [loom_test(), "-", f"--file-output-root={tmp}"]
            if self.gpu:
                cmd += ["--device=amdgpu", "--target=amdgpu:gfx1151"]
            result = subprocess.run(cmd, input="\n".join([self.body, *text, ""]), text=True, stdout=subprocess.PIPE)
            report = json.loads(result.stdout)
            failed = [(s["case"], s.get("issues"), s["expectations"]["failures"]) for s in report["samples"] if not s["passed"]]
            assert result.returncode == 0 and not failed, failed or result.stdout[-2000:]
            assert report["sample_count"] == len(self.cases)
            for name, _, _, want in self.cases if self.gpu else ():
                for key, words in want.items():
                    np.testing.assert_array_equal(np.load(f"{tmp}/got_{name}_{key}.npy")[:words.size], words, f"{name} {key}")


def draws(module):
    """Logits rows with ties, a chunk that holds most candidates and best scores on chunk edges."""
    rng = np.random.default_rng(3)
    settings = [dict(), dict(temperature=1.0), dict(temperature=0.7, top_p=0.8), dict(temperature=1.5, top_k=5),
                dict(temperature=1.0, top_k=1), dict(temperature=0.01), dict(temperature=2.0, top_p=0.3, top_k=40),
                dict(temperature=1.0, top_k=1 << 30 | 3), dict(temperature=1.0, top_p=1e-6)]
    total = 0
    for n, rows in enumerate((1, 4, 8, 8)):
        x = base_logits(rows)
        x[:, rng.integers(0, VOCAB, 40)] += 6
        for r in range(rows):
            if r % 3 != 2:
                x[r, 1000:1060 + r] = np.linspace(9, 7, 60 + r, dtype="<f4")
            if r % 3 == 0:
                x[r, [5, 127, 128, 255, 256, VOCAB - 1]] = 9.5
        words = [record(1 + r, 100 * n + r, 0, SELECT, seed=int(rng.integers(-2**31, 2**31)),
                        **settings[(n * 4 + r) % len(settings)]) for r in range(rows)]
        if n == 3:
            words[2] = record(1, 9, 0, 0, temperature=1.5, seed=11)  # Not selected: takes the best token.
            words = words[:6]  # Two rows without a record: left alone.
        ids = [reference(x[r], w) for r, w in enumerate(words)] + [-1] * (rows - len(words))
        module.case(f"draw{n}", dict(meta=meta(words, rows), part=rows * 4096, x=x, out=rows, head=4),
                    [("nemo_row_maxima", [rows], ["meta", "head", "part", "x"]),
                     ("nemo_select", [rows], ["meta", "part", "x", "out"])], dict(out=ids))
        total += len(words)
    return total


def rows_of(words, packed):
    """The expected row records: one per drafted input, or one per live token on the packed path."""
    rows = []
    for w in words:
        if w[6] & SPEC:
            rows += [[j + 1, *w[1:6], w[6] | SELECT, *w[7:]] for j in range(w[0])]
        elif packed:
            rows += [[w[0], *w[1:6], w[6] & ~SELECT if j + 1 < w[0] else w[6], *w[7:]] for j in range(w[0])]
        elif w[6] & SELECT:
            rows.append(list(w))
    return np.concatenate([[len(rows), 2, 0, 0], *rows, -np.ones(9 * (8 - len(rows)), "<i4")]).astype("<i4")


def results_of(words, packed):
    """What the accept kernel reports when row r predicts 100 + r and every draft matches."""
    out, row = np.zeros((len(words), 10), "<i4"), 0
    for s, w in enumerate(words):
        drafted, emitted = w[6] & SPEC, w[0] if w[6] & SPEC else w[6] & SELECT
        out[s, :2] = w[0], emitted
        first = row if drafted or not packed else row + w[0] - 1
        out[s, 2:2 + emitted] = 100 + first + np.arange(emitted)
        row += w[0] if drafted or packed else w[6] & SELECT
        if drafted and emitted < 8:
            out[s, 9] = w[0] - 1
    return out


def verify(module):
    """Rows built from a plan must be the rows the accept kernels read."""
    draft, plain, idle = SELECT | SPEC, SELECT, 0
    layouts = dict(pair=[(2, draft)], full=[(8, draft)], lanes=[(2, draft)] * 4, single=[(1, draft), (1, plain)],
                   mixed=[(3, draft), (1, plain), (2, draft), (1, plain)], prompt=[(3, plain), (2, idle), (2, draft)])
    for name, spans in layouts.items():
        for packed in (False, True):
            words, cursor = [], 0
            for s, (length, flags) in enumerate(spans):
                words.append(record(length, 1000 * (s + 1), cursor, flags | (8 << 8 if flags & SPEC else 0),
                                    temperature=0.5 + s, top_p=0.9 - s / 10, top_k=10 + s, seed=70 + s, row=s))
                cursor += length
            rows, results = rows_of(words, packed), results_of(words, packed)
            # An emitted token must come from a row with its span's settings, at the token's own position.
            for w, result in zip(words, results):
                for j, token in enumerate(result[2:2 + result[1]]):
                    row = rows[4 + 9 * (token - 100):][:9]
                    assert row[6] & SELECT and [row[i] for i in (2, 3, 5, 7, 8)] == [w[i] for i in (2, 3, 5, 7, 8)]
                    assert row[0] + row[1] == w[1] + (j + 1 if w[6] & SPEC else w[0])
            tokens = np.full(4096 * 8, 7, "<i4")  # The kernels are bounded by 4096 media packets.
            for w, result in zip(words, results):
                if w[6] & SPEC:
                    tokens[w[4] + 1:w[4] + w[0]] = result[2:1 + w[0]]
            buffers = dict(meta=meta(words), tokens=tokens, rows=76, preds=np.arange(100, 108, dtype="<i4"),
                           results=40, committed=64, replay=256, pos=8, row=8, raw=8, pm=16)
            launches = ([("map_tokens_c8", [], ["meta", "tokens", "pos", "row", "raw", "pm"]),
                         ("nemo_verify_rows_c8", [], ["meta", "pm", "rows"]),
                         ("g_spec_accept_c8", [], ["meta", "pm", "tokens", "preds", "committed", "results"])] if packed else
                        [("nemo_verify_rows", [], ["meta", "rows"]),
                         ("g_spec_accept", [4, 8, 32], ["meta", "tokens", "preds", "results", "committed", "replay"])])
            module.case(f"{name}_{'packed' if packed else 'dense'}", buffers, launches, dict(rows=rows, results=results))
    return 2 * len(layouts)


def mixed_prefill(module, control):
    """Check packed offsets, acceptance, restored cursors and host progress in both span orders."""
    if not module.gpu:
        for name in ("plan_capacity", "plain_publish_epoch", "publish_epoch"):
            body = re.search(rf"^func.def (?:public )?@{name}\(.*?^}}$", control, re.M | re.S)[0]
            # Specialize the static bounds to the fixture's four record slots.
            module.body += "\n" + body.replace(", 1, 2147483647)", ", 1, 4)")
        module.body += """
func.def @publish(%meta: buffer, %plan: buffer, %ordinary: buffer, %results: buffer, %progress: buffer) {
  %o = index.constant 0 : offset
  %header = buffer.view %meta[%o] : buffer -> view<4xi32>
  %count = view.load %header[0] : view<4xi32> -> i32
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  func.call @publish_epoch(%meta, %plan, %meta, %count, %zero, %zero, %one, %zero, %meta, %ordinary, %results, %meta, %progress) : (buffer, buffer, buffer, i32, i32, i32, i32, i32, buffer, buffer, buffer, buffer, buffer)
  func.return
}
"""
    count = 0
    for n in (1023, 1024, 1025, 3072, 4096):
        for order in (("solo",) if n == 4096 else ("first", "last", "solo")):
            prompt = record(n, 80, 0, SELECT, row=3)
            decode = record(8, 42, 0, SELECT | SPEC | (8 << 8), row=1)
            words = {"first": [prompt, decode], "last": [decode, prompt], "solo": [prompt]}[order]
            if len(words) == 2:
                words[1][4] = words[0][0]
            original = meta(words)
            original[3] = sum(w[0] for w in words)
            packed, committed = original.copy(), original.copy()
            total, row = 0, 0
            plan = np.zeros((4, 9), "<i4")
            progress = np.zeros((len(words), 21), "<i4")
            for s, w in enumerate(words):
                spec = w is decode
                consumed = 1 if spec else n if order == "solo" else min(n, 1024)
                emit = int(spec or consumed == n)
                base = 4 + 9 * s
                packed[base] = committed[base] = consumed
                packed[base + 4] = total
                if not emit:
                    packed[base + 6] &= ~SELECT
                committed[base + 6] = emit
                total += consumed
                source = 600 + 80 * s
                plan[s, [0, 2, 6, 7]] = w[0], source, SELECT, 8 if spec else 0
                progress[s, :5] = consumed, 0 if spec else consumed, emit, spec, source + 2 * consumed
                if emit:
                    progress[s, 5] = 100 + row
                    row += 1
            packed[3] = total
            buffers = dict(meta=original, packed=76, tokens=4096 * 8, preds=np.arange(100, 108, dtype="<i4"),
                           results=80, committed=76, replay=80)
            launches = [("vpf_pack_meta", [], ["meta", "packed"]),
                        ("g_spec_accept", [4, 8, 4096], ["packed", "tokens", "preds", "results", "committed", "replay"]),
                        ("vpf_restore_committed", [], ["meta", "committed"])]
            used = 4 + len(words) * 9
            want = dict(packed=packed[:used], committed=committed[:used])
            if not module.gpu:
                buffers.update(plan=plan, ordinary=np.zeros(4, "<i4"), progress=4 * 21)
                launches.append(("publish", [], ["meta", "plan", "ordinary", "results", "progress"]))
                want["progress"] = progress
            module.case(f"prefill_{n}_{order}", buffers, launches, want)
            count += 1
    return count


def drafts(module):
    """Given the same scores, a drafter must pick the token that the checker draws at the next position."""
    rng, total, moved = np.random.default_rng(5), 0, 0
    settings = [dict(), dict(temperature=1.0), dict(temperature=0.7, top_p=0.8), dict(temperature=1.5, top_k=5),
                dict(temperature=1.0, top_k=1), dict(temperature=0.7), dict(temperature=2.0, top_p=0.5, top_k=40),
                dict(temperature=1.0, top_k=1 << 30 | 3), dict(temperature=1.0, top_p=1e-6)]
    for case in range(9):
        lanes = (1, 2, 4)[case % 3]
        stored = rng.integers(0, 16, (8, BANDS)) + 16 * rng.integers(0, 9, (8, BANDS))  # Only the low four bits count.
        rows = rng.permutation(4)[:lanes].astype("<i4")
        x = rng.normal(-12, 2, (lanes, PREFIX + BANDS)).astype("<f4")
        tokens = np.full(4096 * 8, 7, "<i4")
        words, want = [], tokens.copy()
        for s, row in enumerate(rows):
            x[s, rng.integers(0, PREFIX + BANDS, 30)] = np.linspace(6, 1, 30, dtype="<f4")
            x[s, rng.integers(PREFIX, PREFIX + BANDS, 3)] = 5.5
            words.append(record(2, 50 * case + s, 2 * s, SELECT | SPEC, seed=int(rng.integers(-2**31, 2**31)), row=int(row),
                                **settings[(total + s) % len(settings)]))
            ids = np.concatenate([np.arange(PREFIX), PREFIX + 16 * np.arange(BANDS) + stored[row] % 16])
            full = np.full(VOCAB, -1e6, "<f4")
            full[ids] = x[s]
            want[2 * s + 1] = reference(full, [1, *words[s][1:6], SELECT, *words[s][7:]])
            moved += want[2 * s + 1] != np.argmax(full)
        total += lanes
        module.case(f"draft{case}", dict(meta=meta(words), row=rows, draft_x=x, tokens=tokens, carry=stored.astype("<i4")),
                    [(f"mtp_short_pick_{lanes}", [], ["meta", "row", "draft_x", "tokens", "carry"])], dict(tokens=want))
    assert moved >= 6, "the cases must include draws other than the best token"
    return total


def chain(module):
    """Exercise the runtime picker, including a runner-up in the winner's own stripe."""
    bands = np.zeros((8, BANDS), "<i4")
    bands[3, 0] = 11
    ids = np.r_[np.arange(PREFIX), PREFIX + 16 * np.arange(BANDS) + bands[3]]
    count = 0
    for slot, lead in enumerate((2.2, 2.8, 3.4, 4.2, 999.0), 1):
        for case, (gap, temp, k, p) in enumerate(((lead, 0, 0, 1), (lead - 0.1, 0, 0, 1),
                                                 (0, 0, 0, 1), (0.1, 1, 0, 1),
                                                 (0.2, 0.7, 1 << 30 | 3, 0.95), (lead, 20, 2, 1))):
            logits = np.full(PREFIX + BANDS, -2000, "<f4")
            logits[[PREFIX, PREFIX + 512, 13, 18]] = [0, -gap, -gap - 1, -gap - 2]
            full = np.full(VOCAB, -1e6, "<f4")
            full[ids] = logits
            w = record(6, 62, 7, SELECT | SPEC, temp, p, k, 154 + case, 3)
            winner = reference(full, [slot, *w[1:]])
            want = np.full(16, -1, "<i4")
            want[w[4] + slot] = winner
            extend = int(winner == ids[PREFIX] and gap >= lead)
            module.case(f"chain_{slot}_{case}", dict(meta=meta([w]), row=np.array([3], "<i4"), draft_x=logits,
                                                       tokens=4096 * 8, carry=bands, conf=1),
                        [("mtp_short_pick_1_chain", [slot], ["meta", "row", "draft_x", "tokens", "carry", lead, "conf"])],
                        dict(tokens=want, conf=[extend]))
            count += 1
    return count


def filtered_drafts(module):
    """Check the mass after top-k, a long race, and the 64-entry cap with ties."""
    key = mix(np.uint32(1) ^ mix(np.uint32(1)))
    order = np.argsort(noise(key, np.arange(18)))
    # The first 16 noisy winners are all outside the top two.
    near = -np.arange(18) * 1e-5
    assert np.all(np.diff(noise(key, order) + near) > 0)
    # The first 64 tied entries are in one lane. A 75% share keeps 48, not 60.
    tied = np.r_[512 * np.arange(64), 32256 + np.arange(1, 17)]
    total = 0
    for name, ids, scores, k, p in (("mass", [0, 1, 2], [0, -0.1, -0.2], 2, 0.45),
                                    ("race", order, near, 2, 1.0),
                                    ("cap", tied, 0, 80, 0.75),
                                    ("p_only", tied, 0, 0, 0.75)):
        full = np.full(VOCAB, -1e6, "<f4")
        full[ids] = scores
        settings = dict(temperature=1, top_k=k, top_p=p, seed=1)
        expected = reference(full, record(1, 0, 0, SELECT, **settings))
        for lanes in (1, 2, 4):
            words = [record(2, 0, 2 * s, SELECT | SPEC, row=s, **settings) for s in range(lanes)]
            tokens = np.full(4096 * 8, 7, "<i4")
            want = tokens.copy()
            want[1:2 * lanes:2] = expected
            buffers = dict(meta=meta(words), row=np.arange(lanes, dtype="<i4"), tokens=tokens,
                           draft_x=np.tile(full[:PREFIX + BANDS], (lanes, 1)), carry=np.zeros((8, BANDS), "<i4"))
            module.case(f"{name}_{lanes}", buffers,
                        [(f"mtp_short_pick_{lanes}", [], ["meta", "row", "draft_x", "tokens", "carry"])], dict(tokens=want))
            total += lanes
    return total


def seam(module):
    words = record(1024, 9, 0, SELECT, 0.5, seed=4)
    module.case("seam", dict(meta=meta([words]), rows=13), [("nemo_seam_row", [], ["meta", "rows"])],
                dict(rows=meta([[1025, *words[1:]]], 1)))


def check_distribution():
    """The race must follow the softmax over positions and over seeds."""
    p, n = np.array([0.4, 0.3, 0.2, 0.1]), 40000
    ids, steps = np.arange(4), np.arange(n, dtype="<u4")
    for keys in (mix(np.uint32(7) ^ mix(steps)), mix(steps ^ mix(7))):
        sums = np.stack([np.log(p[i]) + noise(0, keys ^ np.uint32(i)) for i in ids])
        np.testing.assert_allclose(np.bincount(sums.argmax(0), minlength=4) / n, p, atol=0.01)


# Stand-ins for the host's JSON functions. A request here is each key, padded to 8 bytes, then its value as raw bytes.
IMPORTS = {
    "require": "  func.return",
    "members_range": """  %none = scalar.constant 0 : i32
  %count = scalar.constant 0 : i64
  func.return %json, %none, %count : buffer, i32, i64""",
    "unescape": """  %from_i64 = scalar.assume %offset [range(%offset, 0, 4096)] : i64
  %from = index.cast %from_i64 : i64 to offset
  %to_i64 = scalar.assume %target_offset [range(%target_offset, 0, 4096)] : i64
  %to = index.cast %to_i64 : i64 to offset
  %size_i64 = scalar.assume %length [range(%length, 0, 4096)] : i64
  %size = index.cast %size_i64 : i64 to offset
  buffer.copy %source[%from], %target[%to], %size
  func.return %length : i64""",
    "parse_i64": """  %at_i64 = scalar.assume %offset [range(%offset, 0, 4096)] : i64
  %at = index.cast %at_i64 : i64 to offset
  %view = buffer.view %source[%at] : buffer -> view<1xi64>
  %value = view.load %view[0] : view<1xi64> -> i64
  func.return %value : i64""",
    "parse_f64": """  %at_i64 = scalar.assume %offset [range(%offset, 0, 4096)] : i64
  %at = index.cast %at_i64 : i64 to offset
  %view = buffer.view %source[%at] : buffer -> view<1xf64>
  %value = view.load %view[0] : view<1xf64> -> f64
  func.return %value : f64""",
}


def check_parser(source):
    """The request parser must pass top_k on, and must leave it off by default."""
    text = source.with_name("control.loom").read_text()
    for name, body in IMPORTS.items():
        text, found = re.subn(rf'^func\.decl import\("\w+"\) (@{name}\(.*)$', lambda m: f"func.def {m[1]} {{\n{body}\n}}",
                              text, flags=re.M)
        assert found == 1, name
    cases = [(dict(seed=5), [0.0, 1.0], [0, 5]), (dict(temperature=0.7), [0.7, 1.0], [0, 0]),
             (dict(temperature=1.0, top_p=0.9, top_k=20, seed=5), [1.0, 0.9], [20, 5]),
             (dict(temperature=1.0, top_k=-1), [1.0, 1.0], [0, 0]), (dict(top_k=1 << 40), [0.0, 1.0], [(1 << 28) - 1, 0])]
    for n, (fields, floats, ints) in enumerate(cases):
        request, records = b"", []
        for key, value in fields.items():
            at = len(request)
            request += key.encode().ljust(16, b"\0") + np.array(value, "<f8" if isinstance(value, float) else "<i8").tobytes()
            records += [at, len(key), at + 16, 8, 1]
        want = [bits(v) for v in floats] + ints
        text += f"""
global.rodata.def @request_{n} = bytes("{request.hex()}")
global.rodata.def @fields_{n} = bytes("{np.array(records, "<i8").tobytes().hex()}")
global.rodata.def @empty_{n} = bytes("")
func.def public @record_{n}() -> (i32, i32, i32, i32) {{
  %empty = global.load @empty_{n} : buffer
  %request = global.load @request_{n} : buffer
  %fields = global.load @fields_{n} : buffer
  %count = scalar.constant {len(fields)} : i64
  %record = func.call @request_defaults(%empty) : (buffer) -> (buffer)
  func.call @apply_sampling(%record, %request, %fields, %count) : (buffer, buffer, buffer, i64)
  %o0 = index.constant 0 : offset
  %view = buffer.view %record[%o0] : buffer -> view<8xi32>
""" + "".join(f"  %{v} = view.load %view[{i}] : view<8xi32> -> i32\n" for i, v in enumerate("abcd")) + f"""\
  func.return %a, %b, %c, %d : i32, i32, i32, i32
}}
check.case public @parser_{n} {{
  %a, %b, %c, %d = func.call @record_{n}() : () -> (i32, i32, i32, i32)
""" + "".join(f"  %want_{v} = check.literal value({w}) : i32\n  check.expect.equal actual(%{v}) expected(%want_{v}) : i32\n"
              for v, w in zip("abcd", want)) + "  check.return\n}\n"
    result = subprocess.run([loom_test(), "-"], input=text, text=True, stdout=subprocess.PIPE)
    assert result.returncode == 0, result.stdout[-2000:]
    assert json.loads(result.stdout)["sample_count"] == len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--device", choices=("host", "amdgpu"), default="host")
    args = parser.parse_args()
    module = Module(args.source.read_text(), args.device)
    rows, layouts, drafted = draws(module), verify(module), drafts(module) + filtered_drafts(module) + chain(module)
    prefill = mixed_prefill(module, args.source.with_name("control.loom").read_text())
    seam(module)
    check_distribution()
    check_parser(args.source)
    module.run()
    print(f"OK: {rows} drawn rows, {drafted} drafts, {layouts} verify layouts, {prefill} prefill layouts and the seam row")
