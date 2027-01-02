"""Test sampled and greedy DFlash proposals without model weights.

Run python3 packing/test_draft_selector.py with NumPy and loom-test on PATH.
"""

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from gen_llm import generate


def mix(x):
    x = ((x ^ (x >> 16)) * 2146121005) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * -2048144777) & 0xFFFFFFFF
    return x ^ (x >> 16)


def reference(seed, pos, temp, step, scores):
    key = mix(seed ^ mix(pos + step))

    def draw(i):
        u = ((mix(key ^ i) >> 8) + 0.5) * 2**-24
        return scores[i - 11] - temp * math.log(-math.log(u))

    return max(range(11, 27), key=draw)


def selector(path, case, temp, k, spans, cur, length, seed, mixed, width=4, peak=None, kept=None):
    # Equal codebooks isolate the proposal scores. Greedy peaks at token 11.
    # The original cases have P(max)=0.646. Wide cases set P(max) explicitly.
    pred = width - 1
    second = 0.4 if peak is None else 1.0 + math.log((1 - peak) / peak)
    scores = [1.0, second] + [-20.0] * 14
    tag = f"sel_{case}"
    lines = [f"check.case public @{tag} {{"]
    types = {}

    def arr(name, xs, ty="i32"):
        a = np.array(xs, dtype=np.int32 if ty == "i32" else np.float32)
        file = f"{tag}_{name}.npy"
        np.save(path / file, a.reshape(-1))
        types[name] = f"tensor<{a.size}x{ty}>"
        lines.append(f'  %{name} = check.file.read.npy path("{file}") : {types[name]}')

    for key, value in [
        ("one", 1),
        ("width", width),
        ("pred", pred),
        ("spans", spans),
        ("tokens", spans * width),
    ]:
        types[key] = "index"
        lines.append(f"  %{key} = check.literal value({value}) : index")
    pos = 13001
    si = spans - 1
    meta = (
        [spans, 0, int(mixed), 0]
        + [0] * (9 * si)
        + [length, pos, np.float32(temp).view(np.int32), si, cur, 0, 7, k, seed]
    )
    arr("plan", meta)
    if kept is None:
        kept = min(length - 1, {1: 3, 2: 1, 4: 0}[spans])
    meta[-3] |= (1 << 24) | (kept << 16)
    arr("want_plan", meta)
    stride = 8 if mixed else 1
    tok = list(range(30, 30 + spans * width * stride))
    arr("input", tok)
    for step in range(1, length):
        use = temp if spans == 1 and (k & 0xFFFFFFF) != 1 else 0
        tok[(cur + step) * stride] = reference(seed, pos, use, step, scores)
    if case == 0 and width == 4:
        assert 12 in tok  # Distinguish sampled output from argmax.
    arr("want", tok)
    arr("slot", [si])
    arr("ids", list(range(11, 27)) * pred)
    arr("scores", scores * pred, "f32")
    arr("query", [0] * (256 * pred), "f32")
    types["book"] = "tensor<63569920xbf16>"
    lines.append(f"  %book = check.generate.fill value(0.0) : {types['book']}")
    args = "one pred width spans tokens plan input slot ids scores query book book".split()
    vals = ", ".join("%" + i for i in args)
    tys = ", ".join(types[i] for i in args)
    lines += [
        "  kernel.launch.serial {",
        f"    kernel.launch @agnes_df_selector_commit[%one]({vals}) : [index]({tys})",
        "  }",
        f"  check.expect.bitwise actual(%input) expected(%want) : {types['input']}",
        f"  check.expect.bitwise actual(%plan) expected(%want_plan) : {types['plan']}",
        "  check.return",
        "}",
    ]
    return "\n".join(lines)


def run(src, tests):
    target = next(
        x for x in src.splitlines() if x.startswith("amdgpu.target") and "@agnes_df_w32 " in x
    )
    parts = [target]
    for f in ["agnes_mix", "agnes_gumbel"]:
        start = src.index("func.def inline @" + f + "(")
        parts.append(src[start : src.index("\n}\n", start) + 3])
    i = src.index('export("agnes_df_selector_commit")')
    body = src[src.rindex("kernel.def", 0, i) : src.index("\n}\n", i) + 3]
    # The span map has exactly one live draft, regardless of the number of requests.
    parts.append(
        body[: body.index("%n_spans_b: buffer) {")]
        + "%ny: index) {\n"
        + body[body.index("  %c1 = index.constant 1 : index") :]
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        parts.extend(selector(path, i, *args) for i, args in enumerate(tests))
        (path / "select.loom").write_text("\n".join(parts))
        r = subprocess.run(
            ["loom-test", "select.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"],
            cwd=tmp,
            text=True,
            capture_output=True,
        )
        if r.returncode:
            raise SystemExit(r.stderr[:1400] + r.stdout[:700])
        samples = json.loads(r.stdout)["samples"]
        assert len(samples) == len(tests) and all(
            s["passed"] and s["expectations"]["passed_count"] == 2 for s in samples
        )
        print(f"{len(tests)} exact draft and confidence checks passed")


if __name__ == "__main__":
    shipped = (Path(__file__).resolve().parents[1] / "program/llm.loom").read_text(encoding="utf8")
    assert generate("w4") == shipped
    run(shipped, [
        (0.7, 20, 1, 0, 4, 42, False),
        (0, 20, 1, 0, 4, 42, False),
        (0.7, 0x10000001, 1, 0, 4, 42, False),
        (0.7, 0, 1, 0, 3, 49, True),
        (0.7, 20, 2, 4, 4, 42, False),
        (0.7, 20, 4, 12, 4, 42, True),
        (0.7, 20, 1, 0, 1, 42, False),
    ])
    # Explicit expected prefixes. At p=.80 the fourth proposal clears .35
    # but the fifth misses, so collapse to one tile. C2/C4 keep four.
    wide = [
        (1, 8, .62, 3), (1, 8, .80, 3), (1, 8, .83, 5), (1, 8, .85, 6),
        (1, 8, .98, 7), (1, 5, .98, 3), (1, 1, .98, 0),
        (2, 8, .83, 4), (4, 8, .94, 4),
    ]
    run(generate("w4", dyluhn=True), [
        (temp, 20, spans, (spans - 1) * 8, length, 42, mixed, 8, peak, kept)
        for spans, length, peak, kept in wide
        for temp, mixed in [(0, False), (0.7, True)]
    ])
