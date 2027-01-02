"""Exercise the split, restore and draft warm-up kernels on gfx1151 without model weights.

Run python3 packing/test_prefill_split.py with NumPy and loom-test on PATH.
"""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def split_case(work, n, stop):
    """Stop after each stage so a symmetric restore cannot hide a wrong shift."""
    wide = n == 32768
    stages = ("pipe_head", "pipe_full", "pipe_shift", "pipe_restore") if wide else (
        "edge_head", "edge_tail", "edge_restore")
    name = f"n{n}_{stages[stop]}"
    rows = [f"check.case public @{name} {{"]
    types = {}

    def bind(key, values):
        file = f"{name}_{key}.npy"
        np.save(work / file, values.astype(np.int32))
        types[key] = f"tensor<{values.size}xi32>"
        rows.append(f'  %{key} = check.file.read.npy path("{file}") : {types[key]}')

    # One text span. KV and mRoPE source positions deliberately differ.
    meta = np.array([1, 248044, 0, n, n, 7903, 7, 2, 0, 9, 0, 11, 7123, 6421])
    ids = np.arange(n) + 101
    bind("meta", meta)
    bind("ids", ids)
    bind("saved", np.array([-7]))
    args = ["meta", "ids", "saved"]
    if wide:
        bind("unused", np.array([13]))
        args.append("unused")

    if wide:
        prefix = 2048
    elif 0 < n % 4096 <= 32:
        prefix = n - n % 4096
    else:
        prefix = 30720 if n > 30720 else 1 << (n.bit_length() - 1)
        if n - prefix < 128:
            prefix -= 128
    if stop == 0:
        meta[3:5] = prefix
    if stages[stop] in ("edge_tail", "pipe_shift"):
        meta[3:5] = n - prefix
        meta[[5, 13]] += prefix
        if wide:
            ids = np.roll(ids, -prefix)
        else:
            k = n - prefix
            ids[:k], ids[-k:] = ids[-k:].copy(), ids[:k].copy()
    bind("expected_meta", meta)
    bind("expected_ids", ids)

    inputs = ", ".join("%" + key for key in args)
    signature = ", ".join(types[key] for key in args)
    rows.append("  kernel.launch.serial {")
    for stage in stages[:stop + 1]:
        rows.append(f"    kernel.launch @agnes_{stage}_kernel[]({inputs}) : []({signature})")
    rows.append("  }")
    for key in ("meta", "ids"):
        rows.append(f"  check.expect.bitwise actual(%{key}) expected(%expected_{key}) : {types[key]}")
    rows.extend(["  check.return", "}"])
    return "\n".join(rows)


def warm_case(work, lengths):
    """Check that each span contributes only its own last 2048 DFlash rows."""
    name = "warm_" + "_".join(map(str, lengths))
    capacity = min(32768, 2048 * len(lengths))
    meta = np.zeros(4 + 9 * len(lengths), dtype=np.int32)
    meta[0] = len(lengths)
    expected = np.full((capacity, 3), -1, dtype=np.int32)
    cursor = used = 0
    for i, length in enumerate(lengths):
        # Independent owners, unaligned starts and a wrap in the KV ring.
        start, owner = 2047 + i * 5, 3 - i
        meta[4 + i * 9:9 + i * 9] = length, start, 0, owner, cursor
        tail = np.arange(length, dtype=np.int32)[-2048:]
        expected[used:used + len(tail), 0] = cursor + tail
        expected[used:used + len(tail), 1] = owner
        expected[used:used + len(tail), 2] = start + tail
        cursor += length
        used += len(tail)
    assert cursor <= 32768 and used <= capacity
    np.save(work / f"{name}_plan.npy", meta)
    np.save(work / f"{name}_expected.npy", expected.ravel())
    plan = f"tensor<{meta.size}xi32>"
    rows = f"tensor<{expected.size}xi32>"
    return f"""check.case public @{name} {{
  %t = check.literal value({capacity}) : index
  %s = check.literal value({len(lengths)}) : index
  %meta = check.file.read.npy path("{name}_plan.npy") : {plan}
  %out = check.generate.fill value(-1) : {rows}
  %count = check.generate.fill value(-1) : tensor<1xi32>
  %ref = check.file.read.npy path("{name}_expected.npy") : {rows}
  %n = check.generate.fill value({used}) : tensor<1xi32>
  kernel.launch.serial {{
    kernel.launch @agnes_warm_build_list[](%t, %s, %meta, %out, %count) : [](index, index, {plan}, {rows}, tensor<1xi32>)
  }}
  check.expect.bitwise actual(%out) expected(%ref) : {rows}
  check.expect.bitwise actual(%count) expected(%n) : tensor<1xi32>
  check.return
}}"""


def check_last_route(graph):
    """The 30,720-row band path must not run on the compacted final 64 rows."""
    tail = graph.split("kernel.launch @agnes_last_restore[", 1)[1].split(
        "kernel.launch @agnes_gather_last[", 1)[0]
    for path, cmp, uses in (("whole", "ne", 3), ("split", "eq", 1)):
        guard = f"%last_{path}_route"
        assert f"{guard} = index.cmp {cmp}, %last_T, %band_tokens" in graph
        assert tail.count("scf.if " + guard + " {") == uses
        assert f"scf.if %{path}_route " not in tail


def check_hc_scratch(graph):
    """Check the prefill sharing boundary and temporary lifetimes in each layer."""
    advance = graph.split("command.def public @llm_advance()", 1)[1].split("command.def public", 1)[0]
    assert "%hc_up = scf.select %hc_share, %moe_dn, %hc_small : buffer" in advance
    assert "%hc_share = index.cmp uge, %T, %hc_min_share" in advance
    assert "%gdn_vn = scf.select %hc_share, %moe_dn, %vn_small" in advance
    assert "%tmp_d = scf.select %hc_share, %hc_norm, %tmp_d_small" in advance
    assert "%hc_up_alloc = scf.select %hc_share, %c_1, %hc_rows" in advance
    assert "%sz_hc_small = index.scale %hc_up_alloc, %sz_hc_small_s" in advance
    assert "%sz_moe_dn = index.scale %T, %sz_moe_dn_s" in advance

    def constant(name):
        return int(advance.split(f"%{name} = index.constant ", 1)[1].split()[0])

    width, stride = constant("sz_hc_small_s"), constant("sz_moe_dn_s")
    minimum = constant("hc_min_share")
    assert minimum == (192 * width + stride - 1) // stride and stride >= width
    assert constant("sz_vn_small_s") <= stride
    assert constant("sz_tmp_d_small_s") <= constant("sz_hc_norm_s")

    layers = advance.split("// ================= Layer ")[1:]
    assert len(layers) == 56
    for layer in layers:
        launches = layer.split("// ================= Final mHC4")[0].split("kernel.launch ")[1:]
        # PLE/mixer, optional GDN V, second mixer, then expert output.
        phases = []
        temporary = False
        for launch in launches:
            op = launch.split(" : [")[0]
            uses = [k for k in ("hc_up", "gdn_vn", "moe_dn") if "%" + k in op]
            assert len(uses) <= 1
            if uses and phases[-1:] != uses:
                phases.extend(uses)
            if "%tmp_d" in op:
                assert "%hc_norm" not in op
                temporary = True
            if temporary and "%hc_norm" in op:
                assert op.startswith(("@agnes_hc_inject_norm", "@agnes_mixed_g",
                                      "@agnes_red_slice", "@agnes_moe_reduce_inject_norm"))
                temporary = False
        assert phases in (["hc_up", "gdn_vn", "hc_up", "moe_dn"], ["hc_up", "moe_dn"])


def main():
    program = Path(__file__).resolve().parents[1] / "program"
    source = (program / "engram.loom").read_text(encoding="utf-8")
    graph = (program / "llm.loom").read_text(encoding="utf-8")
    check_last_route(graph)
    check_hc_scratch(graph)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        lengths = (1025, 1151, 1152, 1280, 2049, 2064, 2081, 2337, 3072, 4097, 4098, 4129,
                   6144, 8224, 8444, 11327, 12288, 12289, 16574, 20736, 24576,
                   24608, 28704, 30721, 30847, 30848, 32562, 32767, 32768)
        cases = [split_case(work, n, stop) for n in lengths
                 for stop in range(4 if n == 32768 else 3)]
        # Use just the kernels under test so no runtime services are needed.
        cases += [warm_case(work, sizes) for sizes in (
            (32768,), (30720,), (2047, 2048, 2049, 0), (4097, 8192, 12290, 8189))]
        warm = next(k for k in graph.split("kernel.def ") if 'export("agnes_warm_build_list")' in k.splitlines()[0])
        target = next(line for line in graph.splitlines() if line.startswith("amdgpu.target") and "@agnes_df_w32 " in line)
        kernels = [target, "kernel.def " + warm.split("\n}\n", 1)[0] + "\n}"]
        for part in source.split("kernel.def ")[1:]:
            if not part.startswith(('export("agnes_edge_', 'export("agnes_pipe_')):
                continue
            if "materialize" not in part.splitlines()[0]:
                kernels.append("kernel.def " + part.split("\n}\n", 1)[0] + "\n}")
        (work / "split.loom").write_text("\n\n".join(kernels + cases) + "\n")
        run = subprocess.run(
            ["loom-test", "split.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"],
            cwd=work, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stderr or run.stdout or "loom-test failed")
        samples = json.loads(run.stdout)["samples"]
        if len(samples) != len(cases) or not all(
                s["passed"] and s["expectations"]["passed_count"] == 2 for s in samples):
            raise SystemExit(run.stdout)
        print(f"{len(samples)} split and draft warm-up cases passed")


if __name__ == "__main__":
    main()
