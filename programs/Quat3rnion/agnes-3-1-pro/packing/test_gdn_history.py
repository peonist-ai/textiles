"""Run later convolution tiles before tile zero to expose unordered history writes.

Run python3 packing/test_gdn_history.py with NumPy and loom-test on PATH.
"""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def case(work, name, kernel, capacity, spans):
    lines = [f"check.case public @{name} {{"]
    types = {}

    def bind(key, data, dtype):
        file = f"{name}_{key}.npy"
        np.save(work / file, data.ravel())
        types[key] = f"tensor<{data.size}x{dtype}>"
        lines.append(f'  %{key} = check.file.read.npy path("{file}") : {types[key]}')

    for key, value in (("t", capacity), ("s", len(spans)), ("layer", 0),
                       ("one", 1), ("later", capacity // 32 - 1)):
        types[key] = "index"
        lines.append(f"  %{key} = check.literal value({value}) : index")

    # Select the oldest tap. On these positive inputs SiLU rounds to x in f16.
    w = np.zeros((10240, 4), np.float32)
    w[:, 0] = 1
    x = np.broadcast_to(np.arange(capacity, dtype=np.float32)[:, None] + 128, (capacity, 10240))
    old = np.broadcast_to(np.arange(12, dtype=np.float32).reshape(4, 3, 1) + 32, (4, 3, 10240))
    state = old.copy()
    values = np.zeros((capacity, 6144), np.float16)
    origins = np.zeros((4, 5), np.int64)
    meta = [len(spans), 0, 0, sum(n for n, _ in spans)]
    start = 0
    for slot, (n, pos) in enumerate(spans):
        owner = 3 - slot
        origins[slot, 1] = owner * state[0].nbytes
        meta.extend([n, pos, 0, slot, start, 0, 0, 0, 0])
        history = old[owner] if pos else np.zeros_like(old[owner])
        seq = np.concatenate((history, x[start:start + n]))
        state[owner] = seq[-3:]
        # The full-span boundary kernel only produces the first three rows per 64.
        ids = np.arange(n)
        if kernel.endswith("boundary") and n == capacity:
            ids = ids[ids % 64 < 3]
        values[start + ids] = seq[ids, 4096:]
        start += n
    assert start <= capacity
    bind("meta", np.array(meta, np.int32), "i32")
    bind("origins", origins, "i64")
    bind("state", old, "f32")
    bind("x", x, "f32")
    bind("w", w, "f32")
    bind("expected", state, "f32")
    bind("values", values, "f16")
    for key, width in (("q", 2048), ("k", 2048), ("v", 6144)):
        types[key] = f"tensor<{capacity * width}xf16>"
        lines.append(f"  %{key} = check.generate.fill value(0.0) : {types[key]}")
    args = "t s layer meta origins state x w q k v".split()
    params = ", ".join("%" + k for k in args)
    signature = ", ".join(types[k] for k in args)
    lines.append("  kernel.launch.serial {")
    for op, grid in ((kernel + "_later", "later"), (kernel, "one")):
        lines.append(f"    kernel.launch @{op}[%{grid}, %s]({params}) : [index, index]({signature})")
    lines.append("  }")
    for key, want in (("state", "expected"), ("v", "values")):
        lines.append(f"  check.expect.bitwise actual(%{key}) expected(%{want}) : {types[key]}")
    return "\n".join(lines + ["  check.return", "}"])


def main():
    src = Path(__file__).with_name("kernels").joinpath("agnes_gdn_prefill.loom").read_text()
    parts = [src.split("kernel.def ", 1)[0]]
    generic, boundary = "agnes_gdn_conv1d_norm_prefill", "agnes_gdn_conv_boundary"
    for name in (generic, boundary):
        body = next(k for k in src.split("kernel.def ") if f'export("{name}")' in k.splitlines()[0])
        body = "kernel.def " + body.split("\n}\n", 1)[0] + "\n}"
        tile = "%tb = kernel.workgroup.id<y> : index"
        assert body.count(tile) == 1
        # Split the grid into two serial launches. Only the Y origin changes.
        later = "%raw_y = kernel.workgroup.id<y> : index\n  %tb = index.add %raw_y, %c1 : index"
        parts.extend([body, body.replace(name, name + "_later").replace(tile, later)])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        parts.extend([
            case(work, "packed", generic, 128, [(1, 12), (2, 0), (33, 81), (68, 13)]),
            case(work, "tail", generic, 256, [(129, 1920)]),
            case(work, "partial", boundary, 1024, [(896, 37)]),
            case(work, "full", boundary, 1024, [(1024, 11)]),
        ])
        (work / "history.loom").write_text("\n\n".join(parts) + "\n")
        run = subprocess.run(["loom-test", "history.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"],
                             cwd=work, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stderr or run.stdout)
        samples = json.loads(run.stdout)["samples"]
        assert len(samples) == 4 and all(s["passed"] and s["expectations"]["passed_count"] == 2
                                        for s in samples), samples
        print("4 GDN history and output checks passed with tile zero scheduled last")


if __name__ == "__main__":
    main()
