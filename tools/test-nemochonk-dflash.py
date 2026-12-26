"""Check the optional installer and Loom overlay. Add --gpu for gfx1151 kernel cases."""

import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from install import HALOGEN_02311_DIGEST, HALOGEN_0242_DIGEST, NEMO, ROOT, install, launch, weight_variants
import nemochonk_dflash as draft


SOURCE = ROOT / "programs" / NEMO


def check_package(tmp):
    card = json.loads((SOURCE / "model.json").read_text())
    variants = weight_variants(card)
    assert list(variants) == ["stock", "abliterated"]
    assert launch(NEMO, tmp)[-1].endswith(HALOGEN_02311_DIGEST)
    assert launch(NEMO, tmp, dflash=True)[-1].endswith(HALOGEN_0242_DIGEST)
    cmd8 = launch(NEMO, tmp, slots=8)
    assert "HALOGEN_KV_SLOTS=8" in cmd8 and cmd8[-1].endswith(HALOGEN_0242_DIGEST)
    base = (SOURCE / "program/llm.loom").read_text()
    assert '"dflash.' not in base
    assert not (SOURCE / "draft").exists()
    bad = tmp / "unexpected.safetensors"
    bad.write_bytes(b"wrong revision")
    wrong = copy.deepcopy(card)
    wrong["origins"]["dflash"]["revision"] = "0" * 40
    for variant, origin in variants.items():
        assert draft.TARGETS[origin["repository"]] == origin["revision"]
        staged = tmp / variant
        shutil.copytree(SOURCE, staged)
        for model, source, message in (
            (card, dict(origin, revision="0" * 40), "pinned stock or abliterated"),
            (wrong, origin, "supported DFlash2 revision"),
            (card, origin, "Unexpected DFlash2 checkpoint"),
        ):
            try:
                draft.prepare(staged, model, source, bad)
            except ValueError as exc:
                assert message in str(exc), exc
            else:
                raise AssertionError(f"accepted invalid {variant} settings")
        assert not (staged / "draft").exists()
    package = tmp / "stock"
    text = (package / "program/llm.loom").read_text()
    assert text == (tmp / "abliterated/program/llm.loom").read_text()
    assert "// @dflash " not in text
    assert text.count("kernel.launch @draft_reset_epoch(") == 1
    assert text.count("kernel.launch @draft_begin_epoch(") == 2
    assert text.count("kernel.launch @draft_limit_history(") == 1
    assert text.count("kernel.launch @draft_publish_8(") == 4
    assert text.count("kernel.launch @draft_publish_2048(") == 1
    end = 51036416 + 8 * 5 * 2048 * 4 * 128 * 2
    assert text.count(f"index.constant {end} : offset") == 5
    assert f"scalar.constant {end + 16} : i64" in (package / "program/storage.loom").read_text()

    # git apply can exit successfully while skipping all files in a nested destination.
    checkout = tmp / "enclosing"
    subprocess.run(["git", "init", "-q", checkout], check=True)
    nested = checkout / "models" / "staged"
    shutil.copytree(SOURCE, nested)
    draft.apply_sources(nested)
    for path in ("program/llm.loom", "program/storage.loom", "program/control.loom"):
        assert (package / path).read_bytes() != (SOURCE / path).read_bytes(), path
        assert (nested / path).read_bytes() == (package / path).read_bytes(), path

    # Fail if an overlay edit accidentally changes an existing sampler or verifier kernel.
    def kernels(source):
        return {
            m[1]: m[0]
            for m in re.finditer(
                r'^kernel\.def [^\n]*?export\("([^"]+)"\).*?\} launch\(.*?^\}', source, re.M | re.S
            )
        }

    old, new = kernels(base), kernels(text)
    # Every specialization must be launched. Reject a missing shape or an unused kernel.
    def launches(source):
        return set(re.findall(r"kernel\.launch @(\w+)", source))

    assert set(new) - set(old) == launches(text) - launches(base)
    assert {name for name in old if new.get(name) != old[name]} == {
        "hist_append_multi",
        "ngram_propose_1",
    }
    assert base == (SOURCE / "program/llm.loom").read_text()
    return text


def check_install(tmp):
    """Exercise the CLI's stock and alternate card paths without downloading tensors."""
    checkout = tmp / "checkout"
    src = checkout / "programs" / NEMO
    src.mkdir(parents=True)
    shutil.copyfile(SOURCE / "model.json", src / "model.json")
    original = json.loads((src / "model.json").read_text())

    def stage(command, **kwargs):
        if command[0] == "git":
            assert "restore" in command and command[2] == checkout
            return
        assert command[:2] == ["hf", "download"]
        package = Path(command[-1])
        for name in command[3 : command.index("--revision")]:
            path = package / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")

    def build(package, card, checkpoint):
        assert checkpoint == tmp / "local.safetensors"
        card["model"]["name"] += " + adaptive DFlash2"

    for variant, suffix, origin_key, slots in (
        (None, "-dflash", "prepared", None),
        ("abliterated", "-abliterated-dflash", "prepared_abliterated", 8),
    ):
        args = SimpleNamespace(
            dest=tmp / "models", variant=variant, weights=None, dflash=True,
            dflash_checkpoint=tmp / "local.safetensors", cache_dir=None, slots=slots, run=False,
        )
        with (
            patch("install.subprocess.run", side_effect=stage) as calls,
            patch.object(draft, "prepare", return_value=args.dflash_checkpoint) as prepare,
            patch.object(draft, "build", side_effect=build) as pack,
        ):
            install(checkout, NEMO, args)
        dst = args.dest / (NEMO + suffix)
        card = json.loads((dst / "model.json").read_text())
        pin = original["origins"][origin_key]
        assert prepare.call_args.args[2] == pin == card["origins"]["prepared"]
        assert pack.call_count == 1 and card["model"]["name"].endswith(" + adaptive DFlash2")
        download = calls.call_args.args[0]
        assert download[2] == pin["repository"] and download[-3] == pin["revision"]
        runner = (dst / "run.sh").read_text()
        assert HALOGEN_0242_DIGEST in runner
        assert f"HALOGEN_KV_SLOTS={slots or 4}" in runner


def check_pack(tmp):
    # Two row tiles and two scale groups exercise all packed dimensions.
    x = (np.arange(32 * 128, dtype="<f4") % 15 - 7).reshape(32, 128)
    x[0, :64] = 0
    packed, scales = draft.dense(x)
    assert packed.shape == (2, 2, 4, 16, 8)
    assert scales.shape == (2, 2, 16)
    for row, col in np.ndindex(x.shape):
        tile, lane = divmod(row, 16)
        group, offset = divmod(col, 64)
        word = int(packed[tile, group, offset // 16, lane, offset % 8])
        value = ((word >> (4 if offset % 16 >= 8 else 0)) & 15) - 8
        assert value * scales[tile, group, lane] == x[row, col]
    path = tmp / "fixture.safetensors"
    draft.write(path, "test.", {"q": packed, "s": scales})
    data = draft.TensorFile(path)
    np.testing.assert_array_equal(data.raw("test.q"), packed.ravel())
    np.testing.assert_array_equal(data.raw("test.s"), scales.ravel().view("u1"))

    # Check both the success path and a changed tensor shape on a different ref.
    (tmp / "program").mkdir()
    (tmp / "draft").mkdir()
    for part in ("context", "graph"):
        draft.write(tmp / "draft" / f"dflash-{part}.safetensors", f"dflash.{part}.", {"q": packed})
    program = tmp / "program/llm.loom"
    source = "".join(
        f'  %x = command.parameter %weights, "dflash.{part}.q" : view<{packed.size}xi8>\n'
        for part in ("context", "graph")
    )
    program.write_text(source)
    draft.check_bindings(tmp)
    program.write_text(source.replace(f"{packed.size}xi8", "42xi8", 1))
    try:
        draft.check_bindings(tmp)
    except ValueError as exc:
        assert "tensor bindings" in str(exc)
    else:
        raise AssertionError("accepted an incorrect draft tensor length")


def kernel(text, name):
    start = text.index(f'kernel.def export("{name}")')
    body = text[start : text.index("\n}", text.index("} launch(", start)) + 2]
    if "(%active: buffer)" in body:
        # loom-test cannot bind a launch-geometry argument. Use the enabled
        # grid, retaining the actual kernel body and group dimensions.
        header, code = body.split("} launch(", 1)
        count = re.search(r"%route_groups = scalar.constant (\d+) : i32", header)[1]
        groups = "%one" if name == "dflash_offer_drafts" else "%groups"
        assert f"{groups} = index.constant {count} : index" in header
        header = header[: header.index("  %route_off")] + header[header.index("  kernel.launch.config") :]
        header = header.replace("(%active: buffer)", "()").replace(
            "workgroups(%route_x,", f"workgroups({groups},"
        )
        body = header + "} launch(" + code
    # The four-word descriptor can be tested without allocating 135 MB per case.
    return body.replace("index.constant 134922496 : offset", "index.constant 0 : offset")


def metadata(start, size=8, spans=1, owner=0, seed=4279, credit=8, fresh=False, selected=True):
    meta = np.zeros(76, "<i4")
    meta[:4] = [spans, 2, 0, spans * size]
    flags = (1 if selected else 0) | (4 | (credit << 8) if credit else 0) | (64 if fresh else 0)
    for i in range(spans):
        at = 4 + 9 * i
        meta[at : at + 9] = [size, start, 0, owner + i, i * size, 0, flags, 0, seed]
    return meta


def gpu_checks(text, tmp):
    code = []
    for name in ("packet_offset", "draft_history_length"):
        start = text.index(f"func.def inline @{name}(")
        code.append(text[start : text.index("\n}", start) + 2])
    for name in (
        "certified_rank",
        "graph_top32",
        "dflash_prompt_map_8",
        "dflash_prompt_map_2048",
        "dflash_commit_map",
        "dflash_draft_metadata",
        "dflash_offer_drafts",
        "draft_begin_epoch",
        "draft_reset_epoch",
        "draft_limit_history",
        "draft_publish_8",
        "draft_publish_2048",
        "ngram_propose_1",
        "hist_append_multi",
    ):
        code.append(kernel(text, name))
    cases, types = [], {}

    def case(name):
        cases.append(name)
        code.append(f"check.case public @{name} {{")

    def data(name, value):
        arr = np.ascontiguousarray(value).reshape(-1)
        assert arr.dtype in [np.dtype("float32"), np.dtype("int32")]
        kind = "f32" if arr.dtype.kind == "f" else "i32"
        path = f"{len(cases)}_{name}.npy"
        np.save(tmp / path, arr)
        types[name] = f"tensor<{arr.size}x{kind}>"
        code.append(f'  %{name} = check.file.read.npy path("{path}") : {types[name]}')

    def check(name, value):
        data(name + "_expected", value)
        code.append(f"  check.expect.bitwise actual(%{name}) expected(%{name}_expected) : {types[name]}")

    def call(symbol, *args):
        values = ", ".join("%" + a for a in args)
        signature = ", ".join(types[a] for a in args)
        code.append(f"  kernel.launch @{symbol}({values}) : ({signature})")

    def end():
        code.extend(["  check.return", "}"])

    def ints(*values):
        return np.array(values, "<i4")

    def fill(n, value=-1):
        return np.full(n, value, "<i4")

    case("shortlist_bounds_and_ties")
    counts = ints(0, 1, 255, 256, 257, 2048, 2049)
    data("counts", counts)
    data("indices", np.tile(np.arange(2048, dtype="<i4"), (7, 1)))
    data("values", np.zeros(7 * 2048, "<f4"))
    data("selected", fill(7 * 256, 131071))
    data("status", fill(7))
    call("certified_rank", "counts", "indices", "values", "selected", "status")
    check("status", ints(0, 0, 0, 1, 1, 1, 0))
    expected = np.tile(np.arange(256, dtype="<i4"), (7, 1))
    check("selected", expected)
    data("reranked", np.zeros(7 * 256, "<f4"))
    data("shortlist", fill(7 * 32, 131071))
    data("scores", np.full(7 * 32, -77, "<f4"))
    call("graph_top32", "selected", "reranked", "shortlist", "scores")
    check("shortlist", expected[:, :32])
    check("scores", np.zeros(7 * 32, "<f4"))
    end()

    for i, (spans, count, begin) in enumerate(
        (
            (1, 56, 0),
            (1, 2048, 0),
            (1, 2049, 0),
            (1, 4095, 0),
            (1, 4096, 0),
            (1, 4096, 4096),
            (1, 1000, 4096),
            (2, 256, 0),
        )
    ):
        case(f"prefill_{i}")
        data("meta", metadata(begin, count, spans, credit=0, fresh=True))
        data("omega", np.ones(64, "<f4"))
        data("positions", fill(2048, -7))
        data("phase", np.zeros(2048 * 128, "<f4"))
        data("state", ints(512, begin, 0, 4279))
        data("prior", fill(4))
        call("draft_begin_epoch", "state", "prior")
        call("dflash_prompt_map_2048", "meta", "omega", "positions", "phase")
        call("draft_publish_2048", "state", "prior", "meta", "positions")
        length = min(2048, count) if spans == 1 else 0
        written = fill(2048)
        written[:length] = begin + count - length + np.arange(length, dtype="<i4")
        check("positions", written)
        start = begin + count
        data("nextmeta", metadata(start))
        tokens = fill(128)
        tokens[0] = 341
        data("tokens", tokens)
        data("geo", fill(3))
        data("sampling", fill(3))
        data("flag", fill(1))
        call("draft_begin_epoch", "state", "prior")
        # check.expect observes the final buffers. The next epoch has saved
        # the published descriptor in prior and cleared the live length.
        finish = begin + count if length else begin
        check("prior", ints(length, finish, 0, 4279))
        check("state", ints(0, finish, 0, 4279))
        call("dflash_draft_metadata", "nextmeta", "tokens", "geo", "sampling", "flag")
        call("draft_limit_history", "prior", "nextmeta", "geo", "flag")
        check("geo", ints(length, start - length, 0))
        check("flag", ints(int(length > 0)))
        end()

    # A one-token tail retains the 4096-token prefill's suffix when the 4096 chunk
    # is selected, and cleanly drops non-final chunks (selected=False) with zero stale state.
    for fresh, sel_first, retained, tag in (
        (False, True, 2048, "2048"),
        (True, True, 1, "1"),
        (False, False, 1, "nonfinal"),
    ):
        case(f"prefill_tail_{tag}")
        data("first", metadata(0, 4096, credit=0, fresh=True, selected=sel_first))
        data("tail", metadata(4096, 1, credit=0, fresh=fresh, selected=True))
        data("state", fill(4, 0))
        data("prior", fill(4))
        data("omega", np.ones(64, "<f4"))
        for name, rows in (("first", 2048), ("tail", 8)):
            data(name + "_pos", fill(rows))
            data(name + "_phase", np.zeros(rows * 128, "<f4"))
            call("draft_begin_epoch", "state", "prior")
            call(f"dflash_prompt_map_{rows}", name, "omega", name + "_pos", name + "_phase")
            call(f"draft_publish_{rows}", "state", "prior", name, name + "_pos")
        if not sel_first:
            check("first_pos", fill(2048))
        check("state", ints(retained, 4097, 0, 4279))
        end()

    # Reassign the same physical slot, change the seed, skip a packet, wrap
    # the ring and leave a dispatch without a scatter. Only written rows survive.
    for i, (length, prev_end, row, seed, spans, route, valid) in enumerate(
        (
            (900, 4096, 0, 4279, 1, 1, 900),
            (2048, 4096, 0, 4279, 1, 1, 2048),
            (91, 4096, 1, 4279, 1, 1, 0),
            (91, 4096, 0, 4280, 1, 1, 0),
            (91, 4095, 0, 4279, 1, 1, 0),
            (0, 4096, 0, 4279, 1, 1, 0),
            (91, 4096, 0, 4279, 2, 0, 91),
            (91, 4096, 0, 4279, 1, 0, 91),
        )
    ):
        case(f"commit_{i}")
        data("meta", metadata(4096, 4, spans))
        data("pack", ints(0, 0, 0, 0, 0, 0, 4, *([0] * 9)))
        data("committed", metadata(4096, 3, spans))
        data("freq", np.ones(64, "<f4"))
        data("pos", fill(8, -7))
        data("phase", np.zeros(8 * 128, "<f4"))
        data("active", fill(1, -7))
        data("state", ints(length, prev_end, row, seed))
        data("prior", fill(4))
        data("geo", ints(2048, 2048, 0))
        data("flag", ints(route))
        call("draft_begin_epoch", "state", "prior")
        call("draft_limit_history", "prior", "meta", "geo", "flag")
        check("geo", ints(valid, 4096 - valid, 0))
        check("flag", ints(route if valid else 0))
        call("dflash_commit_map", "meta", "pack", "committed", "freq", "pos", "phase", "active")
        written = fill(8)
        if spans == 1:
            written[:3] = [4096, 4097, 4098]
        check("pos", written)
        check("active", ints(1 if spans == 1 else 0))
        call("draft_publish_8", "state", "prior", "meta", "pos")
        new_length = min(2048, valid + 3) if spans == 1 else 0
        check("state", ints(new_length, 4099 if spans == 1 else 4096, 0, 4279))
        end()

    case("skipped_scatter")
    data("state", ints(103, 103, 0, 4279))
    data("prior", fill(4))
    call("draft_begin_epoch", "state", "prior")
    call("draft_begin_epoch", "state", "prior")
    data("geo", ints(103, 0, 0))
    data("meta", metadata(103))
    data("flag", ints(1))
    call("draft_limit_history", "prior", "meta", "geo", "flag")
    check("flag", ints(0))
    check("geo", ints(0, 103, 0))
    end()

    history = [1, 2, 3, 4, 5, 6, 99, 1, 2, 3, 4, 5, 6, 42, 43, 1, 2, 3, 4, 5]
    for i, (size, credit, score, matched, need, enabled, prior) in enumerate(
        (
            (8, 8, -8, True, 0, 0, "valid"),
            (8, 8, -8, False, 5, 0, "valid"),
            (8, 8, 20, False, 0, 1, "valid"),
            (2, 8, 20, False, 1, 0, "valid"),
            (8, 2, 20, False, 1, 0, "valid"),
            (1, 1, 20, False, 0, 0, "valid"),
            # A seam invalidates DFlash even when the adaptive score is high.
            (8, 8, 20, True, 0, 0, "seam"),
            (8, 8, 20, False, 5, 0, "seam"),
            (8, 8, 20, False, 5, 0, "gap"),
            (8, 8, 20, False, 5, 0, "rebind"),
        )
    ):
        case(f"proposer_{i}_{prior}")
        data("meta", metadata(len(history), size, owner=7, credit=credit, fresh=prior == "rebind"))
        carry = np.zeros((8, 332032 // 4), "<i4")
        carry[7, 331776 // 4 : 331776 // 4 + 4] = [len(history) - 2, score, 4279, 46170001]
        if matched:
            carry[7, 69632 // 4 : 69632 // 4 + len(history)] = history
        data("carry", carry)
        tokens = fill(128)
        tokens[0] = 6
        data("tok", tokens)
        data("need", fill(1))
        prev_end = len(history) - 1 if prior == "gap" else len(history)
        data("state", ints(prev_end, prev_end, 7, 4279))
        data("prior", fill(4))
        if prior == "seam":
            call("draft_reset_epoch", "state", "prior")
        call("ngram_propose_1", "meta", "tok", "carry", "need", "state")
        if matched:
            tokens[1:8] = [42, 43, 1, 2, 3, 4, 5]
        check("tok", tokens)
        check("need", ints(need))
        # A nonzero MTP budget dispatches MTP between these two launches.
        if need:
            tokens[1] = 121
            data("mtp", tokens)
        data("geo", fill(3))
        data("sampling", fill(3))
        data("flag", fill(1))
        call("draft_begin_epoch", "state", "prior")
        call("dflash_draft_metadata", "meta", "mtp" if need else "tok", "geo", "sampling", "flag")
        call("draft_limit_history", "prior", "meta", "geo", "flag")
        check("flag", ints(enabled))
        end()

    # The first uncertified or invalid suggestion terminates the prefix.
    # Exercise the interleaved token layout and preserve neighboring fields.
    for i, (credit, bad_rank, bad_id, length) in enumerate(
        (
            (8, None, None, 7),
            (4, None, None, 3),
            (8, 1, None, 1),
            (8, None, 4, 4),
            (8, 0, None, 0),
            (1, None, None, 0),
        )
    ):
        case(f"offer_{i}")
        meta = metadata(128, credit=credit)
        meta[2] = 1
        meta[8] = 2
        packet = np.arange(128, dtype="<i4") + 777
        proposal = np.arange(7, dtype="<i4") + 71
        status = fill(7, 1)
        if bad_rank is not None:
            status[bad_rank] = 0
        if bad_id is not None:
            proposal[bad_id] = 262144
        data("meta", meta)
        data("packet", packet)
        data("proposal", proposal)
        data("cert", status)
        data("prob", np.ones(7, "<f4"))
        call("dflash_offer_drafts", "meta", "packet", "proposal", "cert", "prob")
        packet[24:80:8] = -1
        packet[24 : 24 + 8 * length : 8] = proposal[:length]
        check("packet", packet)
        end()

    # A request that has shared a packet retains the stock route when the
    # other row drains. Same-seed restore and fresh prompts both release it.
    for i, (seed, start, wanted) in enumerate(((4279, None, 5), (4280, None, 0), (4279, 0, 0), (4279, 6, 0))):
        case(f"mixed_to_solo_{i}")
        data("multi", metadata(3, size=4, spans=2, owner=6))
        data("tokens", np.arange(32, dtype="<i4") + 4)
        data("carry", np.zeros((8, 332032 // 4), "<i4"))
        call("hist_append_multi", "multi", "tokens", "carry")
        if start is not None:
            data("fresh", metadata(start, size=7 - start, owner=7, credit=0, fresh=start > 0))
            call("hist_append_multi", "fresh", "tokens", "carry")
        data("single", metadata(7, owner=7, seed=seed))
        data("state", ints(1, 7, 7, seed))
        data("need", fill(1))
        call("ngram_propose_1", "single", "tokens", "carry", "need", "state")
        check("need", ints(wanted))
        end()

    (tmp / "cases.loom").write_text("\n".join(code) + "\n")
    result = subprocess.run(
        ["loom-test", "cases.loom", "--target=amdgpu:gfx1151", "--device=amdgpu"],
        cwd=tmp,
        text=True,
        stdout=subprocess.PIPE,
    )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise SystemExit(result.stdout[-2000:] or f"loom-test exited {result.returncode}")
    if result.returncode:
        failures = [s for s in report.get("samples", []) if not s["passed"]]
        raise SystemExit(json.dumps(failures or report, indent=2)[:3000])
    assert report["sample_count"] == len(cases)
    assert not any(report[k] for k in ("failed_sample_count", "planning_issue_count", "skipped_case_count"))
    assert all(s["passed"] for s in report["samples"])
    print(f"OK: {len(cases)} gfx1151 checks of shortlist, history, dispatch and n-gram fallback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="run the gfx1151 cases with loom-test")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as path:
        folder = Path(path)
        source = check_package(folder)
        # The existing Podman installer requires a POSIX mount path.
        if os.name == "posix":
            check_install(folder)
        check_pack(folder)
        print("OK: optional package wiring, revision checks and Q4 tensor layout")
        if args.gpu:
            gpu_checks(source, folder)
