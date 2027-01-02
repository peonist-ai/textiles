"""Exercise the Dyluhn package layout offline, without downloading weights."""

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import prepare_dyluhn as builder


def main():
    base = builder.ROOT
    card = json.loads((base / "model.json").read_text())
    assert card["presets"]["chat"]["execution"]["draft_depth"] == 3
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "parameter"
        src.mkdir()
        dest = Path(tmp) / "dyluhn"
        checkpoint = Path(tmp) / "model.safetensors"
        checkpoint.write_bytes(b"test input")
        for group in card["variants"]["native"]["services"]["chat"]["parameters"].values():
            for item in group["files"]:
                (src / Path(item["path"]).name).write_bytes(b"original")

        def must_reject():
            try:
                builder.prepare(dest, src, checkpoint)
            except ValueError:
                return
            raise AssertionError("Unexpected success")

        must_reject()  # Wrong checkpoint digest must not publish a partial package.
        assert not dest.exists()
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        with patch.object(builder, "CHECKPOINT_SHA256", digest), patch.object(builder, "pack") as pack:
            pack.side_effect = lambda source, path: path.write_bytes(b"packed")
            builder.prepare(dest, src, checkpoint)
            must_reject()  # Existing package.
            pack.assert_called_once()

        for source in src.iterdir():
            output = dest / "parameter" / source.name
            assert source.read_bytes() == b"original"
            if source.name == "dflash.safetensors":
                assert not source.samefile(output) and output.read_bytes() == b"packed"
            else:
                assert source.samefile(output)
        card["presets"]["chat"]["execution"]["draft_depth"] = 7
        assert json.loads((dest / "model.json").read_text()) == card
        assert (dest / "program/llm.loom").read_bytes() == builder.generate("w4", dyluhn=True).encode()
        assert (base / "program/llm.loom").read_bytes() == builder.generate("w4").encode()
    print("Dyluhn package isolation and checkpoint guards passed")


if __name__ == "__main__":
    main()
