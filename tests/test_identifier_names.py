"""Writers emit multimodal.* identifiers and readers keep voicecpp.*, as listed in tools/identifier-compat.json."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


def check_sources():
    for row in json.loads((ROOT / "tools/identifier-compat.json").read_text())["identifiers"]:
        for name in row["writers"]:
            text = (ROOT / name).read_text()
            assert any(q + row["new"] + q in text for q in "'\""), f"{name} does not write {row['new']}"
            if name not in row["readers"]:
                assert row["old"] not in text, f"{name} still mentions {row['old']}"
        for name in row["readers"]:
            text = (ROOT / name).read_text()
            assert row["old"] in text and row["new"] in text, f"{name} must accept both names"


def load_tool():
    spec = importlib.util.spec_from_file_location("perth_tool", ROOT / "models/ggml_tts/tools/turbo_gguf_perth.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def check_perth_tool():
    # gguf and numpy are stubbed: only the metadata key logic runs.
    gguf = MagicMock()
    with patch.dict(sys.modules, {"gguf": gguf, "numpy": MagicMock()}):
        tool = load_tool()
        with patch.object(tool, "perth_tensors", return_value=({}, {})):
            tool.perth_only("unused")
        assert gguf.GGUFWriter.return_value.add_string.call_args.args[0] == "multimodal.perth"

        def read(**values):
            fields = {f"{k}.perth": SimpleNamespace(contents=lambda v=v: json.dumps(v)) for k, v in values.items()}
            tensor = MagicMock()
            tensor.name = "perth.c0_w"
            gguf.GGUFReader.return_value = SimpleNamespace(fields=fields, tensors=[tensor])
            return tool.perth_from_gguf("unused")[1]

        assert read(multimodal=1) == 1
        assert read(voicecpp=2) == 2
        assert read(multimodal=1, voicecpp=2) == 1


def perth_tensors(**changed):
    """name -> (GGUF dims, type, data) for a small seven-convolution encoder, 2 -> 3 -> ... -> 3 -> 2 channels."""
    tensors = {}
    for i in range(7):
        ci, co = (2 if i == 0 else 3), (2 if i == 6 else 3)
        tensors[f"perth.c{i}_w"] = ([ci, 3, co], 0, bytes([i + 1]) * (12 * ci * co))
        tensors[f"perth.c{i}_b"] = ([co], 0, bytes([i + 8]) * (4 * co))
        tensors[f"perth.c{i}_g"] = ([6], 26, struct.pack("<6i", 3, ci, co, 1, 1, 1))
    for name, value in changed.items():
        tensors["perth." + name] = value
    return {n: t for n, t in tensors.items() if t}


META = json.dumps({"acts": [True] * 6 + [False], "subband": 2})


def pack(keys, tensors=None, arrays=()):
    """A GGUF v3 with 64-byte alignment and a string array."""
    def text(v):
        return struct.pack("<Q", len(v)) + v.encode()

    tensors = perth_tensors() if tensors is None else tensors
    kv = [("general.alignment", 4, struct.pack("<I", 64)),
          ("list", 9, struct.pack("<IQ", 8, 2) + text("a") + text("bc"))]
    kv += [(k, 8, text(v)) for k, v in keys]
    for key, kind, values in arrays:
        body = b"".join(text(v) if kind == 8 else struct.pack({5: "<i", 11: "<q"}[kind], v) for v in values)
        kv.append((key, 9, struct.pack("<IQ", kind, len(values)) + body))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    head += b"".join(text(k) + struct.pack("<I", t) + v for k, t, v in kv)
    data = b""
    for name, (dims, kind, blob) in tensors.items():
        head += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, len(data))
        data += blob + bytes(-len(blob) % 64)
    return head + bytes(-len(head) % 64) + data


def check_migration():
    with patch.dict(sys.modules, {"gguf": MagicMock(), "numpy": MagicMock()}), tempfile.TemporaryDirectory() as tmp:
        tool = load_tool()
        source, out = Path(tmp, "old.gguf"), Path(tmp, "new.gguf")
        meta = META
        old, new = "voicecpp.perth", "multimodal.perth"

        def refused(data, target=out):
            source.write_bytes(data)
            try:
                tool.migrate(source, target)
            except SystemExit:
                return not out.exists() and source.read_bytes() == data
            return False

        def accepted(data):
            source.write_bytes(data)
            tool.migrate(source, out)
            result = out.read_bytes()
            out.unlink()
            return result

        for keys in ([(old, meta)], [(old, "stale"), (new, meta)], [(new, meta), (old, "stale")]):
            assert accepted(pack(keys)) == pack([(new, meta)]), keys
            assert source.read_bytes() == pack(keys)
        assert refused(pack([(new, meta)]))  # already migrated
        assert refused(pack([]))
        assert refused(pack([(old, meta)])[:40])
        assert refused(pack([(old, meta)])[:-150])
        for bad_meta in ("{", "[]", "{}", json.dumps({"acts": [True]}), json.dumps({"acts": [True] * 7, "subband": 2}),
                         json.dumps({"acts": [True] * 6 + [False]})):  # the last one means a 128-channel subband
            assert refused(pack([(old, bad_meta)])), bad_meta

        def geom(*values, kind=26):
            return ([len(values)], kind, struct.pack(f"<{len(values)}i", *values))

        weight = perth_tensors()["perth.c0_w"]
        bias = perth_tensors()["perth.c0_b"]
        for changed in (
                {"c0_g": geom(3, 2, 3, 1, 1)},                  # five values
                {"c0_g": geom(3, 2, 3, 1, 1, 1, kind=0)},       # F32 geometry
                {"c0_g": geom(2, 2, 3, 1, 1, 1)},               # even kernel
                {"c0_g": geom(3, 4, 3, 1, 1, 1)},               # input is not the subband
                {"c0_g": geom(3, 2, 3, 2, 1, 1)},               # stride
                {"c0_g": geom(3, 2, 3, 1, 0, 1)},               # padding shortens the signal
                {"c0_g": geom(3, 2, 3, 1, 1, 2)},               # dilation
                {"c0_g": geom(-3, 2, 3, 1, -2, 1)},
                {"c1_g": geom(3, 2, 3, 1, 1, 1)},               # chain
                {"c0_w": ([2, 3, 3], 1, weight[2][:36])},       # F16 weight
                {"c0_w": ([3, 3, 2], 0, weight[2])},            # transposed
                {"c0_w": ([18], 0, weight[2])},                 # flattened
                {"c0_b": ([3], 26, bias[2])},                   # I32 bias
                {"c0_b": ([2], 0, bias[2][:8])},                # short bias
                {"c3_b": None},                                 # missing
                {"c7_w": weight}):                              # extra layer
            assert refused(pack([(old, meta)], perth_tensors(**changed))), changed

        # Valid ggml weight types outside Perth are copied: one block each.
        for kind, elements, width in ((2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34),
                                      (12, 256, 144), (14, 256, 210), (30, 1, 2)):
            tensors = {**perth_tensors(), "t": ([elements], kind, bytes(width))}
            assert accepted(pack([(old, meta)], tensors)) == pack([(new, meta)], tensors), kind
        for kind in (4, 99):
            assert refused(pack([(old, meta)], {**perth_tensors(), "t": ([32], kind, bytes(64))})), kind

        # audiocpp's exact shapes are what models/turbo/gguf_read.h uses.
        def exact(edit=None):
            tensors = perth_tensors()
            names, shapes = list(tensors), [list(t[0][::-1]) for t in tensors.values()]
            if edit:
                edit(names, shapes)
            return (("audiocpp.tensor_names", 8, names), ("audiocpp.tensor_ranks", 5, [len(s) for s in shapes]),
                    ("audiocpp.tensor_shapes", 11, [d for s in shapes for d in s]))

        assert accepted(pack([(old, meta)], arrays=exact())) == pack([(new, meta)], arrays=exact())
        assert refused(pack([(old, meta)], arrays=exact(lambda n, s: s[0].reverse())))
        assert refused(pack([(old, meta)], arrays=exact(lambda n, s: n.reverse())))
        assert refused(pack([(old, meta)], arrays=exact(lambda n, s: n.pop())[:2]))  # names do not cover every tensor

        # Names only, or an incomplete or mistyped ranks/shapes pair: the reader falls back to the ggml dims.
        names, ranks, shapes = exact()
        wrong = ("audiocpp.tensor_ranks", 11, ranks[2])
        for arrays in ((names,), (names, ranks), (names, shapes), (names, wrong, shapes)):
            assert accepted(pack([(old, meta)], arrays=arrays)) == pack([(new, meta)], arrays=arrays), arrays
        assert refused(pack([(old, meta)], arrays=(ranks, shapes)))  # the reader needs names
        assert refused(pack([(old, meta)], arrays=(exact(lambda n, s: n.reverse())[0],)))
        assert refused(pack([(old, meta)], arrays=(names, ranks, ("audiocpp.tensor_shapes", 11, shapes[2][:-1]))))

        # Types the hand-tuned reader rejects are migrated for the GGML graph route and reported.
        assert str(sorted(tool.HAND_TUNED_TYPES))[1:-1] in (ROOT / "models/turbo/plugin.cc").read_text()
        for kind, width, only in ((6, 22, [6]), (14, 210, [14]), (8, 34, [])):
            source.write_bytes(pack([(old, meta)], {**perth_tensors(), "t": ([256 if kind == 14 else 32], kind, bytes(width))}))
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                tool.migrate(source, out)
            assert json.loads(report.getvalue())["ggml_graph_only_types"] == only, kind
            out.unlink()

        # Every tensor's whole extent: perth.c6_g is last, 24 bytes of a 64-byte slot.
        good = pack([(old, meta)])
        for kept in (0, 1, 23):
            assert refused(good[: len(good) - 64 + kept]), kept
        assert accepted(good[:-40])  # all 24 bytes, no padding
        info = struct.pack("<I3QIQ", 3, 2, 3, 3, 0, 0)  # perth.c0_w: rank, dims, type, offset
        assert good.count(info) == 1
        for bad in ((3, 2, 3, 99, 0, 0), (3, 2, 3, 3, 0, 4), (3, 2, 3, 3, 0, 64), (3, 2, 3, 3, 8, 0)):
            assert refused(good.replace(info, struct.pack("<I3QIQ", *bad))), bad  # too long, unaligned, overlap, block
        twice = pack([(old, meta)], {**perth_tensors(), "perth.c0_x": weight}).replace(b"perth.c0_x", b"perth.c0_w")
        assert refused(twice)

        # A SOURCE named like the old temporary file survives, and no temporary file is left behind.
        other = Path(tmp, "new.gguf.partial")
        other.write_bytes(good)
        tool.migrate(other, out)
        assert other.read_bytes() == good and out.read_bytes() == pack([(new, meta)])
        out.unlink()
        with patch.object(tool.shutil, "copyfileobj", side_effect=OSError("disk full")):
            try:
                tool.migrate(other, out)
            except OSError:
                pass
            else:
                raise AssertionError("copy failure was swallowed")
        assert sorted(p.name for p in Path(tmp).iterdir()) == ["new.gguf.partial", "old.gguf"]
        other.unlink()
        source.write_bytes(good)
        try:
            tool.migrate(source, source)
        except SystemExit:
            assert source.read_bytes() == good
        else:
            raise AssertionError("migrated over SOURCE")

        # main() migrates a pack that already has Perth tensors, and never writes over its source.
        source.write_bytes(pack([(old, meta)]))
        tensor = MagicMock()
        tensor.name = "perth.c0_w"
        tool.gguf.GGUFReader.return_value = SimpleNamespace(fields={}, tensors=[tensor])
        tool.main(str(source), str(out))
        assert out.read_bytes() == pack([(new, meta)])
        for args in ((str(source), str(source)), (str(source), str(out), "perth.gguf")):
            try:
                tool.main(*args)
            except SystemExit:
                continue
            raise AssertionError(args)
        assert source.read_bytes() == pack([(old, meta)])


if __name__ == "__main__":
    check_sources()
    check_perth_tool()
    check_migration()
    print("identifier names OK")
