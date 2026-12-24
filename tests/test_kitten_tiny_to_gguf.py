from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import numpy as np
    import kitten_tiny_to_gguf as tool
except ImportError:  # numpy is only needed to convert models
    np = None


def unpack(data, shape, bits, scale, axis, block):
    """What kt_dequantize (models/kitten_tts/lite/src/utils/gguf.hpp) computes."""
    q = np.frombuffer(data, np.uint8 if bits == 4 else np.int8).reshape(shape[0], -1)
    if bits == 4:
        q = np.stack([q & 15, q >> 4], axis=2).reshape(shape[0], -1)[:, : int(np.prod(shape[1:]))].astype(np.int8)
        q = np.where(q > 7, q - 16, q)
    if scale.shape[axis] > 1:
        scale = np.repeat(scale, block, axis=axis).take(range(shape[axis]), axis=axis)
    return q.reshape(shape).astype(np.float32) * np.broadcast_to(scale, shape)


@unittest.skipUnless(np, "needs numpy")
class KittenTinyToGgufTest(unittest.TestCase):
    def test_onnx_layouts_and_block_scales_give_the_engine_weights_back(self):
        rng = np.random.default_rng(0)
        q = rng.integers(-8, 8, (5, 6)).astype(np.int8)  # engine layout [out, in]
        full = np.repeat(rng.uniform(0.1, 1, (5, 2)).astype(np.float32), 3, axis=1)  # blocks of 3 along "in"
        lstm = rng.integers(-8, 8, (2, 8, 3)).astype(np.int8)  # ONNX [directions, 4H gates i o f c, in]
        lstm_scale = np.broadcast_to(np.float32(0.5), lstm.shape)
        reference = {"w": q * full, "lstm": (lstm[1] * 0.5)[[0, 1, 4, 5, 6, 7, 2, 3]].astype(np.float32)}
        sources = [((q * full).T, q.T, full.T, 4, 3), (lstm * lstm_scale, lstm, lstm_scale, 8, 3)]
        matched = tool.match(reference, sources)
        tensors, quant = tool.quantised_tensors(reference, sources, matched, 4)
        data = {name: (shape, raw) for name, shape, raw in tensors}
        for name, value in reference.items():
            spec = quant[name]
            shape, raw = data[name + ".scale"]
            scale = np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape)
            got = unpack(data[name][1], spec["shape"], spec["bits"], scale, spec["axis"], spec["block"])
            np.testing.assert_allclose(got, value, atol=1e-3)
        self.assertEqual(data["w.scale"][0], [5, 2])


if __name__ == "__main__":
    unittest.main()
