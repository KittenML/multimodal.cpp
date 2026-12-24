import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOL = Path(__file__).resolve().parents[1] / 'tools' / 'safetensors_to_gguf.py'


class ConverterCLI(unittest.TestCase):
    def test_dtype_error_precedes_tokenizer_and_valid_input_converts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'model.safetensors', root / 'model.gguf'

            def run(dtype, *extra, shape=(1,)):
                header = json.dumps({'weight': {'dtype': dtype, 'shape': list(shape),
                                                'data_offsets': [0, 2]}}).encode()
                source.write_bytes(struct.pack('<Q', len(header)) + header + b'\x80\x3f')
                return subprocess.run([sys.executable, str(TOOL), str(output), str(source), *extra],
                                      capture_output=True, text=True, timeout=5)

            bad = run('F64', '--tokenizer', str(root / 'missing.json'))
            self.assertEqual(bad.returncode, 1)
            self.assertEqual(bad.stderr, 'weight: unsupported dtype F64\n')
            self.assertFalse(output.exists())
            good = run('BF16')
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(output.read_bytes()[:4], b'GGUF')
            kept = output.read_bytes()
            short = run('BF16', shape=(2,))
            self.assertEqual(short.returncode, 1)
            self.assertEqual(short.stderr, 'weight: 2 bytes do not match BF16 shape [2]\n')
            self.assertEqual(output.read_bytes(), kept)
            missing = run('BF16', '--tokenizer', str(root / 'missing.json'))
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('FileNotFoundError', missing.stderr)
            fp8 = run('F8_E4M3', shape=(2,))
            self.assertEqual(fp8.returncode, 0, fp8.stderr)
            self.assertIn(b'weight' + struct.pack('<IQIQ', 1, 2, 43, 0), output.read_bytes())

    def test_nvfp4_repack_keeps_every_code_and_scale(self):
        try:
            import numpy  # noqa: F401  (the repacking itself needs it)
        except ImportError:
            self.skipTest('numpy is not installed')
        sys.path.insert(0, str(TOOL.parent))
        from convert_flux2_klein_gguf import repack_nvfp4
        rows = 128  # one tile of block scales
        codes = [(i * 7 + i // 64) % 16 for i in range(64 * rows)]  # 64 values a row
        weight = bytes(codes[i] << 4 | codes[i + 1] for i in range(0, len(codes), 2))  # the publisher's order
        scale = [[(row * 4 + block) % 113 + 1 for block in range(4)] for row in range(rows)]
        stored = bytearray(4 * rows)
        for row in range(rows):
            for block in range(4):
                stored[row % 32 * 16 + row // 32 * 4 + block] = scale[row][block]
        header = json.dumps({'a.weight': {'dtype': 'U8', 'shape': [rows, 32], 'data_offsets': [0, len(weight)]},
                             'a.weight_scale': {'dtype': 'F8_E4M3', 'shape': [rows, 4],
                                                'data_offsets': [len(weight), len(weight) + len(stored)]}}).encode()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, repacked = root / 'model.safetensors', root / 'repacked.safetensors'
            source.write_bytes(struct.pack('<Q', len(header)) + header + weight + bytes(stored))
            repack_nvfp4(source, repacked)
            data = repacked.read_bytes()
            size, = struct.unpack('<Q', data[:8])
            self.assertEqual(json.loads(data[8:8 + size]),
                             {'a.weight': {'dtype': 'NVFP4', 'shape': [rows, 64], 'data_offsets': [0, 36 * rows]}})
            blocks = data[8 + size:]
            for row in range(rows):
                block = blocks[36 * row:36 * row + 36]
                self.assertEqual(list(block[:4]), scale[row])
                for sub in range(4):
                    for j in range(8):
                        byte = block[4 + 8 * sub + j]
                        first = 64 * row + 16 * sub + j
                        self.assertEqual((byte & 15, byte >> 4), (codes[first], codes[first + 8]))
            run = subprocess.run([sys.executable, str(TOOL), str(root / 'model.gguf'), str(repacked)],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
