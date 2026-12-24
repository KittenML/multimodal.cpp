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


if __name__ == '__main__':
    unittest.main()
