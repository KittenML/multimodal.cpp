import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


SCRIPT = Path(__file__).resolve().parents[1] / 'models/melotts/tools/convert_korean.py'


class MeloConverterTest(unittest.TestCase):
    def test_hash_without_file_digest_and_reject_corrupt_checkpoint(self):
        spec = importlib.util.spec_from_file_location('melotts_converter', SCRIPT)
        converter = importlib.util.module_from_spec(spec)
        with patch.object(hashlib, 'file_digest', create=True):
            del hashlib.file_digest
            spec.loader.exec_module(converter)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint, config, output = (folder / name for name in ('model.pth', 'config.json', 'model.gguf'))
            config.write_bytes(b'{}')
            with ZipFile(checkpoint, 'w') as archive:
                archive.writestr('checkpoint/byteorder', b'little')
                archive.writestr('checkpoint/data.pkl', b'fixture')
            expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with patch.object(converter, 'CONFIG_SHA256', hashlib.sha256(b'{}').hexdigest()), \
                    patch.object(converter, 'CHECKPOINT_SHA256', expected), \
                    patch.object(converter.CheckpointReader, 'load', return_value={'model': {}}), \
                    patch.object(converter, 'write_gguf') as write:
                converter.convert(checkpoint, config, output)
                write.assert_called_once()
                checkpoint.write_bytes(checkpoint.read_bytes() + b'corruption')
                output.write_bytes(b'previous output')
                with self.assertRaisesRegex(ValueError, 'checkpoint SHA-256'):
                    converter.convert(checkpoint, config, output)
                self.assertEqual(output.read_bytes(), b'previous output')
                write.assert_called_once()


if __name__ == '__main__':
    unittest.main()
