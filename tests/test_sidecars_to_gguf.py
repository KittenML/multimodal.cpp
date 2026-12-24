"""tools/sidecars_to_gguf.py packs -> tools/ready_gguf.py takes the files back out, checked against their own pins."""

import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ready_gguf
import sidecars_to_gguf


class Sidecars(unittest.TestCase):
    def test_pack_carries_the_files_and_the_fetch_checks_them(self):
        files = {"M-GGUF/a.json": b"{}", "M-GGUF/text/b.fst": bytes(range(256)) * 9, "M-GGUF/empty": b""}
        pack = "M-GGUF/m-files.gguf"
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            sidecars_to_gguf.write_pack(folder / "m.gguf", files)
            for name, value in files.items():
                self.assertEqual(ready_gguf.embedded_file(folder / "m.gguf", name), value)
            with self.assertRaises(ValueError):
                ready_gguf.embedded_file(folder / "m.gguf", "M-GGUF/other")
            hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
            hashes[pack] = ready_gguf.sha256(folder / "m.gguf")
            downloads = []

            def fetch(repository, revision, filename, destination, checksum):
                downloads.append(filename)
                shutil.copy(folder / "m.gguf", destination)

            release = {"repository": "r", "revision": "0" * 40}
            with patch.object(ready_gguf, "_RELEASE", release), patch.object(ready_gguf, "_RELEASE_HASHES", hashes), \
                    patch.object(ready_gguf, "_RELEASE_PACKED", dict.fromkeys(files, pack)), \
                    patch.object(ready_gguf, "fetch_gguf", fetch):
                targets = {name: folder / "out" / name for name in files}
                self.assertTrue(ready_gguf.fetch_ready_pack(targets))
                self.assertEqual({name: path.read_bytes() for name, path in targets.items()}, files)
                self.assertEqual(downloads, [pack])  # one download for every file it carries
                hashes["M-GGUF/a.json"] = "0" * 64
                with self.assertRaises(ValueError):
                    ready_gguf.fetch_ready_pack({"M-GGUF/a.json": folder / "bad"})
                self.assertFalse((folder / "bad").exists())


if __name__ == "__main__":
    unittest.main()
