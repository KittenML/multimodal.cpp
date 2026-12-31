"""Synthetic metadata-only fixture for mixed immutable GGUF release revisions."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ready_gguf


class MixedRevisions(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="gguf-revision-metadata-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.calls = []
        self.old = "1" * 40
        self.new = "2" * 40
        self.repository = "synthetic/fixture"
        self.hashes = {"legacy/file": "a" * 64, "latest/file": "b" * 64, "latest/archive.tar": "c" * 64}
        self.release = {"repository": self.repository, "revision": self.old, "sha256": self.hashes,
                        "file_revisions": {"latest/file": self.new, "latest/archive.tar": self.new}}
        layout = {"old-layout/member": {"packed_into": "latest/archive.tar", "member": "metadata.txt"}}
        mocked = patch.multiple(ready_gguf, _RELEASE=self.release, _RELEASE_HASHES=self.hashes,
                                _RELEASE_PATHS_BY_HASH={digest: name for name, digest in self.hashes.items()},
                                _LAYOUT=layout, _fetch_gguf=self.fake_fetch)
        mocked.start()
        self.addCleanup(mocked.stop)

    def fake_fetch(self, repository, revision, filename, destination, checksum, terminal):
        self.calls.append((repository, revision, filename, checksum))
        if filename.endswith(".tar"):
            data = b"synthetic metadata"
            with tarfile.open(destination, "w") as archive:
                member = tarfile.TarInfo("metadata.txt")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        else:
            destination.write_text("synthetic metadata")

    def test_mixed_ready_files_use_their_own_pins(self):
        self.assertTrue(ready_gguf.fetch_ready_pack({"legacy/file": self.root / "old",
                                                     "latest/file": self.root / "new",
                                                     "old-layout/member": self.root / "member"}))
        self.assertEqual(self.calls, [(self.repository, self.old, "legacy/file", self.hashes["legacy/file"]),
                                      (self.repository, self.new, "latest/file", self.hashes["latest/file"]),
                                      (self.repository, self.new, "latest/archive.tar", self.hashes["latest/archive.tar"])])
        self.assertEqual((self.root / "member").read_text(), "synthetic metadata")

    def test_hash_mirror_uses_mirrored_file_pin(self):
        for name, revision in (("legacy/file", self.old), ("latest/file", self.new)):
            ready_gguf.fetch_gguf("another/repository", "3" * 40, "external", self.root / "mirror", self.hashes[name])
            self.assertEqual(self.calls[-1], (self.repository, revision, name, self.hashes[name]))

    def test_hash_mirror_of_a_packed_file_unpacks_the_release_pack(self):
        data = b"inside the pack"
        self.hashes["packed/file"] = digest = hashlib.sha256(data).hexdigest()
        ready_gguf._RELEASE_PATHS_BY_HASH[digest] = "packed/file"
        self.hashes["latest/pack.gguf"] = "d" * 64
        with patch.multiple(ready_gguf, _RELEASE_PACKED={"packed/file": "latest/pack.gguf"},
                            embedded_file=lambda pack, name: data):
            ready_gguf.fetch_gguf("another/repository", "3" * 40, "external", self.root / "out", digest)
        self.assertEqual((self.root / "out").read_bytes(), data)
        self.assertEqual(self.calls, [(self.repository, self.old, "latest/pack.gguf", "d" * 64)])

    def test_explicit_revision_for_direct_repository_remains_authoritative(self):
        ready_gguf.fetch_gguf(self.repository, self.old, "latest/file", self.root / "explicit", self.hashes["latest/file"])
        self.assertEqual(self.calls[-1], (self.repository, self.old, "latest/file", self.hashes["latest/file"]))

    def test_release_without_overrides_retains_global_pin(self):
        self.release.pop("file_revisions")
        ready_gguf.fetch_ready_pack({"latest/file": self.root / "global"})
        self.assertEqual(self.calls[-1], (self.repository, self.old, "latest/file", self.hashes["latest/file"]))


class PinnedPacks(unittest.TestCase):
    def test_every_pack_has_the_commit_that_holds_it(self):
        """All packs were uploaded after the release's own revision, so a pull without their commit gets a 404."""
        release = ready_gguf._RELEASE
        for pack in sorted(set(release["packed"].values())):
            self.assertRegex(release["file_revisions"].get(pack, ""), "^[0-9a-f]{40}$",
                             f"{pack}: upload it, then run the tool that made it with --pin COMMIT")


if __name__ == "__main__":
    unittest.main()
