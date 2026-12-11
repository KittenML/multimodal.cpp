"""CPU-only regression checks for golden report coverage."""
import json
from pathlib import Path
import tempfile
import unittest

from golden_gate import check


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class GoldenCoverageTest(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.golden = Path(scratch) / "golden"
        self.run = Path(scratch) / "run"
        self.golden.mkdir()
        self.run.mkdir()
        index = [{"name": f"{fixture}-p{piece}", "fixture": fixture, "piece": piece}
                 for fixture, piece in (("a", 0), ("a", 1), ("b", 0))]
        (self.golden / "index.json").write_text(json.dumps(index))
        write_jsonl(self.golden / "fixtures.jsonl", [{"id": fixture} for fixture in ("a", "b")])
        for row in index:
            (self.golden / f"{row['name']}.audio.f32").write_bytes(bytes(8))
        self.teacher = [{"name": row["name"], "len": 2, "ref_len": 2, "snr_db": 60.0} for row in index]
        self.teacher.append({"summary": "teacher", "pieces": 3, "worst_snr_db": 60.0})
        self.writer = [{"id": "a", "codes": [[], []], "dec_ids": [[], []]},
                       {"id": "b", "codes": [[]], "dec_ids": [[]]}]
        self.parity = {"pieces": 3, "rows": [{"name": row["name"], "same": True} for row in index],
                       "pcm": [{"fixture": "b", "len": 2}], "pcm_len_match": 1,
                       "pcm_min_snr_db": 90.0, "pcm_max_lsb": 1}
        (self.run / "a.pcm").write_bytes(bytes(2 * 3604))
        (self.run / "b.pcm").write_bytes(bytes(4))

    def errors(self):
        write_jsonl(self.run / "teacher.jsonl", self.teacher)
        write_jsonl(self.run / "codes.jsonl", self.writer)
        (self.run / "parity.json").write_text(json.dumps(self.parity))
        return check(self.golden, self.run)[0]

    def test_complete_manifest_including_joined_pcm(self):
        self.assertEqual(self.errors(), [])

    def test_missing_writer_and_pcm_cannot_reduce_expected_counts(self):
        self.writer.pop()
        self.parity["rows"].pop()
        self.parity["pieces"] = 2
        self.parity["pcm"] = []
        self.parity["pcm_len_match"] = 0
        (self.run / "b.pcm").unlink()
        self.assertIn("writer comparison does not cover every golden piece", self.errors())
        self.assertIn("b: missing PCM or sample count differs from the golden", self.errors())

    def test_missing_teacher_row_cannot_pass_with_valid_summary(self):
        self.teacher.pop(0)
        self.assertIn("teacher case names do not match the complete manifest", self.errors())

    def test_teacher_length_and_threshold_checked_per_piece(self):
        self.teacher[0].update(len=1, snr_db=59.9)
        self.assertIn("a-p0: teacher sample count differs from the golden", self.errors())
        self.assertIn("a-p0: teacher SNR 59.90 dB below 60 dB", self.errors())


if __name__ == "__main__":
    unittest.main()
