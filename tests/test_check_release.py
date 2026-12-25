"""The checks of tools/check_release.py fail broken outputs and pass good ones. No model or package needed."""

import array
import contextlib
import io
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import types
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import check_release as check  # noqa: E402

RATE = 24000


def png(path, width, height, pixel):
    rows = b"".join(b"\0" + bytes(v for x in range(width) for v in pixel(x, y)) for y in range(height))
    chunk = lambda name, body: struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def apple(x, y):
    return (200, 30, 40) if (x - 64) ** 2 + (y - 64) ** 2 < 40 ** 2 else (245, 245, 245)


class TextChecks(unittest.TestCase):
    def test_edit_distance_matches_the_table_method(self):
        def table(a, b):
            row = list(range(len(b) + 1))
            for i, x in enumerate(a, 1):
                last, row[0] = row[0], i
                for j, y in enumerate(b, 1):
                    last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
            return row[-1]

        random.seed(1)
        for _ in range(300):
            a = [random.choice("abcd") for _ in range(random.randrange(0, 90))]
            b = [random.choice("abcd") for _ in range(random.randrange(0, 90))]
            self.assertEqual(check.edit_distance(a, b), table(a, b), (a, b))

    def test_dropped_and_looping_transcripts_fail(self):
        whole = " ".join(check.LONG)
        check.check_transcript(check.LONG, whole.upper().replace(",", ""), 0.2)
        check.check_transcript(check.LONG * 40, " ".join(check.LONG * 40), 0.25)
        # Three sentences in the middle are under the word error limit, and still a fault.
        with self.assertRaisesRegex(check.CheckFailed, "3 of 21 sentences are missing"):
            check.check_transcript(check.LONG, " ".join(check.LONG[:10] + check.LONG[13:]), 0.2)
        with self.assertRaisesRegex(check.CheckFailed, "1 of 21 sentences are missing"):
            check.check_transcript(check.LONG, " ".join(check.LONG[:-1]), 0.2)
        with self.assertRaisesRegex(check.CheckFailed, "word error rate"):
            check.check_transcript(check.SHORT, " ".join(check.SHORT) + " thank you" * 20, 0.2)

    def test_common_words_is_a_longest_common_subsequence(self):
        def length(a, b):
            row = [0] * (len(b) + 1)
            for x in a:
                last = 0
                for j, y in enumerate(b, 1):
                    last, row[j] = row[j], last + 1 if x == y else max(row[j], row[j - 1])
            return row[-1]

        random.seed(4)
        for _ in range(300):
            a = [random.choice("abcde") for _ in range(random.randrange(0, 90))]
            b = [random.choice("abcde") for _ in range(random.randrange(0, 90))]
            found = check.common_words(a, b)
            self.assertEqual(len(found), length(a, b), (a, b))
            rest = iter(b)
            self.assertTrue(all(a[i] in rest for i in sorted(found)), (a, b))

    def test_an_hour_of_repeated_text_counts_only_what_was_dropped(self):
        sentences = check.LONG * 43
        heard = [s.replace("the", "a", 1) if i % 17 == 3 else s for i, s in enumerate(sentences)]
        self.assertEqual(check.missing_sentences(sentences, " ".join(heard)), [])
        dropped = heard[:400] + heard[405:]
        self.assertEqual(len(check.missing_sentences(sentences, " ".join(dropped))), 5)

    def test_hindi_spelling_variants_are_equal(self):
        self.assertEqual(check.cer("हम जाएँगे।", "हम जाएंगे"), 0)
        self.assertGreater(check.cer(check.HINDI, "नमस्ते"), 0.7)


class AudioChecks(unittest.TestCase):
    def wav(self, samples):
        path = Path(self.folder.name) / "a.wav"
        check.write_wav(path, array.array("h", samples), RATE)
        return path

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_silent_short_and_clipped_speech_fail(self):
        noise, text = random.Random(2), " ".join(check.SHORT)
        voice = [int(noise.gauss(0, 3000)) for _ in range(RATE * 4)]
        self.assertAlmostEqual(check.check_speech_audio(self.wav(voice), text), 4.0)
        for samples, reason in ([0] * (RATE * 4), "silent"), (voice[:RATE // 2], "of speech for"), \
                ([32767, -32768] * (RATE * 2), "clipped"):
            with self.assertRaisesRegex(check.CheckFailed, reason):
                check.check_speech_audio(self.wav(samples), text)

    def test_float_wav_with_no_numbers_fails(self):
        path = Path(self.folder.name) / "f.wav"
        body = array.array("f", [float("nan")] * 100).tobytes()
        form = struct.pack("<HHIIHH", 3, 1, RATE, RATE * 4, 4, 32)
        path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + struct.pack("<I", 16) + form
                         + b"data" + struct.pack("<I", len(body)) + body)
        with self.assertRaisesRegex(check.CheckFailed, "not numbers"):
            check.read_wav(path)


class PictureChecks(unittest.TestCase):
    def test_blank_noise_and_wrong_colour_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.png"
            png(path, 128, 128, apple)
            check.check_picture(*check.read_png(path))
            noise = random.Random(3)
            for pixel, reason in ((lambda x, y: (128, 128, 128), "blank"),
                                  (lambda x, y: [noise.randrange(256) for _ in range(3)], "noise"),
                                  (lambda x, y: apple(x, y)[::-1], "no red apple")):
                png(path, 128, 128, pixel)
                with self.assertRaisesRegex(check.CheckFailed, reason):
                    check.check_picture(*check.read_png(path))


class CatalogChecks(unittest.TestCase):
    def test_every_catalog_model_gets_a_check(self):
        catalog = Path(__file__).parents[1] / "models" / "catalog"
        kinds = {path.stem: check.kind_of(json.loads(path.read_text("utf-8"))) for path in catalog.glob("*.json")}
        self.assertLessEqual(set(kinds.values()), {"asr", "classify", "embed", "diarize", "speech", "image", "video"})
        others = {name: kind for name, kind in kinds.items() if kind in ("classify", "embed", "diarize")}
        self.assertEqual(others, {"ast-audioset": "classify", "wespeaker-resnet34-lm": "embed",
                                  "nemotron-3-diarization": "diarize"})

    def test_list_output_is_read(self):
        text = ("MODEL          KIND           PRECISIONS   STATUS\n"
                "kokoro         speech         bf16, f32    available\n"
                "ltx-2.5-dev    video          q8_0         other platforms\n")
        self.assertEqual(check.listed_status(text), {"kokoro": "available", "ltx-2.5-dev": "other platforms"})

    def test_a_failed_row_keeps_its_time(self):
        with self.assertRaises(check.RequestFailed) as caught:
            with check.keeping({"wall_s": 1.5}):
                check.check(False, "broken")
        self.assertEqual(caught.exception.measured, {"wall_s": 1.5})

    def test_a_precision_larger_than_the_card_is_not_run(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "out").mkdir()
            refused = (4, "", "error: weights do not fit: out of memory", {"wall_s": 1.0})
            package = types.SimpleNamespace(work=Path(folder), run=lambda *args: refused)
            models = {"m": {"memory": {("cuda:0", "f32"): 38.7, ("cuda:0", "bf16"): 22.2}, "default": {},
                            "cards": {"cuda:0": 25.8}}}
            checker = check.Checker(package, models, types.SimpleNamespace(resume=False, timeout=5))
            for precision, result in (("f32", "NOT RUN"), ("bf16", "FAIL")):
                with contextlib.redirect_stdout(io.StringIO()):
                    row = checker.attempt("request", "m", precision, "cuda:0",
                                          lambda: checker.request("m", precision, "cuda:0", [], "out.txt"))
                self.assertEqual((row["result"], row["wall_s"]), (result, 1.0))


if __name__ == "__main__":
    unittest.main()
