"""The checks of tools/check_release.py fail broken outputs and pass good ones. No model or package needed."""

import array
import contextlib
import io
import json
from pathlib import Path
import random
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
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


def picture(width, height, pixel):
    return width, height, [bytes(v for x in range(width) for v in pixel(x, y)) for y in range(height)]


def drawn_apple(width, height, table=False, shift=0):
    """A shaded apple with a highlight, stem, leaf and shadow, on a light backdrop, or on a table before a dark one."""
    radius, cx, cy = min(width, height) * 0.3, width / 2 + shift, height / 2

    def pixel(x, y):
        dx, dy = (x - cx) / radius, (y - cy) / radius
        if abs(dx - 0.05) < 0.06 and -1.35 < dy < -0.8:
            return 110, 70, 30
        if (dx - 0.35) ** 2 / 0.09 + (dy + 1.1) ** 2 / 0.02 < 1:
            return 60, 140, 50
        if (dx + 0.28) ** 2 + dy ** 2 < 0.8 or (dx - 0.28) ** 2 + dy ** 2 < 0.8:
            if (dx + 0.35) ** 2 + (dy + 0.35) ** 2 < 0.03:
                return 250, 225, 220
            shade = 1 - 0.3 * max(0, min(1, dx + dy))
            return int(205 * shade), int(30 * shade), int(35 * shade)
        if dx ** 2 / 1.3 + (dy - 0.95) ** 2 / 0.03 < 1:
            return 190, 188, 186
        if table:
            return (70, 60, 55) if y < height * 0.45 else (228, 226, 222)
        v = 246 - int(25 * y / height)
        return v, v, v

    return picture(width, height, pixel)


def apple_before_shelves(width, height, shift=0):
    """The drawn apple on its white table, with shelves of books behind: only the bottom side is plain."""
    books = [(40, 60, 90), (150, 120, 70), (60, 100, 70), (200, 190, 160), (90, 70, 110)]
    _, _, apple_rows = drawn_apple(width, height, shift=shift)

    def pixel(x, y):
        own = tuple(apple_rows[y][3 * x:3 * x + 3])
        if own[0] > 60 and own[0] > 1.3 * own[1]:  # the apple and its stem
            return own
        if y < height * 0.6:
            return books[(x // 12 + 2 * (y // 24)) % 5]
        return 228, 226, 222

    return picture(width, height, pixel)


def colour_blocks(width, height, seed, block=32):
    colours = random.Random(seed)
    rows = []
    for _ in range(0, height, block):
        row = b"".join(bytes(colours.randrange(256) for _ in range(3)) * block for _ in range(0, width, block))
        rows += [row[:3 * width]] * block
    return width, height, rows[:height]


def made_checker(folder, models, package=None):
    (Path(folder) / "out").mkdir(exist_ok=True)
    package = package or types.SimpleNamespace(work=Path(folder), ffmpeg="ffmpeg")
    return check.Checker(package, models, types.SimpleNamespace(resume=False, timeout=5))


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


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

    def test_a_drawn_apple_passes(self):
        for width, height in (512, 512), (480, 288), (768, 448):
            for table in False, True:
                check.check_picture(*drawn_apple(width, height, table))

    def test_shelves_behind_the_table_pass_in_a_clip_and_not_in_a_picture(self):
        # The image prompt asks for a plain background, the video prompt only for a white table.
        for width, height in (480, 288), (768, 448):
            frame = apple_before_shelves(width, height)
            check.check_picture(*frame, plain_sides=1)
            with self.assertRaisesRegex(check.CheckFailed, "plain background"):
                check.check_picture(*frame)

    def assertRejected(self, image, name):
        for plain_sides in 1, 2:  # a frame of a clip, a picture
            with self.subTest(name, plain_sides=plain_sides):
                with self.assertRaises(check.CheckFailed):
                    check.check_picture(*image, plain_sides=plain_sides)

    def test_random_colour_blocks_fail(self):
        for width, height, seeds in (128, 128, 100), (256, 256, 100), (480, 288, 40), (512, 512, 40):
            passed = []
            for seed in range(seeds):
                try:
                    check.check_picture(*colour_blocks(width, height, seed), plain_sides=1)  # the laxer of the two
                    passed.append(seed)
                except check.CheckFailed:
                    pass
            self.assertEqual(passed, [], f"{width}x{height}")

    def test_red_that_is_not_one_object_on_a_background_fails(self):
        red, black, white = (200, 30, 40), (0, 0, 0), (245, 245, 245)
        noise = random.Random(5)
        for name, pixel in {
            "noise": lambda x, y: [noise.randrange(256) for _ in range(3)],
            "flat red": lambda x, y: red,
            "left half red": lambda x, y: red if x < 128 else black,
            "top half red": lambda x, y: red if y < 128 else black,
            "right half red": lambda x, y: red if x >= 128 else white,
            "bottom half red": lambda x, y: red if y >= 128 else white,
            "a stripe": lambda x, y: red if 96 <= x < 160 else white,
            "a frame": lambda x, y: white if 40 <= x < 216 and 40 <= y < 216 and not 80 <= x < 176 else red,
            "dots": lambda x, y: red if x % 32 < 18 and y % 32 < 18 and 32 <= x < 224 and 32 <= y < 224 else white,
            "off centre": lambda x, y: red if (x - 60) ** 2 + (y - 90) ** 2 < 55 ** 2 else white,
        }.items():
            self.assertRejected(picture(256, 256, pixel), name)


class ClipChecks(unittest.TestCase):
    def check_clip(self, frames, sound=None, pcm=b"", video_args=None, broken=None):
        def run(args, **_):
            if "-map" in args or "rawvideo" in args:
                audio = "-map" in args
                failed = broken == ("audio" if audio else "video")
                return types.SimpleNamespace(stdout=pcm if audio else b"".join(frames), returncode=int(failed and audio),
                                             stderr=b"partial file" if failed and not audio else b"")
            return types.SimpleNamespace(stderr="  Stream #0:0: Video: h264, yuv420p, 128x96, 24 fps, 24 tbr")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(check.subprocess, "run", run):
            checker = made_checker(folder, {"m": {"kind": "video", "manifest": {}}})
            if video_args is not None:
                checker.options.video_args = video_args
                checker.request = mock.Mock(return_value=(Path("a.mp4"), {"wall_s": 1.5}))
                return checker.other_case("request", "m", "q8", "cuda:0")[0]
            return checker.check_clip("a.mp4", None, *([] if sound is None else [sound]))

    def setUp(self):
        self.moving = [b"".join(drawn_apple(128, 96, shift=i)[2]) for i in range(9)]

    def test_a_moving_clip_passes(self):
        self.assertIn("9 frames", self.check_clip(self.moving))
        shelves = [b"".join(apple_before_shelves(128, 96, shift=i)[2]) for i in range(9)]
        self.assertIn("9 frames", self.check_clip(shelves))

    def test_video_size_matches_request(self):
        self.assertIn("9 frames", self.check_clip(self.moving, video_args="--size 128x96"))
        for size in ("128x192", "256x96"):
            with self.subTest(size=size):
                with self.assertRaisesRegex(check.RequestFailed, "128x96") as error:
                    self.check_clip(self.moving, video_args="--size " + size)
                self.assertEqual(error.exception.measured["wall_s"], 1.5)

    def test_decode_errors_with_usable_output_fail(self):
        for stream, reason in (("video", "partial file"), ("audio", "ffmpeg exited 1")):
            with self.subTest(stream=stream), self.assertRaisesRegex(check.CheckFailed, reason):
                self.check_clip(self.moving, True, array.array("h", [400, -400] * 9000).tobytes(), broken=stream)

    def test_a_broken_frame_that_is_not_the_middle_one_fails(self):
        for broken in 0, 8:
            frames = list(self.moving)
            frames[broken] = bytes(len(frames[0]))
            with self.assertRaisesRegex(check.CheckFailed, f"frame {broken + 1} of 9: a blank picture"):
                self.check_clip(frames)

    def test_one_picture_repeated_fails_also_after_a_codec(self):
        noise, still = random.Random(6), self.moving[0]
        frames = [bytes(max(0, min(255, v + noise.randrange(-6, 7))) for v in still) for _ in range(9)]
        with self.assertRaisesRegex(check.CheckFailed, "one picture repeated"):
            self.check_clip(frames)

    def test_the_sound_track_is_checked(self):
        hum = array.array("h", [400, -400] * 9000).tobytes()  # 0.375 s at 48 kHz, as 9 frames at 24 fps
        self.assertIn("with sound", self.check_clip(self.moving, True, hum))
        for pcm, reason in (b"", "no sound track"), (bytes(len(hum)), "silent"), (hum[:1000], "of sound for 9 frames"):
            with self.assertRaisesRegex(check.CheckFailed, reason):
                self.check_clip(self.moving, True, pcm)

    def test_a_model_that_makes_sound_is_asked_for_it(self):
        with tempfile.TemporaryDirectory() as folder:
            for features, sound in ({"audio_output": "now"}, True), ({}, False):
                checker = made_checker(folder, {"m": {"kind": "video", "manifest": {"features": features}}})
                checker.options.image_args = checker.options.video_args = None
                checker.request = mock.Mock(return_value=(Path("a.mp4"), {"wall_s": 1.0}))
                checker.check_clip = mock.Mock(return_value="ok")
                checker.other_case("request", "m", "q8", "cuda:0")
                self.assertEqual(checker.check_clip.call_args[0][2:], (sound,))
                # A silent sound track is a correct answer to a prompt with nothing to hear.
                self.assertEqual("music" in checker.request.call_args[0][3][0], sound)


class RowChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "fixtures").mkdir()

    def test_a_cloned_voice_that_plays_its_reference_back_fails(self):
        noise = random.Random(8)
        reference = self.folder / "fixtures" / "short.wav"
        check.write_wav(reference, array.array("h", (int(noise.gauss(0, 3000)) for _ in range(RATE * 6))), RATE)
        for tasks, case in (["tts", "clone"], "clone"), (["clone"], "request"):
            checker = made_checker(self.folder, {"m": {"manifest": {"tasks": tasks, "inputs": {}}}})
            asked = []

            def request(model, precision, device, args, output):
                asked.append(args[0])
                shutil.copy(reference, checker.out / output)  # the model returns the reference unchanged
                return checker.out / output, {"wall_s": 1.0}

            checker.request = request
            for heard, result in (lambda: " ".join(check.SHORT), "FAIL"), (lambda: asked[-1], "PASS"):
                checker.done.clear()
                checker.judge = lambda *args: heard()
                row = quiet(checker.attempt, case, "m", "q8", "cpu", checker.speech_case, case, "m", "q8", "cpu")
                self.assertEqual((row["result"], row["wall_s"]), (result, 1.0), row["detail"])

    def test_voice_design_is_asked_with_a_description(self):
        # Without --instructions a VoiceDesign model refuses the request.
        for manifest, described in (({"tasks": ["tts"], "inputs": {}, "features": {"voice_design": "now"}}, True),
                                    ({"tasks": ["tts"], "inputs": {}, "features": {}}, False),
                                    ({"tasks": ["tts", "clone"], "inputs": {}, "features": {"voice_design": "now"}}, False)):
            checker = made_checker(self.folder, {"m": {"manifest": manifest}})
            checker.request = mock.Mock(side_effect=check.CheckFailed("stop"))
            quiet(checker.attempt, "request", "m", "q8", "cpu", checker.speech_case, "request", "m", "q8", "cpu")
            self.assertEqual("--instructions" in checker.request.call_args[0][3], described)
            checker.done.clear()

    def test_a_failed_live_session_keeps_its_time(self):
        check.write_wav(self.folder / "fixtures" / "long.wav", array.array("h", [0]) * 16000, 16000)
        checker = made_checker(self.folder, {"m": {"kind": "asr"}})
        server = types.SimpleNamespace(process=types.SimpleNamespace(pid=1), close=lambda: None)

        def stream(*args):
            time.sleep(0.05)
            raise check.CheckFailed("no final text")

        with mock.patch.object(check, "Server", lambda *args: server), \
                mock.patch.object(check, "Watch", lambda *args: types.SimpleNamespace(stop=dict)), \
                mock.patch.object(check.Checker, "stream", stream):
            row = quiet(checker.run_case, "live", "m", "q8", "cpu")
        self.assertEqual(row["result"], "FAIL")
        self.assertGreaterEqual(row.get("wall_s", 0), 0.04)

    def test_live_requires_visible_text_before_the_last_audio(self):
        check.write_wav(self.folder / "fixtures" / "long.wav", array.array("h", [0]) * 8000, 16000)
        server = types.SimpleNamespace(process=types.SimpleNamespace(pid=1), port=1, close=lambda: None)
        for event, result in (({"type": "transcript.text.snapshot", "text": ""}, "FAIL"),
                              ({"type": "transcript.text.delta", "delta": "  "}, "FAIL"),
                              ({"type": "transcript.text.delta", "delta": "The"}, "PASS"),
                              ({"type": "transcript.text.snapshot", "text": "The"}, "PASS")):
            checker = made_checker(self.folder, {"m": {"kind": "asr"}})
            session = mock.Mock()
            session.closed.is_set.return_value = False
            session.messages = [(time.monotonic() - 1, event),
                                (float("inf"), {"type": "transcript.text.delta", "delta": "The"}),
                                (float("inf"), {"type": "transcript.text.done", "text": " ".join(check.LONG)})]
            with self.subTest(event=event), mock.patch.object(check, "Server", return_value=server), \
                    mock.patch.object(check, "Watch", return_value=types.SimpleNamespace(stop=dict)), \
                    mock.patch.object(check, "WebSocket", return_value=session):
                row = quiet(checker.run_case, "live", "m", "q8", "cpu")
                self.assertEqual(row["result"], result, row)
                self.assertIn("wall_s", row)
                if result == "FAIL":
                    self.assertIn("no text", row["detail"])

    def test_busy_cpu_alone_is_still_compared_with_the_idle_time(self):
        events = []

        def asr_case(checker, case, model, precision, device):
            events.append(case)
            return "WER 0.00", {"wall_s": 100000.0 if case == "busy-cpu" else 1.0}

        checker = made_checker(self.folder, {"m": {"kind": "asr"}})
        with mock.patch.object(check.Checker, "asr_case", asr_case), \
                mock.patch.object(check.os, "cpu_count", return_value=255), \
                mock.patch.object(check.os, "sched_getaffinity", create=True, return_value={2, 3, 16, 17}), \
                mock.patch.object(check.subprocess, "Popen", lambda *args: events.append("spin") or mock.Mock()):
            row = quiet(checker.run_case, "busy-cpu", "m", "q8", "cpu")
        self.assertEqual(row["result"], "FAIL")
        self.assertIn("stalled", row["detail"])
        self.assertEqual(events, ["request", "spin", "spin", "spin", "spin", "busy-cpu"])

    def test_busy_workers_without_affinity(self):
        with mock.patch.object(check.os, "sched_getaffinity", create=True, side_effect=OSError), \
                mock.patch.object(check.os, "cpu_count", side_effect=[3, None]):
            self.assertEqual(check.busy_workers(), 3)
            self.assertEqual(check.busy_workers(), 1)

    def test_busy_cpu_reaps_workers_if_another_worker_fails_to_start(self):
        checker = made_checker(self.folder, {"m": {}})
        first, second, request = mock.Mock(), mock.Mock(), mock.Mock()
        starts = [first, second, OSError("cannot start worker")]
        with mock.patch.object(check, "busy_workers", return_value=3), \
                mock.patch.object(check.subprocess, "Popen", side_effect=starts):
            row = quiet(checker.attempt, "busy-cpu", "m", "q8", "cpu", request)
        self.assertEqual(row["result"], "FAIL")
        self.assertIn("cannot start worker", row["detail"])
        self.assertIn("wall_s", row)
        request.assert_not_called()
        for worker in (first, second):
            worker.kill.assert_called_once_with()
            worker.wait.assert_called_once_with()
        self.assertEqual(checker.load, [])

    def test_the_load_stops_when_the_request_ends_and_before_the_judge(self):
        events = []
        load = mock.Mock(kill=lambda: events.append("stop"))
        (self.folder / "out").mkdir(exist_ok=True)

        def run(command, device, timeout):
            events.append("request")
            (self.folder / "out" / "answer.wav").write_bytes(b"x")
            return 0, '{"timings": {}}', "", {"wall_s": 1.0}

        package = types.SimpleNamespace(work=self.folder, ffmpeg="ffmpeg", run=run)
        checker = made_checker(self.folder, {"m": {}}, package)

        def judged(*args):
            checker.request("m", "q8", "cpu", [], "answer.wav")
            events.append("judge")
            return "heard", {"wall_s": 1.0}

        checker.done[("request", "m", "q8", "cpu")] = {"wall_s": 1.0}
        with mock.patch.object(check, "busy_workers", return_value=1), \
                mock.patch.object(check.subprocess, "Popen", lambda *args: load):
            row = quiet(checker.attempt, "busy-cpu", "m", "q8", "cpu", judged)
        self.assertEqual(row["result"], "PASS", row["detail"])
        self.assertEqual(events, ["request", "stop", "judge"])

    def test_weights_that_windows_still_holds_do_not_end_the_run(self):
        held = mock.MagicMock()
        held.unlink.side_effect = PermissionError(13, "Access is denied")
        with mock.patch.object(check.time, "sleep", lambda s: None):
            quiet(check.unlink, held, 3)
        self.assertEqual(held.unlink.call_count, 3)


class LiveSocket(unittest.TestCase):
    def test_a_server_that_stops_reading_does_not_hang_the_run(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        accepted = []
        frame = lambda text: bytes([0x81, len(text)]) + text

        def serve():
            connection, _ = listener.accept()
            accepted.append(connection)
            asked = b""
            while b"\r\n\r\n" not in asked:
                asked += connection.recv(4096)
            connection.sendall(b"HTTP/1.1 101 Switching Protocols\r\n\r\n" + frame(b'{"n": 1}'))
            time.sleep(1.0)  # silent for longer than the limit on sending: the reader waits
            connection.sendall(frame(b'{"n": 2}'))  # and then nothing is read any more

        server = threading.Thread(target=serve, daemon=True)
        server.start()
        with mock.patch.object(check.WebSocket, "send_timeout", 0.4, create=True):
            session = check.WebSocket(listener.getsockname()[1], "/")
            server.join(10)
            deadline = time.monotonic() + 5
            while len(session.messages) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual([message for _, message in session.messages], [{"n": 1}, {"n": 2}])
            stopped = []

            def send():
                try:
                    for _ in range(2000):
                        session.send(bytes(65536), 2)
                except Exception as error:
                    stopped.append(error)

            sender = threading.Thread(target=send, daemon=True)
            sender.start()
            sender.join(20)
            hung = sender.is_alive()
            accepted[0].close()
            listener.close()
            session.close()
        self.assertFalse(hung, "the send never returned")
        self.assertIsInstance(stopped[0], check.CheckFailed)


class Filters(unittest.TestCase):
    def test_bad_selection_fails_at_argument_parsing(self):
        for flag, value in (("--models", ""), ("--models", " , "), ("--cases", ""), ("--cases", "request,hours")):
            with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as error:
                    check.parse(["multimodal", flag, value])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(flag, errors.getvalue().splitlines()[-1])


class Program:
    """A package whose pull and rm write and remove files in the model cache as the program does."""

    def __init__(self, home, work, models, pull_code):
        self.files, self.work, self.models, self.pull_code = Path(home) / "models/org/repo/rev", work, models, pull_code
        self.binary, self.ffmpeg = "multimodal", None

    def run(self, args, device="", timeout=3600):
        if args == ["--version"]:
            return 0, "multimodal 0", "", {}
        name, precision = args[1].split(":")
        files = self.models[name]["manifest"]["precisions"][precision]["files"]
        if args[0] == "pull" and self.pull_code:
            return self.pull_code, "", "error: HTTP 404", {}
        for file in [f"{prefix}{f}" for f in files for prefix in ("", ".verified/")] + [f".refs/{name}--{precision}.json"]:
            if args[0] == "rm":
                (self.files / file).unlink(missing_ok=True)
            elif not (self.files / file).exists():
                (self.files / file).parent.mkdir(parents=True, exist_ok=True)
                (self.files / file).write_text(file)
        return 0, "", "", {}


def listed_model(**precisions):
    return {"gated": False, "default": {"cpu": "q8"}, "offered": {"cpu": list(precisions)}, "convert": set(),
            "bytes": {}, "memory": {}, "cards": {}, "status": "available", "kind": "asr",
            "manifest": {"params": {}, "precisions": {p: {"files": files} for p, files in precisions.items()}}}


class WholeRuns(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name).resolve()
        self.home = self.work / "home"
        self.binary = self.work / "package" / "bin" / "multimodal"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"first build")

    def run_check(self, models, *options, pull_code=0, meanwhile=lambda model: None):
        def fixtures(checker, device):
            checker.fixtures.mkdir(parents=True, exist_ok=True)
            (checker.fixtures / "done").write_text("kokoro")

        def run_case(checker, case, model, precision, device):
            meanwhile(model)
            checker.record(case, model, precision, device, "PASS", wall_s=1.0)

        argv = ["check_release.py", str(self.binary), "--work", str(self.work), *options]
        with mock.patch.object(check, "Package", lambda binary, home, work: Program(home, work, models, pull_code)), \
                mock.patch.object(check, "discover", lambda *args: (["cpu"], ["cpu"], models)), \
                mock.patch.object(check.Checker, "make_fixtures", fixtures), \
                mock.patch.object(check.Checker, "run_case", run_case), mock.patch.object(sys, "argv", argv):
            self.output = io.StringIO()
            with contextlib.redirect_stdout(self.output):
                code = check.main()
        results = self.work / "results.jsonl"
        rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
        return code, rows

    def cache(self):
        root = self.home / "models/org/repo/rev"
        return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}

    def test_plan_filters_models_and_precisions_but_includes_test_recordings(self):
        models = {m: listed_model(q8=[], f32=[]) for m in ("mine", "skip", "other", "kokoro", "whisper-turbo")}
        for model in models.values():
            model["bytes"] = {"q8": 100_000_000, "f32": 400_000_000}
        for filters in (["--default-precision-only"], ["--cases", "busy-cpu"]):
            with self.subTest(filters=filters):
                code, rows = self.run_check(models, "--plan", "--models", "mine,skip", "--skip", "skip", *filters)
                self.assertEqual((code, rows), (0, []))
                lines = self.output.getvalue().splitlines()
                self.assertEqual(lines[:-1], ["mine q8 cpu 0.1 GB", "kokoro q8 cpu 0.1 GB (test recordings)",
                                              "whisper-turbo q8 cpu 0.1 GB (test recordings)"])
                self.assertTrue(lines[-1].startswith("0.3 GB"))

    def test_plan_counts_the_saved_speaker_and_the_selected_judge_precision(self):
        models = {m: listed_model(q8=[], f32=[]) for m in ("kokoro", "kitten-tts-mini-0.8", "whisper-turbo")}
        models["whisper-turbo"]["manifest"]["aliases"] = ["whisper"]
        models["whisper-turbo"]["manifest"]["precisions"]["f32"]["aliases"] = ["full"]
        saved = self.work / "fixtures" / "done"
        saved.parent.mkdir()
        saved.write_text("kitten-tts-mini-0.8")
        for judge, tag in (("whisper", "q8"), ("whisper-turbo:f32", "f32"), ("whisper:f32", "f32"),
                           ("full", "f32"), ("full:q8", "q8")):
            with self.subTest(judge=judge):
                self.run_check(models, "--plan", "--cases", "two-models", "--judge", judge)
                self.assertEqual([line.split()[:2] for line in self.output.getvalue().splitlines()[:-1]],
                                 [["kitten-tts-mini-0.8", "q8"], ["whisper-turbo", tag]])

    def test_plan_preserves_previous_results(self):
        models = {"mine": listed_model(q8=["G/mine-q8.gguf"])}
        code, rows = self.run_check(models, "--cases", "request")
        self.assertEqual(code, 0)
        self.assertTrue(rows)
        self.assertEqual(self.run_check(models, "--plan"), (0, rows))

    def test_unknown_names_fail_before_overwriting_results(self):
        results = self.work / "results.jsonl"
        results.write_text("previous run")
        for flag in ("--models", "--skip"):
            for mode in ([], ["--plan"]):
                with self.subTest(flag=flag, mode=mode):
                    with self.assertRaisesRegex(SystemExit, f"{flag}: typo"):
                        self.run_check({"mine": listed_model(q8=[])}, flag, "mine,typo", *mode)
                    self.assertEqual(results.read_text(), "previous run")

    def test_spaces_between_names_and_unavailable_models_are_allowed(self):
        models = {name: listed_model(q8=[]) for name in ("a", "b", "c", "d")}
        models["d"].update(offered={}, status="other platforms")
        code, rows = self.run_check(models, "--models", "a, b, c, d", "--skip", "a, c", "--cases", "request")
        self.assertEqual(code, 0)
        self.assertEqual({r["model"]: r["result"] for r in rows}, {"a": "NOT RUN", "b": "PASS", "c": "NOT RUN"})

    def test_delete_weights_removes_only_what_the_run_downloaded(self):
        models = {"mine": listed_model(q8=["G/mine-q8.gguf", "G/tokens.json"], f32=["G/mine-f32.gguf", "G/tokens.json"]),
                  "whisper-turbo": listed_model(q8=["W/judge.gguf"])}
        program = Program(self.home, self.work, models, 0)
        program.run(["pull", "mine:f32"])  # the user's own, before the run
        before = self.cache()
        judge = {"W/judge.gguf", ".verified/W/judge.gguf", ".refs/whisper-turbo--q8.json"}

        self.run_check(models, "--delete-weights", "--cases", "long-text")  # not offered for transcription
        self.assertEqual(self.cache(), before)
        self.run_check(models, "--delete-weights", "--default-precision-only")
        self.assertEqual(self.cache(), before | judge)  # its own q8 weights are gone, the shared and older files are not
        shutil.rmtree(self.home)
        self.run_check(models, "--delete-weights")
        self.assertEqual(self.cache(), judge)

    def test_delete_weights_keeps_the_judge_selected_by_alias_and_tag(self):
        models = {"a": listed_model(q8=["A/a.gguf"]), "whisper-turbo": listed_model(f16=["W/w.gguf"])}
        models["whisper-turbo"]["manifest"]["aliases"] = ["whisper"]
        self.run_check(models, "--delete-weights", "--cases", "request", "--judge", "whisper:f16")
        self.assertEqual(self.cache(), {"W/w.gguf", ".verified/W/w.gguf", ".refs/whisper-turbo--f16.json"})

    def test_delete_weights_keeps_what_the_user_pulled_during_the_run(self):
        models = {"a": listed_model(q8=["G/a.gguf"]), "b": listed_model(q8=["G/b.gguf"])}
        user = Program(self.home, self.work, models, 0)

        def meanwhile(model):
            if model == "a":
                user.run(["pull", "b:q8"])  # into the shared --home, while the run is at another model

        self.run_check(models, "--delete-weights", "--default-precision-only", meanwhile=meanwhile)
        self.assertEqual(self.cache(), {"G/b.gguf", ".verified/G/b.gguf", ".refs/b--q8.json"})

    def test_delete_weights_keeps_a_download_the_user_had_started(self):
        started = self.home / "models/org/repo/rev/G/a.gguf.part"
        started.parent.mkdir(parents=True)
        started.write_text("half")
        self.run_check({"a": listed_model(q8=["G/a.gguf"])}, "--delete-weights", "--default-precision-only")
        self.assertIn("G/a.gguf", self.cache())

    def test_a_broken_download_fails_the_run(self):
        code, rows = self.run_check({"m": listed_model(q8=["G/m.gguf"])}, pull_code=3)
        self.assertEqual((code, [row["result"] for row in rows]), (1, ["FAIL"]))
        self.assertIn("HTTP 404", rows[0]["detail"])

    def assert_resume_refused(self, models):
        previous = {p: p.read_bytes() for p in self.work.iterdir() if p.is_file()}
        with mock.patch.object(Program, "run", side_effect=AssertionError("the package was started")), \
                self.assertRaisesRegex(SystemExit, "--resume.*fresh --work"):
            self.run_check(models, "--resume")
        self.assertEqual(previous, {p: p.read_bytes() for p in self.work.iterdir() if p.is_file()})

    def test_resume_needs_the_same_build_even_when_version_matches(self):
        models = {"mine": listed_model(q8=[])}
        code, rows = self.run_check(models, "--cases", "request")
        self.assertEqual(code, 0)
        self.assertTrue(rows[0]["build_sha256"])
        self.assertEqual(self.run_check(models, "--cases", "request", "--resume", pull_code=3), (0, rows))
        self.binary.write_bytes(b"other build")
        self.assert_resume_refused(models)
        self.assertEqual(self.run_check(models, "--resume", "--plan"), (0, rows))
        self.binary.unlink()
        self.assert_resume_refused(models)

    def test_resume_binds_media_settings_and_preserves_files_on_refusal(self):
        for kind, flag, first, changed in (
                ("image", "--image-args", "--size 512x512", "--size 1024x1024"),
                ("video", "--video-args", "--set frames=9", "--set frames=17")):
            with self.subTest(kind=kind):
                shutil.rmtree(self.work / "fixtures", ignore_errors=True)
                models = {"mine": listed_model(q8=[])}
                models["mine"]["kind"] = kind
                code, rows = self.run_check(models, "--cases", "request", f"{flag}={first}")
                self.assertEqual(code, 0)
                self.assertEqual(self.run_check(models, "--cases", "request", f"{flag}={first}", "--resume"),
                                 (0, rows))
                before = {p.relative_to(self.work): p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
                with self.assertRaisesRegex(SystemExit, "different .*_args.*fresh --work"):
                    self.run_check(models, "--cases", "request", f"{flag}={changed}", "--resume")
                self.assertEqual(before, {p.relative_to(self.work): p.read_bytes()
                                          for p in self.work.rglob("*") if p.is_file()})

    def test_resume_binds_speech_judge_and_allows_model_expansion(self):
        models = {name: listed_model(q8=[]) for name in ("speech", "extra")}
        models["speech"]["kind"] = "speech"
        models["speech"]["manifest"]["tasks"] = ["tts"]
        self.run_check(models, "--models", "speech", "--cases", "request", "--judge", "first")
        code, rows = self.run_check(models, "--models", "speech,extra", "--cases", "request",
                                    "--judge", "first", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual({r["model"] for r in rows}, {"speech", "extra"})
        with self.assertRaisesRegex(SystemExit, "different judge.*fresh --work"):
            self.run_check(models, "--cases", "request", "--judge", "second", "--resume")

    def test_resume_expands_cases_and_devices_with_unchanged_options(self):
        options = check.parse([str(self.binary), "--models", "mine", "--cases", "request,long-text",
                               "--device", "cpu", "--device", "metal"])
        saved = {"case": "request", "model": "mine", "precision": "q8", "device": "cpu",
                 "resume_options": {"judge": "whisper-turbo"}}
        self.assertTrue(check.selected_history(saved, options))
        check.check_resume_options({check.key_of(saved): saved}, options)
        other = dict(saved, device="metal", case="long-text")
        self.assertTrue(check.selected_history(other, options))
        check.check_resume_options({check.key_of(other): other}, options)
        busy = check.parse([str(self.binary), "--cases", "busy-cpu"])
        self.assertTrue(check.selected_history(saved, busy))

    def test_resume_legacy_media_uses_receipt_and_speech_requires_judge(self):
        models = {"mine": listed_model(q8=[])}
        models["mine"]["kind"] = "image"
        _, rows = self.run_check(models, "--cases", "request", "--image-args=--size 512x512")
        row = rows[0]
        row.pop("resume_options")
        row.update(command="multimodal run mine:q8 prompt --seed 42 --size 512x512 --device cpu -o out.png --json",
                   settings="--size 512x512")
        results = self.work / "results.jsonl"
        results.write_text(json.dumps(row) + "\n")
        self.assertEqual(self.run_check(models, "--cases", "request", "--image-args=--size 512x512", "--resume")[0], 0)
        with self.assertRaisesRegex(SystemExit, "different image_args"):
            self.run_check(models, "--cases", "request", "--image-args=--size 1024x1024", "--resume")
        row.update(command="multimodal run mine:q8 prompt --device cpu -o out.wav --json")
        row.pop("settings")
        results.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(SystemExit, "lacks request or judge provenance"):
            self.run_check(models, "--cases", "request", "--resume")

    def test_resume_legacy_media_uses_shell_quoted_argv(self):
        models = {"mine": listed_model(q8=[])}
        models["mine"]["kind"] = "image"
        original = "--set 'negative_prompt=one two'"
        _, rows = self.run_check(models, "--cases", "request", f"--image-args={original}")
        row = rows[0]
        row.pop("resume_options")
        row.update(command="multimodal run mine:q8 prompt --seed 42 --set 'negative_prompt=one two' "
                           "--device cpu -o out.png --json", settings="--set negative_prompt=one two")
        results = self.work / "results.jsonl"
        results.write_text(json.dumps(row) + "\n")
        self.assertEqual(self.run_check(models, "--cases", "request", f"--image-args={original}", "--resume")[0], 0)
        before = {p.relative_to(self.work): p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(SystemExit, "different image_args"):
            self.run_check(models, "--cases", "request", "--image-args=--set negative_prompt=one two", "--resume")
        self.assertEqual(before, {p.relative_to(self.work): p.read_bytes() for p in self.work.rglob("*") if p.is_file()})
        row["command"] += " --offload 8GB"
        row["without_offload_s"] = 1.2
        results.write_text(json.dumps(row) + "\n")
        self.assertEqual(self.run_check(models, "--cases", "request", f"--image-args={original}", "--resume")[0], 0)

    def test_resume_legacy_upscale_ignores_image_arguments(self):
        models = {"mine": listed_model(q8=[])}
        models["mine"]["kind"] = "upscale"
        _, rows = self.run_check(models, "--cases", "request")
        row = rows[0]
        row.pop("resume_options")
        row["command"] = "multimodal run mine:q8 /work/out/upscale-input.png --device cpu -o /work/out/result.png --json"
        results = self.work / "results.jsonl"
        results.write_text(json.dumps(row) + "\n")
        self.assertEqual(self.run_check(models, "--cases", "request", "--image-args=--size 1024x1024", "--resume")[0], 0)
        row["command"] = row["command"].replace("upscale-input.png", "other.png")
        results.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(SystemExit, "lacks request or judge provenance"):
            self.run_check(models, "--cases", "request", "--resume")

    def test_resume_can_start_a_run_and_keep_failed_rows(self):
        models = {"mine": listed_model(q8=[])}
        code, rows = self.run_check(models, "--cases", "request", "--resume", pull_code=3)
        self.assertEqual((code, rows[0]["result"]), (1, "FAIL"))
        self.assertEqual(self.run_check(models, "--cases", "request", "--resume"), (1, rows))

    def test_resume_checks_installed_runners(self):
        models = {"mine": listed_model(q8=[])}
        runners = self.binary.parent.parent / "libexec" / "multimodal"
        for folder in ("tts", "tts-cpu", "cuda/tts"):
            with self.subTest(folder=folder):
                runner = runners / folder / ("multimodal-server.exe" if sys.platform == "win32" else "multimodal-server")
                runner.parent.mkdir(parents=True)
                runner.write_bytes(b"one")
                self.run_check(models, "--cases", "request")
                runner.write_bytes(b"two")
                self.assert_resume_refused(models)
                runner.unlink()
                self.assert_resume_refused(models)

    def test_resume_checks_libraries_helpers_and_catalog_with_an_unchanged_runner(self):
        models = {"mine": listed_model(q8=[])}
        prefix = self.binary.parent.parent
        runner = prefix / "libexec" / "multimodal" / "tts-cpu" / "multimodal-server"
        runner.parent.mkdir(parents=True)
        runner.write_bytes(b"same runner")
        for name in ("libexec/multimodal/tts-cpu/libspeech.so.1.2", "libexec/multimodal/runtime/cuda-runners.txt",
                     "libexec/multimodal/runtime/ggml/cpu/ggml.dll", "share/multimodal/catalog/mine.json",
                     "lib/libggml.so.0.9", "bin/ffmpeg", "bin/avcodec-61.dll"):
            with self.subTest(name=name):
                path = prefix / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"one")
                self.run_check(models, "--cases", "request")
                path.write_bytes(b"two")
                self.assert_resume_refused(models)
                path.unlink()
                self.assert_resume_refused(models)

    def test_resume_checks_linked_runtime_directories(self):
        models = {"mine": listed_model(q8=[])}
        runtime = self.work / "shared"
        runtime.mkdir()
        link = self.binary.parent.parent / "libexec" / "multimodal" / "runtime"
        link.parent.mkdir(parents=True)
        try:
            link.symlink_to(runtime, target_is_directory=True)
        except OSError as error:
            self.skipTest(str(error))
        library = runtime / "libggml.so.1"
        library.write_bytes(b"one")
        self.run_check(models, "--cases", "request")
        library.write_bytes(b"two")
        self.assert_resume_refused(models)
        shutil.rmtree(runtime)
        self.assert_resume_refused(models)

    def test_resume_never_appends_to_a_partial_line(self):
        models = {"mine": listed_model(q8=[])}
        _, rows = self.run_check(models, "--cases", "request")
        (self.work / "results.jsonl").write_text(json.dumps(rows[0]))
        self.assert_resume_refused(models)

    def test_resume_needs_results_if_previous_work_remains(self):
        models = {"mine": listed_model(q8=[])}
        for name in ("report.md", "serve.log"):
            with self.subTest(name=name):
                path = self.work / name
                path.write_text("previous run")
                self.assert_resume_refused(models)
                path.unlink()

    def test_resume_refuses_unverified_rows_before_using_any(self):
        models = {"mine": listed_model(q8=[])}
        _, rows = self.run_check(models, "--cases", "request")
        old = dict(rows[0])
        old.pop("build_sha256")
        results = self.work / "results.jsonl"
        for bad in ("", "broken", json.dumps(old), json.dumps(dict(rows[0], result="unknown")),
                    json.dumps(dict(old, build_sha256="different"))):
            with self.subTest(bad=bad):
                results.write_text(bad + "\n" + json.dumps(rows[0]) + "\n" if bad else "")
                self.assert_resume_refused(models)
        results.unlink()
        results.mkdir()
        self.assert_resume_refused(models)

    def test_speech_judge_uses_the_catalog_id_and_requested_precision(self):
        models = {"whisper-turbo": listed_model(q8=[], f16=[])}
        models["whisper-turbo"]["manifest"]["aliases"] = ["whisper"]
        checker = made_checker(self.work, models)
        checker.options.judge = "whisper:f16"
        checker.transcript = mock.Mock(return_value=("heard", {}))
        checker.judge("answer.wav", "cpu")
        self.assertEqual(checker.transcript.call_args.args[:3], ("whisper-turbo", "f16", "cpu"))

    def test_malformed_judge_never_falls_back_to_a_default(self):
        models = {"whisper-turbo": listed_model(q8=[])}
        for selector in ("whisper-turbo:", ":q8", "whisper-turbo:q8:f32", ""):
            with self.subTest(selector=selector), self.assertRaisesRegex(SystemExit, "invalid model selector"):
                self.run_check(models, "--judge", selector, "--plan")

    def test_two_models_pulls_and_requests_the_selected_judge(self):
        models = {"kokoro": listed_model(q8=[]), "whisper-turbo": listed_model(q8=[], f16=[])}
        models["whisper-turbo"]["manifest"]["aliases"] = ["whisper"]
        for selector, listener, tag in (("whisper", "whisper-turbo", "q8"),
                                        ("whisper-turbo:f16", "whisper-turbo:f16", "f16"),
                                        ("whisper:f16", "whisper-turbo:f16", "f16")):
            with self.subTest(selector=selector), \
                    mock.patch.object(check.Checker, "two_models_case", return_value=("ok", {"wall_s": 1})) as run:
                code, rows = self.run_check(models, "--cases", "two-models", "--models", "whisper-turbo",
                                            "--judge", selector)
                self.assertEqual((code, [row["result"] for row in rows]), (0, ["PASS"]))
                run.assert_called_once_with("kokoro", listener, "cpu")
                self.assertEqual(self.cache(), {".refs/kokoro--q8.json", f".refs/whisper-turbo--{tag}.json"})
                shutil.rmtree(self.home)

    def test_two_models_does_not_substitute_an_unavailable_judge_precision(self):
        models = {"kokoro": listed_model(q8=[]), "whisper-turbo": listed_model(q8=[])}
        _, rows = self.run_check(models, "--cases", "two-models", "--judge", "whisper-turbo:f16")
        self.assertEqual([row["result"] for row in rows], ["NOT RUN"])
        self.assertEqual(self.cache(), set())

    def test_a_broken_download_before_the_two_models_check_is_recorded(self):
        models = {"kokoro": listed_model(q8=["K/k.gguf"]), "whisper-turbo": listed_model(q8=["W/w.gguf"])}
        code, rows = self.run_check(models, "--cases", "two-models", pull_code=3)
        self.assertEqual((code, [(row["case"], row["result"]) for row in rows]), (1, [("two-models", "FAIL")]))


class CatalogChecks(unittest.TestCase):
    def test_every_catalog_model_gets_a_check(self):
        catalog = Path(__file__).parents[1] / "models" / "catalog"
        kinds = {path.stem: check.kind_of(json.loads(path.read_text("utf-8"))) for path in catalog.glob("*.json")}
        self.assertLessEqual(set(kinds.values()), {"asr", "classify", "turn", "embed", "diarize", "speech",
                                                 "image", "upscale", "video", "music"})
        others = {name: kind for name, kind in kinds.items() if kind in ("classify", "turn", "embed", "diarize")}
        self.assertEqual(others, {"ast-audioset": "classify", "smart-turn": "turn", "wespeaker-resnet34-lm": "embed",
                                  "nemotron-3-diarization": "diarize", "pyannote-community-1": "diarize"})

    def test_turn_check_preserves_timing_for_a_bad_decision(self):
        checker = check.Checker.__new__(check.Checker)
        checker.models = {"smart-turn": {"kind": "turn"}}
        checker.fixtures = Path("fixtures")
        measured = {"wall_s": 0.1}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "turn.verbose_json"
            checker.output_name = mock.Mock(return_value=output)
            checker.request = mock.Mock(return_value=(output, measured))
            output.write_text('{"segments":[{"probability":0.5,"complete":false}]}', encoding="utf-8")
            self.assertEqual(checker.other_case("request", "smart-turn", "f32", "cpu")[1], measured)
            checker.output_name.assert_called_with("verbose_json")
            output.write_text('{"segments":[{"probability":0.5,"complete":true}]}', encoding="utf-8")
            with self.assertRaises(check.RequestFailed) as caught:
                checker.other_case("request", "smart-turn", "f32", "cpu")
            self.assertEqual(caught.exception.measured, measured)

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
