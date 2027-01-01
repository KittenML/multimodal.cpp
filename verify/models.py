#!/usr/bin/env python3
"""Does this machine compute Multimodal.cpp's models correctly? See verify/README.md.

  python3 verify/models.py kokoro parakeet                       each model's default precision
  python3 verify/models.py parakeet --precision all --device cpu every precision that runs here
  python3 verify/models.py parakeet:q8_0 --memcheck              also under NVIDIA's memory checker
  python3 verify/models.py --all                                 every model in the installed release
  python3 verify/models.py --selftest                            the checks refuse wrong answers (no model needed)

Standard library only. It drives the installed `multimodal`. Exit status 1 when a row is FAIL or none passed.
"""
import argparse, array, json, math, os, platform, re, shutil, struct, subprocess, sys, tempfile, time, unicodedata
import urllib.request, zlib
from pathlib import Path

WINDOWS, MACOS = os.name == "nt", sys.platform == "darwin"
# The catalog's name for this machine (cpu_platform() in tools/multimodal/catalog.cc).
PLATFORM = "windows" if WINDOWS else "darwin-arm64" if MACOS else \
    "linux-arm64" if platform.machine() in ("aarch64", "arm64") else "linux-x86_64"
SENTENCE = "The quick brown fox jumps over the lazy dog, and then it sleeps quietly under a big green tree."
SECOND = "Please call me back tomorrow morning, because the meeting has moved to Friday."
# Models that do not speak English: (sentence, language).
SENTENCES = {"vieneu-v3-turbo": ("Xin chào, hôm nay trời rất đẹp. Chúng tôi đi dạo trong công viên.", "vi")}
TIMES_LIMIT = 0.6  # seconds from an even reading; Kokoro says SENTENCE within 0.32
HINDI_URL = ("https://raw.githubusercontent.com/rockerritesh/omnivoice-tts.cpp/"
             "5f69b9cfccdd7b4ebb0a44c91552f623230afa6a/samples/hi.wav")  # as docs/models/indicconformer.md
HINDI_TEXT = "नमस्ते यह पूरी तरह से C++ में चलने वाला बहुभाषी वाक संश्लेषण है"


# ---- the judgements: pure, so --selftest can show they refuse wrong answers ----
def words(text):
    text = unicodedata.normalize("NFC", text.lower().replace("सी प्लस प्लस", "c++"))
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def wer(expected, heard):
    """Share of the expected words that are wrong, missing or extra."""
    a, b = words(expected), words(heard)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1] / max(1, len(a))


def judge_words(expected, heard, limit):
    error = wer(expected, heard)
    return error <= limit, f"{error:.0%} of words wrong: {heard.strip()[:80]}"


def judge_times(expected, timed, seconds):
    """Every word once and in order, near where an even reading of the sentence would say it."""
    said = words(expected)
    if [w for t in timed for w in words(t["word"])] != said:
        return False, f"timed other words: {' '.join(t['word'] for t in timed)[:80]}"
    letters, before, furthest = sum(map(len, said)), 0, 0.0
    first, last = timed[0]["start"], timed[-1]["end"]
    for word, t in zip(said, timed):
        furthest = max(furthest, abs(t["start"] - first - (last - first) * before / letters))
        before += len(word)
    ordered = all(a["start"] <= a["end"] <= b["start"] + 0.001 for a, b in zip(timed, timed[1:]))
    ok = ordered and 0.6 * seconds < last - first <= seconds and last <= seconds + 0.1 and furthest < TIMES_LIMIT
    return ok, f"{len(timed)} words from {first:.2f} to {last:.2f} s, at most {furthest:.2f} s from an even reading"


def sounds_right(expected, seconds, loudness):
    """Not silent, and about as long as the words take."""
    count = len(expected.split())
    return loudness > 0.005 and 0.15 * count < seconds < 1.2 * count


def judge_speech(expected, heard, seconds, loudness):
    ok, note = judge_words(expected, heard, 0.25)
    return ok and sounds_right(expected, seconds, loudness), f"{seconds:.1f} s of sound, {note}"


def judge_frame(frame):
    """A 64x64 grey thumbnail: neither one flat colour nor noise. Weak: it cannot tell what the picture shows."""
    mean = sum(frame) / len(frame)
    spread = (sum((p - mean) ** 2 for p in frame) / len(frame)) ** 0.5
    steps = [abs(frame[i] - frame[i + 1]) for i in range(len(frame) - 1) if i % 64 != 63]
    rough = sum(steps) / len(steps) / max(spread, 1e-9)
    return spread > 10 and rough < 0.8, f"contrast {spread:.0f}, roughness {rough:.2f} (noise is above 1)"


def difference(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


# ---- reading what a model wrote ----
def wav(path):
    """(seconds, loudness 0..1) of a PCM16 or float32 WAV."""
    data = Path(path).read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE", "not a WAV file"
    at, fmt = 12, None
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        if name == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", data, at + 8)
        if name == b"data":
            _, channels, rate, _, _, bits = fmt
            code, scale = ("f", 1.0) if bits == 32 else ("h", 32768.0)
            samples = array.array(code, data[at + 8:at + 8 + size // (bits // 8) * (bits // 8)])
            loudness = (sum(s * s for s in samples) / max(1, len(samples))) ** 0.5 / scale
            return len(samples) / channels / rate, loudness
        at += 8 + size + (size & 1)
    raise AssertionError("no sound in the WAV file")


def png_thumbnail(path):
    """64x64 grey points of an 8-bit RGB or RGBA PNG."""
    data, at, packed = Path(path).read_bytes(), 8, b""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG file"
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body, at = data[at + 8:at + 8 + size], at + 12 + size
        if kind == b"IHDR":
            width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            packed += body
    assert depth == 8 and colour in (2, 6) and not interlace, "unexpected kind of PNG"
    step = 3 if colour == 2 else 4
    raw, stride, above, rows = zlib.decompress(packed), width * step, bytearray(width * step), []
    for y in range(height):
        how, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride if how else 0):
            left, up = line[i - step] if i >= step else 0, above[i]
            if how in (1, 2, 3):
                line[i] = (line[i] + (left, up, (left + up) // 2)[how - 1]) & 255
            else:
                corner = above[i - step] if i >= step else 0
                guess = left + up - corner
                near = min((abs(guess - left), 0, left), (abs(guess - up), 1, up), (abs(guess - corner), 2, corner))
                line[i] = (line[i] + near[2]) & 255
        above = line
        rows.append(line)
    return bytes(sum(w * rows[y * height // 64][x * width // 64 * step + c] for c, w in enumerate((299, 587, 114))) // 1000
                 for y in range(64) for x in range(64))


# ---- running the installed program ----
class Failed(Exception):
    pass


class NotRun(Failed):
    """The check itself could not run (no judge, no ffmpeg): it says nothing about the model under test."""


class Checker:
    def __init__(self, args, work):
        self.args, self.work, self.log = args, Path(work), ""  # log: the last run's own messages

    def command(self, arguments, prefix=(), timeout=3600):
        try:
            done = subprocess.run([*prefix, self.args.mm, *arguments], capture_output=True, stdin=subprocess.DEVNULL,
                                  encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            raise Failed(f"no answer after {timeout} s")
        if done.returncode != 0:
            lines = (done.stderr + "\n" + done.stdout).splitlines()
            errors = [l for l in lines if l.startswith("error")] or [l for l in lines if l.strip()][-1:]
            raise Failed(f"exit {done.returncode}: {' '.join(errors)[:200]}")
        self.log = done.stderr
        return done.stdout

    def run(self, model, arguments, device, prefix=()):
        """One `multimodal run`; --verbose makes it load the model itself, never through a server already running."""
        out = self.command(["run", model, *arguments, "--device", device, "--json", "--verbose"], prefix)
        for line in reversed(out.strip().splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        raise Failed("no result line")

    def speech(self, name, text, voice=None):
        """A recording whose words are known: made on the CPU by Kokoro, so the device under test has no part in it."""
        path = self.work / f"{name}.wav"
        if not path.exists():
            self.command(["pull", "kokoro", "--device", "cpu"])
            self.run("kokoro", [text, "-o", str(path)] + (["--voice", voice] if voice else []), "cpu")
        return path

    def hindi(self):
        path = self.work / "hindi.wav"
        if not path.exists():
            urllib.request.urlretrieve(HINDI_URL, path)
        return path

    def heard(self, path, language):
        judge = "whisper-turbo"
        try:
            self.command(["pull", judge, "--device", self.args.judge_device])
            return self.run(judge, [str(path), "--language", language], self.args.judge_device).get("text", "")
        except Failed as error:
            raise NotRun(f"the judge ({judge}) did not run: {error}")

    def ffmpeg(self):
        program = "ffmpeg.exe" if WINDOWS else "ffmpeg"
        found = [p for p in Path(self.args.mm).resolve().parent.parent.rglob(program) if p.is_file()]
        return str(found[0]) if found else program

    def video_frames(self, path):
        try:
            done = subprocess.run([self.ffmpeg(), "-v", "error", "-i", str(path), "-vf", "scale=64:64",
                                   "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True)
        except FileNotFoundError:
            raise NotRun("no ffmpeg to read the video with")
        assert done.returncode == 0 and done.stdout, "cannot read the video"
        return [done.stdout[i:i + 4096] for i in range(0, len(done.stdout), 4096)]

    def checks(self, manifest, model):
        """(task, arguments after `run MODEL`, judge(result) -> (ok, note)) for every task that has a known answer."""
        mid, tasks, inputs = manifest["id"], manifest["tasks"], manifest["inputs"]
        sentence, language = SENTENCES.get(mid, (SENTENCE, "en"))
        out = self.work / model.replace(":", "@")
        out.mkdir(exist_ok=True)

        def spoken(path, text, spoken_language):
            seconds, loudness = wav(path)
            if not sounds_right(text, seconds, loudness):  # before Whisper: a broken file must not look like its fault
                return False, f"{seconds:.1f} s of sound at loudness {loudness:.3f}: silent or the wrong length"
            return judge_speech(text, self.heard(path, spoken_language), seconds, loudness)

        if "similarity" in manifest.get("params", {}):  # speaker embeddings
            clips = [self.speech("a1", SENTENCE, "af_heart"), self.speech("a2", SECOND, "af_heart"),
                     self.speech("b1", SENTENCE, "am_michael")]

            def judge(_):
                a1, a2, b1 = (json.loads(self.run(model, [str(c)], self.args.device)["text"]) for c in clips)
                same, other = cosine(a1, a2), cosine(a1, b1)
                return same > other + 0.15, f"same voice {same:.2f}, different voice {other:.2f}"
            yield "transcribe", [str(clips[0])], judge
        elif mid == "ast-audioset":
            yield "transcribe", [str(self.speech("english", SENTENCE))], \
                lambda r: ("speech" in r.get("text", "").lower().split(";")[0], f"tags: {r.get('text', '')[:80]!r}")
        elif "align_text" in manifest.get("params", {}) and "verbose_json" == manifest["outputs"]["default"]:  # forced alignment
            clip = self.speech("english", SENTENCE)
            yield "transcribe", [str(clip), "--set", f"align_text={SENTENCE}"], \
                lambda r: judge_times(SENTENCE, json.loads(r["text"])["words"], wav(clip)[0])
        elif "transcribe" in tasks:
            if manifest.get("params", {}).get("language", {}).get("values") == ["hi"]:
                yield "transcribe", [str(self.hindi())], lambda r: judge_words(HINDI_TEXT, r.get("text", ""), 0.4)
            else:
                yield "transcribe", [str(self.speech("english", SENTENCE))], \
                    lambda r: judge_words(SENTENCE, r.get("text", ""), 0.15)
        if "tts" in tasks:
            speech = out / "speech.wav"
            described = manifest.get("features", {}).get("voice_design") == "now" and "clone" not in tasks
            extra = ["--instructions", "A calm, warm female voice."] if described else []  # VoiceDesign speaks only from a description
            yield "tts", [sentence, *extra, "-o", str(speech)], lambda _: spoken(speech, sentence, language)
        if "clone" in tasks and manifest["kind"] == "speech":
            clone = out / "clone.wav"
            reference = self.speech("english", SENTENCE)
            extra = ["--in", f"ref_audio={reference}"]
            if "ref_text" in inputs:
                text_file = self.work / "english.txt"
                text_file.write_text(SENTENCE, encoding="utf-8")
                extra += ["--in", f"ref_text={text_file}"]
            yield "clone", [SECOND, *extra, "-o", str(clone)], lambda _: spoken(clone, SECOND, "en")
        if manifest["kind"] == "image":
            first, edit = out / "image.png", out / "edit.png"
            yield "t2i", ["A red apple on a wooden table, studio photo", "--seed", "1", "-o", str(first)], \
                lambda _: judge_frame(png_thumbnail(first))
            if "i2i" in tasks:
                def judge_edit(_):
                    frame = png_thumbnail(edit)
                    ok, note = judge_frame(frame)
                    changed = difference(frame, png_thumbnail(first))
                    return ok and changed > 2, f"{note}, changed by {changed:.0f}"
                yield "i2i", ["Make the apple green", "--in", f"image={first}", "--seed", "1", "-o", str(edit)], judge_edit
        if manifest["kind"] == "video":
            clip = out / "video.mp4"

            def judge_video(_):
                frames = self.video_frames(clip)
                bad = [note for ok, note in map(judge_frame, frames) if not ok]
                moved = difference(frames[0], frames[-1])
                return not bad and moved > 1, f"{len(frames)} frames, motion {moved:.1f}" + (f", {bad[0]}" if bad else "")
            yield "t2v", ["A red kite sways over a grassy field in the wind", "--seed", "1", "-o", str(clip)], judge_video


def offered(manifest, backend):
    """Precisions that run on this backend on this platform."""
    found = []
    for tag, entry in manifest["precisions"].items():
        limit = entry.get("cpu_platforms") if backend == "cpu" else entry.get("backend_platforms", {}).get(backend)
        if backend in entry["backends"] and (not limit or PLATFORM in limit):
            found.append(tag)
    return found


def default_precision(manifest, backend):
    tags = [t for t in offered(manifest, backend) if backend in manifest["precisions"][t].get("default_on", [])]
    limited = [t for t in tags if backend in manifest["precisions"][t].get("backend_platforms", {})]
    if backend == "cpu":
        limited = [t for t in offered(manifest, backend)
                   if PLATFORM in manifest["precisions"][t].get("cpu_default_platforms", [])]
    return next(iter(limited or tags or offered(manifest, backend)), None)


def memory_errors(logs):
    """(errors, note) from the text of compute-sanitizer logs, one per process. Every process must have finished its
    check: an untracked launch or a log without a summary was not checked, so it is not a pass."""
    errors = sum(int(n) for text in logs for n in re.findall(r"ERROR SUMMARY: (\d+) error", text))
    if any("didn't track the launch" in text for text in logs):
        return errors, "the checker could not follow some launches (free GPU memory and run again)"
    if not logs or any("ERROR SUMMARY" not in text for text in logs):
        return errors, "the checker did not finish for every process"
    return errors, ""


def limits(manifest, backend):
    """(setting, value, other settings it needs) for the lowest and highest values offered on this backend."""
    if manifest["kind"] not in ("speech", "transcription"):
        return  # the largest picture or video takes hours
    for name, param in manifest["params"].items():
        parts = [param, param.get("engine", {}), param.get("page", {}), param.get("$backend", {}).get(backend, {})]
        if param["type"] not in ("int", "float") or any(part.get("status") in ("planned", "unsupported") for part in parts):
            continue
        least = [part["min"] for part in parts if "min" in part] + [part["above"] + .001 for part in parts if "above" in part]
        most = [part["max"] for part in parts if "max" in part]
        for value in sorted({*([max(least)] if least else []), *([min(most)] if most else [])}):
            yield name, value, [f"{param['needs']}=true"] if "needs" in param else []


def check_model(checker, spec, out):
    args = checker.args
    mid, _, wanted = spec.partition(":")
    backend = args.device.split(":")[0]
    try:
        manifest = json.loads(checker.command(["show", mid, "--json"]))
    except Failed as error:
        out("FAIL", mid, wanted, "show", 0, str(error))
        return
    tags = [wanted] if wanted else offered(manifest, backend) if args.precision == "all" else \
        [default_precision(manifest, backend)] if args.precision == "default" else [args.precision]
    if not tags or tags[0] is None:
        out("NOT OFFERED", mid, "", "-", 0, f"no precision runs on {backend} on {PLATFORM}")
        return
    for tag in tags:
        model = f"{mid}:{tag}"
        try:
            checker.command(["pull", model, "--device", args.device])
            tasks = list(checker.checks(manifest, model))
        except (Failed, OSError) as error:
            out("NOT RUN", mid, tag, "pull", 0, str(error))
            continue
        for task in sorted(set(manifest["tasks"]) - {name for name, _, _ in tasks}):
            out("NOT CHECKED", mid, tag, task, 0, "no check for this task yet")
        for task, arguments, judge in tasks:
            given = [arguments[i + 1].split("=", 1)[1] for i, a in enumerate(arguments) if a == "--in"]
            if not all(Path(path).exists() for path in given):
                out("NOT RUN", mid, tag, task, 0, "its input was never made: see the row above")
                continue
            if "-o" in arguments:  # a file left by an earlier run with --keep must not be judged as this one's
                Path(arguments[arguments.index("-o") + 1]).unlink(missing_ok=True)
            logs = checker.work / f"{mid}@{tag}" / f"san-{task}"
            prefix = []
            if args.memcheck:
                shutil.rmtree(logs, ignore_errors=True)
                logs.mkdir(parents=True)
                prefix = [shutil.which("compute-sanitizer"), "--tool", "memcheck", "--target-processes", "all",
                          "--report-api-errors", "no", "--log-file", str(logs / "%p.log")]
            start = time.monotonic()
            try:
                result = checker.run(model, arguments, args.device, prefix)
                seconds = time.monotonic() - start
                fallback = "route_fallback" in checker.log  # read before the judge runs anything else
                ran = result.get("precision"), result.get("backend")
                if ran != (tag, backend):
                    out("FAIL", mid, tag, task, seconds, f"asked for {tag} on {backend}, ran {ran[0]} on {ran[1]}")
                    continue
                ok, note = judge(result)
                status = "PASS" if ok else "FAIL"
                if fallback:
                    note += "; the model took a slower fallback route"
                if args.memcheck:
                    errors, incomplete = memory_errors([p.read_text(errors="replace") for p in logs.glob("*.log")])
                    status = "FAIL" if errors or not ok else "NOT RUN" if incomplete else "PASS"
                    note += f"; memory checker: {errors} errors" + (f", {incomplete}" if incomplete else "")
                out(status, mid, tag, task, seconds, note)
            except (Failed, AssertionError, ValueError, KeyError, OSError) as error:
                status = "NOT RUN" if isinstance(error, NotRun) or "needs conversion" in str(error) else "FAIL"
                out(status, mid, tag, task, time.monotonic() - start, str(error) or type(error).__name__)
        for name, value, needed in limits(manifest, backend) if args.limits and tasks else ():
            start, check = time.monotonic(), f"{name}={value}"
            try:
                settings = [word for one in (*needed, check) for word in ("--set", one)]
                checker.run(model, [*tasks[0][1], *settings], args.device)
                out("PASS", mid, tag, check, time.monotonic() - start, "the engine takes it")
            except (Failed, OSError) as error:
                out("FAIL", mid, tag, check, time.monotonic() - start, str(error))


def selftest():
    assert wer(SENTENCE, SENTENCE.lower().replace(",", "")) == 0 and wer("a b c", "x y z") == 1
    assert judge_speech(SENTENCE, SENTENCE, 6.7, 0.1)[0]
    assert not judge_speech(SENTENCE, "something else entirely", 6.7, 0.1)[0], "wrong words"
    assert not judge_speech(SENTENCE, SENTENCE, 6.7, 0.0)[0], "silence"
    assert not judge_speech(SENTENCE, SENTENCE, 60.0, 0.1)[0], "far too long"
    even = [{"word": w, "start": 0.3 + 0.32 * i, "end": 0.6 + 0.32 * i} for i, w in enumerate(words(SENTENCE))]
    assert judge_times(SENTENCE, even, 6.7)[0], judge_times(SENTENCE, even, 6.7)
    assert not judge_times(SENTENCE, even[:-1], 6.7)[0], "a word is missing"
    assert not judge_times(SENTENCE, [dict(t, start=0.0, end=0.0) for t in even], 6.7)[0], "all at the start"
    assert not judge_times(SENTENCE, [dict(t, start=t["start"] ** 2 / 6, end=t["end"] ** 2 / 6) for t in even], 6.7)[0], "crowded"
    smooth = bytes((x + y) * 2 for y in range(64) for x in range(64))
    noise = bytes((i * 2654435761 >> 13) & 255 for i in range(4096))
    assert judge_frame(smooth)[0]
    assert not judge_frame(bytes(4096))[0], "one colour"
    assert not judge_frame(noise)[0], "noise"
    done = "ERROR SUMMARY: 0 errors"
    assert memory_errors([done, done]) == (0, "") and memory_errors([done, "killed"])[1] and memory_errors([])[1]
    assert memory_errors([done, "ERROR SUMMARY: 2 errors"])[0] == 2
    with tempfile.TemporaryDirectory() as folder:
        checker = Checker(None, folder)
        checker.speech = lambda name, *_: Path(folder, name)
        both = {"id": "both", "kind": "speech", "tasks": ["tts", "clone"], "inputs": {}}
        for task, arguments, judge in list(checker.checks(both, "both")):  # listed first, as check_model does
            made = Path(arguments[arguments.index("-o") + 1])
            made.write_bytes(b"RIFF\0\0\0\0WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16) + b"data" + bytes(4))
            assert "0.0 s of sound" in judge({})[1], f"{task} must judge the file it made"
            made.unlink()
    assert cosine([1, 0], [1, 0]) > 0.99 and abs(cosine([1, 0], [0, 1])) < 1e-9
    one = {"precisions": {"f32": {"backends": ["cpu"], "default_on": ["cpu"]}, "q": {"backends": ["cuda"]}}}
    assert offered(one, "cpu") == ["f32"] and default_precision(one, "cpu") == "f32" and offered(one, "metal") == []
    one["precisions"]["q"] = {"backends": ["cpu"], "cpu_default_platforms": [PLATFORM]}
    assert default_precision(one, "cpu") == "q"
    speed = {"type": "float", "min": 0.5, "max": 2, "$backend": {"cuda": {"min": 1, "max": 1}}}
    two = {"kind": "speech", "params": {"speed": speed, "voice": {"type": "string"}}}
    assert [v for _, v, _ in limits(two, "cpu")] == [0.5, 2] and [v for _, v, _ in limits(two, "cuda")] == [1]
    two["params"]["speed"].update(min=0, engine={"above": 0}, page={"max": 1.5})
    assert [v for _, v, _ in limits(two, "cpu")] == [0.001, 1.5] and [v for _, v, _ in limits(two, "cuda")] == [1]
    print("selftest ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="model or model:precision")
    parser.add_argument("--all", action="store_true", help="every model in the installed release")
    parser.add_argument("--device", default="metal" if MACOS else "cuda:0", help="cpu, cuda:0, rocm:0 or metal")
    parser.add_argument("--judge-device", default="cpu", help="where Whisper listens to made speech (default cpu)")
    parser.add_argument("--precision", default="default", help="default, all, or one such as q8_0")
    parser.add_argument("--limits", action="store_true", help="also try the lowest and highest value of every setting")
    parser.add_argument("--memcheck", action="store_true", help="run under compute-sanitizer (NVIDIA)")
    parser.add_argument("--mm", default=shutil.which("multimodal") or "multimodal", help="the program to check")
    parser.add_argument("--out", help="also write the table to this file")
    parser.add_argument("--keep", help="keep what the models made in this folder")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.memcheck and not (args.device.startswith("cuda") and shutil.which("compute-sanitizer")):
        parser.error("--memcheck needs an NVIDIA GPU and compute-sanitizer from the CUDA toolkit")
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="mm-verify-") as temporary:
        work = Path(args.keep or temporary)
        work.mkdir(parents=True, exist_ok=True)
        checker, rows = Checker(args, work), []

        def out(status, model, precision, task, seconds, note):
            note = " ".join(str(note).split()).replace("|", "/")
            rows.append(f"| {status} | {model} | {precision} | {args.device} | {task} | {seconds:.1f} | {note} |")
            print(rows[-1], flush=True)
            if args.out:
                Path(args.out).write_text("\n".join(header + rows) + "\n", encoding="utf-8")

        header = ["| result | model | precision | device | check | seconds | what was seen |", "|---|---|---|---|---|---:|---|"]
        print("\n".join(header), flush=True)
        models = args.models
        if args.all:
            models = [m["id"] for m in json.loads(checker.command(["list", "--all", "--json"]))["models"]]
        if not models:
            parser.error("name a model, or use --all")
        for spec in models:
            check_model(checker, spec, out)
    passed, failed = (sum(r.startswith(f"| {status} |") for r in rows) for status in ("PASS", "FAIL"))
    print(f"{passed} passed, {failed} failed, {len(rows) - passed - failed} not run or not checked")
    return 1 if failed or not passed else 0


if __name__ == "__main__":
    sys.exit(main())
