#!/usr/bin/env python3
"""Check an installed Multimodal.cpp package with real requests.

    python3 tools/check_release.py ~/.local/bin/multimodal

Makes a request for every model, precision and device that the package offers on this computer, then the hard
inputs (silence, noise, long recordings and texts, a live session, two models at once, a busy processor). Every
output is checked against LIMITS, and every request is timed, also when its output fails. Writes report.md and
results.jsonl into --work and exits 1 if anything failed. Needs only Python 3.9 and downloads models (a full run
downloads more than 1 TB on a CPU; --delete-weights keeps the disk small).
"""

from __future__ import annotations

import argparse
import array
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import wave
import zlib

# Fixed before a run. A row fails when its output is outside them. The picture, clip and sound-track limits are sanity
# checks that catch broken output; they are not quality scores.
LIMITS = {
    "asr_wer": 0.20,          # words of a clean synthetic recording that may be wrong
    "asr_hour_wer": 0.25,
    "sentence_recall": 0.50,  # every sentence must keep this many of its words, in order: none may be dropped
    "tts_wer": 0.25,          # generated speech transcribed back
    "hindi_cer": 0.30,
    "silence_words": 8,       # without voice detection; "Thank you." is normal, a loop is not
    "vad_words": 0,           # with --set vad=true
    "seconds_per_char": (0.03, 0.20),
    "min_dbfs": -45.0,
    "clipped": 0.005,
    "music_seconds": 0.5,     # how far generated music may be from the length asked for, in seconds
    "pixel_std": 12.0,        # below: a blank picture
    "noise_ratio": 0.50,      # neighbouring pixel difference over spread; white noise is about 1.1
    "red_fraction": 0.20,     # of the middle of a picture of a red apple
    "red_object": 0.05,       # of the whole picture, at least, in one connected red area
    "red_in_object": 0.60,    # of all the red, at least, in that area
    "red_edge": 0.15,         # of the border of the picture that may be red
    "moved": 0.0005,          # of a clip's colour values that must change by more than 24 between two frames
    "clip_dbfs": -60.0,       # a clip's sound track may be quiet, not silent
    "speaker_margin": 0.15,
    "busy_factor": 10.0,      # a busy processor may slow a request this much, plus 5 s
}

SENTENCES = [
    "The weather is nice today, so we will walk along the river.",
    "Please bring the chairs and a small table into the garden.",
    "My brother keeps his old bicycle in the shed behind the house.",
    "A good cup of coffee helps me think clearly in the morning.",
    "The library closes early on Friday because of the holiday.",
    "Children were playing football in the park after school.",
    "She wrote a long letter to her grandmother in the village.",
    "The train to the city was delayed by heavy snow.",
    "We planted roses and tomatoes next to the kitchen window.",
    "A new song came on the radio while he was driving.",
    "The doctor told him to drink more water and sleep well.",
    "Our teacher explained the lesson with a simple drawing.",
    "The market sells fresh bread, cheese and olives every Saturday.",
    "An owl sat quietly on the branch above the old gate.",
    "They painted the bedroom a soft shade of blue last summer.",
    "The captain asked everyone to stay inside during the storm.",
    "I forgot my umbrella and got completely wet on the way home.",
    "The museum has a large room full of ancient maps.",
    "After dinner we washed the dishes and watched a film.",
    "The mountain road is narrow, so please drive carefully.",
]
LAST_SENTENCE = "Finally, a purple elephant waved goodbye from the lighthouse."
SHORT = SENTENCES[:2]  # also the words of the voice-clone reference
CLONE_TARGET = SENTENCES[4:6]  # what a cloned voice says: never the reference's words, or playing it back would pass
LONG = SENTENCES + [LAST_SENTENCE]
HINDI = "आज मौसम बहुत अच्छा है। हम नदी के किनारे घूमने जाएंगे। कृपया कुर्सियां बगीचे में ले आइए।"
VIETNAMESE = ["Xin chào, hôm nay trời rất đẹp.", "Chúng ta sẽ đi dạo dọc theo bờ sông."]
IMAGE_PROMPT = "A large red apple on a plain white background, studio photo"
# Every word changes what Wan 2.2 draws: with "plain white background" added its apple did not turn, and with music
# added it ran off the bottom of the frame.
VIDEO_PROMPT = "A large red apple on a white table, slowly turning, studio light"
# Added for a model that makes sound: with nothing to be heard, LTX-2.5 dev rightly returned a silent sound track.
SOUND_PROMPT = ", cheerful background music"
# A music model gets a style, not a picture. Its length is set with --duration; 10 s is the shortest ACE-Step 1.5 makes.
MUSIC_PROMPT = "A calm acoustic guitar melody with soft piano, relaxed tempo"
MUSIC_SECONDS = 10

# The speech model that makes the test recordings: the first that the package offers. (voice A, voice B)
FIXTURE_VOICES = {"kokoro": ("af_heart", "am_michael"), "kitten-tts-mini-0.8": ("Bella", "Jasper"),
                  "kitten-tts-nano-0.8": ("Bella", "Jasper")}


class CheckFailed(Exception):
    pass


def check(condition, message):
    if not condition:
        raise CheckFailed(message)


# --- text ------------------------------------------------------------------------------------------------------

def words(text):
    text = unicodedata.normalize("NFC", text).lower().replace("\u0901", "\u0902")  # chandrabindu as anusvara
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text if c not in "'’")
    return kept.split()


def edit_distance(a, b):
    """Levenshtein distance of two sequences (Myers' bit-parallel method: an hour of words takes under a second)."""
    if not a or not b:
        return len(a) or len(b)
    where = {}
    for i, token in enumerate(a):
        where[token] = where.get(token, 0) | (1 << i)
    mask, high = (1 << len(a)) - 1, 1 << (len(a) - 1)
    up, down, score = mask, 0, len(a)
    for token in b:
        equal = where.get(token, 0)
        x = equal | down
        h = (((equal & up) + up) ^ up) | equal
        plus = down | (~(h | up) & mask)
        minus = up & h
        score += 1 if plus & high else -1 if minus & high else 0
        plus = ((plus << 1) | 1) & mask
        minus = (minus << 1) & mask
        up = minus | (~(x | plus) & mask)
        down = plus & x
    return score


def wer(reference, heard):
    return edit_distance(words(reference), words(heard)) / max(1, len(words(reference)))


def cer(reference, heard):
    a, b = "".join(words(reference)), "".join(words(heard))
    return edit_distance(a, b) / max(1, len(a))


def common_words(a, b):
    """Positions in a of a longest common subsequence of a and b. Exact also on a text that repeats, such as an hour
    of the same sentences (Hyyro's bit-parallel table: an hour of words takes seconds)."""
    where = {}
    for i, token in enumerate(a):
        where[token] = where.get(token, 0) | (1 << i)
    full = (1 << len(a)) - 1
    columns = [full]
    for token in b:
        column = columns[-1]
        u = column & where.get(token, 0)
        columns.append(((column + u) | (column - u)) & full)
    i, j, found = len(a), len(b), []
    while i and j:
        if columns[j] >> (i - 1) & 1:
            i -= 1
        else:
            j -= 1
            if not j or columns[j] >> (i - 1) & 1:
                i -= 1
                found.append(i)
    return found


def missing_sentences(sentences, heard):
    """The sentences of which less than half the words were heard, matched in order against the whole text."""
    reference, owner = [], []
    for number, sentence in enumerate(sentences):
        reference += words(sentence)
        owner += [number] * (len(reference) - len(owner))
    found = [0] * len(sentences)
    for i in common_words(reference, words(heard)):
        found[owner[i]] += 1
    return [s for s, n in zip(sentences, found) if n < LIMITS["sentence_recall"] * len(words(s))]


def check_transcript(sentences, heard, limit):
    """Word error rate of the whole text, and no sentence missing from it."""
    missing = missing_sentences(sentences, heard)
    check(not missing, f"{len(missing)} of {len(sentences)} sentences are missing, the first {missing[:1]}: "
                       f"heard {excerpt(heard)!r}")
    error = wer(" ".join(sentences), heard)
    check(error <= limit, f"word error rate {error:.2f} > {limit}: heard {excerpt(heard)!r}")
    return f"WER {error:.2f}"


def excerpt(text, size=90):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size] + "..."


# --- audio and pictures ----------------------------------------------------------------------------------------

def read_wav(path):
    """Mono 16-bit samples and the rate of a PCM16 or float32 WAV file."""
    data = Path(path).read_bytes()
    check(data[:4] == b"RIFF" and data[8:12] == b"WAVE", "the output is not a WAV file")
    at, form, body = 12, None, None
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        if name == b"fmt ":
            form = struct.unpack_from("<HHIIHH", data, at + 8)
        elif name == b"data":  # a streamed file may not know its size
            body = data[at + 8:at + 8 + size] if 0 < size <= len(data) - at - 8 else data[at + 8:]
            break
        at += 8 + size + (size & 1)
    check(form is not None and body is not None, "the WAV file has no sound")
    tag, channels, rate, bits = form[0], form[1], form[2], form[5]
    if bits == 16:
        samples = array.array("h", body[:len(body) // 2 * 2])
    elif bits == 32 and tag in (3, 0xFFFE):
        floats = array.array("f", body[:len(body) // 4 * 4])
        check(all(f == f and abs(f) < 1e4 for f in floats), "the WAV file has samples that are not numbers")
        samples = array.array("h", (int(max(-1.0, min(1.0, f)) * 32767) for f in floats))
    else:
        raise CheckFailed(f"unexpected WAV format {tag} with {bits} bits")
    return samples[::channels], rate


def write_wav(path, samples, rate):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())


def resample(samples, rate, to):
    if rate == to:
        return samples
    out, step, last = array.array("h"), rate / to, len(samples) - 1
    for i in range(int(len(samples) / step)):
        at = i * step
        j = int(at)
        a, b = samples[j], samples[min(j + 1, last)]
        out.append(int(a + (b - a) * (at - j)))
    return out


def check_speech_audio(path, text):
    """Duration, loudness and clipping of generated speech. Returns (seconds, note)."""
    samples, rate = read_wav(path)
    seconds = len(samples) / rate
    check(samples, "the WAV file is empty")
    loud = (sum(s * s for s in samples) / len(samples)) ** 0.5
    check(loud > 32768 * 10 ** (LIMITS["min_dbfs"] / 20), "the speech is silent")
    clipped = sum(1 for s in samples if s >= 32700 or s <= -32700) / len(samples)
    check(clipped <= LIMITS["clipped"], f"{clipped:.1%} of the samples are clipped")
    low, high = LIMITS["seconds_per_char"]
    check(low <= seconds / len(text) <= high, f"{seconds:.1f} s of speech for {len(text)} characters")
    return seconds


def read_png(path):
    """Width, height and RGB rows of an 8-bit PNG."""
    data = Path(path).read_bytes()
    check(data[:8] == b"\x89PNG\r\n\x1a\n", "the output is not a PNG file")
    at, packed, head = 8, [], None
    while at + 8 <= len(data):
        size, name = struct.unpack_from(">I4s", data, at)
        chunk = data[at + 8:at + 8 + size]
        at += 12 + size
        if name == b"IHDR":
            head = struct.unpack(">IIBBBBB", chunk)
        elif name == b"IDAT":
            packed.append(chunk)
    check(head is not None and head[2] == 8 and head[3] in (2, 6) and not head[6], f"unexpected PNG layout {head}")
    width, height, channels = head[0], head[1], 3 if head[3] == 2 else 4
    raw, stride, before, rows = zlib.decompress(b"".join(packed)), width * channels, bytearray(width * channels), []
    for y in range(height):
        method = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride if method else 0):
            left = line[i - channels] if i >= channels else 0
            up = before[i]
            if method == 1:
                add = left
            elif method == 2:
                add = up
            elif method == 3:
                add = (left + up) // 2
            else:
                corner = before[i - channels] if i >= channels else 0
                guess = left + up - corner
                add = min((left, up, corner), key=lambda v: abs(guess - v))
            line[i] = (line[i] + add) & 255
        before = line
        rows.append(line if channels == 3 else bytearray(v for i, v in enumerate(line) if i % 4 != 3))
    return width, height, rows


def write_png(path, width, height, pixel):
    """An 8-bit RGB PNG; `pixel(x, y)` gives the three bytes of one point."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    rows = b"".join(b"\0" + bytes(v for x in range(width) for v in pixel(x, y)) for y in range(height))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def is_red(r, g, b):
    return r > 60 and r > 1.3 * g and r > 1.3 * b


def largest_area(cells):
    """The largest 4-connected area of a set of (x, y)."""
    left, best = set(cells), []
    while left:
        area = [left.pop()]
        for x, y in area:  # grows while it is read
            for near in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if near in left:
                    left.remove(near)
                    area.append(near)
        if len(area) > len(best):
            best = area
    return best


def is_plain(pixels):
    """Most of these pixels are about one colour."""
    middle = [sorted(channel)[len(pixels) // 2] for channel in zip(*pixels)]
    near = sum(all(abs(v - m) <= 48 for v, m in zip(pixel, middle)) for pixel in pixels)
    return near >= 0.8 * len(pixels)


def check_picture(width, height, rows, plain_sides=2):
    """Not blank, not noise, and one red object in the middle, clear of the edges, with plain sides around it, as both
    prompts ask for a red apple. A picture needs two plain sides, its prompt asking for a plain background; a frame of
    a clip needs one, the white table, as what stands behind it is the model's choice. A sanity check against broken
    output, not a quality score."""
    grey = [[(row[3 * x] * 3 + row[3 * x + 1] * 6 + row[3 * x + 2]) / 10 for x in range(width)] for row in rows[::4]]
    values = [v for row in grey for v in row]
    mean = sum(values) / len(values)
    spread = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    check(spread >= LIMITS["pixel_std"], f"a blank picture (spread {spread:.1f})")
    step = sum(abs(row[x + 1] - row[x]) for row in grey for x in range(width - 1)) / (len(grey) * (width - 1))
    check(step / spread <= LIMITS["noise_ratio"], f"noise, not a picture (ratio {step / spread:.2f})")
    red = total = 0
    for row in rows[height // 4:3 * height // 4:4]:
        for x in range(width // 4, 3 * width // 4, 4):
            red += is_red(*row[3 * x:3 * x + 3])
            total += 1
    check(red / total >= LIMITS["red_fraction"], f"no red apple in the middle ({red / total:.0%} red)")
    # The shape, from about 64 samples across the shorter side.
    gap = max(1, min(width, height) // 64)
    grid = [[row[3 * x:3 * x + 3] for x in range(0, width, gap)] for row in rows[::gap]]
    across, down = len(grid[0]), len(grid)
    reds = {(x, y) for y, line in enumerate(grid) for x, pixel in enumerate(line) if is_red(*pixel)}
    found = largest_area(reds)
    check(len(found) >= LIMITS["red_object"] * across * down and len(found) >= LIMITS["red_in_object"] * len(reds),
          "no red apple: the red is scattered, not one object")
    spans = list(zip(zip(*found), (across, down)))  # (the object's x or y positions, the grid's size that way)
    check(all(0.25 <= (sum(v) / len(v) + 0.5) / size <= 0.75 for v, size in spans),
          "no red apple: the red object is not in the middle")
    sides = [grid[0], grid[-1], [line[0] for line in grid], [line[-1] for line in grid]]
    border = [pixel for side in sides for pixel in side]
    edge = sum(is_red(*pixel) for pixel in border) / len(border)
    check(edge <= LIMITS["red_edge"] and not any(min(v) == 0 and max(v) == size - 1 for v, size in spans),
          f"no red apple: the red runs into the edges ({edge:.0%} of the border)")
    check(sum(map(is_plain, sides)) >= plain_sides, "no red apple on a plain background")
    return f"{width}x{height}, {red / total:.0%} red"


# --- processes -------------------------------------------------------------------------------------------------

def process_tree_rss(root):
    """Resident bytes of a process and its children now, and the largest peak of any one of them (Linux)."""
    parents = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat", "rb") as stat:
                    text = stat.read()
                parents[int(name)] = int(text[text.rindex(b")") + 2:].split()[1])
            except OSError:
                pass
    tree = {root}
    while True:
        more = {pid for pid, parent in parents.items() if parent in tree} - tree
        if not more:
            break
        tree |= more
    now = peak = 0
    for pid in tree:
        try:
            with open(f"/proc/{pid}/status") as status:
                for line in status:
                    if line.startswith("VmRSS:"):
                        now += int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:"):
                        peak = max(peak, int(line.split()[1]) * 1024)
        except OSError:
            pass
    return now, peak


class Watch:
    """Peak memory of a process tree, and of a GPU above what it held before, sampled every 50 ms."""

    def __init__(self, pid, device):
        self.pid, self.ram, self.gpu, self.done = pid, 0, None, threading.Event()
        self.smi = None
        if device.startswith("cuda") and shutil.which("nvidia-smi"):
            index = device.partition(":")[2] or "0"
            query = ["nvidia-smi", "-i", index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            self.idle = int(subprocess.run(query, capture_output=True, text=True, check=False).stdout or 0)
            self.gpu = 0
            self.smi = subprocess.Popen(query + ["-lms", "50"], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self.read_gpu, daemon=True).start()
        self.thread = threading.Thread(target=self.read_ram, daemon=True)
        self.thread.start()

    def read_gpu(self):
        for line in self.smi.stdout:
            if line.strip().isdigit():
                self.gpu = max(self.gpu, int(line) - self.idle)

    def read_ram(self):
        while Path("/proc").is_dir() and not self.done.wait(0.05):
            self.ram = max(self.ram, *process_tree_rss(self.pid))

    def stop(self):
        self.done.set()
        self.thread.join()
        if self.smi:
            self.smi.terminate()
        return {"ram_gb": round(self.ram / 1e9, 2) if self.ram else None,
                "gpu_gb": None if self.gpu is None else round(self.gpu * 1048576 / 1e9, 2)}


def kill_tree(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Package:
    def __init__(self, binary, home, work):
        self.binary, self.work = str(Path(binary).expanduser().resolve()), work
        # The installed catalog, runners and ffmpeg are what is checked.
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("MULTIMODAL_CATALOG_DIR", "MULTIMODAL_RUNNER_DIR", "MULTIMODAL_FFMPEG")}
        self.env["MULTIMODAL_HOME"] = str(home)
        bundled = Path(self.binary).with_name("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        self.ffmpeg = str(bundled) if bundled.exists() else shutil.which("ffmpeg")

    def run(self, args, device="", timeout=3600):
        """One command, measured. Returns (exit code, stdout, stderr, seconds and peak memory)."""
        out, err = self.work / "stdout.txt", self.work / "stderr.txt"
        with out.open("wb") as o, err.open("wb") as e:
            started = time.monotonic()
            process = subprocess.Popen([self.binary, *args], env=self.env, stdin=subprocess.DEVNULL, stdout=o,
                                       stderr=e, start_new_session=os.name == "posix")
            watch = Watch(process.pid, device)
            try:
                code = process.wait(timeout)
            except subprocess.TimeoutExpired:
                kill_tree(process)
                process.wait()
                code = "timeout"
            seconds = time.monotonic() - started
        measured = {"wall_s": round(seconds, 2), **watch.stop()}
        return code, out.read_text("utf-8", "replace"), err.read_text("utf-8", "replace"), measured


def failure(code, stderr):
    lines = [line for line in stderr.splitlines() if line.strip()]
    said = [line for line in lines if line.startswith(("error:", "hint:"))]
    tail = [line for line in lines if not line.startswith(("error:", "hint:"))][-3:]
    text = " | ".join(said + tail) or "no message"
    return f"{'timed out' if code == 'timeout' else f'exit {code}'}: {excerpt(text, 400)}"


# --- the server ------------------------------------------------------------------------------------------------

class Server:
    def __init__(self, package, device=""):
        self.port, self.device = free_port(), device
        self.log = package.work / "serve.log"
        args = ["serve", "--port", str(self.port), "--no-ui"] + (["--device", device] if device else [])
        with self.log.open("ab") as log:
            self.process = subprocess.Popen([package.binary, *args], env=package.env, stdout=log, stderr=log,
                                            start_new_session=os.name == "posix")
        deadline = time.monotonic() + 60
        while True:
            try:
                self.get("/health")
                return
            except (OSError, ValueError):
                if self.process.poll() is not None or time.monotonic() > deadline:
                    self.close()
                    raise CheckFailed("multimodal serve did not start: " + excerpt(self.log.read_text()[-600:], 400))
                time.sleep(0.2)

    def request(self, path, body=None, kind="application/json", timeout=3600):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=body,
                                         headers={"Content-Type": kind} if body else {})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise CheckFailed(f"{path} answered {error.code}: {excerpt(error.read().decode('utf-8', 'replace'), 300)}")

    def get(self, path):
        return json.loads(self.request(path, timeout=30))

    def speech(self, model, text):
        return self.request("/v1/audio/speech",
                            json.dumps({"model": model, "input": text, "response_format": "wav"}).encode())

    def transcribe(self, model, path):
        edge = "check-release-boundary"
        body = (f'--{edge}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
                f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n").encode() + Path(path).read_bytes() + f"\r\n--{edge}--\r\n".encode()
        answer = self.request("/v1/audio/transcriptions", body, f"multipart/form-data; boundary={edge}")
        return json.loads(answer)["text"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                pass
        kill_tree(self.process)
        self.process.wait()


class WebSocket:
    """The little of RFC 6455 that a live session needs. Text messages are collected with their arrival times."""

    send_timeout = 60  # seconds for one message: a server that stops reading must not hang the run

    def __init__(self, port, path):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.socket.sendall((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                             f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                             "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        reply = b""
        while b"\r\n\r\n" not in reply and (data := self.socket.recv(4096)):
            reply += data
        head, _, self.buffer = reply.partition(b"\r\n\r\n")
        status = head.split(b"\r\n")[0]
        check(b" 101 " in status, f"no live session: {status!r}")
        self.socket.settimeout(self.send_timeout)  # for sending: receive() waits as long as the server is silent
        self.messages, self.closed, self.lock = [], threading.Event(), threading.Lock()
        threading.Thread(target=self.read, daemon=True).start()

    def send(self, payload, opcode=1):
        n, mask = len(payload), os.urandom(4)
        head = bytes([0x80 | opcode]) + (bytes([0x80 | n]) if n < 126 else
                                         bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else
                                         bytes([0x80 | 127]) + struct.pack(">Q", n))
        keys = (mask * (n // 4 + 1))[:n]
        hidden = (int.from_bytes(payload, "big") ^ int.from_bytes(keys, "big")).to_bytes(n, "big")
        with self.lock:
            try:
                self.socket.sendall(head + mask + hidden)
            except socket.timeout:
                raise CheckFailed(f"the server stopped reading: a message was not sent in {self.send_timeout} s") from None

    def receive(self, size):
        while len(self.buffer) < size:
            try:
                data = self.socket.recv(65536)
            except socket.timeout:
                continue
            if not data:
                raise OSError("closed")
            self.buffer += data
        data, self.buffer = self.buffer[:size], self.buffer[size:]
        return data

    def read(self):
        message = b""
        try:
            while True:
                first, second = self.receive(2)
                size = second & 127
                if size > 125:
                    size = int.from_bytes(self.receive(2 if size == 126 else 8), "big")
                payload = self.receive(size)
                opcode = first & 15
                if opcode == 8:
                    break
                if opcode == 9:
                    self.send(payload, 10)
                elif opcode in (0, 1):
                    message += payload
                    if first & 0x80:
                        self.messages.append((time.monotonic(), json.loads(message)))
                        message = b""
        except (OSError, ValueError, CheckFailed):
            pass
        self.closed.set()

    def close(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()


# --- what the package offers -----------------------------------------------------------------------------------

def listed_status(text):
    """`list --all` as {model: status}."""
    rows = [re.split(r"\s{2,}", line.strip()) for line in text.splitlines()[1:] if line.strip()]
    return {row[0]: row[-1] for row in rows}


def kind_of(manifest):
    features = manifest.get("features", {})
    if manifest["kind"] != "transcription":
        return manifest["kind"]
    if features.get("turn_detection") == "now":
        return "turn"
    if features.get("audio_classification") == "now":
        return "classify"
    if features.get("speaker_embedding") == "now":
        return "embed"
    if "now" in (features.get("diarization"), features.get("speaker_diarization")) and "transcription" not in features:
        return "diarize"
    return "asr"


def discover(package, wanted_devices):
    """Devices, models with their offered precisions per device, and the models `list` calls available."""
    server = Server(package)
    try:
        system = server.get("/v1/system")["devices"]
        found = [d["id"] for d in system]
        cards = {d["id"]: d.get("memory_gb") for d in system}
        devices, kinds = [], set()
        for device in found:  # one card of each kind
            if device.split(":")[0] not in kinds:
                kinds.add(device.split(":")[0])
                devices.append(device)
        if wanted_devices:
            devices = wanted_devices
        models = {}
        for device in devices:
            for row in server.get(f"/v1/models?device={device}")["data"]:
                model = models.setdefault(row["id"], {"gated": row.get("gated"), "default": {}, "offered": {},
                                                      "convert": set(), "bytes": {}, "memory": {}})
                offered = [p for p in row.get("precisions", []) if p.get("available") and device in row["devices"]]
                model["offered"][device] = [p["id"] for p in offered]
                model["default"][device] = row.get("default_precision")
                model["convert"].update(p["id"] for p in offered if p.get("needs_conversion"))
                model["bytes"].update({p["id"]: p.get("download_bytes", 0) for p in offered})
                model["memory"].update({(device, p["id"]): p.get("memory_gb") for p in offered})
    finally:
        server.close()
    status = listed_status(package.run(["list", "--all"])[1])
    for name, model in models.items():
        code, out, err, _ = package.run(["show", name, "--json"])
        if code != 0:
            raise SystemExit(f"show {name} --json failed: {failure(code, err)}")
        model["manifest"] = json.loads(out)
        model["kind"] = kind_of(model["manifest"])
        model["status"] = status.get(name, "missing")
        model["cards"] = cards
    return found, devices, models


def resolve_judge(models, selector):
    """Resolve model and precision aliases as the CLI does. An explicit tag wins."""
    name, colon, tag = selector.partition(":")
    if not name or (colon and not tag) or ":" in tag:
        raise SystemExit(f"invalid model selector '{selector}' for --judge")
    if name not in models:
        for model, info in models.items():
            manifest = info["manifest"]
            if name in manifest.get("aliases", []):
                return model, tag
            for precision, entry in manifest.get("precisions", {}).items():
                if name in entry.get("aliases", []):
                    return model, tag or precision
    return name, tag


# --- the model cache -------------------------------------------------------------------------------------------

def store_files(home):
    """Every file in the model cache, also through linked folders."""
    def unreadable(error):
        raise error  # a file missed here would later count as downloaded by this run

    root = Path(home) / "models"
    if not root.is_dir():
        return set()
    return {Path(folder, name) for folder, _, names in os.walk(root, onerror=unreadable, followlinks=True)
            for name in names}


def remove_downloaded(home, before, model, precision, files, keep):
    """Removes what is in the cache of one precision now and was not there before the run pulled it. Not `multimodal
    rm`, which also removes weights that the run found there, such as those of a precision it never pulled."""
    records = (f"/.refs/{model}--{precision}.json", f"/.refs/{model}--{precision}.unfinished")
    wanted = [f for f in files if f not in keep]
    ends = tuple(f"/{f}{tail}" for f in wanted for tail in ("", ".part", ".sha256", ".d.lock"))
    # A download the user had half finished stays the user's once the pull completes it.
    had = before | {path.with_suffix("") for path in before if path.suffix == ".part"}
    for path in store_files(home) - had:
        name = "/" + path.relative_to(Path(home) / "models").as_posix()
        if name.endswith(records + ends) or any(f"/{f}.d/" in name for f in wanted):  # .d: an unpacked .tar
            unlink(path)


def unlink(path, tries=20):
    """Windows refuses to delete weights that a process which is still ending has mapped: waits, then keeps them."""
    for left in reversed(range(tries)):
        try:
            return path.unlink(missing_ok=True)
        except PermissionError as error:
            if not left:
                print(f"kept {path}: {error.strerror}", flush=True)
            time.sleep(0.5 if left else 0)


# --- the checks ------------------------------------------------------------------------------------------------

def busy_workers():
    """One competitor per CPU the checker and its children can run on."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, NotImplementedError, OSError):
        return os.cpu_count() or 1


def build_sha256(binary):
    """Hash installed names and contents. A runner can change through a shared library alone."""
    cli = Path(binary).expanduser().resolve(strict=True)
    prefix = cli.parent.parent
    seen = {}

    def digest(path):
        # Packages link many runners to the same runtime files and directories.
        info = path.stat()
        key = (info.st_dev, info.st_ino) if info.st_ino else path.resolve(strict=True)
        if key in seen:
            if seen[key] is None:
                raise ValueError(f"circular package link at {path}")
            return seen[key]
        seen[key] = None
        if stat.S_ISDIR(info.st_mode):
            value = hashlib.sha256(b"dir\0")
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                value.update(child.name.encode("utf-8") + b"\0" + digest(child))
        elif stat.S_ISREG(info.st_mode):
            value = hashlib.sha256(b"file\0")
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    value.update(block)
        else:
            raise ValueError(f"unexpected package entry {path}")
        seen[key] = value.digest()
        return seen[key]

    paths = {cli}
    # The catalog, lanes and VAD data ship under share/multimodal or inside the runner tree.
    for folder in (prefix / "libexec" / "multimodal", prefix / "share" / "multimodal"):
        try:
            folder.lstat()  # a dangling link is an error, unlike an absent optional directory
        except FileNotFoundError:
            continue
        paths.add(folder)
    # bin and lib may be shared with other programs. Do not walk an entire system prefix.
    if cli.parent.name.lower() == "bin":
        for folder in (cli.parent, prefix / "lib"):
            try:
                folder.lstat()
            except FileNotFoundError:
                continue
            for path in folder.iterdir():
                name = path.name.lower()
                if (name.endswith((".dll", ".dylib")) or re.search(r"\.so(\.\d+)*$", name)
                        or (folder.name == "lib" and name in ("ggml", "dispatch", "runtime"))
                        or name.removesuffix(".exe") in ("ffmpeg", "ffprobe", "multimodal-server")):
                    paths.add(path)
    build = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.as_posix()):
        build.update(path.relative_to(prefix).as_posix().encode("utf-8") + b"\0" + digest(path))
    return build.hexdigest()


def media_args(kind, model, device, options):
    value = options.image_args if kind == "image" else options.video_args
    return shlex.split(value) if value is not None else \
        ([] if device != "cpu" else ["--size", "512x512"] if kind == "image" else
         [*([] if model.startswith("wan") else ["--size", "512x320"]), "--set", "frames=9"])


def resume_options(kind, model, device, options):
    if kind in ("image", "video"):
        return {kind + "_args": media_args(kind, model, device, options)}
    if kind == "speech":
        return {"judge": options.judge}
    return {}


def selected_history(row, options):
    names = {s.strip() for s in options.models.split(",") if s.strip()} if options.models else None
    cases = set(options.cases.split(",")) if options.cases else None
    return ((names is None or row["model"] in names or row["case"] == "two-models")
            and (cases is None or row["case"] in cases or (row["case"] == "request" and "busy-cpu" in cases))
            and (not options.device or row["device"] in options.device))


def saved_options(row):
    if "resume_options" in row:
        value = row["resume_options"]
        if not isinstance(value, dict):
            raise ValueError("invalid saved request-option identity")
        return value
    # The display-only settings string loses quoting; the command retains the actual argv.
    if row["case"] == "live":
        return {}
    command = row.get("command")
    if command:
        parts = shlex.split(command)
        if "without_offload_s" in row and parts[-2:] == ["--offload", "8GB"]:
            parts = parts[:-2]  # checker-added retry, not an original request option
        if (len(parts) >= 9 and parts[:2] == ["multimodal", "run"]
                and parts[-5] == "--device" and parts[-4] == row["device"]
                and parts[-3] == "-o" and parts[-1] == "--json"):
            suffix = Path(parts[-2]).suffix.lower()
            args = parts[3:-5]
            if suffix == ".png" and len(args) == 1 and \
                    args[0].replace("\\", "/").endswith("/upscale-input.png"):
                return {}  # upscale ignores image arguments
            if suffix in (".png", ".mp4") and len(args) >= 3 and args[1:3] == ["--seed", "42"]:
                kind = "image" if suffix == ".png" else "video"
                return {kind + "_args": args[3:]}
            if suffix in (".txt", ".json", ".verbose_json"):
                return {}

    raise ValueError(f"saved {row['case']} {row['model']} lacks request or judge provenance")


def check_resume_options(done, options):
    for row in done.values():
        if not selected_history(row, options):
            continue
        saved = saved_options(row)
        if not set(saved) <= {"image_args", "video_args", "judge"}:
            raise ValueError("invalid saved request-option identity")
        for field, old in saved.items():
            kind = field.removesuffix("_args")
            current = options.judge if field == "judge" else media_args(kind, row["model"], row["device"], options)
            if old != current:
                raise ValueError(f"saved {row['case']} {row['model']} has different {field}")


def run_history(binary, results, resume, options=None):
    """Check every saved row before even --version can overwrite the work folder's logs."""
    done = {}
    try:
        build = build_sha256(binary)
        if resume:
            try:
                stream = results.open(encoding="utf-8")
            except FileNotFoundError:
                if results.is_symlink():
                    raise
                evidence = ("report.md", "stdout.txt", "stderr.txt", "serve.log", "fixtures", "out")
                if any((results.parent / name).exists() for name in evidence):
                    raise ValueError("previous work exists without results.jsonl")
                return build, done  # first run in this work folder
            with stream:
                for line in stream:
                    if not line.endswith("\n"):
                        raise ValueError("the last saved result lacks a newline")
                    row = json.loads(line)
                    if not isinstance(row, dict) or not row.get("build_sha256"):
                        raise ValueError("a saved result has no build identity")
                    if row["build_sha256"] != build:
                        raise ValueError("the installed build differs from the saved results")
                    if row.get("result") not in ("PASS", "FAIL", "NOT RUN") or not isinstance(row.get("detail"), str):
                        raise ValueError("invalid saved result")
                    done[key_of(row)] = row
            if not done:
                raise ValueError("the saved results are empty")
            if options is not None:
                check_resume_options(done, options)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        if resume:
            raise SystemExit(f"Cannot verify --resume for {results}: {error}. Use a fresh --work directory.") from error
        raise SystemExit(f"Cannot identify the installed build: {error}") from error
    return build, done


class Checker:
    def __init__(self, package, models, options, build=None, done=None):
        self.package, self.models, self.options = package, models, options
        self.work = package.work
        self.fixtures = self.work / "fixtures"
        self.out = self.work / "out"
        self.results_path = self.work / "results.jsonl"
        self.build = build
        self.done = done if done is not None else {}
        self.label = "fixture"  # names the output files of the row that is running
        self.load = []  # the processes that keep the processor busy during a busy-cpu request
        if not options.resume:
            self.results_path.unlink(missing_ok=True)

    def record(self, case, model, precision, device, result, detail="", **measured):
        row = {"case": case, "model": model, "precision": precision, "device": device, "result": result,
               "detail": detail, "build_sha256": self.build,
               "resume_options": resume_options("speech" if case == "two-models" else
                                                self.models.get(model, {}).get("kind"), model, device, self.options),
               **measured}
        self.done[key_of(row)] = row
        with self.results_path.open("a", encoding="utf-8") as results:
            results.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{result:8} {case:11} {model}:{precision} {device}  {measured.get('wall_s', '-')} s  {excerpt(detail, 160)}",
              flush=True)

    # one CLI request; returns the parsed --json report and the measurements
    def request(self, model, precision, device, args, output, timeout=None):
        output = self.out / output
        output.unlink(missing_ok=True)
        command = ["run", f"{model}:{precision}" if precision else model, *args, "--device", device, "-o", str(output),
                   "--json"]
        code, out, err, measured = self.package.run(command, device, timeout or self.options.timeout)
        first = measured
        if code != 0 and "out of memory" in err and self.larger_than_card(model, precision, device):
            smaller = ["--offload", "8GB"]  # what the documentation says to do on a smaller card
            again = self.package.run([*command, *smaller], device, timeout or self.options.timeout)
            if "does not support --offload" not in again[2]:
                command += smaller
                code, out, err, measured = again
                measured.update(settings="--offload 8GB", without_offload_s=first["wall_s"])
        self.stop_load()  # only the request is timed under load: the judge would take it for minutes, or for ever
        measured["command"] = shlex.join(["multimodal", *command])
        if code != 0:
            if "out of memory" in err and self.larger_than_card(model, precision, device):
                raise NotRun("needs more memory than the card has, with and without --offload 8GB: " +
                             failure(code, err), measured)
            raise RequestFailed(failure(code, err), measured)
        with keeping(measured):
            report = json.loads(out.strip().splitlines()[-1])
            measured["load_s"] = round(report["timings"].get("load") or 0, 2)
            check(output.exists() and output.stat().st_size, "no output file")
        return output, measured

    def stop_load(self):
        for process in self.load:
            process.kill()
            process.wait()
        self.load = []

    def larger_than_card(self, model, precision, device):
        info = self.models[model]
        need = info["memory"].get((device, precision or info["default"].get(device)))
        card = info["cards"].get(device)
        return bool(need and card and need > card)

    def output_name(self, extension):
        return f"{self.label}.{extension}"

    def transcript(self, model, precision, device, wav, extra=(), timeout=None, name=None):
        output, measured = self.request(model, precision, device, [str(wav), *extra],
                                        name or self.output_name("txt"), timeout)
        return output.read_text("utf-8"), measured

    def judge(self, wav, device, language="en"):
        """What the judge model hears in generated speech."""
        model, tag = resolve_judge(self.models, self.options.judge)
        heard, _ = self.transcript(model, tag, device, wav, ["--language", language], name="judge.txt")
        return heard

    def make_fixtures(self, device):
        """Test recordings, spoken by a speech model of the package and checked by the judge."""
        self.fixtures.mkdir(parents=True, exist_ok=True)
        if (self.fixtures / "done").exists():
            return
        maker = next((m for m in FIXTURE_VOICES if self.models.get(m, {}).get("offered", {}).get(device)), None)
        check(maker, f"no speech model to make the test recordings on {device} ({', '.join(FIXTURE_VOICES)})")
        voice_a, voice_b = FIXTURE_VOICES[maker]

        def speak(name, text, voice, extra=()):
            output, _ = self.request(maker, "", device, [text, "--voice", voice, *extra], name + ".wav")
            check_speech_audio(output, text)
            samples, rate = read_wav(output)
            write_wav(self.fixtures / (name + ".wav"), samples, rate)
            return samples, rate

        a1, rate = speak("a1", SENTENCES[0], voice_a)
        speak("a2", SENTENCES[2], voice_a)
        b1, _ = speak("b1", SENTENCES[1], voice_b)
        b2, _ = speak("b2", SENTENCES[3], voice_b)
        a2, _ = read_wav(self.fixtures / "a2.wav")
        speak("short", " ".join(SHORT), voice_a)
        check_transcript(SHORT, self.judge(self.fixtures / "short.wav", device), LIMITS["asr_wer"])
        gap = array.array("h", [0]) * int(rate * 0.8)
        write_wav(self.fixtures / "meeting.wav", a1 + gap + b1 + gap + a2 + gap + b2, rate)
        turns, at = [], 0.0
        for speaker, clip in zip("abab", (a1, b1, a2, b2)):
            turns.append([speaker, at + len(clip) / rate / 2])
            at += (len(clip) + len(gap)) / rate
        (self.fixtures / "meeting.json").write_text(json.dumps(turns))
        # Sentence by sentence, so that the recording is long whatever the speech model does with a long text.
        long = array.array("h")
        for i, sentence in enumerate(LONG):
            long += speak(f"s{i}", sentence, voice_a)[0] + gap[:len(gap) // 2]
        write_wav(self.fixtures / "long.wav", long, rate)
        block = resample(long, rate, 16000)
        seconds = len(block) / 16000
        times = int(3660 // seconds) + 1
        write_wav(self.fixtures / "hour.wav", block * times, 16000)
        (self.fixtures / "hour.json").write_text(json.dumps(times))
        write_wav(self.fixtures / "silence.wav", array.array("h", [0]) * (16000 * 15), 16000)
        noise = random.Random(7)
        write_wav(self.fixtures / "noise.wav",
                  array.array("h", (int(noise.gauss(0, 1000)) for _ in range(16000 * 15))), 16000)
        if maker == "kokoro":
            speak("hindi", HINDI, "hf_alpha", ["--language", "hi"])
        (self.fixtures / "ref.txt").write_text(" ".join(SHORT), "utf-8")  # the words of short.wav, to clone from
        (self.fixtures / "done").write_text(maker)

    # Each returns (detail, measured) or raises CheckFailed.
    def asr_case(self, case, model, precision, device):
        hindi = model.startswith("indic")
        language = ["--language", "hi"] if model == "indic-conformer" else []
        fixtures = self.fixtures
        if hindi:
            check((fixtures / "hindi.wav").exists(), "no Hindi test recording (made with kokoro only)")

        def heard_in(name, extra=(), timeout=None):
            return self.transcript(model, precision, device, fixtures / name, [*language, *extra], timeout)

        if case in ("request", "busy-cpu"):
            name = "hindi.wav" if hindi else "short.wav"
            heard, measured = heard_in(name)
            samples, rate = read_wav(fixtures / name)
            measured["audio_s"] = round(len(samples) / rate, 1)
            with keeping(measured):
                if hindi:
                    error = cer(HINDI, heard)
                    check(error <= LIMITS["hindi_cer"], f"character error rate {error:.2f}: heard {excerpt(heard)!r}")
                    return f"CER {error:.2f}", measured
                return check_transcript(SHORT, heard, LIMITS["asr_wer"]), measured
        if case in ("silence", "noise", "silence-vad", "noise-vad"):
            vad = case.endswith("-vad")
            heard, measured = heard_in(case.split("-")[0] + ".wav", ["--set", "vad=true"] if vad else [])
            limit = LIMITS["vad_words" if vad else "silence_words"]
            with keeping(measured):
                check(len(words(heard)) <= limit, f"words from no speech ({len(words(heard))}): {excerpt(heard)!r}")
            return f"{len(words(heard))} words heard {excerpt(heard, 40)!r}", measured
        name, times = ("long.wav", 1) if case == "long" else \
            ("hour.wav", json.loads((fixtures / "hour.json").read_text()))
        samples, rate = read_wav(fixtures / name)
        heard, measured = heard_in(name, timeout=max(self.options.timeout, len(samples) / rate * 2))
        measured["audio_s"] = round(len(samples) / rate, 1)
        with keeping(measured):
            limit = LIMITS["asr_wer" if case == "long" else "asr_hour_wer"]
            return check_transcript(LONG * times, heard, limit), measured

    def speech_case(self, case, model, precision, device):
        manifest = self.models[model]["manifest"]
        sentences, language = (VIETNAMESE, "vi") if model.startswith("vieneu") else (SHORT, "en")
        cloned = case == "clone" or "tts" not in manifest["tasks"]
        if cloned and sentences is SHORT:
            sentences = CLONE_TARGET
        if case == "long-text":
            sentences, language = LONG, "en"
        text = " ".join(sentences)
        args = [text]
        if manifest.get("features", {}).get("voice_design") == "now" and "clone" not in manifest["tasks"]:
            args += ["--instructions", "A calm, warm female voice."]  # VoiceDesign speaks only from a description
        if cloned:  # a reference of 5 to 30 seconds, as the models ask
            args += ["--in", f"ref_audio={self.fixtures / 'short.wav'}"]
            if "ref_text" in manifest["inputs"]:
                args += ["--in", f"ref_text={self.fixtures / 'ref.txt'}"]
        output, measured = self.request(model, precision, device, args, self.output_name("wav"))
        with keeping(measured):
            seconds = check_speech_audio(output, text)
            measured["audio_s"] = round(seconds, 1)
            heard = self.judge(output, device, language)
            return check_transcript(sentences, heard, LIMITS["tts_wer"]), measured

    def other_case(self, case, model, precision, device):
        kind, fixtures = self.models[model]["kind"], self.fixtures
        if kind == "turn":
            output, measured = self.request(model, precision, device, [str(fixtures / "short.wav")],
                                            self.output_name("verbose_json"))
            with keeping(measured):
                segments = json.loads(output.read_text("utf-8"))["segments"]
                check(isinstance(segments, list) and len(segments) == 1, "expected one turn decision")
                probability = segments[0]["probability"]
                complete = segments[0]["complete"]
                check(type(probability) in (int, float) and 0 <= probability <= 1, "invalid turn probability")
                check(type(complete) is bool and complete == (probability > 0.5),
                      "turn decision disagrees with its probability")
            return f"turn complete {complete}, probability {probability:.3f}", measured
        if kind == "classify":
            output, measured = self.request(model, precision, device, [str(fixtures / "short.wav")], self.output_name("txt"))
            top = output.read_text("utf-8").split(";")[0].strip()
            with keeping(measured):
                check("speech" in top.lower() or "speaking" in top.lower(), f"speech was labelled {top!r}")
            return f"top label {top}", measured
        if kind == "embed":
            files = [a for name in ("a1", "a2", "b1") for a in ("--in", f"audio={fixtures / (name + '.wav')}")]
            output, measured = self.request(model, precision, device, files + ["--set", "similarity=true"],
                                            self.output_name("json"))
            with keeping(measured):
                scores = [t["similarity"] for t in json.loads(output.read_text())["transcripts"][1:]]
                check(scores[0] - scores[1] >= LIMITS["speaker_margin"], f"same voice {scores[0]:.2f}, other {scores[1]:.2f}")
            return f"same voice {scores[0]:.2f}, other {scores[1]:.2f}", measured
        if kind == "diarize":
            name = "silence.wav" if case == "silence" else "meeting.wav"
            output, measured = self.request(model, precision, device, [str(fixtures / name)], self.output_name("verbose_json"))
            with keeping(measured):
                turns = json.loads(output.read_text())["segments"]
                if case == "silence":
                    check(not turns, f"{len(turns)} speaker turns in silence")
                    return "no turns", measured
                said = {}
                for speaker, middle in json.loads((fixtures / "meeting.json").read_text()):
                    at = {t["speaker"] for t in turns if t["start"] <= middle <= t["end"]}
                    check(len(at) == 1, f"{len(at)} speakers at {middle:.1f} s")
                    said.setdefault(speaker, set()).update(at)
                check(len(said["a"]) == 1 and len(said["b"]) == 1 and said["a"] != said["b"],
                      f"two voices were told apart as {said}")
            return "two speakers, each turn right", measured
        if kind == "music":
            extra = shlex.split(self.options.music_args) if self.options.music_args is not None else []
            if "--duration" not in extra:
                extra += ["--duration", str(MUSIC_SECONDS)]
            asked = float(re.search(r"--duration (\d+(?:\.\d+)?)", " ".join(extra))[1])
            output, measured = self.request(model, precision, device, [MUSIC_PROMPT, "--seed", "42", *extra],
                                            self.output_name("wav"))
            measured["settings"] = " ".join([*extra, measured.get("settings", "")]).strip() or "model defaults"
            with keeping(measured):
                seconds = self.check_music(output, asked)
                measured["audio_s"] = round(seconds, 1)
                return f"{seconds:.1f} s of music for {asked:g} s asked", measured
        if kind == "upscale":  # a shaded red ball on white, small enough that a processor upscales it in seconds
            photo = self.out / "upscale-input.png"
            write_png(photo, 160, 120, lambda x, y: (230 - x // 4, 30, 30) if (x - 80) ** 2 + (y - 60) ** 2 < 1600
                      else (240, 240, 240))
            output, measured = self.request(model, precision, device, [str(photo)], self.output_name("png"))
            with keeping(measured):
                width, height, rows = read_png(output)
                scale = 2 if "x2" in model else 4
                detail = check_picture(width, height, rows)
                check((width, height) == (160 * scale, 120 * scale), f"{width}x{height} from 160x120")
                return detail, measured
        extra = media_args(kind, model, device, self.options)
        features = self.models[model]["manifest"].get("features", {}) if kind == "video" else {}
        sound = features.get("audio_output") == "now" and "audio=false" not in extra
        prompt = IMAGE_PROMPT if kind == "image" else VIDEO_PROMPT + (SOUND_PROMPT if sound else "")
        output, measured = self.request(model, precision, device, [prompt, "--seed", "42", *extra],
                                        self.output_name("png" if kind == "image" else "mp4"))
        measured["settings"] = " ".join([*extra, measured.get("settings", "")]).strip() or "model defaults"
        with keeping(measured):
            size = re.search(r"--size (\d+)x(\d+)", " ".join(extra))
            if kind == "image":
                width, height, rows = read_png(output)
                detail = check_picture(width, height, rows)
                check(not size or (width, height) == (int(size[1]), int(size[2])), f"asked for another size: {detail}")
                return detail, measured
            return self.check_clip(output, re.search(r"frames=(\d+)", " ".join(extra)), sound, requested=size), measured

    def check_music(self, path, asked):
        """A WAV file about as long as asked for, with sound in it and no clipping. A sanity check, not a quality score."""
        samples, rate = read_wav(path)
        check(samples, "the WAV file is empty")
        seconds = len(samples) / rate
        check(abs(seconds - asked) <= LIMITS["music_seconds"], f"{seconds:.1f} s of music for {asked:g} s asked")
        loud = (sum(s * s for s in samples) / len(samples)) ** 0.5
        check(loud > 32768 * 10 ** (LIMITS["min_dbfs"] / 20), "the music is silent")
        clipped = sum(1 for s in samples if s >= 32700 or s <= -32700) / len(samples)
        check(clipped <= LIMITS["clipped"], f"{clipped:.1%} of the samples are clipped")
        return seconds

    def check_clip(self, path, frames, sound=False, requested=None):
        """Five frames from the first to the last pass the picture check and are not one picture repeated, and the
        sound track is there when the model makes one. A sanity check, not a quality score."""
        probe = subprocess.run([self.package.ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                               check=False).stderr
        size = re.search(r"Video: .*?, (\d+)x(\d+)", probe)
        check(size, "no picture in the clip")
        width, height = int(size[1]), int(size[2])
        check(not requested or (width, height) == (int(requested[1]), int(requested[2])),
              f"asked for another size: {width}x{height}")

        def decode(*args):
            # ffmpeg can write several good frames before reporting a damaged stream.
            result = subprocess.run([self.package.ffmpeg, "-loglevel", "error", "-xerror", "-i", str(path), *args, "-"],
                                    capture_output=True, check=False)
            if result.returncode or result.stderr.strip():
                raise CheckFailed(result.stderr.decode("utf-8", "replace").strip() or f"ffmpeg exited {result.returncode}")
            return result.stdout

        raw = decode("-f", "rawvideo", "-pix_fmt", "rgb24")
        length = width * height * 3
        check(len(raw) % length == 0, "incomplete video frame")
        count = len(raw) // length
        check(count > 1 and (not frames or count == int(frames[1])), f"{count} frames")
        picked = sorted({i * (count - 1) // 4 for i in range(5)})
        for i in picked:
            rows = [raw[i * length + y * width * 3:i * length + (y + 1) * width * 3] for y in range(height)]
            try:
                detail = check_picture(width, height, rows, plain_sides=1)
            except CheckFailed as error:
                raise CheckFailed(f"frame {i + 1} of {count}: {error}") from None
        # A codec changes a still picture a little from frame to frame, so equal bytes are not the test.
        moved = max(sum(abs(a - b) > 24 for a, b in zip(raw[:length], raw[i * length:(i + 1) * length])) / length
                    for i in picked[1:])
        check(moved >= LIMITS["moved"], f"the {count} frames are one picture repeated ({moved:.3%} changes)")
        if sound:
            pcm = decode("-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le")
            check(len(pcm) % 2 == 0, "incomplete audio sample")
            samples = array.array("h", pcm)
            check(samples, "no sound track in the clip")
            loud = (sum(s * s for s in samples) / len(samples)) ** 0.5
            check(loud > 32768 * 10 ** (LIMITS["clip_dbfs"] / 20), "the sound track is silent")
            rate = re.search(r"([\d.]+) fps", probe)
            check(not rate or len(samples) / 48000 >= 0.5 * count / float(rate[1]),
                  f"{len(samples) / 48000:.2f} s of sound for {count} frames")
        return f"{count} frames{', with sound' if sound else ''}, {detail}"

    def live_case(self, model, precision, device):
        samples, rate = read_wav(self.fixtures / "long.wav")
        samples = resample(samples, rate, 16000)
        audio = array.array("f", (s / 32768 for s in samples)).tobytes()
        server = Server(self.package, device)
        watch = Watch(server.process.pid, device)
        measured = {"audio_s": round(len(samples) / 16000, 1)}
        with keeping(measured):
            started = time.monotonic()
            try:
                final, early, measured["wall_s"], sent = self.stream(server, model, precision, audio)
            finally:
                measured.setdefault("wall_s", round(time.monotonic() - started, 2))  # a failed session has a time too
                measured.update(watch.stop())
                server.close()
            check(early, "no text while the recording was still arriving")
            detail = check_transcript(LONG, final, LIMITS["asr_hour_wer"])
        return f"{detail}, final text {measured['wall_s'] - measured['audio_s']:.1f} s after the end", measured

    def stream(self, server, model, precision, audio):
        """Sends float32 16 kHz audio as fast as it is spoken. Returns the final text, timestamps of nonblank
        live updates, the seconds of the session and when the last audio left."""
        session = WebSocket(server.port, "/v1/audio/transcriptions/stream")
        session.send(json.dumps({"type": "session.config", "session": {"model": f"{model}:{precision}"}}).encode())
        started = time.monotonic()
        for at in range(0, len(audio), 32000):  # half a second
            time.sleep(max(0, started + at / 64000 - time.monotonic()))
            check(not session.closed.is_set(), f"the session closed after {at / 64000:.0f} s: {session.messages[-1:]}")
            session.send(audio[at:at + 32000], 2)
        sent = time.monotonic()
        session.send(json.dumps({"type": "input_audio.done"}).encode())
        final = None
        while final is None:
            closed = session.closed.wait(0.1)
            for _, message in list(session.messages):
                check(message.get("type") != "error", f"error event: {excerpt(json.dumps(message), 300)}")
                if message.get("type") == "transcript.text.done":
                    final = message["text"]
            check(final is not None or not closed, "the session closed without a final text")
            check(final is not None or time.monotonic() - sent < 600, "no final text 10 minutes after the end")
        seconds = round(time.monotonic() - started, 2)
        fields = {"transcript.text.delta": "delta", "transcript.text.snapshot": "text"}
        early = []
        for received, message in session.messages:
            field = fields.get(message.get("type"))
            if received < sent and field and isinstance(message.get(field), str) and message[field].strip():
                early.append(received)
        session.close()
        return final, early, seconds, sent

    def two_models_case(self, speaker, listener, device):
        server = Server(self.package, device)
        watch = Watch(server.process.pid, device)
        measured, answers, errors = {}, {}, []

        def ask(name, call):
            try:
                answers[name] = call()
            except Exception as error:  # reported as the row's failure
                errors.append(f"{name}: {error}")

        try:
            started = time.monotonic()
            text = " ".join(SHORT)
            threads = [threading.Thread(target=ask, args=("speech", lambda: server.speech(speaker, text))),
                       threading.Thread(target=ask, args=("text", lambda: server.transcribe(listener, self.fixtures / "short.wav")))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            measured["wall_s"] = round(time.monotonic() - started, 2)
            loaded = [m["id"] for m in server.get("/v1/models/loaded")["data"]]
        finally:
            measured.update(watch.stop())
            server.close()
        with keeping(measured):
            check(not errors, "; ".join(errors))
            check(len(loaded) >= 2, f"the server holds {loaded}")
            check_transcript(SHORT, answers["text"], LIMITS["asr_wer"])
            spoken = self.out / self.output_name("wav")
            spoken.write_bytes(answers["speech"])
            check_speech_audio(spoken, text)
            check_transcript(SHORT, self.judge(spoken, device), LIMITS["tts_wer"])
        return f"both answered, {', '.join(loaded)} loaded", measured

    def attempt(self, case, model, precision, device, function, *args):
        """Runs one check and records its row, with the time it took also when it failed."""
        key = (case, model, precision, device)
        if key in self.done:
            return self.done[key]
        self.label = "-".join(key).replace(":", "")
        started = time.monotonic()
        try:
            if case == "busy-cpu":
                for _ in range(busy_workers()):
                    self.load.append(subprocess.Popen([sys.executable, "-c", "while True: pass"]))
                started = time.monotonic()  # exclude load setup from the request time
            detail, measured = function(*args)
            if case == "busy-cpu":
                idle = self.done.get(("request", model, precision, device), {}).get("wall_s")
                with keeping(measured):
                    check(idle is not None, "no idle time to compare with")
                    detail += f", {measured['wall_s'] / max(0.01, idle):.1f}x the idle time"
                    check(measured["wall_s"] <= LIMITS["busy_factor"] * idle + 5, f"stalled: {detail}")
            self.record(case, model, precision, device, "PASS", detail, **measured)
        except (CheckFailed, RequestFailed) as error:
            measured = getattr(error, "measured", None) or {"wall_s": round(time.monotonic() - started, 2)}
            result = "NOT RUN" if isinstance(error, NotRun) else "FAIL"
            self.record(case, model, precision, device, result, str(error), **measured)
        except Exception as error:  # a broken output must not end the run
            self.record(case, model, precision, device, "FAIL", f"{type(error).__name__}: {error}",
                        wall_s=round(time.monotonic() - started, 2))
        finally:
            self.stop_load()
        return self.done[key]

    def run_case(self, case, model, precision, device):
        kind = self.models[model]["kind"]
        if case == "live":
            return self.attempt(case, model, precision, device, self.live_case, model, precision, device)
        function = self.asr_case if kind == "asr" else self.speech_case if kind == "speech" else self.other_case
        if case == "busy-cpu":  # its limit is against the idle time: measure that first, also with --cases busy-cpu
            self.run_case("request", model, precision, device)
        return self.attempt(case, model, precision, device, function, case, model, precision, device)

    @staticmethod
    def hard_cases(model, info, device):
        manifest, kind = info["manifest"], info["kind"]
        cpu = ["busy-cpu"] if device == "cpu" else []
        if kind == "asr":
            vad = ["silence-vad", "noise-vad"] if "vad" in manifest["params"] else []
            live = ["live"] if manifest.get("features", {}).get("live_microphone") in ("now", "partial") else []
            hindi = model.startswith("indic")  # the long recordings are English
            return ["silence", "noise", *vad] + ([] if hindi else ["long", "hour", *live]) + cpu
        if kind == "speech":
            clone = ["clone"] if {"clone", "tts"} <= set(manifest["tasks"]) else []
            return clone + ([] if model.startswith("vieneu") else ["long-text"]) + cpu
        return ["silence"] if kind == "diarize" else []


class RequestFailed(Exception):
    def __init__(self, message, measured):
        super().__init__(message)
        self.measured = measured


class NotRun(RequestFailed):
    """The request cannot run on this computer, with the error that says so."""


class keeping:
    """Attaches the measurements of a finished request to a failed check, so that the failed row keeps its time."""

    def __init__(self, measured):
        self.measured = measured

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if error is not None and not isinstance(error, RequestFailed):
            raise RequestFailed(str(error) if isinstance(error, CheckFailed) else f"{kind.__name__}: {error}",
                                self.measured) from error
        return False


def key_of(row):
    return row["case"], row["model"], row["precision"], row["device"]


# --- the run ---------------------------------------------------------------------------------------------------

def machine(devices):
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        names = [line.partition(": ")[2] for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")]
        cpu = names[0] if names else cpu
    text = f"{cpu}, {os.cpu_count()} threads"
    if hasattr(os, "sysconf"):
        text += f", {os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9:.0f} GB RAM"
    if any(d.startswith("cuda") for d in devices):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False).stdout.strip()
        text += f"; {gpu}"
    return f"{platform.system()} {platform.machine()}: {text}"


def report(rows, head, previous):
    """The pass/fail table with times, failures first."""
    count = {result: sum(r["result"] == result for r in rows) for result in ("PASS", "FAIL", "NOT RUN")}
    lines = [head, "", f"**{count['PASS']} passed, {count['FAIL']} failed, {count['NOT RUN']} not run.**", ""]
    columns = ["result", "case", "model", "precision", "device", "wall s", "load s", "audio s", "RAM GB", "GPU GB"]
    columns += ["previous s"] if previous else []
    columns += ["detail"]

    def table(selected):
        out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for r in selected:
            cells = [r["result"], r["case"], r["model"], r["precision"], r["device"],
                     r.get("wall_s"), r.get("load_s"), r.get("audio_s"), r.get("ram_gb"), r.get("gpu_gb")]
            if previous:
                old = previous.get(key_of(r), {}).get("wall_s")
                cells.append(f"{old} ({r['wall_s'] / old:.2f}x)" if old and r.get("wall_s") else old)
            settings = f" [{r['settings']}]" if r.get("settings") else ""
            cells.append(excerpt(r["detail"], 220).replace("|", "/") + settings)
            out.append("| " + " | ".join("" if c is None else str(c) for c in cells) + " |")
        return out

    failed = [r for r in rows if r["result"] == "FAIL"]
    if failed:
        lines += ["### Failures", "", *table(failed), ""]
    lines += ["### All requests", "", *table(rows), ""]
    return "\n".join(lines)


def parse(argv=None):
    cases = ("request", "silence", "noise", "silence-vad", "noise-vad", "long", "hour", "live",
             "long-text", "clone", "busy-cpu", "two-models")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", help="the installed multimodal program")
    parser.add_argument("--work", type=Path, default=Path("release-check"), help="outputs and the report go here")
    parser.add_argument("--home", type=Path, help="model cache (default: WORK/home)")
    parser.add_argument("--models", help="only these, separated by commas")
    parser.add_argument("--skip", default="", help="not these, separated by commas; they are reported as not run")
    parser.add_argument("--device", action="append", help="cpu, cuda:0, rocm:0 or metal (default: all of this computer)")
    parser.add_argument("--default-precision-only", action="store_true")
    parser.add_argument("--cases", help="only these: " + ", ".join(cases))
    parser.add_argument("--judge", default="whisper-turbo", help="the model that transcribes generated speech back")
    parser.add_argument("--image-args", help="options for image requests (default on a CPU: --size 512x512)")
    parser.add_argument("--music-args", help="options for music requests (default: --duration 10)")
    parser.add_argument("--video-args", help="options for video requests (default on a CPU: 9 frames at 512x320, Wan at its own size)")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds for one request")
    parser.add_argument("--delete-weights", action="store_true",
                        help="after a precision's checks, remove the weights this run downloaded for it")
    parser.add_argument("--baseline", type=Path, help="results.jsonl of the previous release on this computer")
    parser.add_argument("--resume", action="store_true", help="reuse WORK/results.jsonl from the same build")
    parser.add_argument("--plan", action="store_true", help="only list what would run and what it downloads")
    options = parser.parse_args(argv)
    # An empty shell variable must not turn a filtered run into a full download.
    if options.models is not None and not any(name.strip() for name in options.models.split(",")):
        parser.error("--models needs at least one model")
    if options.cases is not None:
        for case in options.cases.split(","):
            if case not in cases:
                parser.error(f"unknown case {case!r} for --cases. Choose from: {', '.join(cases)}")
    return options


def main():
    options = parse()
    work = options.work.resolve()
    if not options.plan:
        build, done = run_history(options.binary, work / "results.jsonl", options.resume, options)
    (work / "out").mkdir(parents=True, exist_ok=True)
    home = (options.home or work / "home").resolve()
    package = Package(options.binary, home, work)
    code, version, err, _ = package.run(["--version"])
    if code != 0:
        raise SystemExit(f"{package.binary} does not start: {failure(code, err)}")
    found, devices, models = discover(package, options.device)
    def model_names(flag, value):
        names = {s.strip() for s in value.split(",") if s.strip()}
        unknown = names.difference(models)
        if unknown:
            raise SystemExit(f"Unknown model for {flag}: {', '.join(sorted(unknown))}. See multimodal list --all.")
        return names

    only = model_names("--models", options.models) if options.models is not None else None
    skip = model_names("--skip", options.skip)
    cases = set(options.cases.split(",")) if options.cases else None
    judge, tag = resolve_judge(models, options.judge)
    kept = {judge, *FIXTURE_VOICES}
    kept_files = {f for m in kept & set(models) for p in models[m]["manifest"].get("precisions", {}).values()
                  for f in p.get("files", [])}
    wanted = lambda case: cases is None or case in cases

    def unavailable(name, info, precision):
        return "skipped with --skip" if name in skip else \
            "gated: its licence has to be accepted by the user" if info["gated"] else \
            "needs a conversion step before it can run" if precision in info["convert"] else None

    def selected(name, info, precision, device):
        is_default = info["default"].get(device) == precision
        if options.default_precision_only and not is_default:
            return []
        todo = ["request"] + (Checker.hard_cases(name, info, device) if is_default else [])
        return [case for case in todo if wanted(case)]

    if options.plan:
        total = 0
        saved = work / "fixtures" / "done"
        speaker = saved.read_text() if saved.is_file() else None
        for device in devices:
            maker = speaker or next((m for m in FIXTURE_VOICES if models.get(m, {}).get("offered", {}).get(device)), None)
            for name, info in models.items():
                for precision in info["offered"].get(device, []):
                    direct = ((only is None or name in only) and not unavailable(name, info, precision)
                              and selected(name, info, precision, device))
                    # Filtered runs can still need test recordings and a transcription model.
                    default = info["default"].get(device)
                    setup = (name == maker and precision == default) or (name == judge and precision == (tag or default))
                    if not direct and not setup:
                        continue
                    size = info["bytes"].get(precision, 0)
                    total += size
                    suffix = "" if direct else " (test recordings)"
                    print(name, precision, device, f"{size / 1e9:.1f} GB{suffix}")
        print(f"{total / 1e9:.1f} GB estimated; shared files are counted each time")
        return 0

    checker = Checker(package, models, options, build, done)
    # The catalog offers a model only where it runs.
    for name, info in models.items():
        runs = any(info["offered"].values())
        if wanted("request") and (only is None or name in only) and not options.device:
            if info["status"] in ("available", "gated", "convert") and not runs:
                checker.record("listing", name, "-", ",".join(devices), "FAIL",
                               f"list --all says '{info['status']}', but no precision runs on this computer")
            elif info["status"] == "other platforms" and runs:
                checker.record("listing", name, "-", ",".join(devices), "FAIL",
                               "list --all says 'other platforms', but the server offers it")

    for device in devices:
        try:
            checker.make_fixtures(device)
            break
        except (CheckFailed, RequestFailed) as error:
            checker.record("fixtures", "-", "-", device, "FAIL", str(error))
    fixtures = (checker.fixtures / "done").exists()

    def pull(name, precision, device):
        code, _, err, measured = package.run(["pull", f"{name}:{precision}", "--device", device], timeout=14400)
        if code == 3:  # a download error: once more
            code, _, err, measured = package.run(["pull", f"{name}:{precision}", "--device", device], timeout=14400)
        return code, err

    order = sorted(models, key=lambda m: (models[m]["kind"] in ("image", "video", "music"), m not in kept, m))
    for name in order if fixtures else []:
        info = models[name]
        if only is not None and name not in only:
            continue
        precisions = sorted({p for d in devices for p in info["offered"].get(d, [])})
        for precision in precisions:
            here = [d for d in devices if precision in info["offered"].get(d, [])]
            reason = unavailable(name, info, precision)
            before = None  # the cache just before this run pulls the precision: none of it is removed
            for device in here:
                todo = [c for c in selected(name, info, precision, device)
                        if (c, name, precision, device) not in checker.done]
                if not todo:
                    continue
                if reason:
                    checker.record(todo[0], name, precision, device, "NOT RUN", reason)
                    continue
                if options.delete_weights and before is None:  # not at startup: a shared --home changes during a run
                    before = store_files(home)
                code, err = pull(name, precision, device)
                if code != 0:
                    checker.record(todo[0], name, precision, device, "FAIL",  # a broken download is a fault
                                   "offered, but pull failed: " + failure(code, err))
                    continue
                for case in todo:
                    checker.run_case(case, name, precision, device)
            if before is not None and name not in kept:
                files = info["manifest"].get("precisions", {}).get(precision, {}).get("files", [])
                remove_downloaded(home, before, name, precision, files, kept_files)

    if fixtures and wanted("two-models") and (only is None or judge in only or options.judge in only):
        for device in devices:
            speaker = (checker.fixtures / "done").read_text()
            listener = f"{judge}:{tag}" if tag else judge
            key = ("two-models", f"{speaker}+{listener}", "default", device)
            if key not in checker.done and \
                    all(models.get(m, {}).get("offered", {}).get(device) for m in (speaker, judge)):
                if tag and tag not in models[judge]["offered"][device]:
                    checker.record(*key, "NOT RUN", f"{listener} is not offered on {device}")
                    continue
                for name, precision in ((speaker, models[speaker]["default"][device]),
                                        (judge, tag or models[judge]["default"][device])):
                    code, err = pull(name, precision, device)
                    if code != 0:
                        checker.record(*key, "FAIL", f"pull of {name} failed: " + failure(code, err))
                        break
                else:
                    checker.attempt(*key, checker.two_models_case, speaker, listener, device)

    previous = {}
    if options.baseline:
        previous = {key_of(row): row for row in map(json.loads, options.baseline.read_text("utf-8").splitlines())}
    rows = list(checker.done.values())
    head = (f"## {version.strip()} on {machine(devices)}\n\nDevices offered: {', '.join(found)}; checked: "
            f"{', '.join(devices)}. Each request is a new process, so wall s includes loading the model. RAM is the "
            f"peak resident memory of the process tree, mapped weights included; GPU is memory used above idle.\n\n"
            f"Limits: {', '.join(f'{k} {v}' for k, v in LIMITS.items())}.")
    (work / "report.md").write_text(report(rows, head, previous), "utf-8")
    failed = sum(r["result"] == "FAIL" for r in rows)
    print(f"\n{sum(r['result'] == 'PASS' for r in rows)} passed, {failed} failed, "
          f"{sum(r['result'] == 'NOT RUN' for r in rows)} not run. Report: {work / 'report.md'}")
    return 1 if failed or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
