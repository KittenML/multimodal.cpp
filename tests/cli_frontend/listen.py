"""`multimodal listen` writes down what a microphone hears, turn by turn, and stops cleanly on Ctrl-C. A script
stands in for FFmpeg, and the stub model for a speech recognition model."""
from array import array
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_stream_times import voice

# Gives the recording as a microphone would, then goes on with silence until it is told to stop, if it is to.
FFMPEG = """#!{python}
import os, select, sys, time
args = sys.argv[1:]
if "-sources" in args:  # --list-mics on Linux
    print("Auto-detected sources for " + args[-1] + ":")
    if os.environ.get("NO_SERVER") and args[-1] == "pulse":
        sys.exit(print("Cannot list sources: Generic error in an external library"))
    if args[-1] == "pulse":
        print("  alsa_output.card.monitor [Monitor of Card] (none)")
        if not os.environ.get("NO_MIC"):
            print("* alsa_input.card [Card Microphone] (none)")
    else:
        print("* default [Default] (none)")
        print("  sysdefault:CARD=Card [Default Audio Device] (none)")
    sys.exit()
if "-list_devices" in args:  # --list-mics on macOS: FFmpeg ends with an error when all is well
    say = lambda text: print("[AVFoundation indev @ 0x1] " + text, file=sys.stderr)
    say("AVFoundation video devices:")
    say("[0] Capture screen 0")
    say("AVFoundation audio devices:")
    if not os.environ.get("NO_MIC"):
        say("[0] Card Microphone")
    sys.exit("[in#0 @ 0x2] Error opening input: Input/output error")
source = args[args.index("-i") + 1]
if source.endswith("missing") or ("pulse" in args and source == "default"):  # no sound server: ALSA is next
    sys.exit("No such device")
assert args[-1] == "pipe:1" and args[args.index("-ar", args.index("-i")) + 1] == "16000", args
with open({sound!r}, "rb") as file:
    sound = file.read()
for at in range(0, len(sound), 6401):  # pieces that cut a sample in two
    sys.stdout.buffer.write(sound[at:at + 6401])
    sys.stdout.flush()
while os.environ.get("ENDLESS"):
    if select.select([0], [], [], 0.1)[0] and os.read(0, 1) == b"q":
        break
    sys.stdout.buffer.write(bytes(6400))
    sys.stdout.flush()
"""

MODEL = {"schema": "multimodal.model.v1", "aliases": [], "kind": "transcription", "runner": "stub",
         "server_model": "stub-asr", "license": "MIT", "tasks": ["transcribe"],
         "inputs": {"audio": {"types": ["wav"], "main": True, "required": True, "server": "file"}},
         "params": {"language": {"type": "string", "default": "hi", "server": "language"},
                    "prompt": {"type": "string", "server": "prompt"},
                    "vad": {"type": "bool", "default": False, "server": "vad"},
                    "vad_threshold": {"type": "float", "min": 0, "max": 1, "server": "vad_threshold"}},
         "outputs": {"formats": ["json"], "default": "json"}, "route": "/v1/audio/transcriptions",
         "precisions": {"f32": {"backends": ["cpu"], "default_on": ["cpu"], "files": [], "memory_gb": 1,
                                "server_config": {"plugin": "stub-asr"}}}}


def main(cli, server):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        speech = [sample / 32768 for sample in voice(2)]
        (root / "sound").write_bytes(array("f", [0] * 48000 + speech + [0] * 80000 + speech + [0] * 32000).tobytes())
        (root / "ffmpeg").write_text(FFMPEG.format(python=sys.executable, sound=str(root / "sound")))
        (root / "ffmpeg").chmod(0o755)
        (root / "catalog").mkdir()
        # A diarizer hears the whole session as one and has no setting for silence.
        diarizer = {**MODEL, "params": {"prompt": {"type": "string", "default": "speakers", "server": "prompt"}}, "precisions": {
            "f32": {**MODEL["precisions"]["f32"], "server_config": {"plugin": "stub-asr", "options": {"max_audio_s": 0}}}}}
        labelled = {**MODEL, "params": {**MODEL["params"], "diarizer": {"type": "enum", "values": ["speakers", "broken"],
                                                                      "server": "diarizer"}}}
        broken = {**diarizer, "precisions": {"f32": {**diarizer["precisions"]["f32"], "server_config": {"plugin": "none"}}}}
        for name, live, model in (("live", "now", labelled), ("whole", "planned", MODEL), ("speakers", "now", diarizer),
                                  ("broken", "now", broken)):
            model["precisions"]["f32"].update(backends=["cpu", "cuda"], default_on=["cpu", "cuda"])
            (root / "catalog" / f"{name}.json").write_text(json.dumps(
                {**model, "id": name, "name": name, "features": {"live_microphone": live, "live_speakers": "now"}}))
        env = dict(os.environ, MULTIMODAL_HOME=str(root / "home"), MULTIMODAL_CATALOG_DIR=str(root / "catalog"),
                   MULTIMODAL_RUNNER_DIR=str(Path(server).parent), MULTIMODAL_FFMPEG=str(root / "ffmpeg"))
        env.pop("MULTIMODAL_MIC_FILE", None)
        turns = [f"stub transcript: {n} samples at 16000 Hz" for n in (45568, 45056)]

        def listen(*args, code=0, model="live", card="cpu"):
            done = subprocess.run([cli, "listen", model, "--device", card, *args], env=env, capture_output=True,
                                  text=True, timeout=20)
            assert done.returncode == code, (done.returncode, done.stdout, done.stderr)
            return done

        heard = listen()
        assert heard.stdout.splitlines() == turns and "listening" in heard.stderr, heard
        assert listen("--set", "vad_threshold=0.5").stdout.splitlines() == turns
        assert listen("--quiet").stderr == ""
        # A model that must be told the language gets the one of its catalog entry, as with `run`.
        assert set(listen("--set", "prompt=language").stdout.splitlines()) == {"hi"}
        # Without turns the model hears all of it, silence and all, and a line ends where one of its parts does.
        parts = [f"stub transcript: {n} samples at 16000 Hz" for n in (160000, 67200)]
        assert listen("--set", "vad=false").stdout.splitlines() == parts
        events = [json.loads(line) for line in listen("--json").stdout.splitlines()]
        assert [e["text"] for e in events if e["type"] == "transcript.text.turn"] == turns, events
        assert events[-1]["type"] == "transcript.text.done", events
        # Who speaks when comes as `run` writes it, a turn when it has ended.
        assert listen("--set", "prompt=speakers", model="speakers").stdout == (
            "1\n00:00:00,000 --> 00:00:01,500\nspeaker_0\n\n2\n00:00:01,250 --> 00:01:02,500\nspeaker_1\n\n")
        # With eight names given, a ninth voice would get one of them.
        full = "note     8 speakers are the most that can be told apart; any other voice gets one of these names"
        assert [full in listen("--set", f"prompt={who}", model="speakers").stderr for who in ("speakers", "crowd")] == [False, True]
        # On a graphics card a diarizer hears the same, and each part of the words comes with its speaker.
        named = lambda *args, **more: listen("--set", "prompt=words", "--set", "diarizer=speakers", *args, **more)
        assert "need an NVIDIA or AMD graphics card" in named(code=1).stderr
        if sys.platform == "linux":  # a script stands in for nvidia-smi
            (root / "nvidia-smi").write_text("""#!/bin/sh
case "$1" in --query-gpu=compute_cap) echo 8.9 ;; *) echo "20000, 24576" ;; esac""")
            (root / "nvidia-smi").chmod(0o755)
            env.update(MULTIMODAL_TEST_BACKEND="cuda", PATH=str(root) + os.pathsep + env["PATH"])
            said = named(card="cuda:0").stdout.splitlines()
            assert said == ["speaker_1: " + turn for turn in turns], said
            events = [json.loads(line) for line in named("--json", card="cuda:0").stdout.splitlines()]
            assert [part["speaker"] for part in events[-1]["segments"]] == ["speaker_1", "speaker_1"], events[-1]
            # A diarizer that cannot be loaded, as on a full card, takes no words with it.
            alone = listen("--set", "prompt=words", "--set", "diarizer=broken", card="cuda:0")
            assert alone.stdout.splitlines() == turns and "the words come without speakers: " in alone.stderr, alone
            del env["MULTIMODAL_TEST_BACKEND"]
        # An engine that fails after it has the sound says why.
        failed = listen("--set", "prompt=break", code=5).stderr
        assert "error: the stub engine stopped at 100%20 of its limit" in failed, failed
        assert "No such device" in listen("--mic", "missing", code=5).stderr
        assert "cannot write down a microphone" in listen(code=1, model="whole").stderr

        def mics(code=0, **more):
            done = subprocess.run([cli, "listen", "--list-mics"], env=dict(env, **more), capture_output=True,
                                  text=True, timeout=20)
            assert done.returncode == code, (done.returncode, done.stdout, done.stderr)
            return done.stdout if code == 0 else done.stderr

        if sys.platform == "darwin":
            assert mics() == "Microphones, for --mic NUMBER or NAME:\n  0  Card Microphone\n"
        else:
            assert mics() == "Microphones, for --mic NAME:\n  alsa_input.card  Card Microphone  (default)\n"
            assert mics(NO_SERVER="1") == "Microphones, for --mic NAME:\n  alsa:sysdefault:CARD=Card\n"
        assert "no microphone was found" in mics(code=5, NO_MIC="1")

        # Ctrl-C in a terminal signals the whole group. A signal to the CLI alone tells FFmpeg to stop with "q".
        env["ENDLESS"] = "1"
        for interrupt in (os.killpg, os.kill):
            process = subprocess.Popen([cli, "listen", "live", "--device", "cpu"], env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                first = [process.stdout.readline(), process.stdout.readline()]  # each comes while it still listens
                assert first == [turn + "\n" for turn in turns] and process.poll() is None, first
                interrupt(process.pid, signal.SIGINT)
                rest, errors = process.communicate(timeout=10)
                assert (process.returncode, rest) == (0, ""), (process.returncode, rest, errors)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
    print("PASS listen: turns, vad off, events, speakers, a missing microphone, Ctrl-C")


if __name__ == "__main__":
    main(*sys.argv[1:])
