"""Exercise the documented CLI errors without downloading a model."""

import json
import os

if os.name != "nt":
    import pty
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

SOME_MODELS = "this package has only some of the models. For all of them: " + (
    "irm https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1 | iex" if os.name == "nt" else
    "curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh")


def check_errors(executable, env, cases, piped=None):
    for args, code, error, hint in cases:
        result = subprocess.run(
            [str(executable), *args],
            # No piped text means no stdin at all: a speech run with no text reads a pipe.
            **({"stdin": subprocess.DEVNULL} if piped is None else {"input": piped}),
            env=env,
            cwd=env["MULTIMODAL_HOME"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        expected = f"error: {error}\nhint: {hint}\n"
        if (result.returncode, result.stdout, result.stderr) != (code, "", expected):
            raise AssertionError(
                f"multimodal {' '.join(args)}\n"
                f"Expected exit {code} and stderr:\n{expected}"
                f"Got exit {result.returncode}, stdout {result.stdout!r} and stderr:\n{result.stderr}"
            )
        print(f"PASS (exit {code}) multimodal {' '.join(args)}")


def check_signals(executable, env, args):
    """Ctrl-C and SIGTERM end a run that is still waiting for its text on an open pipe."""
    for number in (signal.SIGINT, signal.SIGTERM):
        with subprocess.Popen([str(executable), *args], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, env=env, cwd=env["MULTIMODAL_HOME"]) as process:
            try:
                # Sent more than once: one that arrives before the read starts only sets the interrupt flag.
                for _ in range(10):
                    try:
                        process.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        process.send_signal(number)
                assert process.poll() == -number, f"multimodal {' '.join(args)}: {number.name} gave {process.poll()}"
            finally:
                process.kill()
        print(f"PASS ({number.name}) multimodal {' '.join(args)}")


def main(executable, published_catalog=None, backend="cpu"):
    executable = Path(executable).resolve()
    fixture_catalog = Path(__file__).resolve().parent / "catalog"
    catalog = Path(published_catalog).resolve() if published_catalog else fixture_catalog
    ltx_manifest = "ltx-2.5-dev.json" if published_catalog else "ltx-2.5.json"
    ltx = json.loads((catalog / ltx_manifest).read_text(encoding="utf-8"))
    ltx_keys = ", ".join(sorted(ltx["params"]))
    cases = [
        (
            ["run", "qwen3-tts", "hello", "--device", "cpu"],
            2,
            "no model named 'qwen3-tts'",
            "did you mean qwen3-tts-custom or qwen3-tts-base? See: multimodal list --all",
        ),
        *(
            (["run", typed, "hello", "--device", "cpu"], 2, f"no model named '{typed}'",
             f"did you mean {name}? See: multimodal list --all")
            for typed, name in (("Qwen3-TTS-Custom", "qwen3-tts-custom"), ("qwen3-tts-cutsom", "qwen3-tts-custom"),
                                *((("Kokoro-82M", "kokoro"), ("Kitten-TTS", "kitten-tts-nano-0.8"),
                                   ("wisper", "whisper-turbo"), ("kokoro-v1.0", "kokoro")) if published_catalog else ()))
        ),
        *(
            (["run", typed, "hello", "--device", "cpu"], 2, f"no model named '{typed}'",
             "there are no chat models here; try kokoro (speech), whisper-turbo (transcripts) or flux (images). "
             "See: multimodal list --all" if published_catalog else SOME_MODELS)
            for typed in ("llama3.2", "x" * 100)
        ),
        (
            ["serve", "--models", "qwen3-tts-custom:f32"],
            2,
            "--models takes names without a precision",
            "use --models qwen3-tts-custom; a request picks the precision, as qwen3-tts-custom:f32",
        ),
    ]
    if published_catalog:
        for name in ("ltx-2.5-dev", "wan2.2-ti2v-5b"):  # refused before anything is downloaded
            keys = ", ".join(sorted(json.loads((catalog / f"{name}.json").read_text(encoding="utf-8"))["params"]))
            cases.append((["run", name, "a kite", "--device", "cpu", "--size", "4096x4096"], 1,
                          "4096x4096 is too large for an H.264 video: at this width the largest size is 4096x2304",
                          "valid --set keys: " + keys))
    if backend == "cuda":
        cases += [
            (
                ["run", "ltx-2.5:f32", "a kite", "--device", "cuda:0"],
                2,
                "ltx-2.5:f32 is not available on CUDA",
                "available here: q8_0 (default), bf16, q4_k",
            ),
            (
                ["run", "ltx-2.5", "a kite", "--device", "cuda:0", "--set", "frames=9999"],
                1,
                "--set frames=9999 is out of range (1-625) for ltx-2.5",
                "valid --set keys: " + ltx_keys,
            ),
            (
                ["run", "ltx-2.5", "a kite", "--device", "cuda:0", "--offload", "8..5GiB"],
                1,
                "invalid offload size '8..5GiB'",
                "use auto, none or a size such as 8GB",
            ),
            (
                ["run", "ltx-2.5", "a kite", "--device", "cuda:0", "--offload", "17592186044417M"],
                1,
                "invalid offload size '17592186044417M'",
                "use auto, none or a size such as 8GB",
            ),
            (
                ["run", "ltx-2.5", "a kite", "--device", "cuda:0", "--offload", "8.5GiB", "-o", "-", "--json"],
                1,
                "binary stdout cannot be combined with --json",
                "pass -o FILE to save the output",
            ),
        ]
    with tempfile.TemporaryDirectory(prefix="multimodal-cli-errors-") as temp:
        path = Path(temp)
        env = os.environ.copy()
        env.pop("HF_TOKEN", None)
        env.update(
            HF_ENDPOINT="http://127.0.0.1:1",
            MULTIMODAL_HOME=temp,
            MULTIMODAL_CATALOG_DIR=str(catalog),
            MULTIMODAL_SYSTEM_ROOT=temp,  # no GPU of this computer: its note would join the expected lines
        )
        check_errors(executable, env, cases)
        # With no arguments there is something to copy and run, not only an error. A --kitten or --only package suggests
        # only models that it has, and says how to get the others.
        kitten = path / "kitten"
        kitten.mkdir()
        for manifest in (Path(__file__).resolve().parents[2] / "models/catalog").glob("kitten-*.json"):
            shutil.copy(manifest, kitten)
        for folder, suggested in ((catalog, ["kokoro", "whisper-turbo", "flux"] if published_catalog
                                   else ["qwen3-tts-custom", "whisper"]),
                                  (kitten, ["kitten-tts", "kitten-asr-tiny"])):
            bare = subprocess.run([str(executable)], env={**env, "MULTIMODAL_CATALOG_DIR": str(folder)},
                                  capture_output=True, text=True, timeout=15, check=False)
            assert bare.returncode == 1 and re.findall(r"multimodal run (\S+) \S", bare.stderr) == suggested, bare
            assert f'multimodal run {suggested[0]} "Hello" -o hello.wav ' in bare.stderr, bare
            assert (f"hint: {SOME_MODELS}\n" in bare.stderr) == (suggested[0] != "kokoro"), bare
            assert ("images" in bare.stderr) == ("flux" in suggested), bare
        check_errors(executable, {**env, "MULTIMODAL_CATALOG_DIR": str(kitten)}, [
            *((["run", name, "hello", "--device", "cpu"], 2, f"no model named '{name}'", SOME_MODELS)
              for name in ("kokoro", "whisper-turbo", "flux")),
            (["listen", "kitten-tts-nano-0.8"], 1, "kitten-tts-nano-0.8 cannot write down a microphone",
             "use a model such as kitten-asr-tiny"),
        ])
        # A bad time limit stops a command before it loads anything.
        refused = (1, "MULTIMODAL_REQUEST_TIMEOUT must be a number of seconds from 1 to 604800",
                   "unset it for the default of four hours")
        for value in ("0", "4h", "604801"):
            check_errors(executable, {**env, "MULTIMODAL_REQUEST_TIMEOUT": value},
                         [(["run", "kokoro", "Hello"], *refused), (["serve"], *refused)])
        if published_catalog:
            (path / "blank.txt").write_text(" \t\n", encoding="utf-8")
            (path / "latin1.txt").write_bytes(b"caf\xe9 is open\n")
            (path / "wrong.png").touch()
            output = path / "missing" / "audio.wav"
            directory = path / "dir.wav"
            directory.mkdir()
            run = ["run", "kokoro"]
            blank = ("kokoro needs text to speak", "pass nonblank text or a text file after the model name")
            unsupported = "cuda" if backend != "cuda" else "rocm"
            backend_label = {"cpu": "CPU", "cuda": "CUDA", "rocm": "ROCm", "metal": "Metal"}[backend]
            unsupported_label = {"cuda": "CUDA", "rocm": "ROCm"}[unsupported]
            check_errors(executable, env, [
                (run + [" \t"], 1, *blank),
                (run + ["blank.txt"], 1, *blank),
                (run + ["latin1.txt"], 1, "kokoro needs UTF-8 text", "save or convert the text as UTF-8"),
                (run + ["Hello", "--voice", "af_heart+missing"], 1, "unknown voice 'missing' for kokoro",
                 "see voices in multimodal show kokoro"),
                (run + ["Hello", "-o", str(output)], 1, f"could not open output '{output}'",
                 "choose a writable path with -o"),
                (run + ["Hello", "-o", str(directory)], 1, f"could not write output '{directory}'",
                 "choose a writable path with -o"),
                (["run", "parakeet", "wrong.png"], 1,
                 "input 'audio' needs one of these file types: wav, mp3, flac, opus, aac, m4a, ogg, mp4, mov, webm, mkv",
                 "valid input roles: audio. See: multimodal show parakeet for accepted file types"),
                (run + ["Hello", "--device", unsupported + ":0"], 2,
                 f"{unsupported_label} is not available in this package ({backend_label} build)",
                 f"install the {unsupported} package or use --device cpu"),
                (["serve", "--device", unsupported + ":0"], 2,
                 f"{unsupported_label} is not available in this package ({backend_label} build)",
                 f"install the {unsupported} package or use --device cpu"),
                (["run", "kokoro:q8_0", "Hello", "--device", "cpu"], 2, "kokoro:q8_0 is not available on CPU",
                 "available here: f32 (default), bf16, f16, f32-multilingual, q4_k"),
            ])
            # Lists of recordings, in Kaldi's and NeMo's forms: a bad line stops the run before any model is fetched.
            (path / "bad.scp").write_text("onlyname\n", encoding="utf-8")
            (path / "bad.jsonl").write_text('\n{"offset": 1}\n', encoding="utf-8")
            (path / "late.json").write_text('{"audio_filepath": "a.wav", "offset": -1}\n', encoding="utf-8")
            (path / "empty.jsonl").write_text("\n", encoding="utf-8")
            (path / "gone.scp").write_text("talk gone.wav\n", encoding="utf-8")
            (path / "upper.SCP").write_text("onlyname\n", encoding="utf-8")
            (path / "dots.jsonl").write_text('{"audio_filepath": "a.wav", "uniq_id": ".."}\n', encoding="utf-8")
            (path / "zerobyte.jsonl").write_text('{"audio_filepath": "a\\u0000.wav"}\n', encoding="utf-8")
            scp = "write a name and a file a line, such as: talk talk.wav"
            manifest = 'write one JSON object a line, such as {"audio_filepath": "talk.wav"}'
            check_errors(executable, env, [
                (["run", "parakeet", "bad.scp"], 1, "no file on line 1 of 'bad.scp'", scp),
                (["run", "parakeet", "bad.jsonl"], 1, "no audio_filepath on line 2 of 'bad.jsonl'", manifest),
                (["run", "parakeet", "late.json"], 1, "offset is not a number of seconds on line 1 of 'late.json'",
                 manifest),
                (["run", "parakeet", "empty.jsonl"], 1, "'empty.jsonl' lists no recordings", "give one recording a line"),
                (["run", "parakeet", "gone.scp"], 1, "cannot read input file 'gone.wav'",
                 "provide an existing audio file"),
                (["run", "parakeet", "upper.SCP"], 1, "no file on line 1 of 'upper.SCP'", scp),
                (["run", "parakeet", "dots.jsonl"], 1, "a name of dots only on line 1 of 'dots.jsonl'", manifest),
                (["run", "parakeet", "zerobyte.jsonl"], 1, "a file name with a NUL character on line 1 of 'zerobyte.jsonl'", manifest),
            ])
            assert not (path / "models").exists(), "invalid input touched the model cache"
            # "-", /dev/stdin and a pipe with no text read standard input: blank input is refused, and text gets as far
            # as the output path. A single word ending in an accepted file type is a file name, not text.
            unwritable = (1, f"could not open output '{output}'", "choose a writable path with -o")
            no_output = ["-o", str(output)]
            for args in (run + ["-"], run + ["/dev/stdin"], run):
                check_errors(executable, env, [(args, 1, *blank)], piped=" \n")
                check_errors(executable, env, [(args + no_output, *unwritable)], piped="Hello\n")
            check_errors(executable, env, [
                (run + no_output, 1, *blank),
                (run + ["read notes.txt aloud"] + no_output, *unwritable),
                (run + ["nosuchfile.txt"], 1, "cannot read input file 'nosuchfile.txt'", "provide an existing file for text"),
                (run + ["NOSUCHFILE.TXT"], 1, "cannot read input file 'NOSUCHFILE.TXT'", "provide an existing file for text"),
                (["run", "parakeet", "-"], 1, "cannot read input file '-'", "provide an existing audio file"),
                (["pull", "kokoro", "-"], 1, "unknown option '-' for pull", "see: multimodal --help"),
            ])
            check_errors(executable, env, [
                (run + ["-", "--in", "text=blank.txt"], 1, "input role 'text' already has a file",
                 "valid input roles: text"),
            ], piped="Hello\n")
            with (path / "blank.txt").open("rb") as redirected:
                result = subprocess.run([executable, *run, "/dev/stdin"], stdin=redirected, capture_output=True,
                                        env=env, cwd=path, text=True, timeout=15)
                assert result.stderr == f"error: {blank[0]}\nhint: {blank[1]}\n", result
            picture = ["run", "qwen-image-2.1", "-"]
            check_errors(executable, env, [(picture, 1, "qwen-image-2.1 needs a prompt", "pipe nonblank text")],
                         piped=" \n")
            with (path / "latin1.txt").open("rb") as redirected:
                result = subprocess.run([executable, *picture], stdin=redirected, capture_output=True,
                                        env=env, cwd=path, text=True, timeout=15)
                assert result.stderr == ("error: qwen-image-2.1 needs UTF-8 text\n"
                                         "hint: save or convert the text as UTF-8\n"), result
            if os.name != "nt":
                for args in (run + ["-"], run):
                    check_signals(executable, env, args)
            assert not (path / "models").exists(), "invalid input touched the model cache"
            # A runner that this package does not build is refused before any download, as Kyutai and Mithi are in
            # the Android package (cpu_platforms). The copy names a platform no host reports.
            elsewhere = path / "elsewhere-catalog"
            elsewhere.mkdir()
            kyutai = json.loads((catalog / "kyutai.json").read_text(encoding="utf-8"))
            for precision in kyutai["precisions"].values():
                precision["cpu_platforms"] = ["ios-arm64"]
            (elsewhere / "kyutai.json").write_text(json.dumps(kyutai), encoding="utf-8")
            refused = ("runs on CPU only on ios-arm64", "see: multimodal show kyutai")
            check_errors(executable, {**env, "MULTIMODAL_CATALOG_DIR": str(elsewhere)}, [
                (["pull", "kyutai"], 2, "kyutai " + refused[0], refused[1]),
                (["pull", "kyutai:bf16"], 2, "kyutai:bf16 " + refused[0], refused[1]),
                (["run", "kyutai", "Hello", "--device", "cpu"], 2, "kyutai " + refused[0], refused[1]),
            ])
            assert not (path / "models").exists(), "a refused model touched the model cache"
            # A model for NVIDIA cards only names the card it needs. No published model is NVIDIA only on every
            # platform, so the copy lists CUDA alone.
            nvidia = path / "nvidia-catalog"
            nvidia.mkdir()
            video = json.loads((catalog / "ltx-2.5-distilled.json").read_text(encoding="utf-8"))
            for precision in video["precisions"].values():
                precision["backends"] = precision["default_on"] = ["cuda"]
                precision.pop("cpu_platforms", None)
                precision.pop("backend_platforms", None)
            (nvidia / "ltx-2.5-distilled.json").write_text(json.dumps(video), encoding="utf-8")
            check_errors(executable, {**env, "MULTIMODAL_CATALOG_DIR": str(nvidia)}, [
                (["run", "ltx-2.5-distilled:q8_0", "a kite", "--device", "cpu"], 2,
                 "ltx-2.5-distilled needs an NVIDIA GPU", "see: multimodal show ltx-2.5-distilled"),
            ])
            # --device iphone reads the catalog as the phone's package (ios-arm64) on every computer: runners that
            # ship only for other platforms, converted models and CPU-only precisions of Metal models are refused
            # before any download or phone contact.
            def manifest(name):
                return json.loads((catalog / f"{name}.json").read_text(encoding="utf-8"))

            phone_cases = []
            for name in ("kyutai", "mithi"):
                platforms = next(iter(manifest(name)["precisions"].values()))["cpu_platforms"]
                assert "ios-arm64" not in platforms, name
                for command in (["pull", name], ["run", name, "Hello"]):
                    phone_cases.append((command + ["--device", "iphone"], 2,
                                        f"{name} runs on CPU only on {', '.join(platforms)}",
                                        f"see: multimodal show {name}"))
            # Voice cloning runs on the phone's GPU at Q8_0 and Q4_K; the other precisions ran out of memory in the test app.
            phone_cases.append((["pull", "chatterbox-turbo-clone:f32", "--device", "iphone"], 2,
                                "chatterbox-turbo-clone:f32 is not available on iPhone Metal",
                                "available here: q8_0 (default), q4_k"))
            metal = [f"flux-3-image-klein:{tag}" for tag, entry in sorted(manifest("flux-3-image-klein")["precisions"].items())
                     if "metal" in entry["backends"]]
            phone_cases.append((["pull", "flux-3-image-klein:bf16", "--device", "iphone"], 2,
                                "flux-3-image-klein:bf16 does not run on the iPhone",
                                "on the iPhone flux-3-image-klein runs on the GPU: use " + " or ".join(metal)))
            converted = next(iter(manifest("minimax-h3-image")["precisions"]))
            phone_cases.append((["pull", f"minimax-h3-image:{converted}", "--device", "iphone"], 2,
                                f"minimax-h3-image:{converted} does not run on the iPhone",
                                "it is converted from its original weights on a computer and runs there: "
                                "see multimodal show minimax-h3-image"))
            check_errors(executable, env, phone_cases)

            # A desktop Metal precision says where it works and keeps the phone's alternatives.
            desktop_metal = path / "desktop-metal-catalog"
            desktop_metal.mkdir()
            clone = manifest("chatterbox-turbo-clone")
            clone_f32 = clone["precisions"]["f32"]
            clone_f32["backends"].append("metal")
            clone_f32.setdefault("backend_platforms", {})["metal"] = ["darwin-arm64"]
            (desktop_metal / "chatterbox-turbo-clone.json").write_text(json.dumps(clone), encoding="utf-8")
            check_errors(executable, {**env, "MULTIMODAL_CATALOG_DIR": str(desktop_metal)}, [
                (command + ["--device", "iphone"], 2,
                 "chatterbox-turbo-clone:f32 requires Metal on macOS (Apple silicon) (selected iPhone Metal)",
                 "available here: q8_0 (default), q4_k")
                for command in (["pull", "chatterbox-turbo-clone:f32"],
                                ["run", "chatterbox-turbo-clone:f32", "Hello"])
            ])
            assert not (path / "models").exists(), "a model refused on the iPhone touched the model cache"
            # The Qwen3-TTS runner renders at speed 1.0 only, so the catalog offers no speed and the CLI refuses it
            # before loading the model, on every platform.
            qwen_keys = {
                name: ", ".join(sorted(json.loads((catalog / f"{name}.json").read_text(encoding="utf-8"))["params"]))
                for name in ("qwen3-tts-custom", "qwen3-tts-base")
            }
            check_errors(executable, env, [
                (["run", "qwen3-tts-custom", "Hello", "--speed", "1.5", "--device", "cpu"], 1,
                 "--speed is not supported by qwen3-tts-custom", "valid --set keys: " + qwen_keys["qwen3-tts-custom"]),
                (["run", "qwen3-tts-base", "Hello", "--set", "speed=1.5", "--device", "cpu"], 1,
                 "--set key 'speed' is not supported by qwen3-tts-base", "valid --set keys: " + qwen_keys["qwen3-tts-base"]),
            ])
            assert not (path / "models").exists(), "a refused speed touched the model cache"
            if os.name != "nt":
                master, slave = pty.openpty()
                try:
                    result = subprocess.run([executable, *run, "Hello", "-o", "-"], stdout=slave, stderr=subprocess.PIPE,
                                            env=env, cwd=path, text=True, timeout=20)
                    assert result.returncode == 1 and result.stderr == (
                        "error: refusing to write binary output to a terminal\nhint: redirect stdout or use -o FILE\n"
                    ), result
                finally:
                    os.close(slave)
                    os.close(master)
            ffmpeg = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
            missing_ffmpeg = path / ffmpeg
            env["MULTIMODAL_FFMPEG"] = str(missing_ffmpeg)
            check_errors(executable, env, [
                (
                    ["run", "kokoro", "hello", "--device", "cpu", "-o", "spoken.mp3"],
                    5,
                    f"ffmpeg was not found at {missing_ffmpeg}",
                    "install FFmpeg or set MULTIMODAL_FFMPEG to an executable path",
                ),
            ])


if __name__ == "__main__":
    main(*sys.argv[1:])
