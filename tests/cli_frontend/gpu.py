"""Verify GPU architecture checks and memory warnings with fake CUDA and HIP probes."""

import json
import os
import platform
if os.name != "nt":
    import pty
    import select
    import signal
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def command(path, script):
    path.write_text("#!/bin/sh\n" + script, encoding="ascii")
    path.chmod(0o700)


def nvidia_smi(path, *cards):
    """A stand-in that lists these cards, each as (compute capability, MiB free, MiB in all), and notes what it is asked."""
    kinds = "\\n".join(kind for kind, _, _ in cards)
    rows = "\\n".join(f"GPU-{slot}, {free}, {total}, GPU" for slot, (_, free, total) in enumerate(cards))
    command(path, f"""echo "$1" >> "$0.asked"
case "$1" in
    --query-gpu=compute_cap) printf '{kinds}\\n' ;;
    --query-gpu=uuid,memory.free,memory.total,name) printf '{rows}\\n' ;;
    *) exit 1 ;;
esac
""")


@contextmanager
def reject_downloads():
    # These tests need an immediate final download error after architecture/memory
    # admission. A refused connection now triggers the normal network retry policy.
    class Reject(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_GET

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Reject) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def cpu_for_missing_precisions(root, catalog, env, check, gpu, binary):
    """With no --device, the CPU takes what the first GPU cannot run, if main memory holds it. It says so before the download."""
    old, missing = "runs on the CPU: this GPU cannot run it", f"runs on the CPU: it has no {gpu} version"
    started = "could not download '"
    for verb in (["pull"], ["run", "Hello"]):  # not `command`, the stand-in writer used below
        for model, note in (("vieneu", f"vieneu-v3-turbo:int8 {old}"), ("vieneu:bf16", f"vieneu-v3-turbo:bf16 {old}"),
                            ("vieneu:int8", f"vieneu-v3-turbo:int8 {missing}")):
            check([verb[0], model, *verb[1:]], 3, started, note=note)
    # Every GPU can run Parakeet, in its other precisions. Naming the GPU still refuses.
    check(["pull", "parakeet:bf16"], 3, started, note=f"parakeet:bf16 {missing}")
    check(["pull", "parakeet:q8_0"], 3, started)
    refused = f"parakeet:bf16 is not available on {gpu}"
    check(["pull", "parakeet:bf16", "--device", gpu.lower()], 2, refused)
    if gpu == "CUDA":  # too large for the main memory that main() gives this test
        for precision in ("f32", "f16"):
            check(["pull", f"ltx-2.5:{precision}"], 2, f"ltx-2.5:{precision} is not available on CUDA",
                  "available here: q8_0 (default), bf16, q4_k")

    def catalog_with(name, change):
        folder = root / name
        folder.mkdir()
        for model in ("vieneu-v3-turbo", "parakeet"):
            manifest = json.loads((catalog / f"{model}.json").read_text())
            change(manifest["precisions"])
            (folder / f"{model}.json").write_text(json.dumps(manifest))
        env["MULTIMODAL_CATALOG_DIR"] = str(folder)

    @contextmanager
    def running_router():
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        client = build_opener(ProxyHandler({}))
        server = subprocess.Popen([binary, "serve", "--port", str(port), "--no-ui"], env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    with client.open(f"{base}/v1/models", timeout=5) as reply:
                        models = json.load(reply)["data"]
                    break
                except URLError:
                    time.sleep(0.1)
            else:
                raise AssertionError("Test router did not become ready")
            yield client, base, models
        finally:
            server.terminate()
            server.wait()

    def listed(model):
        """This model's precisions as `serve` lists them: {precision: (available, its own device)}."""
        with running_router() as (_, _, models):
            entry = next(entry for entry in models if entry["id"] == model)
            return {one["id"]: (one["available"], one.get("device")) for one in entry["precisions"]}

    # A GPU that runs VieNeu: only the precision that it lacks goes to the CPU.
    def capable(precisions):
        if "int8" in precisions:
            precisions["bf16"].pop("cuda_min_compute_capability", None)
            precisions["bf16"].pop("cuda_min_compute_capability_by_platform", None)
            precisions["bf16"].pop("rocm_gfx", None)
    catalog_with("capable", capable)
    check(["pull", "vieneu"], 3, started)
    check(["pull", "vieneu:bf16"], 3, started)
    check(["pull", "vieneu:int8"], 3, started, note=f"vieneu-v3-turbo:int8 {missing}")
    assert listed("vieneu-v3-turbo") == {"bf16": (True, None), "int8": (True, "cpu")}
    assert listed("parakeet")["bf16"] == (True, "cpu") and listed("parakeet")["q8_0"] == (True, None)

    # Too little free memory for a precision that the catalog keeps off such a GPU: the CPU takes it, unless it is named.
    if gpu == "CUDA":  # the stand-in's first card has about 15 GB free
        def short(precisions):
            if "q8_0" in precisions:
                precisions["q8_0"]["cpu_if_gpu_memory_short"] = [f"linux-{platform.machine().replace('aarch64', 'arm64')}"]
                precisions["q8_0"]["memory_by_backend"] = {
                    backend: {"memory_gb": gb, "memory_gb_source": "measured"} for backend, gb in (("cpu", 1), ("cuda", 20))}
        catalog_with("short", short)
        check(["pull", "parakeet"], 3, started,
              note="parakeet:q8_0 runs on the CPU: this GPU does not have enough free memory for it")
        named = subprocess.run([binary, "pull", "parakeet", "--device", "cuda"], env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=10)
        assert named.returncode == 3 and "runs on the CPU" not in named.stderr, named

    # More memory than this computer has: refused, as with --device, and not offered by the server.
    def huge(precisions):
        for precision in precisions.values():
            precision["memory_gb"] = 1e6
            precision.pop("memory_by_backend", None)
    catalog_with("huge", huge)
    check(["pull", "parakeet:bf16"], 2, refused, "available here: q8_0 (default), f16, f32, q4_k")
    check(["pull", "vieneu:int8"], 2, f"vieneu:int8 is not available on {gpu}", "available here: bf16 (default)")
    check(["pull", "vieneu"], 2, f"vieneu:bf16 requires {gpu}")
    assert listed("parakeet")["bf16"] == (False, None)

    # A CPU-only diffusion precision can fit with an explicitly selected smaller encoder.
    image_catalog = root / "encoder-fallback"
    image_catalog.mkdir()
    model = json.loads((catalog / "z-image-turbo.json").read_text())
    precision = model["precisions"]["q4_k"]
    precision.update(backends=["cpu"], memory_gb=1e6)
    precision.pop("backend_platforms", None)
    precision.pop("memory_by_backend", None)
    model["text_encoders"]["bf16"]["memory_gb"] = 1e6
    model["text_encoders"]["q4_k"]["memory_gb"] = 1.0
    (image_catalog / "z-image-turbo.json").write_text(json.dumps(model))
    env["MULTIMODAL_CATALOG_DIR"] = str(image_catalog)
    runner_root = root / "encoder-runners"
    runner = runner_root / "image" / "multimodal-server"
    runner.parent.mkdir(parents=True)
    command(runner, 'touch "$0.launched"\nexit 1\n')
    old_runner_dir = env.get("MULTIMODAL_RUNNER_DIR")
    env["MULTIMODAL_RUNNER_DIR"] = str(runner_root)
    label = "z-image-turbo:q4_k"
    check(["pull", label], 2, f"{label} is not available on {gpu}")
    check(["pull", label, "--text-encoder", "q4_k"], 3, started, note=f"{label} {missing}")
    check(["run", label, "A kite", "--text-encoder", "q4_k"], 3, started, note=f"{label} {missing}")
    check(["pull", label, "--text-encoder", "q4_k", "--device", gpu.lower()], 2,
          f"{label} is not available on {gpu}")
    with running_router() as (client, base, _):
        for data, expected in (({"model": label}, 400), ({"model": label, "text_encoder": "q4_k"}, 202)):
            request = Request(f"{base}/v1/models/pull", json.dumps(data).encode(),
                              {"Content-Type": "application/json"})
            before = time.monotonic()
            try:
                response = client.open(request, timeout=5)
            except HTTPError as error:
                response = error
            with response:
                assert response.status == expected, (data, response.status)
                reply = json.load(response)
            if expected == 202:
                assert reply["model"] == f"{label}+q4_k", reply
            else:
                assert reply["error"]["code"] == "precision_unavailable", reply
            print(f"PASS (HTTP {expected}, {time.monotonic() - before:.3f} s) pull {data}")
    assert not runner.with_suffix(".launched").exists(), "admission fixture started a runner"
    if old_runner_dir is None:
        del env["MULTIMODAL_RUNNER_DIR"]
    else:
        env["MULTIMODAL_RUNNER_DIR"] = old_runner_dir
    env["MULTIMODAL_CATALOG_DIR"] = str(catalog)


def main(binary, catalog, hip, backend="cpu"):
    binary = Path(binary).resolve()
    catalog = Path(catalog).resolve()
    hip = Path(hip).resolve()
    with tempfile.TemporaryDirectory(prefix="multimodal-gpu-") as temp, reject_downloads() as endpoint:
        root = Path(temp)
        nvidia_smi(root / "nvidia-smi", ("7.5", 15258, 16380), ("8.9", 24576, 24576))
        command(
            root / "rocminfo",
            "printf 'Name: AMD CPU\\nName: gfx1030\\nName: gfx1102:sramecc+:xnack-\\n"
            "Name: gfx1200\\nName: gfx1201\\n'\n",
        )
        env = dict(
            os.environ,
            MULTIMODAL_CATALOG_DIR=str(catalog),
            MULTIMODAL_HOME=str(root / "cache"),
            HF_ENDPOINT=endpoint,
            HF_TOKEN_PATH=str(root / "no-token"),
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
            PATH=str(root) + os.pathsep + os.environ.get("PATH", ""),
            LD_LIBRARY_PATH=str(hip.parent),
            MULTIMODAL_TEST_CUDA_ORDER="GPU-0,GPU-1",
            MULTIMODAL_SYSTEM_ROOT=str(root / "system"),  # this computer's own GPUs are not looked at
        )
        env.pop("HF_TOKEN", None)
        memory = root / "system/sys/fs/cgroup/memory.max"  # main memory: the same on every computer
        memory.parent.mkdir(parents=True)
        memory.write_text(f"{8 << 30}\n")

        def check(args, code, message, hint=None, warning=None, note=None):
            started = time.monotonic()
            result = subprocess.run([binary, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                    timeout=10)
            elapsed = time.monotonic() - started
            assert result.returncode == code, (args, result)
            assert f"error: {message}" in result.stderr, (args, result)
            if hint:
                assert f"hint: {hint}\n" in result.stderr, (args, result)
            warnings = [line for line in result.stderr.splitlines() if line.startswith("warning:")]
            assert warnings == ([f"warning: {warning}"] if warning else []), (args, result)
            notes = [line for line in result.stderr.splitlines() if line.startswith("note ")]
            assert notes == ([f"note     {note}"] if note else []), (args, result)
            print(f"PASS (exit {code}, {elapsed:.3f} s) multimodal {' '.join(args)}")

        for unsupported, label in (("cuda", "CUDA"), ("rocm", "ROCm"), ("metal", "Metal")):
            if backend != unsupported:
                device = unsupported if unsupported == "metal" else unsupported + ":0"
                check(["run", "kokoro", "Hello", "--device", device], 2,
                      f"{label} is not available in this package")
        assert not (root / "cache" / "models").exists(), "device validation created a download cache"

        if backend == "cuda":
            check(
                ["run", "vieneu", "hello", "--device", "cuda:0"],
                2,
                "vieneu:bf16 requires CUDA compute capability 8.0+; cuda:0 has 7.5",
                "try vieneu:bf16 --device cuda:1 or vieneu:int8 --device cpu",
            )
            # A shared pack may have distinct architecture floors in the Linux and Windows packages.
            scoped_catalog = root / "platform-catalog"
            scoped_catalog.mkdir()
            model_path = catalog / "vieneu-v3-turbo.json"
            model = json.loads(model_path.read_text())
            bf16 = model["precisions"]["bf16"]
            bf16["backend_platforms"]["cuda"] = ["linux-x86_64", "windows"]
            bf16["cuda_min_compute_capability_by_platform"] = {"linux-x86_64": [8, 9], "windows": [7, 5]}
            (scoped_catalog / model_path.name).write_text(json.dumps(model))
            env["MULTIMODAL_CATALOG_DIR"] = str(scoped_catalog)
            check(["run", "vieneu", "hello", "--device", "cuda:0"], 2,
                  "vieneu:bf16 requires CUDA compute capability 8.9+; cuda:0 has 7.5",
                  "try vieneu:bf16 --device cuda:1 or vieneu:int8 --device cpu")
            check(["run", "vieneu", "--device", "cuda:1"], 1, "vieneu-v3-turbo needs text to speak")
            # A platform default tested up to some GPU gives way to the general default on a newer one.
            model_path = catalog / "kitten-tts-2-gguf.json"
            model = json.loads(model_path.read_text())
            ternary = model["precisions"]["ternary"]
            for newest, expected in (([8, 9], "KittenTTS-2-GGUF/ternary/"), ([8, 6], "kitten-tts-2-q8_0.gguf")):
                ternary["cuda_default_max_compute_capability_by_platform"] = {"linux-x86_64": newest}
                (scoped_catalog / model_path.name).write_text(json.dumps(model))
                result = subprocess.run([binary, "pull", "kitten-tts-2-gguf", "--device", "cuda:1"],
                                        env=dict(env, MULTIMODAL_HOME=str(root / "ceiling-cache")),
                                        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
                assert expected in result.stderr, (newest, result)
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
        elif backend == "rocm":
            check(
                ["pull", "vieneu:bf16", "--device", "rocm:0"],
                2,
                "vieneu:bf16 requires ROCm GPU architecture gfx1100 or gfx1101 or gfx1102 or gfx1103 or "
                "gfx1150 or gfx1151 or gfx1200 or gfx1201; rocm:0 has gfx1030",
                "try vieneu:bf16 --device rocm:1 or vieneu:int8 --device cpu",  # rocm:1 is new enough
            )
            # A model for NVIDIA cards only names the card it needs, also where the device falls back to the CPU.
            # No published model is NVIDIA only on every platform, so the copy lists CUDA alone.
            nvidia = root / "nvidia-catalog"
            nvidia.mkdir()
            video = json.loads((catalog / "ltx-2.5-distilled.json").read_text())
            for precision in video["precisions"].values():
                precision["backends"] = precision["default_on"] = ["cuda"]
                precision.pop("cpu_platforms", None)
                precision.pop("backend_platforms", None)
            (nvidia / "ltx-2.5-distilled.json").write_text(json.dumps(video))
            env["MULTIMODAL_CATALOG_DIR"] = str(nvidia)
            for args in (["pull", "ltx-2.5-distilled"], ["run", "ltx-2.5-distilled", "a kite", "--device", "rocm:1"]):
                check(args, 2, "ltx-2.5-distilled needs an NVIDIA GPU", "see: multimodal show ltx-2.5-distilled")
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
        if backend in ("cuda", "rocm"):
            device = backend + ":1"
            check(["run", "vieneu", "--device", device], 1, "vieneu-v3-turbo needs text to speak")
            assert not (root / "cache" / "models").exists(), "architecture gate created a download cache"
            check(
                ["run", "ltx-2.5:q8_0", "a kite", "--device", device],
                3,
                "could not download '",
                warning="ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB free (try ltx-2.5:q4_k or --offload 8GB)",
            )
            # LTX streams its weights by default, so `pull` does not judge the card by the estimate.
            check(["pull", "ltx-2.5:q8_0", "--device", device], 3, "could not download '")
            # Without that setting `pull` counts the whole card: 24 GB on cuda:1, and 48 GB on the HIP stand-in.
            resident = root / "resident-catalog"
            resident.mkdir()
            video = json.loads((catalog / "ltx-2.5-dev.json").read_text())
            for precision in video["precisions"].values():
                options = precision["server_config"]["options"]
                options["dit_offload"] = options["mapped_weights"] = False
            (resident / "ltx-2.5-dev.json").write_text(json.dumps(video))
            env["MULTIMODAL_CATALOG_DIR"] = str(resident)
            check(
                ["pull", "ltx-2.5:q8_0", "--device", device],
                3,
                "could not download '",
                warning="ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB (try ltx-2.5:q4_k or --offload 8GB)"
                if backend == "cuda" else None,
            )
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
            cpu_for_missing_precisions(root, catalog, env, check, "CUDA" if backend == "cuda" else "ROCm", binary)
        if backend == "cuda":
            # A model whose runner has nothing to offload is not told to use --offload.
            full = root / "full-catalog"
            full.mkdir()
            speech = json.loads((catalog / "chatterbox-turbo-clone.json").read_text())
            for precision in speech["precisions"].values():
                precision["memory_by_backend"]["cuda"]["memory_gb"] = 100
            (full / "chatterbox-turbo-clone.json").write_text(json.dumps(speech))
            env["MULTIMODAL_CATALOG_DIR"] = str(full)
            check(["pull", "chatterbox-turbo-clone", "--device", "cuda:1"], 3, "could not download '",
                  warning="chatterbox-turbo-clone:f32 needs about 110 GB and this GPU has 26 GB")
            env["MULTIMODAL_CATALOG_DIR"] = str(catalog)
            # MiniMax-H3 streams by default on CUDA: its 24 GB estimate says nothing about a 16 GB card. It is converted,
            # so `pull` prints the command and downloads nothing.
            result = subprocess.run([binary, "pull", "minimax-h3-image", "--device", "cuda:0"], env=env,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
            assert result.returncode == 0 and "warning:" not in result.stderr, result
        if backend == "rocm":
            for device in ("rocm:2", "rocm:3"):
                check(["pull", "vieneu:bf16", "--device", device], 3, "could not download '")
        if backend == "cuda":
            check(
                ["run", "flux:bf16", "a kite", "--device", "cuda:0"],
                3,
                "could not download '",
            )
            check(
                ["run", "wan2.2-ti2v-5b", "A red kite sways over a grassy field", "--device", "cuda:0",
                 "--size", "512x320", "--set", "frames=9", "--set", "fps=24", "--set", "flow_shift=3",
                 "--steps", "20", "--seed", "42", "-o", str(root / "kite.mp4")],
                3,
                "could not download '",
                warning="wan2.2-ti2v-5b:mixed needs about 24 GB and this GPU has 16 GB free (try wan2.2-ti2v-5b:q4_k or --offload 8GB)",
            )

        hidden_gpu(root, catalog, env, check, binary)
        # Last: these download, or stand in another nvidia-smi.
        if sys.platform == "linux":
            gpu_without_a_driver(root, env, check, backend, binary)
        large_download_asks_first(env, binary)
        if backend == "cuda":
            default_precision_fits_the_card(root, catalog, env, check, binary)


def hidden_gpu(root, catalog, env, check, binary):
    """A list that hides every GPU leaves the work to the processor, once a driver that runs has said that it does."""
    only = root / "gpu-only-catalog"  # a model that this computer's processor cannot run
    only.mkdir()
    model = json.loads((catalog / "kokoro.json").read_text())
    for precision in model["precisions"].values():
        precision["cpu_platforms"] = ["android-arm64"]
    (only / "kokoro.json").write_text(json.dumps(model))
    system = root / "hidden"
    driver = system / "dev/kfd"
    driver.parent.mkdir(parents=True)
    fetching = "could not download '"
    saved = dict(env)
    for backend, name in (("cuda", "CUDA_VISIBLE_DEVICES"), ("rocm", "HIP_VISIBLE_DEVICES")):
        env.update({"MULTIMODAL_TEST_BACKEND": backend, name: "-1", "MULTIMODAL_SYSTEM_ROOT": str(system),
                    "PATH": str(system) + os.pathsep + env["PATH"], "MULTIMODAL_TEST_CUDA_ORDER": ""})
        # Without a driver CUDA and HIP count no GPU either, whatever the list says: the GPU stays the choice, also in a
        # server that is running when the driver starts.
        command(system / "nvidia-smi", "exit 9\n")
        for args in (["pull", "kokoro"], ["run", "kokoro", "Hello"], ["run", "kokoro", "Hello", "--device", backend]):
            check(args, 3, fetching)
        with serving(binary, env, []) as call:
            for _ in range(2):
                listed = next(entry for entry in call("GET", "/v1/models")["data"] if entry["id"] == "kokoro")
                assert listed["device"] == backend + ":0", listed["device"]
                command(system / "nvidia-smi", "echo GPU-one\n")
                driver.touch()
        if backend == "rocm":  # a HIP that fails has not said that there is no GPU
            env[name] = "broken"
            check(["run", "kokoro", "Hello"], 3, fetching)
            env[name] = "-1"
        why = f'no graphics card is visible with {name}="-1"'
        for args in (["pull", "kokoro"], ["run", "kokoro", "Hello"]):
            check(args, 3, fetching, note=f"kokoro:f32 runs on the CPU: {why}")
        for device in (backend, backend + ":1"):
            check(["run", "kokoro", "Hello", "--device", device], 2, why, "change that setting or use --device cpu")
        check(["pull", "kokoro", "--device", backend], 3, fetching)  # a download needs no GPU
        env["MULTIMODAL_CATALOG_DIR"] = str(only)
        check(["run", "kokoro", "Hello"], 2, f"kokoro is not available on CPU, and {why}", "change that setting to use the GPU")
        driver.unlink()
        env.clear()
        env.update(saved)


def gpu_without_a_driver(root, env, check, backend, binary):
    """A GPU on the PCI bus whose driver does not work is named, with the command, before anything is downloaded."""
    system = root / "no-driver"
    device = system / "sys/bus/pci/devices/0000:01:00.0"
    device.mkdir(parents=True)
    vendor, name = ("0x1002", "AMD") if backend == "rocm" else ("0x10de", "NVIDIA")
    (device / "vendor").write_text(vendor + "\n")
    (device / "class").write_text("0x030000\n")
    (system / "etc").mkdir()
    (system / "etc/os-release").write_text("ID=ubuntu\n")
    broken = root / "no-driver-path"
    broken.mkdir()
    command(broken / "nvidia-smi", "exit 9\n")
    saved = dict(env)
    env.update(MULTIMODAL_SYSTEM_ROOT=str(system), PATH=str(broken) + os.pathsep + env["PATH"])
    fix = ("run: sudo apt-get install -y linux-modules-extra-$(uname -r) && sudo modprobe amdgpu" if name == "AMD"
           else "run: sudo apt-get update && sudo ubuntu-drivers install && sudo reboot")
    try:
        if backend in ("cuda", "rocm"):
            check(["run", "kokoro", "hi"], 2, f"the {name} GPU here has no working driver", fix + ", or use --device cpu")
            # A download needs no driver (a Docker build has none): said, not refused.
            check(["pull", "kokoro"], 3, "could not download '",
                  warning=f"the {name} GPU here has no working driver. To run the model, {fix}")
            with serving(binary, env, device=()) as call:  # and the page says so
                assert call("GET", "/v1/system")["gpu_note"] == f"the {name} GPU here has no working driver. To use it, {fix}"
        elif backend == "cpu" and os.uname().machine == "x86_64":
            note = (f"the {name} GPU here has no working driver, so the CPU is used. To use it, {fix}, then run the "
                    "installer again (--device cpu hides this)")
            check(["pull", "kokoro"], 3, "could not download '", note=note)
            env["MULTIMODAL_TEST_GLIBC"] = "2.36"  # Debian 12: the installer has no GPU package for it
            check(["pull", "kokoro"], 3, "could not download '",
                  note=f"the {name} GPU here is not used: the {'ROCm' if name == 'AMD' else 'CUDA'} package needs a newer "
                       "Linux system (glibc 2.38 or newer) (--device cpu hides this)")
            del env["MULTIMODAL_TEST_GLIBC"]
            check(["pull", "kokoro", "--device", "cpu"], 3, "could not download '")
            check(["pull", "kokoro", "--device", "cuda:0"], 2, "CUDA is not available in this package",
                  fix + ", then install the cuda package or use --device cpu")
        if name == "AMD" or (backend == "cpu" and os.uname().machine != "x86_64") or backend not in ("cpu", "cuda"):
            return
        # A loaded driver whose nvidia-smi fails, or hangs, may well work: said, never refused, and no reboot command is given.
        loaded = system / "proc/driver/nvidia/version"
        loaded.parent.mkdir(parents=True)
        loaded.write_text("NVRM\n")
        env["MULTIMODAL_TEST_DRIVER_WAIT_MS"] = "200"
        for smi in ("exit 9\n", "exec sleep 5\n"):
            command(broken / "nvidia-smi", smi)
            check(["pull", "kokoro"], 3, "could not download '",
                  note="nvidia-smi fails or does not answer here; run it to see why. After a driver update, restart the "
                  "computer" if backend == "cuda" else
                  "the NVIDIA GPU here is not used: nvidia-smi fails or does not answer, run it to see why. After a "
                  "driver update, restart the computer. Then run the installer again for the CUDA package "
                  "(--device cpu hides this)")
        if backend == "cuda":  # `run` asks for the card's kind, and once for the rest: a warning goes by what is free now
            smi = broken / "nvidia-smi"
            asked = Path(f"{smi}.asked")
            video = ["run", "ltx-2.5:q8_0", "a kite"]
            for free, warning in ((8000, "ltx-2.5:q8_0 needs about 30 GB and this GPU has 8.4 GB free "
                                         "(try ltx-2.5:q4_k or --offload 8GB)"), ("[N/A]", None)):
                nvidia_smi(smi, ("8.9", free, 24576))
                check(video, 3, "could not download '", warning=warning)
                assert len(asked.read_text().splitlines()) == 2, asked.read_text()
                asked.unlink()
        # Without the driver in a container, --gpus all alone cannot help: the host has none loaded.
        loaded.unlink()
        command(broken / "nvidia-smi", "exit 9\n")
        (system / ".dockerenv").touch()
        inside = "install the NVIDIA driver on the host, then start the container with --gpus all"
        if backend == "cuda":
            check(["run", "kokoro", "hi"], 2, f"the {name} GPU here has no working driver",
                  inside + ", or use --device cpu")
        else:
            check(["pull", "kokoro"], 3, "could not download '",
                  note=f"the {name} GPU here has no working driver, so the CPU is used. To use it, {inside}, then run the "
                       "installer again (--device cpu hides this)")
    finally:
        env.clear()
        env.update(saved)


@contextmanager
def serving(binary, env, device=("--device", "cuda:0")):
    """A `multimodal serve` on that device, and a call to its HTTP API."""
    with socket.socket() as free_port:
        free_port.bind(("127.0.0.1", 0))
        port = free_port.getsockname()[1]
    server = subprocess.Popen([binary, "serve", "--port", str(port), *device], env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    opener = build_opener(ProxyHandler({}))

    def call(method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"}, method=method)
        with opener.open(request, timeout=10) as response:
            return json.load(response)

    try:
        for _ in range(100):
            try:
                opener.open(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except URLError:
                time.sleep(0.1)
        yield call
    finally:
        server.kill()
        server.wait()


def large_download_asks_first(env, binary):
    """33 GB of Qwen Image: a person at a shell is asked before it starts, and nothing else ever waits for an answer."""
    args = [str(binary), "pull", "qwen-image-2.1:bf16", "--device", "cpu"]
    result = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    assert result.returncode == 3 and "[y/N]" not in result.stderr, result

    def at_a_terminal(argv, answer=None, environment=env):
        # argv leads the terminal's foreground job, as a command typed at a shell does.
        pid, terminal = pty.fork()
        if pid == 0:
            os.execve(argv[0], argv, environment)
        if answer:
            os.write(terminal, (answer + "\n").encode())
        said, deadline = b"", time.monotonic() + 10
        while time.monotonic() < deadline and (answer or b"[y/N]" not in said):
            if not select.select([terminal], [], [], 0.1)[0]:
                continue
            try:
                chunk = os.read(terminal, 4096)
            except OSError:  # the program ended and its terminal closed
                break
            if not chunk:
                break
            said += chunk
        else:
            os.kill(pid, signal.SIGKILL)  # it waits for an answer that nobody will give
        os.close(terminal)
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), said

    for answer, code in (("n", 1), ("y", 3)):  # 3: the download started, and the stand-in server refused it
        got, said = at_a_terminal(args, answer)
        assert got == code, (answer, got, said)
        assert b"download qwen-image-2.1:bf16  33.1 GB" in said and b"Download it? [y/N]" in said, said
        assert (b"nothing was downloaded" in said) == (answer == "n"), said
    unasked = [
        ("a script", ["/bin/sh", "-c", '"$@"; exit $?', "sh", *args], env),  # also timeout and make
        ("a background job", ["/bin/sh", "-c", 'set -m; "$@" & wait $!', "sh", *args], env),
        ("--yes", [*args, "--yes"], env),
    ]
    if sys.platform == "linux":
        container = Path(env["MULTIMODAL_SYSTEM_ROOT"]).parent / "container"
        container.mkdir()
        (container / ".dockerenv").touch()  # docker run -t without -i has a terminal that nobody types into
        unasked.append(("a container", args, dict(env, MULTIMODAL_SYSTEM_ROOT=str(container))))
    for name, argv, environment in unasked:
        got, said = at_a_terminal(argv, environment=environment)
        assert got == 3 and b"[y/N]" not in said and b"33.1 GB" in said, (name, got, said)
    print("PASS a large download asks a person at a shell, and nothing else waits")


def default_precision_fits_the_card(root, catalog, env, check, binary):
    """A card too small for the default takes q8_0 and says so. Nobody who worked before gets another model."""
    fetching = "could not download '"
    picked = ("picked qwen-image-2.1:q8_0: bf16 needs about 18 GB and this GPU has {} free "
              "(to use it anyway: qwen-image-2.1:bf16)")
    release = json.loads((catalog.parents[1] / "tools/gguf-release.json").read_text())
    files = root / "cache/models" / release["repository"] / release["revision"]
    precisions = json.loads((catalog / "qwen-image-2.1.json").read_text())["precisions"]

    def downloaded(tag):
        for name in precisions[tag]["files"]:
            (files / name).parent.mkdir(parents=True, exist_ok=True)
            (files / name).touch()

    def missing(tag):
        return [name for name in precisions[tag]["files"] if not (files / name).exists()]

    def card(free, total):  # MiB
        nvidia_smi(root / "nvidia-smi", ("8.9", free, total))

    def run(*args):
        return subprocess.run([binary, *args, "--device", "cuda:0"], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=10)

    def keeps_bf16(*args):
        result = run(*args)
        assert result.returncode == 3 and "picked " not in result.stderr, (args, result)  # picked: not the default

    two_cards = (root / "nvidia-smi").read_text()
    # A new picture takes less than an edit does: a 20 GB card, and a 24 GB card with some of it in use, hold bf16.
    for free, total in ((20100, 20470), (18000, 24576)):
        card(free, total)
        keeps_bf16("pull", "qwen-image-2.1")
    (root / "nvidia-smi").write_text(two_cards)
    check(["pull", "qwen-image-2.1", "--device", "cuda:0"], 3, fetching, note=picked.format("16 GB"))
    check(["pull", "qwen-image-2.1", "--device", "cuda:1"], 3, fetching)  # 24 GB holds bf16
    keeps_bf16("pull", "qwen-image-2.1:bf16")
    keeps_bf16("run", "qwen-image-2.1", "a kite", "--offload", "auto", "-o", str(root / "kite.png"))
    card(10000, 24576)  # another program fills the card, and nothing is downloaded yet
    check(["pull", "qwen-image-2.1", "--device", "cuda:0"], 3, fetching, note=picked.format("10 GB"))
    # What is downloaded is used before the default, or its stand-in for this card, is downloaded: also where bf16 fits or
    # could stream. `pull` still gets bf16.
    kite = ["qwen-image-2.1", "a kite", "-o", str(root / "kite.png"), "--device"]
    using = "using {}, which is downloaded; the default is {}".format
    for only, args, note in (("f32", ["run", *kite, "cuda:0"], picked.format("10 GB")),  # larger: it may not fit
                             ("f32", ["run", *kite, "cuda:1"], None),
                             ("q4_k", ["run", *kite, "cuda:0"], using("q4_k", "bf16")),
                             ("q8_0", ["run", *kite, "cuda:0", "--offload", "auto"], using("q8_0", "bf16")),
                             ("q8_0", ["run", *kite, "cuda:1"], using("q8_0", "bf16")),
                             ("q8_0", ["run", *kite, "cuda:0"], picked.format("10 GB")),
                             ("q8_0", ["run", "qwen-image-2.1:bf16", *kite[1:], "cuda:1"], None),
                             ("q8_0", ["pull", "qwen-image-2.1", "--device", "cuda:1"], None)):
        downloaded(only)
        result = subprocess.run([binary, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
        assert result.returncode == 3, (args, result)  # the stand-in is no real file, so it is fetched again
        notes = [line for line in result.stderr.splitlines() if line.startswith("note ")]
        assert notes == ([f"note     {note}"] if note else []), (args, result)
    # Removal does not look at the card: without a precision it is the published default, never the downloaded q8_0.
    q8_0 = files / "Qwen-Image-2.1-GGUF/q8_0/transformer.gguf"
    result = run("rm", "qwen-image-2.1")
    assert result.returncode == 0 and "qwen-image-2.1:bf16" in result.stdout and q8_0.exists(), result
    downloaded("q8_0")  # these stand-ins have no pull records, so removing bf16 took the files the two share
    with serving(binary, env) as call:
        answer = call("DELETE", "/v1/models/qwen-image-2.1")
        assert answer["id"] == "qwen-image-2.1:bf16" and q8_0.exists(), answer

    # Cancel stops what pull started: q8_0 on this card, where DELETE names the published default.
    with socket.socket() as stalled:  # it takes the connection and never answers, so the download stays running
        stalled.bind(("127.0.0.1", 0))
        stalled.listen()
        endpoint = f"http://127.0.0.1:{stalled.getsockname()[1]}"
        with serving(binary, dict(env, HF_ENDPOINT=endpoint, MULTIMODAL_HOME=str(root / "cancel-cache"))) as call:
            started = call("POST", "/v1/models/pull", {"model": "qwen-image-2.1"})
            stopped = call("POST", "/v1/models/pull/cancel", {"model": "qwen-image-2.1"})
            assert started["model"] == stopped["model"] == "qwen-image-2.1:q8_0", (started, stopped)
    # A downloaded bf16 is never replaced by a download.
    downloaded("bf16")
    for free, total in ((10000, 24576), (15258, 16380)):
        card(free, total)
        result = run("pull", "qwen-image-2.1")
        assert "picked " not in result.stderr, result

    # With --set weights the file has its own precision, so none is picked for the card.
    own = root / "own-weights"
    own.mkdir()
    whisper = json.loads((catalog / "whisper-turbo.json").read_text())
    whisper["precisions"]["q8_0"]["fallback_on"] = ["cuda"]  # no published precision of it has this yet
    (own / "whisper-turbo.json").write_text(json.dumps(whisper))
    (own / "talk.wav").touch()
    (own / "own.gguf").touch()
    (own / "whisper").mkdir()
    command(own / "whisper" / "multimodal-server", "exit 1\n")  # a stand-in: no model is loaded
    card(2000, 24576)  # holds q8_0, not the default f16
    saved = dict(env)
    env.update(MULTIMODAL_CATALOG_DIR=str(own), MULTIMODAL_RUNNER_DIR=str(own))
    try:
        for extra, picks in (([], True), (["--set", "weights=" + str(own / "own.gguf")], False)):
            result = run("run", "whisper-turbo", str(own / "talk.wav"), *extra)
            assert ("picked whisper-turbo:q8_0" in result.stderr) == picks, (extra, result)
    finally:
        env.clear()
        env.update(saved)
    print("PASS a given weights file keeps the default precision")


if __name__ == "__main__":
    main(*sys.argv[1:])
