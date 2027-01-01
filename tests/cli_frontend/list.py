"""`list --all` calls a model available exactly when `pull` accepts it, in every release package.

A test build stands in for each package: its backend, its platform's catalog and its runner folders.
"""

from concurrent.futures import ThreadPoolExecutor
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading

# Release package -> the platform its catalog is read for. The backend is the end of the name.
PACKAGES = {
    "linux-x64-cpu": "linux-x86_64",
    "linux-x64-cuda": "linux-x86_64",
    "linux-x64-rocm": "linux-x86_64",
    "linux-arm64-cpu": "linux-arm64",
    "macos-arm64-metal": "darwin-arm64",
    "windows-x64-cpu": "windows",
    "windows-x64-cuda": "windows",
    "android-arm64": "android-arm64",
}


# A package's GPUs in slot order, as their compute capability or architecture. GATED runs on the newer ones only.
CARDS = {
    "linux-x64-cuda": (["6.1"], ["8.9"], ["6.1", "8.9"], ["8.9", "6.1"], ["6.1", "7.5"]),
    "linux-x64-rocm": (["gfx1030"], ["gfx1100"], ["gfx1030", "gfx1100"]),
}
NEW_ENOUGH = {"8.9", "gfx1100"}
GATED = "vieneu-v3-turbo"  # its GPU precision alone, on GPUs alone
# The tools that a package asks about its GPUs, for the cards in CARDS.
TOOLS = {
    "cuda": ("nvidia-smi", """import sys
for slot, capability in enumerate(CARDS):
    card = {"uuid": f"GPU-{slot}", "compute_cap": capability, "name": "GPU", "memory.total": "8192", "memory.free": "8000"}
    print(", ".join(card[field] for field in sys.argv[1].split("=", 1)[1].split(",")))
"""),
    "rocm": ("rocminfo", """for architecture in CARDS:
    print("  Name:    " + architecture)
"""),
}


def stand_in(folder, name, script):
    """A program on the PATH, ahead of any real one."""
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(script)
    (folder / name).chmod(0o700)
    return {"PATH": str(folder) + os.pathsep + os.environ["PATH"]}


def check_cards(executable, catalog, env, temp):
    """With GPUs that answer: GATED is available when one of them is new enough, and `pull` takes it on that one."""
    backend = env["MULTIMODAL_TEST_BACKEND"]
    gated = temp / "catalog"
    shutil.copytree(catalog, gated, dirs_exist_ok=True)
    manifest = json.loads((gated / f"{GATED}.json").read_text(encoding="utf-8"))
    card = manifest["precisions"]["bf16"]  # also published for the processor, which would hide what the cards answer
    card["backends"] = ["cuda", "rocm"]
    card.pop("cpu_platforms", None)
    manifest["precisions"] = {"bf16": card}
    (gated / f"{GATED}.json").write_text(json.dumps(manifest), encoding="utf-8")
    env = dict(env, MULTIMODAL_CATALOG_DIR=str(gated))
    env.pop("CUDA_VISIBLE_DEVICES", None)

    def run(*args, timeout=30):
        print(f"starting package=linux-x64-{backend} command={' '.join(args)}", file=sys.stderr, flush=True)
        return subprocess.run([str(executable), *args], env=env, capture_output=True, text=True, timeout=timeout,
                              check=False)

    def status():
        listed = run("list", "--all", timeout=45)
        assert listed.returncode == 0, listed
        return next(re.split(r"\s{2,}", line)[-1] for line in listed.stdout.splitlines() if line.startswith(GATED))

    name, script = TOOLS[backend]
    for cards in CARDS[f"linux-x64-{backend}"]:
        print(f"checking {backend} cards {', '.join(cards)}", flush=True)
        env.update(stand_in(temp / "bin", name, f"#!{sys.executable}\nCARDS = {cards}\n{script}"),
                   MULTIMODAL_TEST_CUDA_ORDER=",".join(f"GPU-{slot}" for slot in range(len(cards))))  # as the driver
        fits = [card in NEW_ENOUGH for card in cards]
        assert status() == ("available" if any(fits) else "other platforms"), (cards, status())
        # With no --device, pull goes to the first GPU.
        for device, fit in [((), fits[0]), *((("--device", f"{backend}:{i}"), fit) for i, fit in enumerate(fits))]:
            result = run("pull", GATED, *device)
            assert (result.returncode != 2) == fit, (cards, device, result)
            if not fit and any(fits):  # the refusal names a card that runs it
                assert f"{GATED}:bf16 --device {backend}:{fits.index(True)}" in result.stderr, (cards, device, result)
        if backend == "cuda":
            check_package_floor(run, cards)
        print(f"checked {backend} cards {', '.join(cards)}")

    if backend == "cuda":  # a driver tool that never answers is stopped, and the card counts as too old
        stand_in(temp / "bin", name, "#!/bin/sh\nexec sleep 60\n")
        del env["MULTIMODAL_TEST_CUDA_ORDER"]  # the driver follows nvidia-smi: no answer, no cards
        assert status() == "other platforms"
        # A precision with no floor of its own is not refused for want of an answer.
        env["MULTIMODAL_TEST_DRIVER_WAIT_MS"] = "200"
        result = run("pull", "kokoro", "--device", "cuda:0")
        assert result.returncode == 3 and "requires CUDA" not in result.stderr, result
        print(f"checked a {name} that hangs")


def check_package_floor(run, cards):
    """Kokoro's precisions name no floor: the package's own, 7.5 in a test build, holds for them."""
    built = [float(card) >= 7.5 for card in cards]
    result = run("pull", "kokoro")  # with no --device, the CPU takes what the first GPU is too old for
    assert result.returncode == 3, (cards, result)
    note = "kokoro:f32 runs on the CPU: this GPU cannot run it"
    assert (note in result.stderr) == (not built[0]), (cards, result)
    for index, fit in enumerate(built):
        result = run("pull", "kokoro", "--device", f"cuda:{index}")
        assert result.returncode == (3 if fit else 2), (cards, index, result)
        if not fit:
            refusal = f"kokoro:f32 requires CUDA compute capability 7.5+; cuda:{index} has {cards[index]}"
            assert refusal in result.stderr and "kokoro:f32 --device cpu" in result.stderr, (cards, index, result)
            if any(built):  # another card of this computer runs it
                assert f"kokoro:f32 --device cuda:{built.index(True)}" in result.stderr, (cards, index, result)


class NoFiles(http.server.BaseHTTPRequestHandler):
    """A Hugging Face that has nothing: a `pull` that asks it was accepted."""

    def do_GET(self):
        self.send_error(404)

    do_HEAD = do_GET

    def log_message(self, *_):
        pass


def runner_folders(packaging, package):
    """The runner folders of a package, named as tools/package_release.py names them."""
    names = set(packaging["platforms"][package])
    fallback = packaging["cpu_fallbacks"].get(package)
    for name in packaging["platforms"].get(fallback, {}):
        names.add(name + "-cpu" if name in packaging["platforms"][package] else name)
    return names


def main(executable, catalog):
    executable = Path(executable).resolve()
    packaging = json.loads((Path(__file__).parents[2] / "packaging" / "runners.json").read_text(encoding="utf-8"))
    binary = "multimodal-server.exe" if os.name == "nt" else "multimodal-server"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), NoFiles)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    statuses, wrong = {}, []
    # The CLI is started some hundred times, which is slow one by one under a sanitizer.
    with tempfile.TemporaryDirectory(prefix="multimodal-cli-list-") as temp, ThreadPoolExecutor(os.cpu_count()) as pool:
        for package, platform in PACKAGES.items():
            runners = Path(temp) / package
            for name in runner_folders(packaging, package):
                (runners / name).mkdir(parents=True)
                (runners / name / binary).touch()
            backend = package.rsplit("-", 1)[1]
            env = {key: value for key, value in os.environ.items()
                   if not key.lower().endswith("_proxy") and key != "HF_TOKEN"}
            env.update(
                HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}",
                MULTIMODAL_HOME=str(Path(temp) / "home"),
                MULTIMODAL_CATALOG_DIR=str(Path(catalog).resolve()),
                MULTIMODAL_RUNNER_DIR=str(runners),
                MULTIMODAL_TEST_BACKEND="cpu" if backend == "arm64" else backend,
                MULTIMODAL_TEST_PLATFORM=platform,
            )

            def run(*args):
                # Arguments here are fixture commands and selectors, never environment or child output.
                print(f"starting package={package} command={' '.join(args)}", file=sys.stderr, flush=True)
                return subprocess.run([str(executable), *args], env=env, capture_output=True, text=True,
                                      encoding="utf-8", timeout=30, check=False)

            def accepted(selector):
                """Whether `pull` takes it by itself or with --device cpu."""
                for device in ((), ("--device", "cpu")):
                    result = run("pull", selector, *device)
                    # 2 refuses the model or the device; 3 is the download; 0 prints a conversion command.
                    assert result.returncode in (0, 2, 3), (package, selector, result)
                    if result.returncode != 2:
                        return True
                return False

            def first_accepted(selectors):
                """An available model needs one selector that `pull` takes; a refused one is tried with them all."""
                return next((selector for selector in selectors if accepted(selector)), None)

            listed = run("list", "--all")
            assert listed.returncode == 0, (package, listed)
            statuses[package], selectors = {}, []
            for line in listed.stdout.splitlines()[1:]:
                model, _, precisions, status = re.split(r"\s{2,}", line.strip())
                statuses[package][model] = status
                selectors.append([model] + [f"{model}:{tag.split()[0]}" for tag in precisions.split(", ")])
            for (model, status), taken in zip(statuses[package].items(), pool.map(first_accepted, selectors)):
                if (status != "other platforms") != (taken is not None):
                    wrong.append(f"{package}: {model} is listed '{status}', "
                                 + (f"and pull accepts {taken}" if taken else "and pull refuses it"))
            print(f"checked {package}: {len(statuses[package])} models", flush=True)
            # The stand-ins are scripts, and a real Radeon would answer in place of rocminfo.
            if os.name != "nt" and (package == "linux-x64-cuda" or (
                    package == "linux-x64-rocm" and sys.platform == "linux" and not Path("/dev/kfd").exists())):
                check_cards(executable, Path(catalog).resolve(), env, Path(temp) / f"cards-{backend}")
    server.shutdown()
    assert not wrong, "\n".join(wrong)
    # Agreement alone would pass if both refused everything.
    for package, listed in statuses.items():
        assert listed["kokoro"] == "available", (package, listed["kokoro"])
    assert statuses["linux-x64-cuda"]["ltx-2.5-distilled"] == "available"
    assert statuses["linux-x64-cpu"]["ltx-2.5-distilled"] == "available"
    assert statuses["linux-arm64-cpu"]["ltx-2.5-distilled"] == "available"
    assert statuses["macos-arm64-metal"]["flux-2-klein-4b"] == "available"
    assert statuses["macos-arm64-metal"]["ltx-2.5-distilled"] == "other platforms"
    print("list --all and pull agree in every package")


if __name__ == "__main__":
    main(*sys.argv[1:])
