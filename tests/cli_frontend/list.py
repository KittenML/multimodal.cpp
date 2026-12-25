"""`list --all` calls a model available exactly when `pull` accepts it, in every release package.

A test build stands in for each package: its backend, its platform's catalog and its runner folders.
"""

from concurrent.futures import ThreadPoolExecutor
import http.server
import json
import os
from pathlib import Path
import re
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
            print(f"checked {package}: {len(statuses[package])} models")
    server.shutdown()
    assert not wrong, "\n".join(wrong)
    # Agreement alone would pass if both refused everything.
    for package, listed in statuses.items():
        assert listed["kokoro"] == "available", (package, listed["kokoro"])
    assert statuses["linux-x64-cuda"]["ltx-2.5-distilled"] == "available"
    assert statuses["linux-x64-cpu"]["ltx-2.5-distilled"] == "other platforms"
    for model in ("flux-2-klein-4b", "ltx-2.5-distilled"):
        assert statuses["macos-arm64-metal"][model] == "other platforms", model
    print("list --all and pull agree in every package")


if __name__ == "__main__":
    main(*sys.argv[1:])
