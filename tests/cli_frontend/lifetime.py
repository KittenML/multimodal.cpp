"""The real runner exits when its frontend is killed, and when it fails to start."""

import http.client
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting for " + condition.__name__)


def main(cli, server, release_path):
    release = json.loads(Path(release_path).read_text())
    # A small pinned file with known content: the weights layout marker at the repository root.
    file = "layout-version.txt"
    with tempfile.TemporaryDirectory(prefix="mm-runner-lifetime-") as tmp:
        root = Path(tmp)
        catalog = root / "catalog"
        catalog.mkdir()
        manifest = {
            "schema": "multimodal.model.v1", "id": "fixture", "name": "Fixture",
            "kind": "speech", "runner": "fixture", "server_model": "fixture",
            "license": "MIT", "aliases": [], "tasks": ["tts"], "features": {}, "params": {},
            "inputs": {"text": {"main": True, "types": ["txt"]}},
            "outputs": {"default": "wav", "formats": ["wav"]},
            "route": "/v1/audio/speech",
            "precisions": {"default": {"backends": ["cpu"], "default_on": ["cpu"],
                "files": [file], "server_config": {"backend": "tone", "ttfa_ms": 5000.0}}},
        }
        (catalog / "fixture.json").write_text(json.dumps(manifest))
        wrapper = root / "runners/fixture/multimodal-server"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text("#!/bin/sh\nprintf '%s\\n' \"$$\" > \"$MULTIMODAL_TEST_PID\"\nexec " +
                           shlex.quote(server) + ' "$@"\n')
        wrapper.chmod(0o700)

        for command in ("run", "serve"):
            for sig in (signal.SIGKILL, signal.SIGHUP):
                home = root / f"{command}-{sig.name}"
                path = home / "models" / release["repository"] / release["revision"] / file
                path.parent.mkdir(parents=True)
                path.write_bytes(b"Multimodal.cpp weights layout 2: one folder per model.\n")
                pid_file = home / "pid"
                env = dict(os.environ, MULTIMODAL_HOME=str(home), MULTIMODAL_CATALOG_DIR=str(catalog),
                           MULTIMODAL_RUNNER_DIR=str(wrapper.parent.parent), MULTIMODAL_TEST_PID=str(pid_file))
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                args = ["run", "fixture", "hello"] if command == "run" else ["serve", "--port", str(port)]
                frontend_log = home / "frontend.log"
                with frontend_log.open("wb") as log:
                    parent = subprocess.Popen([cli, *args, "--device", "cpu"], env=env, cwd=home,
                                              stdout=log, stderr=subprocess.STDOUT)
                connection = None
                try:
                    if command == "serve":
                        def listening():
                            with socket.socket() as client:
                                return client.connect_ex(("127.0.0.1", port)) == 0
                        wait_for(listening)
                        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                        connection.request("POST", "/v1/audio/speech", '{"model":"fixture","input":"hello"}',
                                           {"Content-Type": "application/json"})

                    def runner_is_ready():
                        return pid_file.exists() and any(
                            '"event":"ready"' in log.read_text(errors="replace")
                            for log in (home / "logs").glob("*.log")
                        )

                    wait_for(runner_is_ready)
                    pid = int(pid_file.read_text())
                    stopped = time.monotonic()
                    parent.send_signal(sig)
                    parent.wait(timeout=2)
                    assert parent.returncode == (-sig if sig == signal.SIGKILL else 130), parent.returncode

                    def runner_exited():
                        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
                        return not state.stdout.strip() or state.stdout.lstrip().startswith("Z")

                    wait_for(runner_exited, 2 - (time.monotonic() - stopped))
                except Exception:
                    for log in (frontend_log, *(home / "logs").glob("*.log")):
                        print(f"{log.name}:\n{log.read_text(errors='replace')}", file=sys.stderr)
                    raise
                finally:
                    if connection:
                        connection.close()
                    if parent.poll() is None:
                        parent.kill()
                        parent.wait()
                    if pid_file.exists():
                        try:
                            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass

        # A runner that fails to start must exit, so the frontend reports why instead of waiting.
        lanes = root / "lanes.json"
        lanes.write_text(json.dumps({"schema": "multimodal.lanes.v1", "entries": []}))
        manifest["server_model"] = "stub-tts"
        manifest["precisions"]["default"]["server_config"] = {
            "$engine": {"lane": "cpu-missing", "lanes_json": str(lanes)}}
        (catalog / "fixture.json").write_text(json.dumps(manifest))
        result = subprocess.run([cli, "run", "fixture", "hello", "--device", "cpu"], env=env, cwd=home,
                                capture_output=True, text=True, timeout=10)
        assert result.returncode != 0, result.stderr
        assert f"(stub-tts, cpu-missing, default) in {lanes}" in result.stderr, result.stderr


if __name__ == "__main__":
    main(*sys.argv[1:])
