"""Exercise pull, resume, auth failures, checksums, and shared rm on loopback.

With "retries" as the second argument, only the checks that wait out the whole retry window, about three minutes. ctest
runs them as a test of their own, beside the others."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from urllib.parse import quote
import urllib.request


def main(executable, retries):
    root = Path(__file__).resolve().parents[2]
    release = json.loads((root / "tools/gguf-release.json").read_text(encoding="utf-8"))
    repo, revision = release["repository"], release["revision"]
    publisher_file = next(iter(release.get("file_sources", {})), None)
    # A small pinned file with known content: the weights layout marker at the repository root.
    asset = "layout-version.txt"
    payload = b"Multimodal.cpp weights layout 2: one folder per model.\n"
    assert hashlib.sha256(payload).hexdigest() == release["sha256"][asset]

    # A second pinned file with known content, for a model's extra file.
    extra = "Z-Image-Turbo-GGUF/LICENSE.md"
    extra_payload = (root / "models/kitten_tts/kt2n/licenses/Apache-2.0.txt").read_bytes()
    assert hashlib.sha256(extra_payload).hexdigest() == release["sha256"][extra]
    second = "VieNeu-TTS-v3-Turbo-GGUF/LICENSE"  # the same text, pinned under another name
    third = "VieNeu-TTS-v3-Turbo-GGUF/licenses/SEA-G2P/LICENSE"
    assert release["sha256"][second] == release["sha256"][extra] == release["sha256"][third]

    seen = []
    mode = "resume"
    broken = {"count": 0}
    held, release_held = Event(), Event()
    # Each with the built-in HTTPS client and with curl, which a proxy setting selects.
    paced = {f"{kind}-{client}": [] for kind in ("first", "line", "whole", "refused", "crawl")
             for client in ("built-in", "curl")}
    ranged = []  # the Range headers that the mirrors for pieces were sent

    class Mirror(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def pace(self, kind, byte_range):
            """Few bytes a second: on the first connection, on every one, or from a server that ignores Range."""
            paced[kind].append(byte_range)
            if kind.startswith("refused") and len(paced[kind]) == 2:
                return self.send_error(503)
            if kind.startswith("crawl"):  # pieces, each on a slow connection: a byte after 11 s, then the rest
                first, last = map(int, byte_range[6:].split("-"))
                self.send_response(206)
                self.send_header("Content-Length", str(last + 1 - first))
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(payload)}")
                self.end_headers()
                try:
                    time.sleep(11)
                    self.wfile.write(payload[first:first + 1])
                    time.sleep(1)
                    self.wfile.write(payload[first + 1:last + 1])
                except OSError:
                    pass
                return
            line = kind.startswith("line")
            body, wait = (bytes(10**6), .01) if line else (payload, .8)
            start = int(byte_range[6:-1]) if byte_range and not kind.startswith("whole") else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.end_headers()
            try:
                for i in range(start, len(body)):
                    self.wfile.write(body[i:i + 1])
                    if not kind.startswith(("first", "refused")) or not start:
                        time.sleep(wait)
            except OSError:
                pass  # the client went on over another connection

        def pieces(self, byte_range, kind):
            """A mirror with Range requests, or without ("norange"). The first answer from byte 8 to 11 is cut short.
            "busy" answers every request from byte 8 with 503, "busyonce" only the first; "gone" has nothing."""
            honoured = kind != "norange"
            ranged.append(byte_range)
            if kind == "gone":
                return self.send_error(404)
            if kind.startswith("busy") and byte_range.startswith("bytes=8-") and (
                    kind == "busy" or ranged.count(byte_range) == 1):
                time.sleep(2)  # the other pieces are in by now
                return self.send_error(503)
            asked = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range or "") if honoured else None
            first = int(asked[1]) if asked else 0
            end = int(asked[2]) + 1 if asked and asked[2] else len(payload)
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(end - first))
            if asked:
                self.send_header("Content-Range", f"bytes {first}-{end - 1}/{len(payload)}")
            self.end_headers()
            cut = 3 if byte_range == "bytes=8-11" and ranged.count(byte_range) == 1 else 0
            try:
                self.wfile.write(payload[first:end - cut])
            except OSError:
                pass  # the client stopped the other pieces

        def do_GET(self):
            authorization = self.headers.get("Authorization")
            byte_range = self.headers.get("Range")
            if (kind := self.path.split("/")[1]) in paced:
                return self.pace(kind, byte_range)
            if kind in ("pieces", "norange", "busy", "busyonce", "gone"):
                return self.pieces(byte_range, kind)
            seen.append((self.path, authorization, byte_range))
            content_range = None
            error_code = None
            body = b""
            resolve = f"/{repo}/resolve/{revision}/{asset}"
            if mode.startswith(("drop", "stall")) and self.path.startswith("/cdn/"):
                # The "CDN": the first transfer (every transfer for "drop always") breaks part-way, the rest resume.
                if byte_range == "bytes=19-" and mode != "drop always":
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(payload) - 19))
                    self.send_header("Content-Range", f"bytes 19-{len(payload) - 1}/{len(payload)}")
                    self.end_headers()
                    self.wfile.write(payload[19:])
                    return
                broken["count"] += 1
                start = int(byte_range[6:-1]) if byte_range else 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(payload) - start))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.end_headers()
                self.wfile.write(payload[start:max(start + 1, 19)])
                self.wfile.flush()
                if mode == "stall once":
                    time.sleep(25)
                return
            if mode.startswith(("drop", "stall")) and self.path == resolve:
                # Hugging Face answers the resolve URL with a signed, expiring redirect to its CDN.
                self.send_response(302)
                self.send_header("Location", f"/cdn/{asset}?signature={len(seen)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if mode == "hold" and not release_held.is_set():
                held.set()
                release_held.wait(20)
            if self.path.endswith(("/" + extra, "/" + second, "/" + third)) and mode == "public":  # it can be pinned at its own revision
                status, body = 200, extra_payload
            elif self.path != resolve or mode == "missing":
                status = 404
            elif mode == "gate header":
                status, error_code = 403, "GatedRepo"
            elif mode == "gate body":
                status, body = 403, b'{"error":"Access to this gated model requires approval."}'
            elif mode == "server error":
                status = 502
            elif authorization is None and mode != "public":
                status = 401
            elif authorization == "Bearer revoked-loopback-token":
                status = 401
            elif authorization not in (None, "Bearer loopback-test-token"):
                status, body = 403, b"Permission denied for wrong-loopback-token"
            elif mode == "bad checksum":
                status, body = 200, b"bad"
            elif mode == "resume" and byte_range == "bytes=19-":
                status, body = 206, payload[19:]
                content_range = f"bytes 19-{len(payload) - 1}/{len(payload)}"
            else:
                status, body = 200, payload
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if error_code:
                self.send_header("X-Error-Code", error_code)
            if content_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            if body:
                self.wfile.write(body)

    temp_root = os.environ.get("MULTIMODAL_HOME")
    if temp_root and not Path(temp_root).is_dir():
        temp_root = None
    with TemporaryDirectory(prefix="multimodal-download-", dir=temp_root) as tmp:
        home = Path(tmp) / "cache"
        catalog = Path(tmp) / "catalog"
        catalog.mkdir()
        manifest = json.loads(
            (root / "tests/cli_frontend/catalog/qwen3-tts-custom.json").read_text(encoding="utf-8")
        )
        manifest["aliases"] = []
        manifest["precisions"]["q8_0"]["files"] = [asset]
        for name, old_names in (("fixture-one", []), ("fixture-two", ["fixture-old"])):
            manifest["id"] = name
            manifest["precisions"]["q8_0"]["aliases"] = old_names
            (catalog / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
        # More memory than any computer has, beside a precision that fits.
        manifest["id"] = "fixture-big"
        small = dict(manifest["precisions"]["q8_0"], aliases=[])
        manifest["precisions"] = {"q8_0": dict(small, memory_gb=100000), "f16": dict(small, memory_gb=0.5, default_on=[])}
        (catalog / "fixture-big.json").write_text(json.dumps(manifest), encoding="utf-8")
        # As large, and it reads its weights from the file on the CPU by default.
        manifest["id"] = "fixture-mapped"
        config = dict(small["server_config"], **{"$backend": {"cpu": {"options": {"mapped_weights": True}}}})
        manifest["precisions"] = {"q8_0": dict(small, memory_gb=100000, server_config=config)}
        (catalog / "fixture-mapped.json").write_text(json.dumps(manifest), encoding="utf-8")
        # Mapped too: a measured need still counts, but not a resident peak, which includes the mapped pages.
        peak = {"memory_gb": 100000, "memory_gb_source": "measured"}
        for name, figure in (("fixture-need", peak), ("fixture-rss", dict(peak, memory_gb_scope="host RSS"))):
            manifest["id"] = name
            manifest["precisions"]["q8_0"]["memory_by_backend"] = {"cpu": figure}
            (catalog / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
        # More than any disk or memory holds: the largest file of the release, a thousand times, and no memory estimate.
        manifest["id"] = "fixture-huge"
        del small["memory_gb"]
        small["files"] = [max(release["sizes"], key=release["sizes"].get)] * 1000
        manifest["precisions"] = {"q8_0": small}
        (catalog / "fixture-huge.json").write_text(json.dumps(manifest), encoding="utf-8")
        # A precision whose other text encoder is the only one that the mirror has.
        manifest["id"] = "fixture-encoder"
        manifest["precisions"] = {"q8_0": dict(small, files=["layout-map.json"], aliases=[])}
        encoders = {"full": {"file": "layout-map.json", "memory_gb": 1}, "small": {"file": asset, "memory_gb": 1}}
        (catalog / "fixture-encoder.json").write_text(json.dumps(dict(manifest, text_encoders=encoders)), encoding="utf-8")
        if publisher_file:
            publisher_pack = dict(small, files=[publisher_file], aliases=[])
            publisher_manifest = dict(manifest, id="fixture-publisher", precisions={"q8_0": publisher_pack})
            (catalog / "fixture-publisher.json").write_text(json.dumps(publisher_manifest), encoding="utf-8")
        # A file that only the setting paragraphs=true needs, one for notes=true, and one of the precision's own for
        # two values of pack.
        manifest["id"] = "fixture-extra"
        manifest["precisions"] = {"q8_0": dict(small, files=[asset], aliases=[])}
        own = {"q8_0": dict(manifest["precisions"]["q8_0"], extra_files={third: {"pack": ["de", "fr"]}})}
        own["f16"] = dict(own["q8_0"], default_on=[])  # a second precision that lists the same file
        params = dict(manifest.get("params", {}), paragraphs=dict(type="bool", default=False),
                      notes=dict(type="bool", default=False), pack=dict(type="string", default=""))
        (catalog / "fixture-extra.json").write_text(
            json.dumps(dict(manifest, params=params, precisions=own,
                            extra_files={extra: {"paragraphs": True}, second: {"notes": True}})),
            encoding="utf-8")
        gated_model = json.loads(
            (root / "tests/cli_frontend/catalog/whisper.json").read_text(encoding="utf-8")
        )
        gated_model["precisions"]["q8_0"]["files"] = [asset]
        (catalog / "whisper.json").write_text(json.dumps(gated_model), encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env.pop("HF_TOKEN_PATH", None)
        hf_home = Path(tmp) / "huggingface"
        hf_home.mkdir()
        env["HF_HOME"] = str(hf_home)
        env["MULTIMODAL_SYSTEM_ROOT"] = tmp  # no GPU of this computer: its note would join the exact lines below

        def cli(*args, token="", code=0, timeout=28):
            result = subprocess.run(
                [executable, *args],
                env={**env, "HF_TOKEN": token},
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            assert result.returncode == code, (args, result.returncode, result.stderr)
            return result

        def cli_at(environment, *args, code=0):
            result = subprocess.run([executable, *args], env=environment, capture_output=True, text=True, timeout=28)
            assert result.returncode == code, (args, result.returncode, result.stderr)
            return result

        def check_extras(server):
            fresh = {**env, "HF_TOKEN": "", "MULTIMODAL_HOME": str(Path(tmp) / "extras-cache")}
            files = Path(fresh["MULTIMODAL_HOME"]) / "models" / repo / revision
            run = lambda *args, code=0: cli_at(fresh, *args, code=code)

            def asked(since):
                return sorted({path.rsplit("/", 1)[-1] for path, _, _ in seen[since:]})

            # The model's own download leaves the extra file out, and so does a request without the setting.
            since = len(seen)
            run("pull", "fixture-extra")
            assert "runner 'qwen-tts' was not found" in run("run", "fixture-extra", "Hello", code=4).stderr
            assert asked(since) == [asset] and not (files / extra).exists(), seen[since:]
            # A run that may not download says what to pull.
            with subprocess.Popen([executable, "run", "fixture-extra", "Hello", "--set", "paragraphs=true"],
                                  env=dict(fresh, MULTIMODAL_MCP_CALL="1"),
                                  stdin=subprocess.PIPE,  # its end would stop the run
                                  stderr=subprocess.PIPE, text=True) as assistant:
                assert assistant.wait(timeout=20) == 3
                said = assistant.stderr.read()
            assert "is incomplete\nhint: run: multimodal pull fixture-extra:q8_0 --set paragraphs=true" in said, said
            assert asked(since) == [asset], seen[since:]
            # The first request with the setting gets it, once.
            for _ in range(2):
                run("run", "fixture-extra", "Hello", "--set", "paragraphs=true", code=4)
            assert (files / extra).read_bytes() == extra_payload
            assert len([path for path, _, _ in seen[since:] if path.endswith(extra)]) == 1, seen[since:]
            # Another setting gets its own file and leaves the first.
            for setting in ("notes=true", "paragraphs=true"):
                run("run", "fixture-extra", "Hello", "--set", setting, code=4)
                assert (files / extra).exists() and (files / second).exists(), setting
            assert len([path for path, _, _ in seen[since:] if path.endswith((extra, second))]) == 2, seen[since:]
            run("rm", "fixture-extra")
            assert not (files / asset).exists() and not (files / extra).exists() and not (files / second).exists()
            # A pull with a setting gets what that setting needs and no more; either value of the list will do.
            for setting in ("pack=fr", "pack=de"):
                since = len(seen)
                run("pull", "fixture-extra", "--set", setting)
                assert (files / third).read_bytes() == extra_payload and not (files / extra).exists(), setting
                assert asked(since) == (sorted([asset, "LICENSE"]) if setting == "pack=fr" else []), seen[since:]
            run("rm", "fixture-extra")
            assert not (files / third).exists()
            # A file that two precisions list stays until both are removed.
            for tag in ("q8_0", "f16"):
                run("pull", f"fixture-extra:{tag}", "--set", "pack=de")
            run("rm", "fixture-extra:q8_0")
            assert (files / third).exists()
            run("rm", "fixture-extra:f16")
            assert not (files / third).exists() and not (files / asset).exists()
            # Ahead of time, two at once: each file is downloaded once.
            since = len(seen)
            pulls = [subprocess.Popen([executable, "pull", "fixture-extra", "--extras"], env=fresh,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
            for pull in pulls:
                _, error = pull.communicate(timeout=30)
                assert pull.returncode == 0, error
            assert asked(since) == sorted([asset, "LICENSE", "LICENSE.md"]) and len(seen) == since + 4, seen[since:]
            run("rm", "fixture-extra")

            # The same over HTTP: the listing says what is missing, and a download can ask for it.
            with socket.socket() as free:
                free.bind(("127.0.0.1", 0))
                port = free.getsockname()[1]
            served = subprocess.Popen([executable, "serve", "--port", str(port), "--no-ui"], env=fresh,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            address = f"http://127.0.0.1:{port}"

            def listed():
                deadline = time.monotonic() + 20
                while True:
                    try:
                        with urllib.request.urlopen(address + "/v1/models", timeout=5) as reply:
                            return next(m for m in json.load(reply)["data"] if m["id"] == "fixture-extra")
                    except OSError:
                        assert time.monotonic() < deadline and served.poll() is None, "serve did not answer"
                        time.sleep(0.05)

            def post(body):
                request = urllib.request.Request(address + "/v1/models/pull", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=10) as reply:
                    return json.load(reply)

            try:
                missing = [{"param": name, "value": True, "missing_bytes": len(extra_payload)}
                           for name in ("notes", "paragraphs")]  # the files in their order
                assert listed()["extras"] == missing, listed()
                here = [dict(entry, missing_bytes=0) for entry in missing]
                own = lambda: next(p for p in listed()["precisions"] if p["id"] == "q8_0")["extras"]
                assert own() == [{"param": "pack", "value": ["de", "fr"], "missing_bytes": len(extra_payload)}], own()
                since = len(seen)
                for wrong in ({"pak": "de"}, {"pack": "es"}, {"paragraphs": "true"}):
                    try:
                        post({"model": "fixture-extra", "extras": wrong})
                    except urllib.error.HTTPError as error:
                        assert error.code == 400, (wrong, error.code)
                    else:
                        raise AssertionError(f"{wrong} was accepted")
                assert not seen[since:], seen[since:]
                reply = post({"model": "fixture-extra", "extras": {"pack": "de"}})
                assert reply["model"] == 'fixture-extra:q8_0 --extras {"pack":"de"}', reply
                deadline = time.monotonic() + 20
                while own()[0]["missing_bytes"]:
                    assert time.monotonic() < deadline, listed()
                    time.sleep(0.05)
                assert asked(since) == sorted([asset, "LICENSE"]) and listed()["extras"] == missing, seen[since:]
                for body, wanted in (({"model": "fixture-extra"}, missing), ({"model": "fixture-extra", "extras": True}, here)):
                    since = len(seen)
                    post(body)
                    deadline = time.monotonic() + 20
                    while not listed()["pulled"] or listed()["extras"] != wanted:
                        assert time.monotonic() < deadline, listed()
                        time.sleep(0.05)
                    assert asked(since) == ([] if "extras" not in body else ["LICENSE", "LICENSE.md"]), seen[since:]
            finally:
                served.terminate()
                served.wait(timeout=10)

        def check_retries(server, partial):
            nonlocal mode
            # After ten retries (waits of 1, 2, 4, 8 and 16 s, then 30 s five times: 181 s) the failure is
            # reported as before. A connection that is refused gets the same retries; it runs alongside, in its own
            # cache, so the test waits out the backoff once.
            retry_window = 181
            with socket.socket() as unlistening:
                unlistening.bind(("127.0.0.1", 0))
                refused_port = unlistening.getsockname()[1]
                # macOS does not refuse a connection to a port that is bound but not listening: it drops it, and each
                # attempt then waits out the 15 s connect timeout. There the port is let go, so that it refuses.
                if sys.platform == "darwin":
                    unlistening.close()
                refused_start = time.monotonic()
                refused = subprocess.Popen(
                    [executable, "pull", "fixture-one"],
                    env={**env, "HF_TOKEN": "", "MULTIMODAL_HOME": str(Path(tmp) / "refused-cache"),
                         "HF_ENDPOINT": f"http://127.0.0.1:{refused_port}"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                # So do the pulls over slow connections.
                slow = {kind: subprocess.Popen(
                    [executable, "pull", "fixture-one"],
                    env={**env, **({"HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "*"} if kind.endswith("curl") else {}),
                         **({"MULTIMODAL_DOWNLOAD_PIECE_BYTES": "5"} if kind.startswith("crawl") else {}),
                         "HF_TOKEN": "", "MULTIMODAL_HOME": str(Path(tmp) / kind),
                         "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}/{kind}"},
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for kind in paced}
                try:
                    mode = "drop always"
                    broken["count"] = 0
                    start = time.monotonic()
                    failure = cli("pull", "fixture-one", code=3, timeout=retry_window + 60)
                    assert any(text in failure.stderr for text in (
                        "network read failed (connection closed or stalled)",  # built-in HTTPS client
                        "network connection ended before the download completed",  # curl
                        "server ended the download early",
                    )), failure.stderr
                    assert broken["count"] == 11 and time.monotonic() - start >= retry_window, broken
                    partial.unlink(missing_ok=True)
                    _, error = refused.communicate(timeout=60)
                    for kind, pull in slow.items():
                        if kind.startswith("line"):
                            assert pull.poll() is None, (kind, paced)
                            continue
                        _, failed = pull.communicate(timeout=60)
                        assert pull.returncode == 0, (kind, failed, paced)
                finally:
                    for process in (refused, *slow.values()):
                        process.kill()
                        process.wait()
                assert refused.returncode == 3, (refused.returncode, error)
                assert "network error" in error or "could not connect" in error, error
                assert time.monotonic() - refused_start >= retry_window, "a refused connection is retried with backoff"
                # A slow connection is replaced at the byte it had reached. On a slow line that happens twice in
                # three minutes, and on a server that starts every file again it happens once.
                for client in ("built-in", "curl"):
                    reached = {kind: [int(asked[6:-1]) if asked else 0 for asked in paced[f"{kind}-{client}"]]
                               for kind in ("first", "line", "whole", "refused")}
                    assert len(reached["first"]) == 2 and 0 < reached["first"][1] < 20, paced
                    assert len(reached["line"]) == 3 and 0 < reached["line"][1] < reached["line"][2], paced
                    # A server too busy for another connection is asked again.
                    assert len(reached["refused"]) == 3 and 0 < reached["refused"][1] == reached["refused"][2], paced
                    # curl reports that it cannot resume, and asks once more for the whole file.
                    assert 0 < reached["whole"][1] < 20 and reached["whole"][2:] in ([], [0]), paced
                    # 11 pieces over 8 connections: each connection tries another twice, not twice for each piece.
                    assert 11 < len(paced[f"crawl-{client}"]) <= 11 + 2 * 8, paced

        with ThreadingHTTPServer(("127.0.0.1", 0), Mirror) as server:
            env.update(
                MULTIMODAL_HOME=str(home),
                MULTIMODAL_CATALOG_DIR=str(catalog),
                MULTIMODAL_RUNNER_DIR=str(Path(tmp) / "missing-runners"),
                HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}",
            )
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                dest = home / "models" / repo / revision / asset
                partial = dest.with_name(dest.name + ".part")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if retries:
                    check_retries(server, partial)
                    print("pull: the whole retry window for broken and refused connections, and replaced slow "
                          "connections passed")
                    return
                partial.write_bytes(payload[:19])
                full = cli("pull", "fixture-huge", "--device", "cpu", code=3).stderr
                assert re.fullmatch(r"warning: fixture-huge:q8_0 needs about 80000 GB of memory and this computer has \S+ GB" "\n"
                                    r"error: not enough disk space in .+: 79976\.4 GB needed, \S+ [GMk]?B free" "\n"
                                    "hint: free space, or set MULTIMODAL_HOME to a folder on another disk\n", full), full
                large = Path(tmp) / "large.wav"
                with large.open("wb") as recording:
                    recording.truncate(300_000_000)
                refused = cli("run", "whisper", str(large), code=1).stderr
                assert "up to 268.4 MB, and this is 300.0 MB" in refused and "MP3" in refused, refused
                large.unlink()
                assert not seen, "a download that cannot fit or a recording that is too large reached the network"
                unavailable = f"error: fixture-one files are unavailable (HTTP 401); set HF_TOKEN if {repo} is private.\n"
                assert cli("pull", "fixture-one", code=3).stderr == unavailable
                assert cli("run", "fixture-one", "Hello", code=3).stderr == unavailable
                assert cli("pull", "whisper", code=3).stderr == (
                    f"error: whisper files are unavailable (HTTP 401); set HF_TOKEN if {repo} is private.\n"
                )
                mode = "missing"
                assert cli("pull", "fixture-one", code=3).stderr == unavailable.replace("401", "404")
                if publisher_file:
                    # Exercise the resolve URL through the relay without fetching any weights.
                    source = release["file_sources"][publisher_file]
                    address = f"/{source['repository']}/resolve/{source['revision']}/{quote(source['path'])}"
                    first = len(seen)
                    missing = cli("pull", "fixture-publisher", "--device", "cpu", code=3)
                    assert "HTTP 404" in missing.stderr, missing.stderr
                    assert {path for path, _, _ in seen[first:]} == {address}, seen[first:]
                    assert not (home / "models" / repo / revision / publisher_file).exists()
                mode = "resume"
                assert cli("pull", "fixture-one", token="wrong-loopback-token", code=3).stderr == (
                    "error: access to fixture-one files was denied (HTTP 403)\n"
                    f"hint: check access to {repo} and the permissions of HF_TOKEN\n"
                )

                assert cli("pull", "fixture-one", token="revoked-loopback-token", code=3).stderr == (
                    "error: Hugging Face rejected HF_TOKEN (HTTP 401)\n"
                    "hint: check the token at https://huggingface.co/settings/tokens and set HF_TOKEN to it\n"
                )
                calls = len(seen)
                assert cli("pull", "fixture-one", token='"loopback-test-token"', code=3).stderr == (
                    "error: HF_TOKEN contains quotes\n"
                    "hint: set HF_TOKEN to the token alone, without the quotes from the .env line\n"
                )
                assert len(seen) == calls, "a quoted token reached the network"

                mode = "gate header"
                calls = len(seen)
                error = cli("pull", "whisper", code=3).stderr
                assert error == (
                    "error: this model is gated on Hugging Face\n"
                    f"hint: accept the licence at {gated_model['license_url']}, then set HF_TOKEN\n"
                )
                assert len(seen) == calls + 1 and seen[-1][1] is None
                mode = "gate body"
                assert cli("pull", "fixture-one", code=3).stderr == (
                    "error: this model is gated on Hugging Face\n"
                    f"hint: accept the licence at https://huggingface.co/{repo}, then set HF_TOKEN\n"
                )
                assert partial.read_bytes() == payload[:19]
                mode = "resume"
                token = "loopback-test-token"
                token_file = hf_home / "token"
                token_file.write_bytes(b"loopback-test-token\r\n")
                result = json.loads(cli("pull", "fixture-one", "--json").stdout)
                token_file.write_text("wrong-loopback-token\n", encoding="utf-8")
                assert not result["cache_hit"] and dest.read_bytes() == payload and not partial.exists()
                assert seen[-1][2] == "bytes=19-"
                # A model that is too large for this computer: `pull` and `run` warn and go on.
                warned = cli("pull", "fixture-big", "--device", "cpu").stderr
                assert re.fullmatch(r"warning: fixture-big:q8_0 needs about 110000 GB of memory and this computer has \S+ GB"
                                    r" \(try fixture-big:f16\)" "\n", warned), warned
                assert warned in cli("run", "fixture-big", "Hello", "--device", "cpu", code=4).stderr
                assert not cli("pull", "fixture-one", "--device", "cpu").stderr
                assert not cli("pull", "fixture-mapped", "--device", "cpu").stderr
                assert not cli("pull", "fixture-rss", "--device", "cpu").stderr
                assert "warning: fixture-need:q8_0 needs about 110000 GB" in cli("pull", "fixture-need", "--device", "cpu").stderr
                for name in ("fixture-big", "fixture-mapped", "fixture-need", "fixture-rss"):
                    cli("rm", name)  # they name the same file as fixture-one
                # A pull with another text encoder records itself, `list` shows it, and `rm` drops the record.
                refs = dest.parent.joinpath(".refs")
                cli("pull", "fixture-encoder", "--text-encoder", "small")
                assert len(list(refs.glob("fixture-encoder*.json"))) == 1
                listed = {m["id"]: m["pulled"] for m in json.loads(cli("list", "--json").stdout)["models"]}
                assert listed["fixture-encoder"] == ["q8_0"], listed
                # An assistant downloads nothing, so its call names the encoder that is here and gets as far as the runner.
                call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "speak", "arguments": {"model": "fixture-encoder", "text": "Hello"}}}
                with subprocess.Popen([executable, "mcp"], env=dict(env, HOME=tmp), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True) as mcp:
                    mcp.stdin.write(json.dumps(call) + "\n")
                    mcp.stdin.flush()
                    reply = json.loads(mcp.stdout.readline())["result"]
                    mcp.stdin.close()
                assert "runner 'qwen-tts' was not found" in reply["content"][0]["text"], reply
                cli("rm", "fixture-encoder")
                assert not list(refs.glob("fixture-encoder*.json")) and dest.exists()
                calls = len(seen)
                for name in ("fixture-one", "fixture-two"):
                    result = json.loads(cli("pull", name, "--json").stdout)
                    assert result["cache_hit"]
                assert "runner 'qwen-tts' was not found" in cli("run", "fixture-one", "Hello", code=4).stderr
                dest.write_bytes(payload[:19])
                with subprocess.Popen([executable, "run", "fixture-one", "Hello"], env=dict(env, MULTIMODAL_MCP_CALL="1"),
                                      stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as run:
                    assert run.wait(timeout=20) == 3 and "is incomplete\nhint: run: multimodal pull fixture-one" in run.stderr.read()
                dest.write_bytes(payload)
                assert cli("pull", "fixture-one").returncode == 0 and len(seen) == calls, "a run for an assistant downloads"
                assert len(seen) == calls

                # An edit that changes mtime must be repaired before even trying to start a runner.
                stat = dest.stat()
                dest.write_bytes(b"X" + payload[1:])
                os.utime(dest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
                assert "runner 'qwen-tts' was not found" in cli("run", "fixture-one", "Hello", token=token, code=4).stderr
                assert dest.read_bytes() == payload and len(seen) == calls + 1
                token_file.unlink()

                cli("rm", "fixture-one")
                assert dest.read_bytes() == payload
                # An older release recorded fixture-two:q8_0 as its own model, "fixture-old".
                old_record = home / "models" / repo / revision / ".refs" / "fixture-old--q8_0.json"
                old_record.write_text(json.dumps([asset]), encoding="utf-8")
                cli("rm", "fixture-old")
                assert not dest.exists() and not old_record.exists()

                # A model whose files changed since its pull: `rm` and the next pull both remove the earlier ones,
                # keep a file that another model names, and never leave the cache folder.
                record = old_record.with_name("fixture-one--q8_0.json")
                earlier, shared, outside = dest.with_name("earlier.onnx"), dest.with_name("shared.onnx"), home / "outside"
                for command in ("rm", "pull"):
                    for path in (earlier, shared, outside):
                        path.write_bytes(b"earlier weights")
                    record.write_text(json.dumps([asset, earlier.name, shared.name, os.path.relpath(outside, dest.parent)]),
                                      encoding="utf-8")
                    old_record.write_text(json.dumps([shared.name]), encoding="utf-8")
                    cli(command, "fixture-one", token=token)
                    assert not earlier.exists() and shared.exists() and outside.exists(), command
                # A file that only an older model name records is removed, and counted.
                earlier.write_bytes(b"earlier weights")
                old_record.write_text(json.dumps([earlier.name]), encoding="utf-8")
                assert json.loads(cli("rm", "fixture-old", "--json").stdout)["removed_files"] == 1 and not earlier.exists()
                # Another model's unreadable record does not fail a pull that has its files.
                earlier.write_bytes(b"earlier weights")
                record.write_text(json.dumps([asset, earlier.name]), encoding="utf-8")
                old_record.write_text("", encoding="utf-8")
                cli("pull", "fixture-one", token=token)
                assert json.loads(record.read_text(encoding="utf-8")) == [asset] and earlier.exists()
                earlier.unlink()
                old_record.write_text(json.dumps([shared.name]), encoding="utf-8")
                cli("rm", "fixture-one")
                assert not dest.exists()
                for path in (old_record, shared, outside):
                    path.unlink()

                # `rm` of another model finishes while a pull is running, and keeps a file the pull claimed.
                other = "layout-map.json"
                manifest["id"] = "fixture-other"
                manifest["precisions"]["q8_0"].update(files=[other, asset], aliases=[])
                (catalog / "fixture-other.json").write_text(json.dumps(manifest), encoding="utf-8")
                dest.with_name(other).write_bytes(b"other weights")
                mode = "hold"
                pulling = subprocess.Popen([executable, "pull", "fixture-one"], env={**env, "HF_TOKEN": token},
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    assert held.wait(10), "the pull did not start"
                    partial.write_bytes(payload[:19])
                    cli("rm", "fixture-other", timeout=8)
                    assert not dest.with_name(other).exists() and partial.exists()
                    release_held.set()
                    _, error = pulling.communicate(timeout=20)
                finally:
                    release_held.set()
                    pulling.kill()
                    pulling.wait()
                assert pulling.returncode == 0 and dest.read_bytes() == payload, error

                # The GGUF that a stopped pull left after taking its files out goes with the next `run`.
                unpacked, pack = next(iter(release["packed"].items()))
                (catalog / "fixture-packed.json").write_text(json.dumps(
                    {**manifest, "id": "fixture-packed", "precisions": {
                        "q8_0": {**manifest["precisions"]["q8_0"], "files": [unpacked]}}}), encoding="utf-8")
                for path in (dest.parent / unpacked, dest.parent / ".verified" / unpacked, dest.parent / pack):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                os.utime(dest.parent / unpacked, ns=(dest.stat().st_atime_ns, dest.stat().st_mtime_ns))
                checked = (dest.parent / ".verified" / asset).read_text(encoding="utf-8")
                (dest.parent / ".verified" / unpacked).write_bytes(
                    checked.replace(release["sha256"][asset], release["sha256"][unpacked]).encode())
                assert "runner 'qwen-tts' was not found" in cli("run", "fixture-packed", "Hello", code=4).stderr
                assert (dest.parent / unpacked).exists() and not (dest.parent / pack).exists(), "the GGUF stayed"
                cli("rm", "fixture-packed")

                # `run` of a model that is ready does not wait for that download either.
                held.clear()
                release_held.clear()
                pulling = subprocess.Popen([executable, "pull", "fixture-other"], env={**env, "HF_TOKEN": token},
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    assert held.wait(10), "the pull did not start"
                    assert "runner 'qwen-tts' was not found" in cli("run", "fixture-one", "Hello", code=4, timeout=8).stderr
                    record.unlink()  # As when its files came with another model: it only has to be recorded.
                    assert "runner 'qwen-tts' was not found" in cli("run", "fixture-one", "Hello", code=4, timeout=8).stderr
                    assert json.loads(record.read_text(encoding="utf-8")) == [asset]
                    dest.write_bytes(payload)  # A new time: the file is checked again, so this one waits.
                    waiting = subprocess.Popen([executable, "run", "fixture-one", "Hello"], env={**env, "HF_TOKEN": token},
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    try:
                        waiting.wait(2)
                        raise AssertionError("a changed file was not checked")
                    except subprocess.TimeoutExpired:
                        pass
                    if os.name != "nt":  # Ctrl-C ends an `rm` that waits for the download of its own model.
                        removing = subprocess.Popen([executable, "rm", "fixture-other"], env=env, stderr=subprocess.PIPE, text=True)
                        time.sleep(1)
                        assert removing.poll() is None, "rm did not wait for the download"
                        removing.send_signal(signal.SIGINT)
                        assert "waiting for another download" in removing.communicate(timeout=5)[1] and removing.returncode == 130
                finally:
                    release_held.set()
                    pulling.wait(20)
                assert waiting.wait(20) == 4 and pulling.returncode == 3

                # A pull that fails gives up its claim, and keeps the reference of an earlier pull of the same model.
                cli("pull", "fixture-two")
                manifest["id"] = "fixture-two"
                (catalog / "fixture-two.json").write_text(json.dumps(manifest), encoding="utf-8")
                assert "HTTP 404" in cli("pull", "fixture-two", token=token, code=3).stderr
                cli("rm", "fixture-one")
                assert dest.exists(), "a failed second pull lost the reference of the first"
                manifest["precisions"]["q8_0"]["files"] = [asset]
                (catalog / "fixture-two.json").write_text(json.dumps(manifest), encoding="utf-8")
                assert "HTTP 404" in cli("pull", "fixture-other", token=token, code=3).stderr
                cli("rm", "fixture-two")
                assert not dest.exists(), "a failed pull kept its claim"

                # `rm` keeps a file that another model's stopped download has, until that model is removed too.
                stopped = record.with_name("fixture-other--q8_0.unfinished")
                cli("pull", "fixture-one", token=token)
                stopped.write_text(json.dumps([asset]), encoding="utf-8")
                cli("rm", "fixture-one")
                assert dest.exists() and stopped.exists(), "rm took a file from another model's stopped download"
                cli("rm", "fixture-other")
                assert not dest.exists() and not stopped.exists()

                # A killed pull leaves only its claim. When the next one stops before anything new arrives, what the first
                # left is still recorded, so that it stays shown and can be deleted.
                claim, stopped = (record.with_name(f"fixture-one--q8_0{end}") for end in (".pull.json", ".unfinished"))
                held.clear()
                release_held.clear()
                pulling = subprocess.Popen([executable, "pull", "fixture-one"], env={**env, "HF_TOKEN": token},
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    assert held.wait(10), "the pull did not start"
                    partial.write_bytes(payload[:19])
                finally:
                    pulling.kill()
                    pulling.wait()
                    release_held.set()
                assert claim.exists() and not stopped.exists()
                mode = "missing"
                assert "HTTP 404" in cli("pull", "fixture-one", token=token, code=3).stderr
                assert stopped.exists() and not claim.exists() and partial.exists(), "a killed pull's part lost its record"
                cli("rm", "fixture-one")
                assert not stopped.exists() and not partial.exists()
                mode = "resume"

                # A large file comes over several Range requests (here a few bytes are large), with each client. A piece
                # that breaks is resumed, a stopped pull goes on from what each piece has, and a mirror without ranges
                # still serves the file. A piece answered with an error is asked for again over one connection, and
                # nothing that is already here is fetched again, by this pull or by the next one. A file that is not
                # there is asked for once and leaves nothing behind.
                proxied = {"HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "*"}
                for client, proxy in (("built-in", {}), ("curl", proxied)):
                    each = [f"bytes={first}-{first + 3}" for first in range(0, 48, 4)] + ["bytes=48-54"]
                    new, again = sorted([*each, "bytes=9-11"]), sorted([*each, "bytes=8-11"])
                    for case, mirror, have, asked in (
                            ("new", "pieces", {}, new),
                            ("stopped", "pieces", {"": payload[:4], ".30": payload[30:40]},
                             ["bytes=4-29", "bytes=40-54"]),
                            ("joining", "pieces", {"": payload[:40], ".30": payload[30:]}, []),
                            ("no ranges", "norange", {}, None),
                            ("gone", "gone", {}, ["bytes=0-3"]),
                            ("busy once", "busyonce", {}, again),
                            ("busy", "busy", {}, again),
                            ("after busy", "pieces", {}, ["bytes=8-11", "bytes=9-11"])):
                        cache = Path(tmp) / f"{case.removeprefix('after ')}-{client}"
                        stored = cache / "models" / repo / revision
                        stored.mkdir(parents=True, exist_ok=True)
                        for suffix, data in have.items():
                            (stored / f"{asset}.part{suffix}").write_bytes(data)
                        ranged.clear()
                        result = subprocess.run(
                            [executable, "pull", "fixture-one"], capture_output=True, text=True, timeout=28,
                            env={**env, **proxy, "HF_TOKEN": "", "MULTIMODAL_HOME": str(cache),
                                 "MULTIMODAL_DOWNLOAD_PIECE_BYTES": "4",  # 13 pieces over 8 connections
                                 "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}/{mirror}"})
                        if mirror == "busy":
                            assert result.returncode and "HTTP 503" in result.stderr, (case, client, result.stderr)
                        elif mirror == "gone":
                            assert result.returncode and "HTTP 404" in result.stderr, (case, client, result.stderr)
                            assert not list(stored.glob("*.part*")), (case, client)
                        else:
                            assert result.returncode == 0, (case, client, result.stderr, ranged)
                            assert (stored / asset).read_bytes() == payload, (case, client)
                            assert not list(stored.glob("*.part*")), (case, client)
                        assert len(ranged) > 1 if asked is None else sorted(ranged) == asked, (case, client, ranged)

                mode = "bad checksum"
                failure = cli("pull", "fixture-one", token=token, code=3)
                assert failure.stderr.startswith(f"error: SHA-256 verification failed for '{asset}'\n")
                assert not dest.exists() and not partial.exists()

                mode = "ignore range"
                partial.write_bytes(b"corrupt prefix")
                result = cli("pull", "fixture-one", token=token)
                assert re.fullmatch(rf"fixture-one:q8_0 pulled  {len(payload)} B  \d+\.\d s\n", result.stdout)
                assert cli("pull", "fixture-one", token=token).stdout == "fixture-one:q8_0 already up to date\n"
                assert dest.read_bytes() == payload and not partial.exists()

                mode = "public"
                dest.write_bytes(b"damaged cache entry")
                result = json.loads(cli("pull", "fixture-one", "--json").stdout)
                assert not result["cache_hit"] and dest.read_bytes() == payload
                dest.unlink()
                mode = "server error"
                assert "HTTP 502" in cli("pull", "fixture-one", code=3).stderr

                # A transfer that breaks part-way is retried within the same pull: each retry asks the resolve URL
                # again (a fresh signed redirect) and resumes from the partial file with Range.
                resolve = f"/{repo}/resolve/{revision}/{asset}"
                for mode in ("drop once", "stall once"):
                    broken["count"] = 0
                    calls = len(seen)
                    start = time.monotonic()
                    result = json.loads(cli("pull", "fixture-one", "--json", timeout=40).stdout)
                    assert not result["cache_hit"] and dest.read_bytes() == payload and not partial.exists(), mode
                    requests = seen[calls:]
                    assert [path for path, _, _ in requests if path == resolve] == [resolve, resolve], (mode, requests)
                    assert requests[-1][0].startswith("/cdn/") and requests[-1][2] == "bytes=19-", (mode, requests)
                    assert broken["count"] == 1 and time.monotonic() - start >= 1, mode
                    dest.unlink()
                if os.name != "nt":  # the retry notice is shown on a terminal only, like the progress line
                    broken["count"] = 0
                    mode = "drop once"
                    controller, terminal = os.openpty()
                    subprocess.run([executable, "pull", "fixture-one"], env={**env, "HF_TOKEN": ""},
                                   stdout=subprocess.PIPE, stderr=terminal, timeout=40, check=True)
                    shown = b""  # read before closing the terminal: macOS discards unread output on close
                    while select.select([controller], [], [], 1)[0]:
                        shown += os.read(controller, 4096)
                    os.close(terminal)
                    os.close(controller)
                    assert b"retrying " in shown and b"attempt 2/11 in 1 s" in shown, shown
                    dest.unlink()
                mode = "public"
                check_extras(server)
            finally:
                server.shutdown()
                thread.join()
    print("pull: private or missing repo, gated 403, Range resume, several ranges at once, in-pull retry of broken or "
          "stalled transfers, verified cache hits, shared rm, checksum failure, "
          "and anonymous repair passed")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()), sys.argv[2:] == ["retries"])
