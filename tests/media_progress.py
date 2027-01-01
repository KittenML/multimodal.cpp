"""An image request with "stream": true reports the start of the first step, the end of every step and then the same images as a request without it."""

import base64
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

IMAGES, EDITS = "/v1/images/generations", "/v1/images/edits"


def post(port, path, *, timeout=10, **body):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    client.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    response = client.getresponse()
    return response.status, response.getheader("Content-Type"), response


def events(port, path, **body):
    status, kind, response = post(port, path, stream=True, **body)
    assert (status, kind) == (200, "text/event-stream"), (status, kind, response.read())
    return [json.loads(line[5:]) for line in response.read().decode().splitlines() if line]


def main(server):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "server.json"
        config.write_text(json.dumps({"models": [{"name": "test-image", "backend": "test-image", "step_ms": 20}]}))
        process = subprocess.Popen([server, "--config", config, "--host", "127.0.0.1", "--port", str(port)])
        try:
            for _ in range(100):
                assert process.poll() is None, "the server did not start"
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            status, kind, response = post(port, IMAGES, prompt="a kite", steps=3)
            whole = json.loads(response.read())
            assert (status, kind) == (200, "application/json"), whole
            assert base64.b64decode(whole["image_b64"]) == b"a kite" and whole["data"][0]["b64_json"] == whole["image_b64"], whole
            assert whole["device"] == "CPU", whole

            for path, name, more in ((IMAGES, "image_generation", {}), (EDITS, "image_edit", {"image": "aGk="})):
                *steps, last = events(port, path, prompt="a kite", steps=3, **more)
                assert steps == [{"type": name + ".progress", "step": n, "steps": 3} for n in (0, 1, 2, 3)], steps
                assert last["type"] == name + ".completed" and last["b64_json"] == whole["image_b64"], last
                assert last["effective"] == whole["effective"] and "image_b64" not in last, last
                assert last["device"] == whole["device"], last

            # "n" images come with consecutive seeds, and their steps count as one run.
            status, _, response = post(port, IMAGES, prompt="a kite", steps=2, n=3, seed=7)
            several = json.loads(response.read())
            assert status == 200, several
            pictures = [(base64.b64decode(item["b64_json"]), item["seed"]) for item in several["data"]]
            assert pictures == [(b"a kite 7", 7), (b"a kite 8", 8), (b"a kite 9", 9)], several
            assert several["image_b64"] == several["data"][0]["b64_json"] and several["effective"]["seed"] == 7, several
            received = events(port, IMAGES, prompt="a kite", steps=2, n=3, seed=7)
            assert [(event["step"], event["steps"]) for event in received[:7]] == [(n, 6) for n in range(7)], received
            assert [(event["b64_json"], event["seed"], event["effective"]["seed"]) for event in received[7:]] == [
                (item["b64_json"], item["seed"], item["seed"]) for item in several["data"]], received
            previewed = events(port, IMAGES, prompt="a kite", steps=2, n=3, seed=7, preview=True)
            assert [(event["step"], event["steps"]) for event in previewed[:7]] == [(n, 6) for n in range(7)], previewed
            assert all(base64.b64decode(event["preview_b64"]) == b"test preview" for event in previewed[1:7]), previewed
            assert [event["b64_json"] for event in previewed[7:]] == [item["b64_json"] for item in several["data"]], previewed
            assert all("preview_b64" not in event for event in received), received
            for path, body in ((IMAGES, {"preview": True}), (IMAGES, {"preview": "yes", "stream": True}),
                               (EDITS, {"preview": True, "stream": True})):
                status, _, response = post(port, path, prompt="x", **body)
                assert status == 400 and json.loads(response.read())["error"]["param"] == "preview", status
            # Ordinary references are also accepted by the generations route, but cannot opt in to previews.
            reference = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
            for image in (reference, [reference]):
                status, _, response = post(port, IMAGES, prompt="a kite", image=image, stream=True, preview=True)
                assert status == 400 and json.loads(response.read())["error"]["param"] == "preview", status
            empty_reference = events(port, IMAGES, prompt="a kite", steps=1, image=[], preview=True)
            assert empty_reference[1]["preview_b64"] == previewed[1]["preview_b64"], empty_reference
            without_preview = events(port, IMAGES, prompt="a kite", steps=1, image=[reference], preview=False)
            assert without_preview[-1]["b64_json"] == whole["image_b64"], without_preview

            for body in ({"n": 0}, {"n": 11}, {"n": 1.5}, {"n": "2"}):
                status, _, response = post(port, IMAGES, prompt="x", **body)
                assert status == 400 and json.loads(response.read())["error"]["param"] == "n", (body, status)

            # A picture may use all that a request may hold. Allow for the 24 MiB JSON body under ThreadSanitizer.
            status, _, response = post(port, EDITS, timeout=60, prompt="x", steps=1,
                                       image=base64.b64encode(bytes(18 << 20)).decode())
            assert status == 200, response.read()

            # A body nested past what a thread's stack can copy is refused, and the server goes on.
            for path in ("/v1/images/upscale", "/v1/videos/upscale"):
                client = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
                client.request("POST", path, '{"x":' + "[" * 3_000_000 + "]" * 3_000_000 + "}", {"Content-Type": "application/json"})
                response = client.getresponse()
                answer = json.loads(response.read())["error"]
                assert (response.status, answer["param"]) == (400, "body"), (path, response.status, answer)

            # Before the first step a failure is an HTTP error, later it is an event.
            for body, code in (({"prompt": ""}, 400), ({"prompt": "x", "stream": "yes"}, 400), ({"prompt": "fail 0"}, 500)):
                status, kind, response = post(port, IMAGES, **{"stream": True, **body})
                assert (status, kind) == (code, "application/json"), (body, status, response.read())
            *steps, error = events(port, IMAGES, prompt="fail 1")
            assert [event["step"] for event in steps] == [0, 1] and error["type"] == "error", error
            assert error["error"]["message"] == "the test image failed", error

            # A large result comes in pieces, so that a slow reader is never one long write behind.
            _, _, response = post(port, IMAGES, prompt="big", steps=1, stream=True)
            pieces = [size for size in iter(lambda: int(response.fp.readline(), 16), 0) if len(response.fp.read(size + 2)) == size + 2]
            assert len(pieces) == 7 and max(pieces) == 1 << 20, pieces

            # A client that leaves stops the work: 200 more steps would take 4 seconds.
            _, _, response = post(port, IMAGES, prompt="a kite", steps=200, stream=True)
            assert response.readline().startswith(b"data:")
            response.close()
            start = time.monotonic()
            assert len(events(port, IMAGES, prompt="next", steps=1)) == 3 and time.monotonic() - start < 2
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
