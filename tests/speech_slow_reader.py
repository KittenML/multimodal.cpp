"""A client that asks for speech over a WebSocket and stops reading is turned away, and the server goes on."""
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen


def main(server):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "server.json"
        config.write_text(json.dumps({"engines": {"default": {"device_kind": "cpu"}},
                                      "models": [{"name": "stub-tts", "backend": "multimodal"}]}))
        process = subprocess.Popen([server, "--config", config, "--host", "127.0.0.1", "--port", str(port),
                                    "--max-buffered-mb", "1"])
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            for _ in range(3):
                check(port)
                assert process.poll() is None, "the server ended"
        finally:
            process.terminate()
            process.wait(timeout=10)


def turned_away(port):
    lines = urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode().splitlines()
    return sum(float(line.split()[-1]) for line in lines if 'reason="slow_reader"' in line)


def check(port):
    before = turned_away(port)
    with socket.socket() as conn:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        conn.settimeout(20)
        conn.connect(("127.0.0.1", port))

        def send(event):
            data = json.dumps(event).encode()
            size = bytes([0x80 | len(data)]) if len(data) < 126 else b"\xfe" + len(data).to_bytes(2, "big")
            conn.sendall(b"\x81" + size + bytes(4) + data)

        conn.sendall(b"GET /v1/audio/speech/stream?model=stub-tts HTTP/1.1\r\nHost: a\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
                     b"Sec-WebSocket-Key: c2VydmUtdGVzdC1rZXkhIQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
        for _ in range(20):
            send({"type": "input_text.append", "text": "a" * 600})
            send({"type": "input_text.commit"})
        for _ in range(200):  # reads nothing until the server gives up
            if turned_away(port) > before:
                break
            time.sleep(0.05)
        with conn.makefile("rb") as stream:
            while stream.readline() != b"\r\n":
                pass
            opcode = 0
            while opcode != 8:  # whole frames up to the one that closes the session
                head = stream.read(2)
                size = head[1] & 127
                size = int.from_bytes(stream.read({126: 2, 127: 8}[size]), "big") if size > 125 else size
                opcode, data = head[0] & 15, stream.read(size)
        assert (int.from_bytes(data[:2], "big"), data[2:]) == (1008, b"slow reader"), data


if __name__ == "__main__":
    main(sys.argv[1])
