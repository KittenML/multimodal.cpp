#!/usr/bin/env python3
"""Pin a Multimodal.cpp media model selector for a local InferenceKit capture."""

import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selector", help="Multimodal.cpp model selector, including precision")
    parser.add_argument("--backend-port", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=310)
    args = parser.parse_args()
    model = args.selector.split(":", 1)[0]

    class Route(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ("/v1/images/generations", "/v1/clips"):
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model", model) != model:
                self.send_error(400, "Fixture model differs from the pinned benchmark model")
                return
            body["model"] = args.selector
            self.forward(json.dumps(body).encode())

        def do_GET(self):
            if self.path not in ("/health", "/v1/models"):
                self.send_error(404)
                return
            self.forward()

        def forward(self, body=None):
            conn = HTTPConnection("127.0.0.1", args.backend_port, timeout=args.timeout)
            try:
                conn.request(self.command, self.path, body, {"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    self.send_response(response.status)
                    for key in ("Content-Type", "Content-Length"):
                        value = response.getheader(key)
                        if value is not None:
                            self.send_header(key, value)
                    self.end_headers()
                    shutil.copyfileobj(response, self.wfile)
            finally:
                conn.close()

    ThreadingHTTPServer(("127.0.0.1", args.port), Route).serve_forever()


if __name__ == "__main__":
    main()
