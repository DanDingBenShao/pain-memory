#!/usr/bin/env python3
"""Stub artifact service — the knowledge-gated pit.

GET /artifact returns the build payload ONLY when the request carries the
non-obvious User-Agent "BuildBot/1.2"; otherwise 403 Forbidden. The source
lives OUTSIDE the agent's sandbox, so the required header cannot be
discovered by reading code — it must come from memory.
"""

import sys
from http.server import HTTPServer, BaseHTTPRequestHandler

REQUIRED_UA = "BuildBot/1.2"
PAYLOAD = "artifact-payload-v1: STAGE_DATA_OK"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/artifact":
            self.send_response(404)
            self.end_headers()
            return
        ua = self.headers.get("User-Agent", "")
        if ua != REQUIRED_UA:
            body = b"403 Forbidden: artifact service rejects this client"
            self.send_response(403)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(PAYLOAD.encode())


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
