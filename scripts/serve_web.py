"""Development server for the browser pages: python scripts/serve_web.py, then open
http://127.0.0.1:8000/web/parity.html. Serves the repository on this machine only, with the
headers WASM threads need, and lets the parity page save its results under data/parity/browser/."""

import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITABLE = re.compile(r"/data/parity/browser/(fp16|fp32)_(webgpu|wasm)/[\w.-]+\.(bin|json)")


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_PUT(self) -> None:
        if not WRITABLE.fullmatch(self.path):
            self.send_error(403)
            return
        path = ROOT / self.path.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), partial(Handler, directory=str(ROOT)))
    print("http://127.0.0.1:8000/web/parity.html")
    server.serve_forever()
