#!/usr/bin/env python3
"""Static file server for label_tool.html that also accepts POST /save to write
the labeled spots JSON straight into spots/<name>.json on this machine.

Usage:
    python3 label_server.py [port]   # default port 8765
"""
import http.server
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SPOTS_DIR = ROOT / "spots"
SPOTS_DIR.mkdir(exist_ok=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(f"invalid json: {e}".encode())
            return

        video = data.get("video", "spots")
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(video).stem) or "spots"
        out_path = SPOTS_DIR / f"{stem}.json"
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"saved": str(out_path.relative_to(ROOT))}).encode())

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{fmt % args}\n")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"serving {ROOT} on http://0.0.0.0:{port}  (open /label_tool.html)")
    server.serve_forever()
