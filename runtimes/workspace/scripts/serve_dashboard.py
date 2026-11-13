#!/usr/bin/env python3
"""Serve the canonical dashboard from any working directory, on loopback only."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        aliases = {
            "/": "/visualization/index.html",
            "/index.html": "/visualization/index.html",
            "/case_dashboard_20260911/index.html": "/visualization/cases/index.html",
            "/experiments/recurrent720_20260908/case_dashboard_20260911/index.html": "/visualization/cases/index.html",
        }
        if path in aliases:
            self.send_response(302)
            self.send_header("Location", aliases[path])
            self.end_headers()
            return
        super().do_GET()


def create_server(port=8780):
    handler = partial(DashboardHandler, directory=str(ROOT))
    for candidate in range(port, port + 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", candidate), handler)
        except OSError as error:
            if error.errno not in (48, 98):
                raise
    raise RuntimeError("No free dashboard port in the requested range")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    server = create_server(args.port)
    print(f"Dashboard: http://127.0.0.1:{server.server_port}/visualization/index.html", flush=True)
    server.serve_forever()
