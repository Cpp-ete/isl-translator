"""Regression: the server must not block when whoever started it never reads its output (the e2e tests and
some launchers pipe stdout without reading it; one JSON log line per request used to fill the pipe and hang
every request)."""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_default_server_output_does_not_fill_an_unread_pipe():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k != "ISL_LOG_LEVEL"}
    env.update(ISL_DATA_DIR=tempfile.mkdtemp(prefix="isl-pipe-"), ISL_BACKUP_DAILY="0")
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port), "--no-download"], cwd=ROOT, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)          # deliberately never read
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(150):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1)
                break
            except Exception:
                time.sleep(0.2)
        t0 = time.time()
        for _ in range(400):                                   # far more than a pipe buffer of log lines
            urllib.request.urlopen(base + "/api/vocab", timeout=10).read()
        assert time.time() - t0 < 120
    finally:
        srv.kill()
        srv.wait(10)
