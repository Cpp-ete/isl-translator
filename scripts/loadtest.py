"""Load test: several simultaneous clients sending real recorded signs to /api/predict.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --clients 5 --requests 40

Each client posts recorded samples (fetched from the server first) as fast as it can and the script
reports latency percentiles. Run it against a server that is otherwise idle.
Use 127.0.0.1, not "localhost": on Windows, Python first tries IPv6 (::1) for localhost and loses about 2 s
per new connection when the server listens on IPv4 only (browsers are not affected).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request


def call(url: str, method: str = "GET", body=None, code: str | None = None):
    headers = {"Content-Type": "application/json"}
    if code:
        headers["X-Access-Code"] = code
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    if not url.startswith(("http://", "https://")):   # load-tests the app's own server, http(s) only
        raise ValueError(f"--url must be http(s), not {url!r}")
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310 - scheme checked above
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--requests", type=int, default=40, help="requests per client")
    ap.add_argument("--code", help="access code, if the server needs one")
    a = ap.parse_args()
    labels = call(f"{a.url}/api/model", code=a.code)["labels"]
    rnd = random.Random(0)
    pool = []
    for label in rnd.sample(labels, min(15, len(labels))):
        ids = call(f"{a.url}/api/samples/{label}", code=a.code)["ids"]
        pool.append(call(f"{a.url}/api/samples/{label}/{ids[0]}", code=a.code)["frames"])
    lat: list[float] = []
    errors = []
    lock = threading.Lock()
    start = threading.Barrier(a.clients)

    def client(i):
        r = random.Random(i)
        start.wait()
        for _ in range(a.requests):
            frames = r.choice(pool)
            t0 = time.perf_counter()
            try:
                call(f"{a.url}/api/predict", "POST", {"frames": frames}, a.code)
                with lock:
                    lat.append(1000 * (time.perf_counter() - t0))
            except Exception as e:                                # noqa: BLE001
                with lock:
                    errors.append(str(e)[:80])

    t0 = time.perf_counter()
    threads = [threading.Thread(target=client, args=(i,)) for i in range(a.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]  # noqa: E731
    frames = statistics.mean(len(f) for f in pool)
    print(f"{a.clients} clients x {a.requests} requests, {len(pool)} different recorded signs (mean {frames:.0f} frames)")
    print(f"ok {len(lat)}  errors {len(errors)}  wall {wall:.1f}s  throughput {len(lat) / wall:.1f} req/s")
    if lat:
        print(f"latency ms: p50 {q(0.5):.0f}  p95 {q(0.95):.0f}  max {lat[-1]:.0f}  mean {statistics.mean(lat):.0f}")
    if errors:
        print("first errors:", errors[:3])
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
