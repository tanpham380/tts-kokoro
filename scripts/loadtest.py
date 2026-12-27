#!/usr/bin/env python3
"""Concurrent-client load test for the VieNeu-TTS server.

Hammers the model-free routes so it runs without a GPU or weights:
``/health``, ``/v1/models``, ``/v1/voices``, ``/v1/config``, ``/metrics``.
``/v1/models`` answers 503 while the model loads; that is a valid response
and counts as success.

Usage:
    python scripts/loadtest.py [BASE_URL] [--clients N] [--requests N]

Exits non-zero when the error rate (non-2xx/503 responses or transport
errors) exceeds 1% or the p95 latency exceeds 2 seconds.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

ROUTES = ("/health", "/v1/models", "/v1/voices", "/v1/config", "/metrics")
OK_STATUS = {200, 503}  # 503 = model still loading, a valid answer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", nargs="?", default="http://127.0.0.1:8880")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--requests", type=int, default=400)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    client = httpx.Client(base_url=base, timeout=10.0)
    latencies: list[float] = []
    errors = 0
    started = time.perf_counter()

    def one(i: int) -> tuple[float, int | None]:
        route = ROUTES[i % len(ROUTES)]
        begin = time.perf_counter()
        try:
            response = client.get(route)
            return time.perf_counter() - begin, response.status_code
        except httpx.HTTPError:
            return time.perf_counter() - begin, None

    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        for _latency, status in pool.map(one, range(args.requests)):
            latencies.append(_latency)
            if status is None or status not in OK_STATUS:
                errors += 1

    elapsed = time.perf_counter() - started
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    rps = len(latencies) / elapsed
    error_rate = errors / len(latencies)

    print(f"requests={len(latencies)} clients={args.clients} elapsed={elapsed:.2f}s")
    print(f"rps={rps:.1f} p50={p50 * 1000:.1f}ms p95={p95 * 1000:.1f}ms")
    print(f"errors={errors} error_rate={error_rate:.2%}")

    client.close()
    if error_rate > 0.01:
        print("FAIL: error rate above 1%")
        return 1
    if p95 > 2.0:
        print("FAIL: p95 latency above 2s")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
