"""Deribit public market data: paging, retrying and rate limiting.

Only public endpoints are used and no key is needed. The paging rule matters: the trade endpoint
returns at most 1000 rows and several trades often share a millisecond, so advancing the cursor to
``last_timestamp + 1`` silently drops trades. The cursor is advanced to ``last_timestamp`` instead
(the bound is inclusive) and rows already seen are removed by ``trade_id``.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

HISTORY = "https://history.deribit.com/api/v2/public/"
LIVE = "https://www.deribit.com/api/v2/public/"
PAGE = 1000
DAY_MS = 86_400_000

Fetch = Callable[[str, dict[str, Any]], dict[str, Any]]


class PagingStall(RuntimeError):
    """A full page of trades shares one timestamp, so the time cursor cannot advance."""


class RateLimiter:
    """At most one request start every ``min_interval`` seconds, across threads."""

    def __init__(self, min_interval: float) -> None:
        self._gap = min_interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._gap
        time.sleep(max(0.0, start - now))


class Client:
    """JSON-RPC over GET with exponential back-off on every transport or server error."""

    def __init__(self, base: str = HISTORY, min_interval: float = 0.2, max_tries: int = 9) -> None:
        self.base = base
        self.limiter = RateLimiter(min_interval)
        self.max_tries = max_tries
        self.retries = 0

    def __call__(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        url = self.base + method + "?" + urllib.parse.urlencode(params)
        for attempt in range(self.max_tries):
            self.limiter.wait()
            try:
                with urllib.request.urlopen(url, timeout=45) as resp:
                    body = json.load(resp)
                if "result" in body:
                    return body["result"]
                reason = str(body.get("error"))
            except urllib.error.HTTPError as err:
                reason = f"HTTP {err.code} {err.read()[:160]!r}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as err:
                reason = repr(err)
            self.retries += 1
            if attempt + 1 < self.max_tries:
                time.sleep(min(120.0, 1.5 * 2**attempt))
        raise RuntimeError(f"giving up after {self.max_tries} tries: {method} {params}: {reason}")


def page_trades(fetch: Fetch, params: dict[str, Any], start_ms: int, end_ms: int, *,
                method: str = "get_last_trades_by_currency_and_time",
                page: int = PAGE) -> list[dict[str, Any]]:
    """All trades with ``start_ms <= timestamp <= end_ms``, each once, in exchange order."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor = start_ms
    while True:
        res = fetch(method, {**params, "start_timestamp": cursor, "end_timestamp": end_ms,
                             "count": page, "sorting": "asc"})
        trades = res["trades"]
        fresh = [t for t in trades if t["trade_id"] not in seen]
        seen.update(t["trade_id"] for t in fresh)
        out.extend(fresh)
        if not res["has_more"] or not trades:
            break
        last = max(t["timestamp"] for t in trades)
        if last <= cursor and not fresh:
            raise PagingStall(f"{len(trades)} trades at {cursor} ms with more to come")
        if last <= cursor and len(trades) >= page:
            raise PagingStall(f"a full page of trades shares timestamp {cursor}")
        cursor = last
    out.sort(key=lambda t: (t["timestamp"], int(t["trade_id"])))
    return out
