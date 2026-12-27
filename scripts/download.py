"""Download Deribit BTC option trades and futures candles into a resumable Parquet cache.

    python scripts/download.py options  --start 2024-11-20 --end 2026-12-26
    python scripts/download.py futures  --start 2024-11-20 --end 2026-12-26
    python scripts/download.py dvol     --start 2024-11-20 --end 2026-12-26

Files are written to a temporary name and then renamed, so an interrupted run never leaves a
partial file and a rerun continues from the first missing one.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from volsurf.data.deribit import DAY_MS, HISTORY, LIVE, Client, page_trades  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UTC = dt.UTC
MIN_FREE_GB = 10  # stop downloading when the data disk has less than this left
OPTION_COLS = [
    "trade_id",
    "trade_seq",
    "timestamp",
    "instrument_name",
    "price",
    "mark_price",
    "iv",
    "index_price",
    "direction",
    "amount",
    "block_trade_id",
    "combo_id",
    "liquidation",
]


class DiskLow(RuntimeError):
    """Free space on the data disk is below the floor."""


def check_disk() -> None:
    free = shutil.disk_usage(RAW.parents[1]).free / 1e9
    if free < MIN_FREE_GB:
        raise DiskLow(f"{free:.1f} GB free, floor is {MIN_FREE_GB} GB")


def to_ms(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def option_day(client: Client, day: dt.date) -> str:
    path = RAW / "options" / f"{day}.parquet"
    if path.exists():
        return f"{day} cached"
    check_disk()
    rows = page_trades(client, {"currency": "BTC", "kind": "option"}, to_ms(day), to_ms(day) + DAY_MS - 1)
    df = pd.DataFrame(rows).reindex(columns=OPTION_COLS)
    for c in ("block_trade_id", "combo_id", "liquidation"):
        df[c] = df[c].astype("string")
    write(df, path)
    return f"{day} rows={len(df)}"


def future_candles(client: Client, name: str, start: int, end: int) -> str:
    path = RAW / "futures_1m" / f"{name}.parquet"
    if path.exists():
        return f"{name} cached"
    parts = []
    step = 3 * DAY_MS
    for s in range(start, end, step):
        check_disk()
        r = client(
            "get_tradingview_chart_data",
            {"instrument_name": name, "start_timestamp": s, "end_timestamp": min(s + step, end) - 1, "resolution": 1},
        )
        if r.get("ticks"):
            parts.append(pd.DataFrame({k: r[k] for k in ("ticks", "open", "high", "low", "close", "volume")}))
    df = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["ticks", "open", "high", "low", "close", "volume"])
    )
    df = df.rename(columns={"ticks": "bar_start"}).drop_duplicates("bar_start").sort_values("bar_start")
    write(df, path)
    return f"{name} bars={len(df)}"


def run(jobs, workers: int) -> int:
    t0, bad = time.time(), 0
    with cf.ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(f, *a): a for f, *a in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                msg = fut.result()
            except DiskLow as err:
                for other in futs:
                    other.cancel()
                print(f"STOPPED {err}", flush=True)
                pool.shutdown(cancel_futures=True)
                return bad + 1
            except Exception as err:  # one bad file must not stop the rest; a rerun retries it
                bad += 1
                msg = f"FAILED {futs[fut][1:]} {err!r}"
            print(f"[{i}/{len(futs)} {time.time() - t0:.0f}s] {msg}", flush=True)
    print(f"DONE failed={bad}", flush=True)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["options", "futures", "dvol"])
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--end", type=dt.date.fromisoformat, required=True, help="last UTC day, inclusive")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-interval", type=float, default=0.2, help="seconds between request starts")
    a = ap.parse_args()
    lo, hi = to_ms(a.start), to_ms(a.end) + DAY_MS
    if a.what == "options":
        client = Client(HISTORY, a.min_interval)
        n = (a.end - a.start).days + 1
        return run([(option_day, client, a.start + dt.timedelta(days=i)) for i in range(n)], a.workers)
    if a.what == "futures":
        hist, client = Client(HISTORY, a.min_interval), Client(LIVE, a.min_interval)
        listed = {
            i["instrument_name"]: i
            for flag in ("true", "false")
            for i in hist("get_instruments", {"currency": "BTC", "kind": "future", "expired": flag})
        }
        listed |= {
            i["instrument_name"]: i
            for i in client("get_instruments", {"currency": "BTC", "kind": "future", "expired": "false"})
        }
        rows = [
            i
            for i in listed.values()
            if i["instrument_name"].startswith("BTC-")
            and i["expiration_timestamp"] > lo
            and i["creation_timestamp"] < hi
        ]
        write(
            pd.DataFrame(
                [
                    {
                        k: i.get(k)
                        for k in (
                            "instrument_name",
                            "creation_timestamp",
                            "expiration_timestamp",
                            "settlement_period",
                            "taker_commission",
                            "maker_commission",
                        )
                    }
                    for i in rows
                ]
            ),
            RAW / "futures_instruments.parquet",
        )
        jobs = [
            (
                future_candles,
                client,
                i["instrument_name"],
                max(lo, i["creation_timestamp"] // 60000 * 60000),
                min(hi, i["expiration_timestamp"]),
            )
            for i in rows
        ]
        return run(jobs, a.workers)
    client = Client(LIVE, a.min_interval)
    parts = []
    for s in range(lo, hi, 30 * DAY_MS):
        r = client(
            "get_volatility_index_data",
            {
                "currency": "BTC",
                "start_timestamp": s,
                "end_timestamp": min(s + 30 * DAY_MS, hi) - 1,
                "resolution": 3600,
            },
        )
        parts.append(pd.DataFrame(r["data"], columns=["bar_start", "open", "high", "low", "close"]))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("bar_start").sort_values("bar_start")
    write(df, RAW / "dvol_1h.parquet")
    print(f"dvol rows={len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
