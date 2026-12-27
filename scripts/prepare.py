"""Build data/processed/{fit,holdout}/<day>.parquet from the raw cache and check it is complete.

    python scripts/prepare.py            # all cached days
    python scripts/prepare.py --until 2025-03-31

The holdout is written to its own folder so that no fit-period script can read it by accident.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from volsurf.data import prepare as P  # noqa: E402

_BASIS: dict[int, pd.Series] = {}


def _init(basis: dict[int, pd.Series]) -> None:
    _BASIS.update(basis)


def one_day(f: Path) -> tuple[str, str, int, int, int] | None:
    """Clean one day and write it; returns (part, day, rows, rows with an own future, rows without a forward)."""
    d = pd.read_parquet(f)
    if d.empty:
        return None
    day = dt.date.fromisoformat(f.stem)
    part = "holdout" if P.HOLDOUT_START <= day <= P.HOLDOUT_END else "fit"
    t = P.clean_day(d, _BASIS)
    out = ROOT / "data" / "processed" / part
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / f"{day}.parquet", index=False, compression="zstd")
    return part, f.stem, len(t), int(t["fwd_listed"].sum()), int(t["forward"].isna().sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", type=dt.date.fromisoformat, default=P.HOLDOUT_END)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    raw = ROOT / "data" / "raw"
    files = [f for f in sorted((raw / "options").glob("*.parquet")) if dt.date.fromisoformat(f.stem) <= a.until]
    cols = ["timestamp", "index_price", "instrument_name", "trade_seq"]
    light = [pd.read_parquet(f, columns=cols) for f in files]
    light = [d for d in light if len(d)]
    index_min = pd.concat([P.index_by_minute(d) for d in light]).sort_index()
    index_min = index_min[~index_min.index.duplicated(keep="last")]
    summary: dict[str, object] = {"completeness": P.sequence_gaps(light)}
    del light
    basis = P.load_basis(raw, index_min)
    rows: dict[str, int] = {"fit": 0, "holdout": 0}
    listed: dict[str, int] = {"fit": 0, "holdout": 0}
    nofwd: dict[str, int] = {"fit": 0, "holdout": 0}
    first: dict[str, str] = {}
    last: dict[str, str] = {}
    with cf.ProcessPoolExecutor(a.workers, initializer=_init, initargs=(basis,)) as pool:
        for res in pool.map(one_day, files, chunksize=8):
            if res is None:
                continue
            part, day, n, own, bad = res
            rows[part] += n
            listed[part] += own
            nofwd[part] += bad
            first.setdefault(part, day)
            last[part] = day
    summary |= {
        "trades": rows,
        "own_future": listed,
        "no_forward": nofwd,
        "first_day": first,
        "last_day": last,
        "futures_used": len(basis),
        "minutes_with_index": int(len(index_min)),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
