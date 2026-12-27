"""Turn cached Deribit files into one clean trade table with a forward for every trade.

Forward of expiry T at the instant of an option trade::

    F_T(t) = index(t) * b_T(t)

``index(t)`` is the BTC index stamped on the trade itself. ``b_T(t)`` is the futures basis: the
trailing 60-minute median of (one-minute close of the dated future) / (index in that minute).

Look-ahead rule: a candle that starts at ``m`` is known only at ``m + 60 s``, so a trade at ``t``
uses candles with ``m + 60 s <= t``. Minutes with no futures trade are ignored, because the exchange
fills them with the previous price.

Expiries with no listed future (mostly daily options before spring 2026) get a log-basis
interpolated linearly in time to expiry between the neighbouring futures, anchored at zero for
T = 0 and extended at the last future's rate beyond the longest one.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
YEAR_MS = 365.0 * DAY_MS
EXPIRY_HOUR_UTC = 8
BASIS_WINDOW_MIN = 60
BASIS_MIN_OBS = 5
BASIS_STALE_MIN = 360
HOLDOUT_START = dt.date(2026, 6, 27)
HOLDOUT_END = dt.date(2026, 12, 26)


def expiry_ms(code: str) -> int:
    """'28MAR25' -> 08:00 UTC on that date, in epoch milliseconds."""
    d = dt.datetime.strptime(code, "%d%b%y").replace(hour=EXPIRY_HOUR_UTC, tzinfo=dt.UTC)
    return int(d.timestamp() * 1000)


def parse_instruments(names: pd.Series) -> pd.DataFrame:
    """Expiry (ms), strike and call flag for option names such as BTC-28MAR25-100000-C."""
    cat = names.astype("category")
    parts = pd.Series(cat.cat.categories).str.split("-", expand=True)
    if parts.shape[1] != 4 or not (parts[0] == "BTC").all() or not parts[3].isin(["C", "P"]).all():
        raise ValueError("unexpected option name format")
    table = pd.DataFrame(
        {"expiry": [expiry_ms(e) for e in parts[1]], "strike": parts[2].astype(float), "is_call": parts[3] == "C"}
    )
    out = table.iloc[cat.cat.codes.to_numpy()].reset_index(drop=True)
    out.index = names.index
    return out


def index_by_minute(trades: pd.DataFrame) -> pd.Series:
    """Last index print in each minute that has an option trade (key: minutes since the epoch)."""
    m = trades["timestamp"].to_numpy() // MIN_MS
    s = pd.Series(trades["index_price"].to_numpy(), index=m)
    return s.groupby(level=0, sort=True).last()


def basis_series(bars: pd.DataFrame, index_min: pd.Series) -> pd.Series:
    """Trailing median basis, keyed by the first minute in which it is known."""
    b = bars[(bars["volume"] > 0) & (bars["close"] > 0)]  # a new listing can start with candles priced at zero
    ratio = pd.Series(b["close"].to_numpy(), index=b["bar_start"].to_numpy() // MIN_MS)
    ratio = (ratio / index_min.reindex(ratio.index)).dropna().sort_index()
    if ratio.empty:
        return pd.Series(dtype=float)
    stamp = pd.to_datetime(ratio.index.to_numpy() * MIN_MS, unit="ms")
    med = pd.Series(ratio.to_numpy(), index=stamp).rolling(f"{BASIS_WINDOW_MIN}min", min_periods=BASIS_MIN_OBS).median()
    known = pd.Series(med.to_numpy(), index=ratio.index.to_numpy() + 1)  # the bar must have closed
    return known.dropna()


def asof(series: pd.Series, minutes: np.ndarray, stale: int = BASIS_STALE_MIN) -> np.ndarray:
    """Latest value known at or before each minute; NaN when older than ``stale`` minutes."""
    out = np.full(len(minutes), np.nan)
    if series.empty:
        return out
    keys = series.index.to_numpy()
    pos = np.searchsorted(keys, minutes, side="right") - 1
    ok = pos >= 0
    ok[ok] = minutes[ok] - keys[pos[ok]] <= stale
    out[ok] = series.to_numpy()[pos[ok]]
    return out


def interpolate_log_basis(tau: float, taus: np.ndarray, logs: np.ndarray) -> float:
    """Log-basis at ``tau`` years from futures at ``taus`` (ascending), anchored at zero for T = 0."""
    ok = np.isfinite(logs) & (taus > 1e-9)
    if not ok.any():
        return np.nan
    x, y = np.r_[0.0, taus[ok]], np.r_[0.0, logs[ok]]
    if tau >= x[-1]:
        return float(y[-1] * tau / x[-1])
    return float(np.interp(tau, x, y))


def add_forwards(t: pd.DataFrame, basis: dict[int, pd.Series]) -> pd.DataFrame:
    """Adds ``basis``, ``forward`` and ``fwd_listed`` (True when the expiry has its own live future)."""
    minute = t["timestamp"].to_numpy() // MIN_MS
    exp = t["expiry"].to_numpy()
    b = np.full(len(t), np.nan)
    for e in np.unique(exp):
        if int(e) in basis:
            sel = exp == e
            b[sel] = asof(basis[int(e)], minute[sel])
    listed = np.isfinite(b)
    miss = np.flatnonzero(~listed)
    if miss.size:
        mins, which = np.unique(minute[miss], return_inverse=True)
        now = mins * MIN_MS
        exps = np.array(sorted(basis), dtype=np.int64)
        exps = exps[(exps > now[0]) & (exps < now[-1] + 400 * DAY_MS)]
        taus = (exps[None, :] - now[:, None]) / YEAR_MS  # an expired future has a negative time and is skipped
        logs = np.full(taus.shape, np.nan)
        for j, e in enumerate(exps):
            logs[:, j] = np.log(asof(basis[int(e)], mins))
        for (i, e), idx in pd.DataFrame({"i": which, "e": exp[miss]}).groupby(["i", "e"]).indices.items():
            b[miss[idx]] = np.exp(interpolate_log_basis((e - now[i]) / YEAR_MS, taus[i], logs[i]))
    return t.assign(basis=b, forward=b * t["index_price"].to_numpy(), fwd_listed=listed)


def load_basis(raw: Path, index_min: pd.Series) -> dict[int, pd.Series]:
    out = {}
    for f in sorted((raw / "futures_1m").glob("BTC-*.parquet")):
        code = f.stem.split("-", 1)[1]
        if code != "PERPETUAL":
            s = basis_series(pd.read_parquet(f), index_min)
            if not s.empty:
                out[expiry_ms(code)] = s
    return out


def clean_day(raw_day: pd.DataFrame, basis: dict[int, pd.Series]) -> pd.DataFrame:
    """One day of raw trades with contract terms, time to expiry and forward attached."""
    t = raw_day.reset_index(drop=True)
    t = pd.concat([t, parse_instruments(t["instrument_name"])], axis=1)
    t["tau"] = (t["expiry"] - t["timestamp"]) / YEAR_MS
    t["off_book"] = t["block_trade_id"].notna() | t["combo_id"].notna()
    t["liquidation"] = t["liquidation"].notna()
    t["taker_buy"] = t["direction"] == "buy"
    t = add_forwards(t, basis)
    t["iv_exchange"] = t["iv"] / 100.0
    return t[
        [
            "trade_id",
            "trade_seq",
            "timestamp",
            "instrument_name",
            "expiry",
            "strike",
            "is_call",
            "tau",
            "price",
            "amount",
            "taker_buy",
            "index_price",
            "basis",
            "forward",
            "fwd_listed",
            "off_book",
            "liquidation",
            "mark_price",
            "iv_exchange",
        ]
    ]


def sequence_gaps(days: Iterable[pd.DataFrame]) -> dict[str, float]:
    """Completeness check: each instrument's ``trade_seq`` must run without gaps or repeats."""
    parts = [d.groupby("instrument_name")["trade_seq"].agg(["min", "max", "count", "nunique"]) for d in days]
    g = pd.concat(parts).groupby(level=0).agg({"min": "min", "max": "max", "count": "sum", "nunique": "sum"})
    span = g["max"] - g["min"] + 1
    return {
        "instruments": int(len(g)),
        "trades": int(g["count"].sum()),
        "expected": int(span.sum()),
        "missing": int((span - g["nunique"]).sum()),
        "duplicated": int((g["count"] - g["nunique"]).sum()),
        "instruments_with_gaps": int((span != g["nunique"]).sum()),
    }
