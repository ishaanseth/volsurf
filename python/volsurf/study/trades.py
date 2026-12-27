"""Filtered trades with implied volatilities, and hourly snapshots of strikes built from them."""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import _core
from volsurf.data.prepare import DAY_MS, HOUR_MS, YEAR_MS

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
MIN_MARK = 0.0005  # BTC
THREADS = 8


def day_files(part: str) -> list[Path]:
    """Processed days of ``part`` ('fit' or 'holdout') in date order."""
    return sorted((PROCESSED / part).glob("*.parquet"))


def merge_fills(t: pd.DataFrame) -> pd.DataFrame:
    """One row per (instrument, millisecond, taker side): volume-weighted price, summed amount."""
    key = ["instrument_name", "timestamp", "taker_buy"]
    if not t.duplicated(key).any():
        return t
    notional = (t["price"] * t["amount"]).groupby([t[c] for c in key], sort=False).transform("sum")
    amount = t.groupby(key, sort=False)["amount"].transform("sum")
    return t.assign(price=notional / amount, amount=amount).drop_duplicates(key)


def on_screen(t: pd.DataFrame) -> pd.DataFrame:
    """Drops block, combo and liquidation trades and merges fills; nothing here depends on the price."""
    t = merge_fills(t[~t["off_book"] & ~t["liquidation"]])
    return t.sort_values(["timestamp", "trade_id"], kind="stable").reset_index(drop=True)


def clean(t: pd.DataFrame) -> pd.DataFrame:
    """Applies the filters of PLAN.md and inverts each trade at its own forward and time to expiry."""
    t = on_screen(t)
    t = t[t["forward"].notna() & (t["mark_price"] >= MIN_MARK) & (t["tau"] > 0)].reset_index(drop=True)
    args = (t["forward"].to_numpy(), t["strike"].to_numpy(), t["tau"].to_numpy())
    call = t["is_call"].to_numpy().astype(np.uint8)
    return t.assign(
        k=np.log(args[1] / args[0]),
        vol=_core.implied_vol(*args, t["price"].to_numpy(), call, threads=THREADS),
        vol_mark=_core.implied_vol(*args, t["mark_price"].to_numpy(), call, threads=THREADS),
    )


KEEP = [
    "timestamp",
    "instrument_name",
    "expiry",
    "strike",
    "is_call",
    "tau",
    "price",
    "mark_price",
    "amount",
    "taker_buy",
    "index_price",
    "forward",
    "fwd_listed",
    "k",
    "vol",
    "vol_mark",
]


def load(files: list[Path]) -> pd.DataFrame:
    """Clean trades of several days, in time order."""
    return pd.concat([clean(pd.read_parquet(f))[KEEP] for f in files], ignore_index=True)


def snapshot_hour(timestamp: np.ndarray) -> np.ndarray:
    """Hour T (hours since the epoch) of the window (T - 1h, T] that contains each trade."""
    return -(-timestamp // HOUR_MS)


def weight(k: np.ndarray, vol: np.ndarray, t: np.ndarray, n: np.ndarray) -> np.ndarray:
    """min(sqrt(n), 3) times the coin vega relative to its largest value, floored to stay positive."""
    s = vol * np.sqrt(t)
    d1 = -k / s + 0.5 * s
    return np.maximum(np.minimum(np.sqrt(n), 3.0) * np.exp(-0.5 * d1 * d1), 1e-6)


def build_cells(
    trades: pd.DataFrame, min_strikes: int, min_expiries: int, tau_days: tuple[float, float]
) -> pd.DataFrame:
    """One row per (snapshot, expiry, strike) for the expiries that qualify, in increasing k.

    A strike whose trades all lie outside the no-arbitrage bounds keeps a row with ``vol`` NaN and
    ``n`` 0: it is never fitted, but its trades are still scored.
    """
    c = (
        trades.assign(snap=snapshot_hour(trades["timestamp"].to_numpy()))
        .groupby(["snap", "expiry", "strike"], sort=True)
        .agg(k=("k", "median"), vol=("vol", "median"), n=("vol", "count"))
        .reset_index()
    )
    c["t"] = (c["expiry"] - c["snap"] * HOUR_MS) / YEAR_MS
    lo, hi = (d * DAY_MS / YEAR_MS for d in tau_days)
    c = c[(c["t"] >= lo) & (c["t"] <= hi)]
    c = c[(c["n"] > 0).groupby([c["snap"], c["expiry"]]).transform("sum") >= min_strikes]
    c = c[c.groupby("snap")["expiry"].transform("nunique") >= min_expiries]
    # the forward moves within the hour, so neighbouring strikes can swap order in k
    c = c.sort_values(["snap", "expiry", "k"]).drop_duplicates(["snap", "expiry", "k"]).reset_index(drop=True)
    c["weight"] = weight(c["k"].to_numpy(), c["vol"].to_numpy(), c["t"].to_numpy(), c["n"].to_numpy())
    return c


def assign_folds(cells: pd.DataFrame, folds: int) -> np.ndarray:
    """Deals the strikes of each (snapshot, expiry) into folds in the order of a fixed hash."""
    h = np.array(
        [
            int.from_bytes(hashlib.sha256(f"{s}|{e}|{x:.1f}".encode()).digest()[:8], "big")
            for s, e, x in zip(cells["snap"], cells["expiry"], cells["strike"], strict=True)
        ],
        dtype=np.uint64,
    )
    rank = pd.Series(h).groupby([cells["snap"].to_numpy(), cells["expiry"].to_numpy()]).rank(method="first")
    return (rank.to_numpy().astype(int) - 1) % folds


@dataclass(frozen=True)
class Fitted:
    """Fitted slices, one row per (snapshot, expiry), with everything needed to evaluate each method."""

    slices: pd.DataFrame  # snap, expiry, t, first, last (cell range)
    cells_k: np.ndarray
    cells_vol: np.ndarray
    raw: dict[str, np.ndarray]

    def lookup(self, snap: np.ndarray, expiry: np.ndarray) -> np.ndarray:
        """Row of each (snapshot, expiry); -1 when it was not fitted."""
        idx = pd.MultiIndex.from_frame(self.slices[["snap", "expiry"]])
        return idx.get_indexer(pd.MultiIndex.from_arrays([snap, expiry]))


def fit_cells(cells: pd.DataFrame, cfg: _core.FitConfig, *, free: bool = True, constrained: bool = True) -> Fitted:
    """Fits every method to every snapshot in ``cells`` (sorted by snapshot, expiry, k; no NaN)."""
    key = cells[["snap", "expiry"]].to_numpy()
    new_slice = np.r_[True, (key[1:] != key[:-1]).any(axis=1)]
    first = np.flatnonzero(new_slice)
    cell_start = np.r_[first, len(cells)]
    slices = cells.iloc[first][["snap", "expiry", "t"]].reset_index(drop=True)
    snap = slices["snap"].to_numpy()
    snap_start = np.r_[np.flatnonzero(np.r_[True, snap[1:] != snap[:-1]]), len(slices)]
    k, vol = cells["k"].to_numpy(), cells["vol"].to_numpy()
    raw = _core.fit_snapshots(
        snap_start,
        cell_start,
        slices["t"].to_numpy(),
        k,
        vol,
        cells["weight"].to_numpy(),
        cfg,
        free=free,
        constrained=constrained,
        threads=THREADS,
    )
    return Fitted(slices.assign(first=cell_start[:-1], last=cell_start[1:]), k, vol, raw)


def svi_jet(p: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total variance and its first derivative in k for rows (a, b, rho, m, s)."""
    a, b, rho, m, s = p.T
    u = k - m
    q = np.sqrt(u * u + s * s)
    return a + b * (rho * u + q), b * (rho + u / q)


def atm_vol(fit: Fitted, row: np.ndarray) -> np.ndarray:
    """Volatility at k = 0 interpolated between the fitted cells."""
    return np.sqrt(_linear(fit, row, np.zeros(len(row))))


def total_variance(fit: Fitted, method: str, row: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """w(k) and dw/dk of ``method`` for slices ``row``; the derivative is NaN for 'linear'."""
    r, t = fit.raw, fit.slices["t"].to_numpy()[row]
    if method == "flat":
        return r["flat"][row] ** 2 * t, np.zeros_like(k)
    if method == "svi":
        return svi_jet(r["free_svi"][row], k)
    if method == "ssvi":
        return svi_jet(r["ssvi_slice"][row], k)
    if method == "constrained":
        blend = r["blend"][row]
        w1, d1 = svi_jet(r["constrained"][row], k)
        w2, d2 = svi_jet(r["ssvi_slice"][row], k)
        return (1 - blend) * w1 + blend * w2, (1 - blend) * d1 + blend * d2
    if method == "linear":
        return _linear(fit, row, k) * t, np.full_like(k, np.nan)
    raise ValueError(method)


def _linear(fit: Fitted, row: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Squared volatility interpolated linearly in k inside a slice and held flat outside it."""
    first = fit.slices["first"].to_numpy()[row]
    last = fit.slices["last"].to_numpy()[row] - 1
    # one global search: shift every slice onto its own segment of the real line
    span = 1.0 + 2.0 * float(max(np.abs(fit.cells_k).max(), np.abs(k).max(initial=0.0)))
    owner = np.repeat(np.arange(len(fit.slices)), fit.slices["last"].to_numpy() - fit.slices["first"].to_numpy())
    hi = np.searchsorted(fit.cells_k + owner * span, k + row * span, side="right")
    hi = np.clip(hi, first + 1, np.maximum(last, first + 1))
    lo = hi - 1
    v = fit.cells_vol**2
    u = np.clip((k - fit.cells_k[lo]) / (fit.cells_k[hi] - fit.cells_k[lo]), 0.0, 1.0)
    return (1 - u) * v[lo] + u * v[hi]


def utc_day(ms: np.ndarray) -> np.ndarray:
    """Whole UTC days since the epoch."""
    return ms // DAY_MS


def day_name(day: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=int(day))).isoformat()
