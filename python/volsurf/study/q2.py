"""Q2: does a smile-aware hedge reduce the variance of the daily hedging error? (PLAN.md, "Q2")

All amounts are in coin. The position is long one option and short ``D`` coins of the perpetual.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erfc

from volsurf import _core
from volsurf.data.prepare import DAY_MS, HOUR_MS, MIN_MS, YEAR_MS
from volsurf.study import q1, stats
from volsurf.study import trades as T

WINDOW_HOURS = (14, 16)
MIN_TAU_DAYS = 2.0
MAX_FILL_DELAY_MS = 5 * MIN_MS
FEE = 0.0005
HALF_SPREADS = (0.00005, 0.0, 0.0002)  # the first is the base case
TRAIN_DAYS = 120
MIN_TRAIN_DAYS = 60
RULES = ("black", "mv", "smile")
RAW_FUTURES = T.ROOT / "data" / "raw" / "futures_1m"
TAU_EDGES = (2.0, 7.0, 35.0, 400.0)


def _cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * erfc(-x / np.sqrt(2.0))


def _pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def next_open(bars: pd.DataFrame, ms: np.ndarray) -> np.ndarray:
    """Open of the first traded one-minute bar that starts at or after ``ms``, within five minutes; else NaN."""
    b = bars[(bars["volume"] > 0) & (bars["open"] > 0)]
    start, opening = b["bar_start"].to_numpy(), b["open"].to_numpy()
    if len(start) == 0:
        return np.full(len(ms), np.nan)
    i = np.searchsorted(start, ms, side="left")
    j = np.minimum(i, len(start) - 1)
    return np.where((i < len(start)) & (start[j] - ms <= MAX_FILL_DELAY_MS), opening[j], np.nan)


def in_window(ms: np.ndarray) -> np.ndarray:
    h = ms % DAY_MS
    return (h >= WINDOW_HOURS[0] * HOUR_MS) & (h < WINDOW_HOURS[1] * HOUR_MS)


def day_trades(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(entries, exits) of one day: the first trade of each instrument in the window, by two filters."""
    w = raw[in_window(raw["timestamp"].to_numpy())]
    exits = T.on_screen(w).drop_duplicates("instrument_name")
    exits = exits[["instrument_name", "timestamp", "price", "index_price"]]
    e = T.clean(w)
    s = e["vol"].to_numpy() * np.sqrt(e["tau"].to_numpy())
    d1 = -e["k"].to_numpy() / s + 0.5 * s
    ok = e["vol"].notna() & (e["tau"] * 365 >= MIN_TAU_DAYS) & (_pdf(d1) * np.sqrt(e["tau"]) >= q1.MIN_VEGA)
    return e.assign(d1=d1)[ok].drop_duplicates("instrument_name"), exits


def make_pairs(
    files: list[Path],
    smile_method: str,
    perpetual: pd.DataFrame,
    read: Callable[[Path], pd.DataFrame] = pd.read_parquet,
) -> pd.DataFrame:
    """One row per entry; ``paired`` says whether the instrument traded in the next day's window.

    Days must be consecutive; the entries of the last file are dropped because their exit is not covered.
    """
    entries, exits, cells = [], [], []
    for f in files:
        raw = read(f)
        e, x = day_trades(raw)
        day = int(T.utc_day(raw["timestamp"].to_numpy()[:1])[0])
        entries.append(e.assign(day=day))
        exits.append(x.assign(day=day - 1))
        hour = raw["timestamp"].to_numpy() % DAY_MS
        before = raw[(hour > 13 * HOUR_MS) & (hour <= 14 * HOUR_MS)]
        cells.append(T.build_cells(T.clean(before), q1.MIN_STRIKES, q1.MIN_EXPIRIES, q1.TAU_DAYS))
    e = pd.concat(entries, ignore_index=True)
    x = pd.concat(exits, ignore_index=True)
    e = e[e["day"] < e["day"].max()]
    p = e.merge(x, on=["instrument_name", "day"], how="left", suffixes=("", "_exit"), validate="one_to_one")
    p["paired"] = p["price_exit"].notna()
    p["h0"] = next_open(perpetual, p["timestamp"].to_numpy())
    p["h1"] = np.nan
    has = p["paired"].to_numpy()
    p.loc[has, "h1"] = next_open(perpetual, p.loc[has, "timestamp_exit"].to_numpy().astype(np.int64))
    c = pd.concat([x for x in cells if len(x)], ignore_index=True)
    p["slope"] = smile_slope(p, c[c["vol"].notna()].reset_index(drop=True), smile_method)
    return p


def smile_slope(p: pd.DataFrame, cells: pd.DataFrame, method: str) -> np.ndarray:
    """d sigma / d k at each entry from the surface fitted to 13:00-14:00 of the same day; NaN if none."""
    fit = T.fit_cells(cells, _core.FitConfig())
    row = fit.lookup(p["day"].to_numpy() * 24 + 14, p["expiry"].to_numpy())
    out = np.full(len(p), np.nan)
    ok = row >= 0
    w, dw = T.total_variance(fit, method, row[ok], p["k"].to_numpy()[ok])
    out[ok] = dw / (2 * np.sqrt(w * fit.slices["t"].to_numpy()[row[ok]]))
    return out


def add_errors(p: pd.DataFrame) -> pd.DataFrame:
    """Black delta, its cost-free hedging error, and the regressors of the minimum-variance rule."""
    p = p[p["paired"] & p["h0"].notna() & p["h1"].notna()].reset_index(drop=True)
    sign = np.where(p["is_call"], 1.0, -1.0)
    f, k, tau, vol = (p[c].to_numpy() for c in ("forward", "strike", "tau", "vol"))
    call = p["is_call"].to_numpy().astype(np.uint8)
    d1 = p["d1"].to_numpy()
    c0, c1 = p["price"].to_numpy(), p["price_exit"].to_numpy()
    later = tau - (p["timestamp_exit"].to_numpy() - p["timestamp"].to_numpy()) / YEAR_MS
    theta = _core.inverse_price(f, k, later, vol, call) - _core.inverse_price(f, k, tau, vol, call)
    move = 1.0 - p["h0"].to_numpy() / p["h1"].to_numpy()
    black = sign * _cdf(sign * d1) - c0
    return p.assign(
        theta=theta,
        move=move,
        x=_cdf(d1),
        phi=_pdf(d1),
        delta_black=black,
        delta_smile=black - _pdf(d1) * np.sqrt(tau) * p["slope"].to_numpy(),
        raw_black=c1 - c0 - theta - black * move,
    )


def minimum_variance(p: pd.DataFrame, target: str = "raw_black") -> pd.DataFrame:
    """Daily coefficients (day, a, b, c, train_days) of the walk-forward regression.

    An entry of day ``e`` exits on ``e + 1``, so the pairs that exited before day ``d`` have ``e <= d - 2``;
    the window holds exits on days ``d - 120`` to ``d - 1``.
    """
    x = p["x"].to_numpy()
    r = p["phi"].to_numpy() * p["move"].to_numpy()
    design = np.column_stack([r, r * x, r * x * x, np.ones(len(p))])
    y = p[target].to_numpy()
    days, inv = np.unique(p["day"].to_numpy(), return_inverse=True)
    xx = np.zeros((len(days), 4, 4))
    xy = np.zeros((len(days), 4))
    np.add.at(xx, inv, design[:, :, None] * design[:, None, :])
    np.add.at(xy, inv, design * y[:, None])
    rows = []
    for d in days:
        use = (days + 1 >= d - TRAIN_DAYS) & (days + 1 <= d - 1)
        if use.sum() >= MIN_TRAIN_DAYS:
            coef = np.linalg.solve(xx[use].sum(axis=0), xy[use].sum(axis=0))
            rows.append((int(d), *coef[:3], int(use.sum())))
    return pd.DataFrame(rows, columns=["day", "a", "b", "c", "train_days"])


def hedge(p: pd.DataFrame, first_day: int, last_day: int) -> pd.DataFrame:
    """Net errors of every rule for the entries of [first_day, last_day] that have coefficients."""
    e = add_errors(p)
    m = e.merge(minimum_variance(e), on="day", how="inner")
    m = m[(m["day"] >= first_day) & (m["day"] <= last_day)].reset_index(drop=True)
    x = m["x"]
    m["delta_mv"] = m["delta_black"] + m["phi"] * (m["a"] + m["b"] * x + m["c"] * x * x)
    pnl = m["price_exit"] - m["price"] - m["theta"]
    for rule in RULES:
        d = m[f"delta_{rule}"]
        m[f"gross_{rule}"] = pnl - d * m["move"]
        m[f"turnover_{rule}"] = d.abs() * (1 + m["h0"] / m["h1"])
    return m


def net(m: pd.DataFrame, rule: str, half_spread: float = HALF_SPREADS[0]) -> np.ndarray:
    return (m[f"gross_{rule}"] - m[f"turnover_{rule}"] * (FEE + half_spread)).to_numpy()


def compare(
    day: np.ndarray, a: np.ndarray, b: np.ndarray, *, level: float = 0.95, block: int = stats.BLOCK_DAYS
) -> dict[str, float]:
    """G = 1 - Var(a) / Var(b), with the interval from the log ratio, resampling days."""
    _, sums = stats.day_sums(day, [a, a * a, b, b * b])
    if len(sums) < 2 * block:
        return {"estimate": float(1 - a.var() / b.var()), "days": len(sums), "pairs": len(a)}
    r = stats.bootstrap(sums, stats.log_variance_ratio, level=level, block=block)
    return {
        "estimate": 1 - np.exp(r["estimate"]),
        "lo": 1 - np.exp(r["hi"]),
        "hi": 1 - np.exp(r["lo"]),
        "se_log_ratio": r["se"],
        "level": level,
        "days": r["days"],
        "block": block,
        "pairs": len(a),
    }


def widened(g: dict[str, float], factor: float = 1.5) -> dict[str, float]:
    """The interval of ``compare`` stretched around its estimate on the log scale (a sensitivity, see PLAN.md)."""
    mid = np.log(1 - g["estimate"])
    return {
        "estimate": g["estimate"],
        "lo": float(1 - np.exp(mid + factor * (np.log(1 - g["lo"]) - mid))),
        "hi": float(1 - np.exp(mid + factor * (np.log(1 - g["hi"]) - mid))),
        "factor": factor,
    }


def claim(p2: dict[str, float], without_top_day: float, real_minus_constant: dict[str, float]) -> str:
    """The only statement PLAN.md allows about P2, fixed before the rehearsal."""
    if p2["hi"] < 0:
        return "increased variance"
    if p2["lo"] <= 0:
        return "not detected at this sample size"
    if without_top_day <= 0:
        return "depends on one day; no claim"
    if real_minus_constant["hi"] >= 0:
        return "reduced variance in this period, but not by more than on the same prices with constant volatility"
    return "reduced variance in this period"


def influence(day: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float | str]:
    """G without the day whose removal changes it most, and how concentrated the squared error is."""
    u, sums = stats.day_sums(day, [a, a * a, b, b * b])
    g = 1 - np.exp(stats.log_variance_ratio(sums.sum(axis=0) - sums))
    full = 1 - np.exp(stats.log_variance_ratio(sums.sum(axis=0)))
    worst = int(np.argmax(np.abs(g - full)))
    share = np.sort(sums[:, 4])[::-1][:5].sum() / sums[:, 4].sum()
    ratio = np.log(sums[:, 2] / sums[:, 4])
    return {
        "day": T.day_name(u[worst]),
        "G_without_it": float(g[worst]),
        "top5_share": float(share),
        "mean_daily_log_ratio": float(ratio.mean()),
        **{
            f"mean_daily_log_ratio_{k}": v
            for k, v in stats.bootstrap(np.column_stack([np.ones(len(ratio)), ratio]), stats.mean_of_days).items()
            if k in ("lo", "hi")
        },
    }


def own_future(m: pd.DataFrame, folder: Path = RAW_FUTURES) -> dict[str, object]:
    """Hedges the same pairs with the expiry's own future where both fills exist."""
    h0, h1 = np.full(len(m), np.nan), np.full(len(m), np.nan)
    code = m["instrument_name"].str.split("-").str[1]
    for c, idx in code.groupby(code).indices.items():
        path = folder / f"BTC-{c}.parquet"
        if path.exists():
            bars = pd.read_parquet(path)
            h0[idx] = next_open(bars, m["timestamp"].to_numpy()[idx])
            h1[idx] = next_open(bars, m["timestamp_exit"].to_numpy()[idx].astype(np.int64))
    ok = np.isfinite(h0) & np.isfinite(h1)
    s = m[ok]
    move = 1 - h0[ok] / h1[ok]
    pnl = (s["price_exit"] - s["price"] - s["theta"]).to_numpy()
    out: dict[str, object] = {"pairs": int(ok.sum()), "share": 100 * float(ok.mean())}
    err = {}
    for r in ("black", "mv"):
        d = s[f"delta_{r}"].to_numpy()
        err[r] = pnl - d * move - np.abs(d) * (FEE + HALF_SPREADS[0]) * (1 + h0[ok] / h1[ok])
    day = s["day"].to_numpy()
    out["G_own_future"] = compare(day, err["mv"], err["black"])
    out["G_perpetual_same_pairs"] = compare(day, net(s, "mv"), net(s, "black"))
    out["sd_black_own_future"] = float(err["black"].std())
    out["sd_black_perpetual"] = float(net(s, "black").std())
    return out


def summarise(p: pd.DataFrame, m: pd.DataFrame, first_day: int, last_day: int, own: bool = True) -> dict[str, object]:
    """All Q2 numbers for the scored pairs ``m`` out of all entries ``p``."""
    p = p[(p["day"] >= first_day) & (p["day"] <= last_day)]
    day = m["day"].to_numpy()
    black, mv = net(m, "black"), net(m, "mv")
    s = m[m["slope"].notna()].reset_index(drop=True)
    unhedged = (m["price_exit"] - m["price"] - m["theta"]).to_numpy()
    buckets = []
    tau = m["tau"].to_numpy() * 365
    for lo, hi in zip(TAU_EDGES[:-1], TAU_EDGES[1:], strict=True):
        i = (tau >= lo) & (tau < hi)
        buckets.append({"tau": [lo, hi], **compare(day[i], mv[i], black[i])})
    for name, i in (("calls", m["is_call"].to_numpy()), ("puts", ~m["is_call"].to_numpy())):
        buckets.append({"type": name, **compare(day[i], mv[i], black[i])})

    def describe(q: pd.DataFrame) -> dict[str, float]:
        return {
            "count": len(q),
            "median_tau_days": float(q["tau"].median() * 365),
            "median_abs_k": float(q["k"].abs().median()),
            "median_price": float(q["price"].median()),
            "median_vol": float(q["vol"].median()),
        }

    primary = compare(day, mv, black, level=0.975)
    out: dict[str, object] = {
        "pairs": len(m),
        "days": int(len(np.unique(day))),
        "entries": len(p),
        "paired_share": 100 * float(p["paired"].mean()),
        "no_hedge_fill": int((p["paired"] & (p["h0"].isna() | p["h1"].isna())).sum()),
        "paired": describe(p[p["paired"]]),
        "unpaired": describe(p[~p["paired"]]),
        "P2": primary,
        "P2_widened": widened(primary),
        "P2_block1": compare(day, mv, black, level=0.975, block=1),
        "P2_block10": compare(day, mv, black, level=0.975, block=10),
        "influence": influence(day, mv, black),
        "gross": compare(day, m["gross_mv"].to_numpy(), m["gross_black"].to_numpy()),
        "half_spread_sensitivity": {
            f"{1e4 * h:g}bp": compare(day, net(m, "mv", h), net(m, "black", h)) for h in HALF_SPREADS[1:]
        },
        "usd": compare(day, mv * m["index_price_exit"].to_numpy(), black * m["index_price_exit"].to_numpy()),
        "smile": {
            "pairs_share": 100 * len(s) / len(m),
            **compare(s["day"].to_numpy(), net(s, "smile"), net(s, "black")),
        },
        "sd": {"unhedged": float(unhedged.std()), "black": float(black.std()), "mv": float(mv.std())},
        "mean": {"black": float(black.mean()), "mv": float(mv.mean())},
        "mean_cost": {r: float((m[f"turnover_{r}"] * (FEE + HALF_SPREADS[0])).mean()) for r in ("black", "mv")},
        "mean_abs_delta": {r: float(m[f"delta_{r}"].abs().mean()) for r in ("black", "mv")},
        "median_hours_held": float((m["timestamp_exit"] - m["timestamp"]).median() / HOUR_MS),
        "coefficients": {
            c: {
                "first": float(m[c].iloc[0]),
                "last": float(m[c].iloc[-1]),
                "min": float(m[c].min()),
                "max": float(m[c].max()),
            }
            for c in ("a", "b", "c")
        },
        "buckets": buckets,
    }
    if own:
        out["own_future"] = own_future(m)
    return out


def load_perpetual() -> pd.DataFrame:
    return pd.read_parquet(RAW_FUTURES / "BTC-PERPETUAL.parquet")
