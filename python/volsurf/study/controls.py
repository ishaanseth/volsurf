"""Checks with a known answer, run before the holdout (PLAN.md, "Controls"), and the forward check."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import _core
from volsurf.data import prepare as P
from volsurf.study import q1, q2, stats
from volsurf.study import trades as T

HALF_SPREAD = 0.004  # volatility; with NOISE the size of real trade noise
NOISE = 0.004
SSVI = (-0.25, 1.1, 0.45)  # rho, eta, gamma
ATM_VOL = 0.55
SEED = 7


def ssvi_vol(k: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Volatility of a fixed SSVI surface with a flat at-the-money term structure."""
    rho, eta, gamma = SSVI
    theta = ATM_VOL**2 * tau
    y = eta * theta**-gamma * (1 + theta) ** (gamma - 1) * k
    return np.sqrt(0.5 * theta * (1 + rho * y + np.sqrt((y + rho) ** 2 + 1 - rho * rho)) / tau)


def _noisy(vol: np.ndarray, taker_buy: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    side = HALF_SPREAD * np.where(taker_buy, 1.0, -1.0)
    return np.maximum(vol + scale * (side + NOISE * rng.standard_normal(len(vol))), 0.01)


def _synthetic_errors(files: list[Path], scale: float) -> tuple[dict[str, float], pd.DataFrame]:
    """Interior error of every method against the noiseless surface, and the trades it was fitted to."""
    rng = np.random.default_rng(SEED)
    t = T.load(files)
    tau, k = t["tau"].to_numpy(), t["k"].to_numpy()
    truth = ssvi_vol(k, tau)
    call = t["is_call"].to_numpy().astype(np.uint8)
    args = (t["forward"].to_numpy(), t["strike"].to_numpy(), tau)
    price = _core.inverse_price(*args, _noisy(truth, t["taker_buy"].to_numpy(), rng, scale), call)
    t = t.assign(
        price=price,
        vol=_core.implied_vol(*args, price, call),
        vol_mark=truth,
        mark_price=_core.inverse_price(*args, truth, call),
    )
    t["snap"] = T.snapshot_hour(t["timestamp"].to_numpy())
    window = t[np.isin(t["snap"] % 24, q1.SNAP_HOURS)]
    cells = T.build_cells(window, q1.MIN_STRIKES, q1.MIN_EXPIRIES, q1.TAU_DAYS)
    cells["fold"] = T.assign_folds(cells, q1.FOLDS)
    key = cells[["snap", "expiry", "strike", "fold", "k"]].rename(columns={"k": "k_cell"})
    exact = window.assign(price=window["mark_price"], vol=window["vol_mark"])
    exact = exact.merge(key, on=["snap", "expiry", "strike"])
    out = []
    for q in range(q1.FOLDS):
        train = cells[(cells["fold"] != q) & cells["vol"].notna()].reset_index(drop=True)
        out.append(q1.per_strike(q1.score_trades(T.fit_cells(train, _core.FitConfig()), exact[exact["fold"] == q])))
    s = pd.concat(out)
    d = q1.daily(s[s["inside"]], [f"vol_{m}" for m in q1.METHODS]).mean() * 100
    return {m: float(d[f"vol_{m}"]) for m in q1.METHODS}, t


def synthetic_surface(files: list[Path], entrant: str) -> dict[str, object]:
    """Real trade times, strikes and forwards with SSVI prices, without and with realistic noise.

    Without noise the entrant has to recover the surface. With noise its error is the estimation error of a
    five-parameter smile fitted to about ten noisy strikes, which has to stay below the noise of one trade.
    """
    exact, _ = _synthetic_errors(files, 0.0)
    noisy, t = _synthetic_errors(files, 1.0)
    noise = q1.noise_floor(q1.noise_pairs(t))
    true_rmse = 100 * float(np.hypot(HALF_SPREAD, NOISE))
    ok = exact[entrant] < 0.02 and noisy[entrant] < true_rmse and abs(noise["rmse"] / true_rmse - 1) < 0.10
    return {
        "days": len(files),
        "error_without_noise": exact,
        "error_with_noise": noisy,
        "noise_true_rmse": true_rmse,
        "noise_recovered_rmse": noise["rmse"],
        "pass": bool(ok),
    }


def synthetic_reader(vol_of: Callable[[pd.DataFrame], np.ndarray]) -> Callable[[Path], pd.DataFrame]:
    """Reader that replaces every traded price with a Black price at a known volatility plus noise."""

    def read(f: Path) -> pd.DataFrame:
        t = pd.read_parquet(f)
        t = t[t["forward"].notna() & (t["tau"] > 0)].reset_index(drop=True)
        rng = np.random.default_rng([SEED, dt.date.fromisoformat(f.stem).toordinal()])
        vol = vol_of(t)
        args = (t["forward"].to_numpy(), t["strike"].to_numpy(), t["tau"].to_numpy())
        call = t["is_call"].to_numpy().astype(np.uint8)
        return t.assign(
            price=_core.inverse_price(*args, _noisy(vol, t["taker_buy"].to_numpy(), rng), call),
            mark_price=_core.inverse_price(*args, vol, call),
        )

    return read


def hedging_worlds(files: list[Path], entrant: str) -> dict[str, object]:
    """Constant volatility: the minimum-variance rule must gain nothing. Volatility that falls when the
    price rises: it must gain. Both on the real forwards and hedge prices."""
    perp = q2.load_perpetual()
    worlds = {
        "constant": lambda t: np.full(len(t), ATM_VOL),
        "leverage": lambda t: ATM_VOL * (t["forward"].to_numpy() / 90_000.0) ** -1.0,
    }
    out: dict[str, object] = {}
    for name, vol_of in worlds.items():
        p = q2.make_pairs(files, entrant, perp, synthetic_reader(vol_of))
        m = q2.hedge(p, int(p["day"].min()), int(p["day"].max()))
        g = q2.compare(m["day"].to_numpy(), q2.net(m, "mv"), q2.net(m, "black"), level=0.975)
        out[name] = g | {"pass": bool(g["lo"] <= 0 <= g["hi"] if name == "constant" else g["lo"] > 0)}
    return out


def same_path(
    files: list[Path], entrant: str, scored: pd.DataFrame, first_day: int, last_day: int, perpetual: pd.DataFrame
) -> dict[str, object]:
    """What the minimum-variance rule gets on the scored period's own prices if volatility never moves.

    ``G`` depends on the path of the price, so the real gain is read against this one. The difference of the
    log variance ratios, real minus constant, resamples the same days for both; below zero the real gain is larger.
    """
    p = q2.make_pairs(files, entrant, perpetual, synthetic_reader(lambda t: np.full(len(t), ATM_VOL)))
    m = q2.hedge(p, first_day, last_day)
    sums = {}
    for name, x in (("real", scored), ("constant", m)):
        mv, black = q2.net(x, "mv"), q2.net(x, "black")
        day, s = stats.day_sums(x["day"].to_numpy(), [mv, mv * mv, black, black * black])
        sums[name] = pd.DataFrame(s, index=day)
    both = sums["real"].join(sums["constant"], how="inner", lsuffix="_real", rsuffix="_constant").to_numpy()
    difference = stats.bootstrap(
        both, lambda x: stats.log_variance_ratio(x[..., :5]) - stats.log_variance_ratio(x[..., 5:])
    )
    return {
        "G": q2.compare(m["day"].to_numpy(), q2.net(m, "mv"), q2.net(m, "black"), level=0.975),
        "real_minus_constant_log_ratio": difference,
    }


def truncation(files: list[Path], entrant: str, extra: int = 20) -> dict[str, object]:
    """Deletes everything after a cut and checks that nothing dated before it changes."""
    perp = q2.load_perpetual()
    full = q2.make_pairs(files, entrant, perp)
    keep = files[:-extra]
    cut_day = int(T.utc_day(pd.read_parquet(keep[-1], columns=["timestamp"])["timestamp"].to_numpy()[:1])[0])
    short = q2.make_pairs(keep, entrant, perp[perp["bar_start"] < (cut_day + 1) * P.DAY_MS])
    cols = ["day", "instrument_name", "forward", "vol", "d1", "slope", "h0", "paired", "price_exit", "h1"]
    a = full[full["day"] < cut_day][cols].reset_index(drop=True)
    same_pairs = a.equals(short[cols].reset_index(drop=True))
    ca = q2.minimum_variance(q2.add_errors(full))
    cb = q2.minimum_variance(q2.add_errors(short))
    ca = ca[ca["day"] < cut_day].reset_index(drop=True)
    same_coef = len(ca) > 0 and ca.equals(cb)

    # the forward, rebuilt from raw data cut in the middle of a day
    raw = P_RAW / "options"
    day = files[len(files) // 2].stem
    names = [(dt.date.fromisoformat(day) - dt.timedelta(days=i)).isoformat() for i in (2, 1, 0)]
    trades = pd.concat([pd.read_parquet(raw / f"{n}.parquet") for n in names], ignore_index=True)
    cut = int(pd.Timestamp(day, tz="UTC").value // 1_000_000) + 12 * P.HOUR_MS + 17 * P.MIN_MS + 23_456
    trades = trades[trades["timestamp"] <= cut]
    index_min = P.index_by_minute(trades)
    basis = {}
    for f in sorted((P_RAW / "futures_1m").glob("BTC-*.parquet")):
        code = f.stem.split("-", 1)[1]
        if code != "PERPETUAL":
            bars = pd.read_parquet(f)
            s = P.basis_series(bars[bars["bar_start"] + P.MIN_MS <= cut], index_min)
            if not s.empty:
                basis[P.expiry_ms(code)] = s
    today = trades[trades["timestamp"] >= cut - 12 * P.HOUR_MS - 17 * P.MIN_MS - 23_456]
    cut_fwd = P.clean_day(today, basis).set_index("trade_id")["forward"]
    ref = (
        pd.read_parquet(T.PROCESSED / "fit" / f"{day}.parquet").set_index("trade_id")["forward"].reindex(cut_fwd.index)
    )
    same_fwd = bool(np.array_equal(cut_fwd.to_numpy(), ref.to_numpy(), equal_nan=True))
    return {
        "pairs_compared": len(a),
        "coefficient_days": len(ca),
        "forwards_compared": len(cut_fwd),
        "forward_day": day,
        "pass": bool(same_pairs and same_coef and same_fwd),
        "same": {"pairs": bool(same_pairs), "coefficients": bool(same_coef), "forwards": same_fwd},
    }


P_RAW = T.ROOT / "data" / "raw"


def _greek(g: np.ndarray, name: str) -> np.ndarray:
    return g[:, _core.GREEKS.index(name)]


def implied_forward(
    price: np.ndarray, vol: np.ndarray, strike: np.ndarray, tau: np.ndarray, is_call: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Forward at which the Black coin price with volatility ``vol`` equals ``price`` (Newton in ln F)."""
    x = np.log(start)
    call = is_call.astype(np.uint8)
    for _ in range(30):
        g = _core.greeks(np.exp(x), strike, tau, vol, call)
        slope = _greek(g, "premium_delta")  # d coin price / d ln F: w (K/F) N(w d2)
        x = x - np.clip((_greek(g, "coin_price") - price) / np.where(np.abs(slope) < 1e-9, np.nan, slope), -0.2, 0.2)
    return np.exp(x)


def forward_check(files: list[Path], every: int = 5) -> dict[str, object]:
    """Distance in basis points between our forward and the one implied by the exchange's own volatilities."""
    out = []
    for f in files[::every]:
        t = T.on_screen(pd.read_parquet(f))
        t = t[
            (t["tau"] * 365 >= 1) & t["forward"].notna() & (t["iv_exchange"] > 0.05) & (t["mark_price"] >= T.MIN_MARK)
        ]
        fwd = t["forward"].to_numpy()
        g = _core.greeks(
            fwd,
            t["strike"].to_numpy(),
            t["tau"].to_numpy(),
            t["iv_exchange"].to_numpy(),
            t["is_call"].to_numpy().astype(np.uint8),
        )
        ok = np.abs(_greek(g, "premium_delta")) > 0.15  # elsewhere rounding in the published numbers dominates
        t, fwd = t[ok], fwd[ok]
        imp = implied_forward(
            t["price"].to_numpy(),
            t["iv_exchange"].to_numpy(),
            t["strike"].to_numpy(),
            t["tau"].to_numpy(),
            t["is_call"].to_numpy(),
            fwd,
        )
        out.append(
            pd.DataFrame(
                {
                    "bp": 1e4 * np.log(fwd / imp),
                    "own": t["fwd_listed"].to_numpy(),
                    "tau": t["tau"].to_numpy() * 365,
                    "index_bp": 1e4 * np.log(t["index_price"].to_numpy() / imp),
                }
            )
        )
    d = pd.concat(out).dropna()
    a = d["bp"].abs()

    def q(x: pd.Series) -> dict[str, float]:
        return {
            "trades": len(x),
            "median_abs_bp": float(x.abs().median()),
            "p95_abs_bp": float(x.abs().quantile(0.95)),
            "median_bp": float(x.median()),
        }

    res = {
        "all": q(d["bp"]),
        "own_future": q(d.loc[d["own"], "bp"]),
        "interpolated": q(d.loc[~d["own"], "bp"]),
        "index_instead_of_forward": q(d["index_bp"]),
        "by_tau": {
            f"{lo}-{hi}d": q(d.loc[(d["tau"] >= lo) & (d["tau"] < hi), "bp"])
            for lo, hi in ((1, 3), (3, 10), (10, 35), (35, 400))
        },
    }
    return res | {"days": len(files[::every]), "pass": bool(a.median() <= 5 and a.quantile(0.95) <= 25)}
