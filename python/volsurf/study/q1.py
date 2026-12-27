"""Q1: how well does each surface price the strikes it was not fitted to? (PLAN.md, "Q1")"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import _core
from volsurf.study import stats
from volsurf.study import trades as T

SNAP_HOURS = (2, 6, 10, 14, 18, 22)
FOLDS = 5
MIN_STRIKES = 8
MIN_EXPIRIES = 2
TAU_DAYS = (1.0, 400.0)
MIN_VEGA = 0.01
METHODS = ("flat", "linear", "svi", "ssvi", "constrained")
GRID = 101
GRID_OFFSET = 0.382  # keeps the test grid away from the grid the repair uses
WIDE_SD = 4.0
BUTTERFLY_TOL = 1e-9
CALENDAR_TOL = 1e-8
HALF_TICK = 0.00005
TAU_EDGES = (1.0, 3.0, 10.0, 35.0, 400.1)
Z_EDGES = (-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf)
MIN_DAYS_PER_CELL = 30
CHUNK_DAYS = 30


def _pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def score_trades(fit: T.Fitted, held: pd.DataFrame) -> pd.DataFrame:
    """Errors of every method on held-out trades (columns snap, expiry, k, tau, vol, price, ...)."""
    row = fit.lookup(held["snap"].to_numpy(), held["expiry"].to_numpy())
    held, row = held[row >= 0], row[row >= 0]
    k, tau = held["k"].to_numpy(), held["tau"].to_numpy()
    z = k / (T.atm_vol(fit, row) * np.sqrt(tau))
    vega = _pdf(z) * np.sqrt(tau)
    ok = vega >= MIN_VEGA
    held, row, k, tau, z, vega = held[ok], row[ok], k[ok], tau[ok], z[ok], vega[ok]
    vol, price = held["vol"].to_numpy(), held["price"].to_numpy()
    invertible = np.isfinite(vol)
    first, last = fit.slices["first"].to_numpy()[row], fit.slices["last"].to_numpy()[row] - 1
    out = {c: held[c].to_numpy() for c in ("snap", "expiry", "strike")}
    out |= {
        "tau": tau,
        "z": z,
        "invertible": invertible,
        "inside": (held["k_cell"].to_numpy() > fit.cells_k[first]) & (held["k_cell"].to_numpy() < fit.cells_k[last]),
    }
    call = held["is_call"].to_numpy().astype(np.uint8)
    t_slice = fit.slices["t"].to_numpy()[row]
    for m in METHODS:
        w, _ = T.total_variance(fit, m, row, k)
        sigma = np.sqrt(np.maximum(w, 1e-14) / t_slice)
        model = _core.inverse_price(
            held["forward"].to_numpy(), held["strike"].to_numpy(), tau, sigma, call, threads=T.THREADS
        )
        coin = np.abs(model - price)
        out[f"vol_{m}"] = np.where(invertible, np.abs(sigma - vol), coin / vega)
        out[f"coin_{m}"] = coin
    mark = held["vol_mark"].to_numpy()
    out["vol_mark"] = np.where(
        invertible & np.isfinite(mark), np.abs(mark - vol), np.abs(held["mark_price"].to_numpy() - price) / vega
    )
    out["coin_mark"] = np.abs(held["mark_price"].to_numpy() - price)
    return pd.DataFrame(out)


def per_strike(errors: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute (and mean squared volatility) errors within each held-out strike of a snapshot."""
    cols = [c for c in errors if c.startswith(("vol_", "coin_"))]
    sq = errors[[c for c in cols if c.startswith("vol_")]].pow(2).add_prefix("sq_")
    e = pd.concat([errors, sq], axis=1)
    how = {c: "mean" for c in [*cols, *sq.columns, "tau", "z"]}
    g = e.groupby(["snap", "expiry", "strike"], sort=True)
    out = g.agg(how | {"inside": "first"})
    out["trades"] = g.size()
    out["not_invertible"] = (~e["invertible"]).groupby([e["snap"], e["expiry"], e["strike"]]).sum()
    return out.reset_index()


def _coin(w: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Coin price of a call with total variance w at log-strike k (forward 1)."""
    n = k.size
    one = np.ones(n)
    return _core.inverse_price(
        one,
        np.exp(k).ravel(),
        one,
        np.sqrt(np.maximum(w, 1e-14)).ravel(),
        np.ones(n, dtype=np.uint8),
        threads=T.THREADS,
    ).reshape(k.shape)


def _butterfly(c: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Weighted butterflies of consecutive strikes along the last axis; negative means arbitrage."""
    x = np.exp(k)
    lam = (x[..., 2:] - x[..., 1:-1]) / (x[..., 2:] - x[..., :-2])
    return lam * c[..., :-2] + (1 - lam) * c[..., 2:] - c[..., 1:-1]


def _spread(c: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Margin in 0 <= c(K1) - c(K2) <= K2 - K1 for consecutive strikes; negative means arbitrage."""
    fall = c[..., :-1] - c[..., 1:]
    return np.minimum(fall, np.diff(np.exp(k), axis=-1) - fall)


def violations(fit: T.Fitted, cells: pd.DataFrame) -> pd.DataFrame:
    """Butterfly, vertical-spread and calendar tests of every method on every fitted slice.

    ``cells`` holds all strikes that traded in the snapshot (fitted or held out), sorted by k. Columns end in
    fly, spr and cal; ``worst`` is the largest price violation between traded strikes, in coin.
    """
    s = fit.slices
    n = len(s)
    rows = np.arange(n)
    own = fit.lookup(cells["snap"].to_numpy(), cells["expiry"].to_numpy())
    ck, own = cells["k"].to_numpy()[own >= 0], own[own >= 0]
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)  # the traded range, held-out strikes included
    np.minimum.at(lo, own, ck)
    np.maximum.at(hi, own, ck)
    has_prev = np.r_[False, s["snap"].to_numpy()[1:] == s["snap"].to_numpy()[:-1]]
    prev = np.maximum(rows - 1, 0)
    u = (np.arange(GRID) + GRID_OFFSET) / GRID
    reach = WIDE_SD * T.atm_vol(fit, rows) * np.sqrt(s["t"].to_numpy())
    grids = {"traded": lo[:, None] + (hi - lo)[:, None] * u, "wide": reach[:, None] * (2 * u - 1)}

    triple = np.flatnonzero(own[2:] == own[:-2])
    double = np.flatnonzero(own[1:] == own[:-1])
    later = np.minimum(own + 1, n - 1)
    pair = (own + 1 < n) & has_prev[later] & (ck >= lo[later]) & (ck <= hi[later])

    out = s[["snap", "expiry"]].copy()
    out["has_prev"] = has_prev
    for m in METHODS:
        for name, g in grids.items():
            w = T.total_variance(fit, m, np.repeat(rows, GRID), g.ravel())[0].reshape(g.shape)
            positive = w.min(axis=1) > 0
            c = _coin(w, g)
            out[f"{m}_{name}_fly"] = ~positive | (_butterfly(c, g).min(axis=1) < -BUTTERFLY_TOL)
            out[f"{m}_{name}_spr"] = ~positive | (_spread(c, g).min(axis=1) < -BUTTERFLY_TOL)
            both = np.concatenate([g, g[prev]], axis=1)  # the grids of this expiry and of the one before
            here, before = (
                T.total_variance(fit, m, np.repeat(r, 2 * GRID), both.ravel())[0].reshape(both.shape)
                for r in (rows, prev)
            )
            low, high = (np.maximum(lo, lo[prev]), np.minimum(hi, hi[prev])) if name == "traded" else (-np.inf, np.inf)
            common = (both.T >= low).T & (both.T <= high).T
            out[f"{m}_{name}_cal"] = has_prev & (common & (here - before < -CALENDAR_TOL)).any(axis=1)
        c = _coin(T.total_variance(fit, m, own, ck)[0], ck)
        worst = np.zeros(n)
        x = np.exp(ck)
        lam = (x[triple + 2] - x[triple + 1]) / (x[triple + 2] - x[triple])
        np.minimum.at(worst, own[triple], lam * c[triple] + (1 - lam) * c[triple + 2] - c[triple + 1])
        fall = c[double] - c[double + 1]
        np.minimum.at(worst, own[double], np.minimum(fall, x[double + 1] - x[double] - fall))
        if pair.any():
            then = _coin(T.total_variance(fit, m, later[pair], ck[pair])[0], ck[pair])
            np.minimum.at(worst, later[pair], then - c[pair])
        out[f"{m}_worst"] = worst
    return out


def noise_pairs(t: pd.DataFrame) -> pd.DataFrame:
    """Consecutive trades of one instrument 3 seconds to 5 minutes apart, inside the study's scope."""
    s = np.sqrt(t["tau"].to_numpy())
    z = t["k"].to_numpy() / (t["vol_mark"].to_numpy() * s)
    keep = t["vol"].notna() & (t["tau"] >= TAU_DAYS[0] / 365) & (_pdf(z) * s >= MIN_VEGA)
    x = t[keep].sort_values(["instrument_name", "timestamp"], kind="stable")
    same = x["instrument_name"].to_numpy()[1:] == x["instrument_name"].to_numpy()[:-1]
    gap = np.diff(x["timestamp"].to_numpy())
    ok = same & (gap >= 3_000) & (gap <= 300_000)
    d = np.minimum(np.abs(np.diff(x["vol"].to_numpy())), 0.10)[ok]
    side = x["taker_buy"].to_numpy()
    return pd.DataFrame(
        {"day": T.utc_day(x["timestamp"].to_numpy()[1:][ok]), "d": d, "opposite": (side[1:] != side[:-1])[ok]}
    )


def run_days(files: list[Path], cfg: _core.FitConfig | None = None) -> dict[str, pd.DataFrame]:
    """Everything Q1 needs from a set of days, at strike, slice and noise-pair level."""
    cfg = cfg or _core.FitConfig()
    strikes, later, checks, noise, fits = [], [], [], [], []
    for i in range(0, len(files), CHUNK_DAYS):
        t = T.load(files[i : i + CHUNK_DAYS])
        noise.append(noise_pairs(t))
        t["snap"] = T.snapshot_hour(t["timestamp"].to_numpy())
        window = t[np.isin(t["snap"] % 24, SNAP_HOURS)]
        cells = T.build_cells(window, MIN_STRIKES, MIN_EXPIRIES, TAU_DAYS)
        if cells.empty:
            continue
        cells["fold"] = T.assign_folds(cells, FOLDS)
        key = cells[["snap", "expiry", "strike", "fold", "k"]].rename(columns={"k": "k_cell"})
        now = window.merge(key, on=["snap", "expiry", "strike"])
        after = t[np.isin((t["snap"] - 1) % 24, SNAP_HOURS)].assign(snap=lambda d: d["snap"] - 1)
        after = after[after["tau"] * 365 >= TAU_DAYS[0]].merge(key, on=["snap", "expiry", "strike"])
        for q in range(FOLDS):
            train = cells[(cells["fold"] != q) & cells["vol"].notna()].reset_index(drop=True)
            fit = T.fit_cells(train, cfg)
            strikes.append(per_strike(score_trades(fit, now[now["fold"] == q])))
            later.append(per_strike(score_trades(fit, after[after["fold"] == q])))
            checks.append(violations(fit, cells[cells["vol"].notna()]))
            r = fit.raw
            fits.append(
                pd.DataFrame(
                    {
                        "snap": fit.slices["snap"],
                        "blend": r["blend"],
                        "min_g": r["min_g"],
                        "min_gap": r["min_gap"],
                        "conv_ssvi": r["converged"][:, 0],
                        "conv_svi": r["converged"][:, 1],
                        "conv_con": r["converged"][:, 2],
                        "it_svi": r["iterations"][:, 1],
                        "it_con": r["iterations"][:, 2],
                    }
                )
            )
    return {
        "strikes": pd.concat(strikes, ignore_index=True),
        "later": pd.concat(later, ignore_index=True),
        "checks": pd.concat(checks, ignore_index=True),
        "noise": pd.concat(noise, ignore_index=True),
        "fits": pd.concat(fits, ignore_index=True),
    }


def daily(strikes: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean over the held-out strikes of each day."""
    return strikes.groupby(strikes["snap"].to_numpy() // 24)[cols].mean()


def _interval(x: np.ndarray, level: float = 0.95, block: int = stats.BLOCK_DAYS) -> dict[str, float]:
    return stats.bootstrap(np.column_stack([np.ones(len(x)), x]), stats.mean_of_days, level=level, block=block)


def table(strikes: pd.DataFrame, unit: str) -> dict[str, dict[str, float]]:
    """Day-equal mean error of every method, with intervals; volatility errors in points."""
    scale = 100.0 if unit == "vol" else 1.0
    d = daily(strikes, [f"{unit}_{m}" for m in (*METHODS, "mark")]) * scale
    return {m: _interval(d[f"{unit}_{m}"].to_numpy()) for m in (*METHODS, "mark")}


def noise_floor(noise: pd.DataFrame) -> dict[str, float]:
    d2 = noise["d"] ** 2
    opp, same = noise["opposite"], ~noise["opposite"]
    mad = float(noise.loc[opp, "d"].mean())
    by_day = float(noise[opp].groupby("day")["d"].mean().mean())  # weighted like the errors it is shown next to
    return {
        "rmse": 100 * float(np.sqrt((d2[opp].mean() + d2[same].mean()) / 4)),
        "mae_low": 100 * mad / 2,
        "mae_high": 100 * mad / np.sqrt(2),
        "mae_low_by_day": 100 * by_day / 2,
        "mae_high_by_day": 100 * by_day / np.sqrt(2),
        "pairs_opposite": int(opp.sum()),
        "pairs_same": int(same.sum()),
    }


def summarise(r: dict[str, pd.DataFrame], entrant: str) -> dict[str, object]:
    """All Q1 numbers. ``entrant`` is the arbitrage-free method chosen on the development period."""
    s = r["strikes"]
    inner = s[s["inside"]]
    d = daily(inner, [f"vol_{m}" for m in METHODS]) * 100
    diff = {
        f"{a}_minus_{b}": (d[f"vol_{a}"] - d[f"vol_{b}"]).to_numpy()
        for a, b in ((entrant, "linear"), (entrant, "svi"), (entrant, "flat"), ("ssvi", "linear"), ("svi", "linear"))
        if a != b
    }
    everything = daily(s, [f"vol_{m}" for m in METHODS]) * 100
    primary = f"{entrant}_minus_linear"
    buckets = []
    tau_days = inner["tau"].to_numpy() * 365
    for a, b in zip(TAU_EDGES[:-1], TAU_EDGES[1:], strict=True):
        for lo, hi in zip(Z_EDGES[:-1], Z_EDGES[1:], strict=True):
            x = inner[(tau_days >= a) & (tau_days < b) & (inner["z"] >= lo) & (inner["z"] < hi)]
            days = x["snap"].nunique() and int((x["snap"] // 24).nunique())
            row: dict[str, object] = {
                "tau": [a, b],
                "z": [None if np.isinf(lo) else lo, None if np.isinf(hi) else hi],
                "strikes": len(x),
                "days": int(days),
            }
            if days >= MIN_DAYS_PER_CELL:
                g = daily(x, [f"{u}_{m}" for u in ("vol", "coin") for m in (*METHODS, "mark")]).mean()
                row["vol"] = {m: 100 * float(g[f"vol_{m}"]) for m in (*METHODS, "mark")}
                row["coin"] = {m: float(g[f"coin_{m}"]) for m in (*METHODS, "mark")}
            buckets.append(row)
    c = r["checks"]
    arb: dict[str, dict[str, float]] = {}
    for m in METHODS:
        arb[m] = {}
        for g in ("traded", "wide"):
            test = {v: c[f"{m}_{g}_{v}"] for v in ("fly", "spr", "cal")}
            arb[m] |= {
                f"{g}_fly": 100 * float(test["fly"].mean()),
                f"{g}_spr": 100 * float(test["spr"].mean()),
                f"{g}_cal": 100 * float(test["cal"][c["has_prev"]].mean()),
                f"{g}_any": 100 * float((test["fly"] | test["spr"] | test["cal"]).mean()),
            }
        arb[m]["material"] = 100 * float((c[f"{m}_worst"] < -HALF_TICK).mean())
        arb[m]["worst_coin"] = float(c[f"{m}_worst"].min())
    f = r["fits"]
    return {
        "entrant": entrant,
        "days": int((s["snap"] // 24).nunique()),
        "snapshots": int(s["snap"].nunique()),
        "strikes_scored": len(s),
        "strikes_inside": len(inner),
        "trades_scored": int(s["trades"].sum()),
        "not_invertible": int(s["not_invertible"].sum()),
        "P1": {"name": primary} | _interval(diff[primary], level=0.975),
        "P1_block1": _interval(diff[primary], 0.975, 1),
        "P1_block10": _interval(diff[primary], 0.975, 10),
        "inside_vol": table(inner, "vol"),
        "all_vol": table(s, "vol"),
        "outside_vol": table(s[~s["inside"]], "vol"),
        "inside_coin": table(inner, "coin"),
        "inside_rmse": {
            m: 100 * float(np.sqrt(daily(inner, [f"sq_vol_{m}"]).mean().iloc[0])) for m in (*METHODS, "mark")
        },
        "differences_inside": {k: _interval(v) for k, v in diff.items()},
        "differences_all": {
            f"{entrant}_minus_{b}": _interval((everything[f"vol_{entrant}"] - everything[f"vol_{b}"]).to_numpy())
            for b in ("linear", "svi")
            if b != entrant
        },
        "next_hour_inside": table(r["later"][r["later"]["inside"]], "vol"),
        "noise": noise_floor(r["noise"]),
        "arbitrage": arb,
        "slices_tested": len(c),
        "fits": {
            "blended_share": 100 * float((f["blend"] > 0).mean()),
            "mean_blend": float(f["blend"].mean()),
            "full_ssvi_share": 100 * float((f["blend"] >= 1).mean()),
            "converged": {
                m: 100 * float(f[f"conv_{x}"].mean())
                for m, x in (("ssvi", "ssvi"), ("svi", "svi"), ("constrained", "con"))
            },
        },
        "buckets": buckets,
    }
