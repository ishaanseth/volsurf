"""Extension: calibrates Heston to one development snapshot a day and scores it like the surfaces of Q1.

Writes results/heston.json. See "Extension" in PLAN.md. Heston is registered as one more method, so cells, folds,
scoring and arbitrage tests are the code of Q1.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_study as study  # noqa: E402
from volsurf import _core  # noqa: E402
from volsurf.study import q1  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

NAMES = ("v0", "kappa", "vbar", "xi", "rho")
LOW = np.array([0.01, 0.05, 0.01, 0.05, -0.95])
HIGH = np.array([4.0, 50.0, 4.0, 20.0, 0.95])
WIDER = np.array([4.0, 1000.0, 4.0, 200.0, 0.95])  # a check on the bounds, not the planned fit
STARTS = ((2.0, 1.5), (15.0, 5.0))  # kappa and xi
WORKERS = 8
FIT_CELLS, TOTAL_VARIANCE, METHODS = T.fit_cells, T.total_variance, q1.METHODS
Expiry = tuple[float, np.ndarray, np.ndarray, np.ndarray]  # t, k, vol, weight


def encode(p: np.ndarray) -> np.ndarray:
    return np.r_[np.log(p[:4]), p[4]]


def decode(x: np.ndarray) -> np.ndarray:
    return np.r_[np.exp(x[:4]), x[4]]


def heston_vol(p: np.ndarray, t: float, k: np.ndarray) -> np.ndarray:
    """Implied volatilities at log-strikes k (forward 1), from out-of-the-money prices."""
    strike = np.exp(k)
    call = _core.heston_price(_core.HestonParams(*p), 1.0, strike, t, True)
    is_call = k >= 0
    price = np.where(is_call, call, call - (1.0 - strike))
    one = np.ones(len(k))
    vol = _core.implied_vol(one, strike, t * one, price, is_call.astype(np.uint8), threads=1)
    return np.where(np.isfinite(vol), vol, 0.0)


def calibrate(expiries: list[Expiry], high: np.ndarray) -> np.ndarray:
    """Parameters, training cost and convergence flag of the better of the two starts."""

    def residuals(x: np.ndarray) -> np.ndarray:
        p = decode(x)
        out = []
        for t, k, vol, weight in expiries:
            e = (heston_vol(p, t, k) - vol) / _core.FitConfig().huber
            out.append(np.sqrt(weight) * np.sign(e) * np.sqrt(2 * (np.sqrt(1 + e * e) - 1)))
        return np.concatenate(out)

    near, far = (float(np.interp(0.0, e[1], e[2])) ** 2 for e in (expiries[0], expiries[-1]))
    fits = []
    for kappa, xi in STARTS:
        start = np.clip([near, kappa, far, xi, -0.1], LOW * (1 + 1e-6 * np.sign(LOW)), high * (1 - 1e-6))
        fits.append(
            least_squares(
                residuals,
                encode(start),
                bounds=(encode(LOW), encode(high)),
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                max_nfev=100,
            )
        )
    best = min(fits, key=lambda r: r.cost)
    return np.r_[decode(best.x), best.cost, best.success]


def snapshots(fit: T.Fitted, weight: np.ndarray) -> list[list[Expiry]]:
    s, out = fit.slices, []
    for _, g in s.groupby("snap", sort=True):
        cells = [slice(a, b) for a, b in zip(g["first"], g["last"], strict=True)]
        out.append([(t, fit.cells_k[c], fit.cells_vol[c], weight[c]) for t, c in zip(g["t"], cells, strict=True)])
    return out


def register(pool: ProcessPoolExecutor, high: np.ndarray) -> list[pd.DataFrame]:
    """Adds Heston to the methods of Q1; the returned list collects the parameters of every fit."""
    seen: list[pd.DataFrame] = []

    def fit_all(cells: pd.DataFrame, cfg: _core.FitConfig) -> T.Fitted:
        fit = FIT_CELLS(cells, cfg)
        jobs = snapshots(fit, cells["weight"].to_numpy())
        rows = np.array(list(pool.map(calibrate, jobs, [high] * len(jobs))))
        snap, own = np.unique(fit.slices["snap"], return_inverse=True)
        fit.raw["heston"] = rows[own, :5]
        seen.append(pd.DataFrame(rows, columns=[*NAMES, "cost", "converged"]).assign(snap=snap))
        return fit

    def variance(fit: T.Fitted, method: str, row: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if method != "heston":
            return TOTAL_VARIANCE(fit, method, row, k)
        w = np.empty(len(k))
        order = np.argsort(row, kind="stable")
        groups = [g for g in np.split(order, np.flatnonzero(np.diff(row[order])) + 1) if len(g)]
        params = [fit.raw["heston"][row[g[0]]] for g in groups]
        times = [float(fit.slices["t"].iloc[row[g[0]]]) for g in groups]
        for g, t, vol in zip(groups, times, pool.map(heston_vol, params, times, [k[g] for g in groups]), strict=True):
            w[g] = vol * vol * t
        return w, np.full_like(k, np.nan)

    T.fit_cells, T.total_variance = fit_all, variance  # type: ignore[assignment]
    q1.METHODS = (*METHODS, "heston")  # type: ignore[assignment]
    q1.SNAP_HOURS = (14,)  # type: ignore[assignment]
    return seen


def report(r: dict[str, pd.DataFrame], p: pd.DataFrame, high: np.ndarray) -> dict[str, object]:
    q = q1.summarise(r, "constrained")
    inner = r["strikes"][r["strikes"]["inside"]]
    d = q1.daily(inner, [f"vol_{m}" for m in q1.METHODS]) * 100
    after = q1.daily(inner[inner["tau"] * 365 >= 3], [f"vol_{m}" for m in q1.METHODS]) * 100
    edge = 1e-3 * (encode(high) - encode(LOW))
    x = np.column_stack([np.log(p[list(NAMES[:4])]), p["rho"]])
    at_bound = (x < encode(LOW) + edge) | (x > encode(high) - edge)
    by_day = p[list(NAMES)].groupby(p["snap"] // 24).median()
    change = (
        np.log(by_day).diff().abs() if (by_day > 0).all(axis=None) else np.log(by_day[list(NAMES[:4])]).diff().abs()
    )
    step = by_day.index.to_series().diff() == 1
    return {
        "days": q["days"],
        "strikes_inside": q["strikes_inside"],
        "fits": len(p),
        "inside_vol": q["inside_vol"],
        "outside_vol": q["outside_vol"],
        "differences_inside": {
            f"heston_minus_{m}": q1._interval((d["vol_heston"] - d[f"vol_{m}"]).to_numpy())
            for m in ("ssvi", "linear", "constrained")
        },
        "heston_minus_ssvi_from_3_days": q1._interval((after["vol_heston"] - after["vol_ssvi"]).dropna().to_numpy()),
        "by_expiry": [
            {
                "days_to_expiry": [a, b],
                "strikes": int(len(g)),
                **{
                    m: float((q1.daily(g, [f"vol_{m}"]) * 100).mean().iloc[0])
                    for m in ("heston", "ssvi", "constrained")
                },
            }
            for a, b in zip(q1.TAU_EDGES[:-1], q1.TAU_EDGES[1:], strict=True)
            for g in [inner[(inner["tau"] * 365 >= a) & (inner["tau"] * 365 < b)]]
        ],
        "arbitrage": {m: q["arbitrage"][m] for m in ("heston", "ssvi")},  # type: ignore[index]
        "parameters": {n: {f"p{c}": float(np.percentile(p[n], c)) for c in (10, 50, 90)} for n in NAMES},
        "converged_share": 100 * float(p["converged"].mean()),
        "at_bound_share": 100 * float(at_bound.any(axis=1).mean()),
        "at_bound_by_parameter": {n: 100 * float(at_bound[:, j].mean()) for j, n in enumerate(NAMES)},
        "feller_broken_share": 100 * float((2 * p["kappa"] * p["vbar"] < p["xi"] ** 2).mean()),
        "median_daily_change": {n: 100 * float(np.expm1(change[n][step].median())) for n in change},
    }


def main() -> None:
    files = study.files_between(*study.PERIODS["development"])
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 1  # a coarser sample, only for trying the script
    out: dict[str, dict[str, object]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, high in (("planned", HIGH), ("wider_bounds", WIDER)):
            seen = register(pool, high)
            r = q1.run_days(files[::every])
            out[name] = report(r, pd.concat(seen, ignore_index=True), high)
            print(name, json.dumps(out[name], indent=1), flush=True)
    if every == 1:
        (ROOT / "results" / "heston.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
