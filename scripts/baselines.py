"""Scores two smooth interpolations on the strikes of Q1. Exploratory: added after the holdout had been scored
(PLAN.md, change 5). Writes results/baselines.json; nothing planned depends on it.

PCHIP and Akima are drawn through the implied volatilities of the fitted strikes of each expiry, as a function of
k, and held flat beyond the end strikes, like linear interpolation. They have no settings. Cells, folds, filters,
scoring, arbitrage tests and intervals are the code of Q1. The planned methods are computed again next to them and
must equal the stored results, or nothing is written.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_study as study  # noqa: E402
from volsurf import _core  # noqa: E402
from volsurf.study import q1  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

CURVES = {"pchip": PchipInterpolator, "akima": partial(Akima1DInterpolator, method="akima")}
LEVEL = 0.975  # as for P1
WORKERS = 5
TOLERANCE = 1e-6  # as in "run_study.py reproduce"
TABLES = ("inside_vol", "outside_vol", "all_vol", "inside_coin", "next_hour_inside", "arbitrage")


def coefficients(fit: T.Fitted, curve: str) -> np.ndarray:
    """Cubic from each fitted strike to the next one of its expiry, highest power first; a last strike has none."""
    out = np.full((len(fit.cells_k), 4), np.nan)
    for a, b in zip(fit.slices["first"], fit.slices["last"], strict=True):
        out[a : b - 1] = CURVES[curve](fit.cells_k[a:b], fit.cells_vol[a:b]).c.T
    return out


def curve_vol(fit: T.Fitted, curve: str, row: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Volatility of the curve of slices ``row`` at k, flat beyond their end strikes."""
    first, last = fit.slices["first"].to_numpy(), fit.slices["last"].to_numpy() - 1
    x = np.clip(k, fit.cells_k[first[row]], fit.cells_k[last[row]])
    start = np.empty(len(k), dtype=int)
    order = np.argsort(row, kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(row[order])) + 1):
        if len(ix):
            a, b = first[row[ix[0]]], last[row[ix[0]]]
            start[ix] = a + np.searchsorted(fit.cells_k[a + 1 : b], x[ix], side="right")
    c3, c2, c1, c0 = fit.raw[curve][start].T
    u = x - fit.cells_k[start]
    return ((c3 * u + c2) * u + c1) * u + c0


@contextmanager
def registered() -> Iterator[None]:
    """Makes both curves methods of Q1 for as long as it is open."""
    fit_cells, total_variance, methods = T.fit_cells, T.total_variance, q1.METHODS

    def fit_all(cells: pd.DataFrame, cfg: _core.FitConfig) -> T.Fitted:
        fit = fit_cells(cells, cfg)
        fit.raw.update({c: coefficients(fit, c) for c in CURVES})
        return fit

    def variance(fit: T.Fitted, method: str, row: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if method not in CURVES:
            return total_variance(fit, method, row, k)
        vol = np.maximum(curve_vol(fit, method, row, k), 0.0)  # a negative volatility would count as arbitrage
        return vol * vol * fit.slices["t"].to_numpy()[row], np.full_like(k, np.nan)

    T.fit_cells, T.total_variance = fit_all, variance  # type: ignore[assignment]
    q1.METHODS = (*methods, *CURVES)  # type: ignore[assignment]
    try:
        yield
    finally:
        T.fit_cells, T.total_variance, q1.METHODS = fit_cells, total_variance, methods  # type: ignore[assignment]


def project(new: Any, stored: Any) -> Any:
    """``new`` without what ``stored`` does not have, which is the values of the two curves."""
    if isinstance(stored, dict):
        return {k: project(new[k], v) for k, v in stored.items()}
    if isinstance(stored, list):
        return [project(a, b) for a, b in zip(new, stored, strict=True)]
    return new


def check_planned(new: dict[str, Any], stored: dict[str, Any]) -> tuple[int, float]:
    """Number of planned Q1 values compared with the stored ones, and the largest relative difference."""
    found = study.differences(project(study.plain(new), stored), stored)
    path, worst = max(found, key=lambda d: d[1])
    if worst > TOLERANCE:
        raise SystemExit(f"a planned value differs from the stored one by {worst:.1e} ({path.lstrip('.')})")
    return len(found), worst


def run(files: list[Path]) -> dict[str, pd.DataFrame]:
    with registered():
        return q1.run_days(files)


def summarise(period: str, r: dict[str, pd.DataFrame]) -> dict[str, Any]:
    stored = study.read(period)
    with registered():
        q = q1.summarise(r, stored["entrant"])
        inner = r["strikes"][r["strikes"]["inside"]]
        d = q1.daily(inner, [f"vol_{m}" for m in q1.METHODS]) * 100
    compared, worst = check_planned(q, stored["q1"])
    print(f"{period}: {compared} planned values match the stored ones, largest relative difference {worst:.1e}")
    return {
        "days": q["days"],
        "strikes_inside": q["strikes_inside"],
        "slices_tested": q["slices_tested"],
        **{name: {c: q[name][c] for c in CURVES} for name in TABLES},  # type: ignore[index]
        "largest_error_inside": {c: 100 * float(inner[f"vol_{c}"].max()) for c in CURVES},
        "differences_inside": {
            f"{m}_minus_{c}": q1._interval((d[f"vol_{m}"] - d[f"vol_{c}"]).to_numpy(), level=LEVEL)
            for c in CURVES
            for m in ("constrained", "svi", "ssvi", "linear")
        },
        "buckets": [
            {"tau": b["tau"], "z": b["z"], "vol": {c: b["vol"][c] for c in CURVES}}
            for b in q["buckets"]  # type: ignore[attr-defined]
            if "vol" in b
        ],
    }


def main() -> None:
    # the chunks of q1.run_days, side by side
    chunks = {
        p: [files[i : i + q1.CHUNK_DAYS] for i in range(0, len(files), q1.CHUNK_DAYS)]
        for p in study.PERIODS
        for files in [study.files_between(*study.PERIODS[p])]
    }
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = pool.map(run, [files for of_period in chunks.values() for files in of_period])
        joined = []
        for of_period in chunks.values():
            mine = [next(parts) for _ in of_period]
            joined.append({k: pd.concat([x[k] for x in mine], ignore_index=True) for k in mine[0]})
        out = dict(zip(chunks, map(summarise, chunks, joined), strict=True))
    status = {"status": "exploratory, added after the holdout was scored (PLAN.md, change 5)"}
    path = ROOT / "results" / "baselines.json"
    path.write_text(json.dumps(study.plain(status | out), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
