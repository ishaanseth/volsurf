"""Times the C++ engine against NumPy/SciPy doing the same work, and writes results/benchmark.json.

Inputs are real: one million development trades for prices and implied volatilities, and development
snapshots for the surfaces. Each time is the median over repeats of one call on the whole batch. A row is
only valid if both sides give the same answer, so the agreement is measured and stored next to the times.
Run it on an idle machine:  python scripts/benchmark.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from volsurf import _core, reference  # noqa: E402
from volsurf.study import q1  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

QUOTES = 1_000_000
SNAPSHOTS = 200
THREADS = 8


def timed(fn: Callable[[], Any], repeats: int) -> tuple[dict[str, float], Any]:
    fn()  # warm up
    seconds, out = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        seconds.append(time.perf_counter() - start)
    return {
        "median_s": float(np.median(seconds)),
        "p10_s": float(np.quantile(seconds, 0.1)),
        "p90_s": float(np.quantile(seconds, 0.9)),
        "repeats": repeats,
    }, out


def per_item(t: dict[str, float], n: int, unit: float) -> dict[str, float]:
    return {
        "median": t["median_s"] / n * unit,
        "p10": t["p10_s"] / n * unit,
        "p90": t["p90_s"] / n * unit,
        "repeats": t["repeats"],
    }


def quotes(files: list[Path]) -> dict[str, np.ndarray]:
    t = T.load(files)
    t = t[t["vol"].notna()].iloc[:QUOTES]
    if len(t) < QUOTES:
        raise SystemExit(f"only {len(t)} quotes")
    return {c: t[c].to_numpy() for c in ("forward", "strike", "tau", "vol", "price", "is_call")}


def surface_inputs(files: list[Path]) -> tuple[np.ndarray, ...]:
    t = T.load(files)
    t["snap"] = T.snapshot_hour(t["timestamp"].to_numpy())
    c = T.build_cells(t[np.isin(t["snap"] % 24, q1.SNAP_HOURS)], q1.MIN_STRIKES, q1.MIN_EXPIRIES, q1.TAU_DAYS)
    c = c[c["vol"].notna()]
    keep = np.unique(c["snap"])[:SNAPSHOTS]
    c = c[c["snap"].isin(keep)].reset_index(drop=True)
    key = c[["snap", "expiry"]].to_numpy()
    first = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)])
    snap = key[first, 0]
    snap_start = np.r_[np.flatnonzero(np.r_[True, snap[1:] != snap[:-1]]), len(first)]
    return (
        snap_start,
        np.r_[first, len(c)],
        c["t"].to_numpy()[first],
        c["k"].to_numpy(),
        c["vol"].to_numpy(),
        c["weight"].to_numpy(),
    )


def scipy_surfaces(x: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """SSVI per snapshot and SVI per expiry with SciPy; returns both costs, per snapshot and per expiry."""
    snap_start, cell_start, t, k, vol, w = x
    ssvi, svi = [], []
    for a, b in zip(snap_start[:-1], snap_start[1:], strict=True):
        lo, hi = cell_start[a], cell_start[b]
        owner = np.repeat(np.arange(b - a), np.diff(cell_start[a : b + 1]))
        p, cost = reference.fit_ssvi(owner, t[a:b][owner], k[lo:hi], vol[lo:hi], w[lo:hi])
        ssvi.append(cost)
        for i in range(a, b):
            s = slice(cell_start[i], cell_start[i + 1])
            start, theta = reference.ssvi_slice(p, i - a)
            svi.append(reference.fit_svi(t[i], k[s], vol[s], w[s], start, theta)[1])
    return np.array(ssvi), np.array(svi)


def cpp_costs(x: tuple[np.ndarray, ...], raw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The same two costs at the C++ solutions, evaluated with the reference code."""
    snap_start, cell_start, t, k, vol, w = x
    owner = np.repeat(np.arange(len(t)), np.diff(cell_start))
    out = []
    for key in ("ssvi_slice", "free_svi"):
        model = np.sqrt(T.svi_jet(raw[key][owner], k)[0] / t[owner])
        out.append(np.bincount(owner, 0.5 * reference._robust(model - vol, w)[0] ** 2))
    return np.add.reduceat(out[0], snap_start[:-1]), out[1]


def machine() -> dict[str, Any]:
    cpu = (
        next(
            (
                line.split(":", 1)[1].strip()
                for line in open("/proc/cpuinfo", encoding="utf-8")
                if line.startswith("model name")
            ),
            platform.processor(),
        )
        if os.path.exists("/proc/cpuinfo")
        else ""
    )
    cxx = next((c for c in (os.environ.get("CXX"), "g++-13", "g++", "clang++") if c and shutil.which(c)), None)
    gcc = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines() if cxx else []
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "system": f"{platform.system()} {platform.release()}",
        "compiler": gcc[0] if gcc else "unknown",
        "flags": "-O3 -DNDEBUG (CMake Release, no -march)",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "load_average": list(os.getloadavg()),
    }


def main() -> None:
    files = T.day_files("fit")
    out: dict[str, Any] = {"machine": machine(), "quotes": QUOTES, "threads": THREADS}
    q = quotes(files[:110])
    f, k, t, v, call = q["forward"], q["strike"], q["tau"], q["vol"], q["is_call"]
    c = call.astype(np.uint8)
    base, ref = timed(lambda: reference.inverse_price(f, k, t, v, call), 7)
    one, mine = timed(lambda: _core.inverse_price(f, k, t, v, c, threads=1), 15)
    many, _ = timed(lambda: _core.inverse_price(f, k, t, v, c, threads=THREADS), 15)
    price = mine
    out["price_ns"] = {
        "numpy_scipy": per_item(base, QUOTES, 1e9),
        "cpp_1": per_item(one, QUOTES, 1e9),
        f"cpp_{THREADS}": per_item(many, QUOTES, 1e9),
        "max_abs_difference_btc": float(np.abs(mine - ref).max()),
    }
    base, ref = timed(lambda: reference.implied_vol(price, f, k, t, call), 3)
    one, mine = timed(lambda: _core.implied_vol(f, k, t, price, c, threads=1), 9)
    many, _ = timed(lambda: _core.implied_vol(f, k, t, price, c, threads=THREADS), 15)
    gap = np.abs(mine - ref)
    out["implied_vol_ns"] = {
        "numpy_scipy": per_item(base, QUOTES, 1e9),
        "cpp_1": per_item(one, QUOTES, 1e9),
        f"cpp_{THREADS}": per_item(many, QUOTES, 1e9),
        "p99.9_abs_difference_vol": float(np.nanquantile(gap, 0.999)),
        "missing": [int(np.isnan(mine).sum()), int(np.isnan(ref).sum())],
        "cpp_round_trip_p99.9": float(np.nanquantile(np.abs(mine - v), 0.999)),
    }
    x = surface_inputs(files[:45])
    n, slices = len(x[0]) - 1, len(x[2])
    cfg = _core.FitConfig()
    base, (ssvi, svi) = timed(lambda: scipy_surfaces(x), 3)
    one, raw = timed(lambda: _core.fit_snapshots(*x, cfg, free=True, constrained=False, threads=1), 9)
    many, _ = timed(lambda: _core.fit_snapshots(*x, cfg, free=True, constrained=False, threads=THREADS), 15)
    a, b = cpp_costs(x, raw)
    out["ssvi_and_svi_fit_us"] = {
        "snapshots": n,
        "expiries": slices,
        "cells": len(x[3]),
        "scipy": per_item(base, n, 1e6),
        "cpp_1": per_item(one, n, 1e6),
        f"cpp_{THREADS}": per_item(many, n, 1e6),
        "ssvi_cost_ratio_total": float(a.sum() / ssvi.sum()),
        "svi_cost_ratio_total": float(b.sum() / svi.sum()),
        "svi_not_worse_share": 100 * float((b <= svi * (1 + 1e-4) + 1e-12).mean()),
    }
    one, _ = timed(lambda: _core.fit_snapshots(*x, cfg, free=True, constrained=True, threads=1), 5)
    many, _ = timed(lambda: _core.fit_snapshots(*x, cfg, free=True, constrained=True, threads=THREADS), 9)
    out["arbitrage_free_fit_us"] = {"cpp_1": per_item(one, n, 1e6), f"cpp_{THREADS}": per_item(many, n, 1e6)}
    out["speedup"] = {
        "price_1_thread": out["price_ns"]["numpy_scipy"]["median"] / out["price_ns"]["cpp_1"]["median"],
        "implied_vol_1_thread": out["implied_vol_ns"]["numpy_scipy"]["median"]
        / out["implied_vol_ns"]["cpp_1"]["median"],
        "ssvi_and_svi_1_thread": out["ssvi_and_svi_fit_us"]["scipy"]["median"]
        / out["ssvi_and_svi_fit_us"]["cpp_1"]["median"],
    }
    (ROOT / "results" / f"{sys.argv[1] if len(sys.argv) > 1 else 'benchmark'}.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
