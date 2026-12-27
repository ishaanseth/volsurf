"""Describes the hedging result after the holdout: what happened on its largest day, and how often the
interval of P2 is right in simulations. Writes results/diagnostics.json; no choice in the study uses it.

The simulations draw 182 days in blocks of 5 from the days of one period. To make a world without an effect the two
hedges are swapped at random on each day; for power, one of them is then made better by a known amount.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_study as study  # noqa: E402
from volsurf import _core  # noqa: E402
from volsurf.study import q2, stats  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

REPEATS, DRAWS, DAYS, LEVEL = 1000, 2000, 182, 0.975
GAINS = (0.23, 0.27)


def hedged_pairs(period: str, lookback_from: str | None = None) -> pd.DataFrame:
    first, last = study.PERIODS[period]
    pairs = q2.make_pairs(study.files_between(lookback_from or first, last), "constrained", q2.load_perpetual())
    return q2.hedge(pairs, study.epoch_day(first), study.epoch_day(last) - 1)


def day_sums(m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mv, black = q2.net(m, "mv"), q2.net(m, "black")
    return stats.day_sums(m["day"].to_numpy(), [mv, mv * mv, black, black * black])


def largest_day(m: pd.DataFrame) -> dict[str, float | str]:
    """Splits the Black error of the largest day: the price move at the entry volatility (curvature), and the rest."""
    day, sums = day_sums(m)
    top = int(np.argmax(sums[:, 4]))
    d = m[m["day"] == day[top]]
    later = d["tau"] - (d["timestamp_exit"] - d["timestamp"]) / q2.YEAR_MS
    call = d["is_call"].to_numpy().astype(np.uint8)
    moved = _core.inverse_price(d["forward"] * d["h1"] / d["h0"], d["strike"], later, d["vol"], call)
    curvature = moved - d["price"] - d["theta"] - d["delta_black"] * d["move"]
    volatility = d["price_exit"] - moved
    total = float((d["gross_black"] ** 2).sum())
    return {
        "day": T.day_name(day[top]),
        "share_of_squared_error": float(sums[top, 4] / sums[:, 4].sum()),
        "price_at_entry": float(d["h0"].median()),
        "price_at_exit": float(d["h1"].median()),
        "change": float(d["h1"].median() / d["h0"].median() - 1),
        "curvature_share": float((curvature**2).sum()) / total,
        "volatility_share": float((volatility**2).sum()) / total,
        "cross_share": float(2 * (curvature * volatility).sum()) / total,
        "mv_against_black": float((d["gross_mv"] ** 2).sum()) / total,
    }


def simulate(sums: np.ndarray, gain: float | None) -> tuple[float, float]:
    """Shares of simulated intervals that hold the truth and that lie wholly below zero (a claimed reduction).

    ``gain`` None resamples the days as they are; otherwise the hedges are swapped at random and one is improved."""
    truth = float(stats.log_variance_ratio(sums.sum(axis=0)) if gain is None else np.log(1 - gain))
    rng = np.random.default_rng(stats.SEED)
    covered = claimed = 0
    for i in range(REPEATS):
        s = sums[stats.block_index(len(sums), 5, 1, int(rng.integers(2**31)))[0]]
        s = np.concatenate([s, s])[:DAYS] if len(s) < DAYS else s[:DAYS]
        if gain is not None:
            s = np.where(rng.random(len(s))[:, None] < 0.5, s, s[:, [0, 3, 4, 1, 2]])
            s = s * np.array([1, np.sqrt(1 - gain), 1 - gain, 1, 1])
        r = stats.bootstrap(s, stats.log_variance_ratio, level=LEVEL, draws=DRAWS, seed=i)
        covered += r["lo"] <= truth <= r["hi"]
        claimed += r["hi"] < 0
    return 100 * covered / REPEATS, 100 * claimed / REPEATS


def main() -> None:
    holdout = hedged_pairs("holdout", "2026-02-19")
    _, scored = day_sums(holdout)
    _, dev = day_sums(hedged_pairs("development"))
    with ProcessPoolExecutor(5) as pool:
        null, own, own_holdout, *power = pool.map(
            simulate, [dev, dev, scored, *[dev] * len(GAINS)], [0.0, None, None, *GAINS]
        )
    out = {
        "largest_day": largest_day(holdout),
        "simulated_interval": {
            "repeats": REPEATS,
            "days": DAYS,
            "nominal": 100 * LEVEL,
            "coverage_no_effect": null[0],
            "coverage_development_days": own[0],
            "coverage_holdout_days": own_holdout[0],
            "false_reduction": null[1],
            "power": {f"{100 * g:.0f}%": p[1] for g, p in zip(GAINS, power, strict=True)},
        },
    }
    (ROOT / "results" / "diagnostics.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
