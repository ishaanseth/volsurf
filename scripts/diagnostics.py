"""Describes the hedging result after the holdout: what happened on its largest day, and how often the
interval of P2 is right in simulations. Writes results/diagnostics.json; no choice in the study uses it.

The simulations draw 182 days in blocks of 5 from the development days. In the world without an effect the two
hedges are swapped at random on each day; for power, one of them is then made better by a known amount.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_study as study  # noqa: E402
from volsurf.study import q2, stats  # noqa: E402
from volsurf.study import trades as T  # noqa: E402

REPEATS, DRAWS, DAYS, LEVEL = 1000, 2000, 182, 0.975
GAINS = (0.23, 0.27)


def day_sums(period: str, lookback_from: str | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    first, last = study.PERIODS[period]
    files = study.files_between(lookback_from or first, last)
    m = q2.hedge(
        q2.make_pairs(files, "constrained", q2.load_perpetual()), study.epoch_day(first), study.epoch_day(last) - 1
    )
    mv, black = q2.net(m, "mv"), q2.net(m, "black")
    day, sums = stats.day_sums(m["day"].to_numpy(), [mv, mv * mv, black, black * black])
    prices = m.groupby("day")[["h0", "h1"]].median()
    return day, sums, {c: prices[c].to_numpy() for c in prices}


def share(sums: np.ndarray, truth: float, change: Callable[[np.ndarray, np.random.Generator], np.ndarray]) -> tuple:
    """Shares of simulated intervals that hold ``truth`` and that lie wholly below zero (a claimed reduction)."""
    rng = np.random.default_rng(stats.SEED)
    covered = claimed = 0
    for i in range(REPEATS):
        sample = change(sums[stats.block_index(len(sums), 5, 1, int(rng.integers(2**31)))[0][:DAYS]], rng)
        r = stats.bootstrap(sample, stats.log_variance_ratio, level=LEVEL, draws=DRAWS, seed=i)
        covered += r["lo"] <= truth <= r["hi"]
        claimed += r["hi"] < 0
    return 100 * covered / REPEATS, 100 * claimed / REPEATS


def swapped(gain: float) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    def change(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.where(rng.random(len(s))[:, None] < 0.5, s, s[:, [0, 3, 4, 1, 2]])
        scale = np.sqrt(1 - gain)
        return out * np.array([1, scale, scale * scale, 1, 1])

    return change


def main() -> None:
    day, sums, price = day_sums("holdout", "2026-02-19")
    top = int(np.argmax(sums[:, 4]))
    _, dev, _ = day_sums("development")
    own, _ = share(dev, float(stats.log_variance_ratio(dev.sum(axis=0))), lambda s, _: s)
    null, false = share(dev, 0.0, swapped(0.0))
    out = {
        "largest_day": {
            "day": T.day_name(day[top]),
            "share_of_squared_error": float(sums[top, 4] / sums[:, 4].sum()),
            "price_at_entry": float(price["h0"][top]),
            "price_at_exit": float(price["h1"][top]),
            "change": float(price["h1"][top] / price["h0"][top] - 1),
        },
        "simulated_interval": {
            "repeats": REPEATS,
            "days": DAYS,
            "nominal": 100 * LEVEL,
            "coverage_no_effect": null,
            "coverage_development_days": own,
            "false_reduction": false,
            "power": {f"{100 * g:.0f}%": share(dev, float(np.log(1 - g)), swapped(g))[1] for g in GAINS},
        },
    }
    (ROOT / "results" / "diagnostics.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
