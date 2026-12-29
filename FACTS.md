# Facts

Every headline number of this project, where it is stored and which command writes it. The numbers below are filled in
from `results/` by `python scripts/report.py`, and `--check` fails if they differ. All commands run in the project's
container. `scripts/reproduce.sh` recomputes the numbers of the studies but not the benchmark. `run_study.py holdout` runs only once, so
the script checks its numbers with `run_study.py reproduce`.

| Statement | Number | Stored in | Command |
| --- | --- | --- | --- |
| Option trades downloaded, all periods | 9,586,235 | `results/data_summary.json` | `python scripts/prepare.py` |
| Trades scored as held-out prices, all periods | 1,089,780 | `results/development.json`, `rehearsal.json`, `holdout.json`: `q1.trades_scored` | `python scripts/run_study.py`, once per period |
| Interior error on held-out strikes, holdout, constrained SVI | 0.614 vol points | `results/holdout.json`: `q1.inside_vol.constrained` | `python scripts/run_study.py holdout` |
| The same, linear interpolation | 0.764 vol points | `q1.inside_vol.linear` | same |
| The same, PCHIP† / Akima† | 0.663 / 0.652 vol points | `results/baselines.json`: `holdout.inside_vol` | `python scripts/baselines.py` |
| Constrained SVI minus linear interpolation, 97.5% interval (planned) | -0.150 (-0.174 to -0.129) vol points | `results/holdout.json`: `q1.P1` | `python scripts/run_study.py holdout` |
| Constrained SVI minus PCHIP†, 97.5% interval | -0.049 (-0.068 to -0.033) vol points | `results/baselines.json`: `holdout.differences_inside` | `python scripts/baselines.py` |
| Constrained SVI minus Akima†, 97.5% interval | -0.038 (-0.060 to -0.021) vol points | same | same |
| Error of constrained SVI below linear / PCHIP† / Akima† | 20% / 7% / 6% | from the rows above | `python scripts/report.py` |
| Share of the lead over linear interpolation that PCHIP† / Akima† get too | 68% / 75% | from the rows above, before rounding | same |
| Holdout | 27 June 2026 to 26 December 2026, planned methods scored once | `results/holdout.json`: `first_day`, `last_day` | `python scripts/run_study.py holdout` |
| Trades scored for pricing in the holdout | 151,451 | `q1.trades_scored` | same |
| Smiles with arbitrage between traded strikes, constrained SVI / linear | 0 / 77.4% | `q1.arbitrage` | same |
| The same, PCHIP† / Akima† | 75.7% / 75.9% | `results/baselines.json`: `holdout.arbitrage` | `python scripts/baselines.py` |
| Hedged pairs in the holdout | 14,050 | `results/holdout.json`: `q2.pairs` | `python scripts/run_study.py holdout` |
| Reduction in hedging-error variance, minimum-variance against Black delta | -6.3% (-84.4 to 7.7): not detected at this sample size | `q2.P2`, `q2.claim` | same |
| SSVI and SVI fits of one snapshot, C++ against SciPy, one thread | 55 times faster (2.0 ms against 109.6 ms) | `results/benchmark.json`: `ssvi_and_svi_fit_us` | `python scripts/benchmark.py` |

† Added after the holdout had been scored: exploratory and not part of the plan (change 5 in `PLAN.md`). The gain over linear
interpolation is not to be quoted without the smaller gain over PCHIP and Akima.

The speed figure is for the SSVI and SVI fits, which both sides compute. The arbitrage-free fit has no SciPy counterpart. Timings
depend on the machine (12th Gen Intel(R) Core(TM) i5-12450H); the other numbers do not.
