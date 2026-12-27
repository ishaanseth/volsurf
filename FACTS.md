# Facts

Every headline number of this project, where it is stored and which command writes it. The numbers below are filled in
from `results/` by `python scripts/report.py`, and `--check` fails if they differ. All commands run in the project's
container; `scripts/reproduce.sh` runs them all.

| Statement | Number | Stored in | Command |
| --- | --- | --- | --- |
| Option trades in the study, both periods | 9,586,235 | `results/data_summary.json` | `python scripts/prepare.py` |
| Interior error on held-out strikes, holdout, constrained SVI | 0.614 vol points | `results/holdout.json`: `q1.inside_vol.constrained` | `python scripts/run_study.py holdout` |
| The same, linear interpolation | 0.764 vol points | `q1.inside_vol.linear` | same |
| Difference, 97.5% interval | -0.150 (-0.174 to -0.129) vol points | `q1.P1` | same |
| Holdout | 27 June 2026 to 26 December 2026, scored once | `first_day`, `last_day` | same |
| Trades scored for pricing in the holdout | 151,451 | `q1.trades_scored` | same |
| Smiles with arbitrage between traded strikes, constrained SVI / linear | 0 / 77.4% | `q1.arbitrage` | same |
| Hedged pairs in the holdout | 14,050 | `q2.pairs` | same |
| Reduction in hedging-error variance, minimum-variance against Black delta | -6.3% (-84.4 to 7.7): not detected at this sample size | `q2.P2`, `q2.claim` | same |
| SSVI and SVI fits of one snapshot, C++ against SciPy, one thread | 55 times faster (2.0 ms against 109.6 ms) | `results/benchmark.json`: `ssvi_and_svi_fit_us` | `python scripts/benchmark.py` |

The speed figure is for the SSVI and SVI fits, which both sides compute. The arbitrage-free fit has no SciPy counterpart. Timings
depend on the machine (12th Gen Intel(R) Core(TM) i5-12450H); the other numbers do not.
