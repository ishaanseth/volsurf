# Facts

Every headline number of this project, where it is stored and which command writes it. The numbers below are filled in
from `results/` by `python scripts/report.py`, and `--check` fails if they differ. All commands run in the project's
container; `scripts/reproduce.sh` runs them all.

| Statement | Number | Stored in | Command |
| --- | --- | --- | --- |
| Option trades in the study, both periods | {{trades}} | `results/data_summary.json` | `python scripts/prepare.py` |
| Interior error on held-out strikes, holdout, constrained SVI | {{holdout.inside.constrained}} vol points | `results/holdout.json`: `q1.inside_vol.constrained` | `python scripts/run_study.py holdout` |
| The same, linear interpolation | {{holdout.inside.linear}} vol points | `q1.inside_vol.linear` | same |
| Difference, 97.5% interval | {{holdout.P1}} vol points | `q1.P1` | same |
| Holdout | {{holdout_dates}}, scored once | `first_day`, `last_day` | same |
| Trades scored for pricing in the holdout | {{holdout.trades_scored}} | `q1.trades_scored` | same |
| Smiles with arbitrage between traded strikes, constrained SVI / linear | {{holdout.arb.constrained}} / {{holdout.arb.linear}} | `q1.arbitrage` | same |
| Hedged pairs in the holdout | {{holdout.pairs}} | `q2.pairs` | same |
| Reduction in hedging-error variance, minimum-variance against Black delta | {{holdout.P2}}: {{holdout.claim}} | `q2.P2`, `q2.claim` | same |
| SSVI and SVI fits of one snapshot, C++ against SciPy, one thread | {{speed_fit}} times faster ({{fit_cpp}} against {{fit_scipy}}) | `results/benchmark.json`: `ssvi_and_svi_fit_us` | `python scripts/benchmark.py` |

The speed figure is for the SSVI and SVI fits, which both sides compute. The arbitrage-free fit has no SciPy counterpart. Timings
depend on the machine ({{cpu}}); the other numbers do not.
