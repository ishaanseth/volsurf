# Facts

Every headline number of this project, where it is stored and which command writes it. The numbers below are filled in
from `results/` by `python scripts/report.py`, and `--check` fails if they differ. All commands run in the project's
container. `scripts/reproduce.sh` recomputes the numbers of the studies but not the benchmark. `run_study.py holdout` runs only once, so
the script checks its numbers with `run_study.py reproduce`.

| Statement | Number | Stored in | Command |
| --- | --- | --- | --- |
| Option trades downloaded, all periods | {{trades}} | `results/data_summary.json` | `python scripts/prepare.py` |
| Trades scored as held-out prices, all periods | {{trades_scored}} | `results/development.json`, `rehearsal.json`, `holdout.json`: `q1.trades_scored` | `python scripts/run_study.py`, once per period |
| Interior error on held-out strikes, holdout, constrained SVI | {{holdout.inside.constrained}} vol points | `results/holdout.json`: `q1.inside_vol.constrained` | `python scripts/run_study.py holdout` |
| The same, linear interpolation | {{holdout.inside.linear}} vol points | `q1.inside_vol.linear` | same |
| The same, PCHIP† / Akima† | {{holdout.inside.pchip}} / {{holdout.inside.akima}} vol points | `results/baselines.json`: `holdout.inside_vol` | `python scripts/baselines.py` |
| Constrained SVI minus linear interpolation, 97.5% interval (planned) | {{holdout.P1}} vol points | `results/holdout.json`: `q1.P1` | `python scripts/run_study.py holdout` |
| Constrained SVI minus PCHIP†, 97.5% interval | {{holdout.vs_pchip}} vol points | `results/baselines.json`: `holdout.differences_inside` | `python scripts/baselines.py` |
| Constrained SVI minus Akima†, 97.5% interval | {{holdout.vs_akima}} vol points | same | same |
| Error of constrained SVI below linear / PCHIP† / Akima† | {{holdout.P1_cut}} / {{holdout.pchip_cut}} / {{holdout.akima_cut}} | from the rows above | `python scripts/report.py` |
| Share of the lead over linear interpolation that PCHIP† / Akima† get too | {{holdout.pchip_share}} / {{holdout.akima_share}} | from the rows above, before rounding | same |
| Holdout | {{holdout_dates}}, planned methods scored once | `results/holdout.json`: `first_day`, `last_day` | `python scripts/run_study.py holdout` |
| Trades scored for pricing in the holdout | {{holdout.trades_scored}} | `q1.trades_scored` | same |
| Smiles with arbitrage between traded strikes, constrained SVI / linear | {{holdout.arb.constrained}} / {{holdout.arb.linear}} | `q1.arbitrage` | same |
| The same, PCHIP† / Akima† | {{holdout.arb.pchip}} / {{holdout.arb.akima}} | `results/baselines.json`: `holdout.arbitrage` | `python scripts/baselines.py` |
| Hedged pairs in the holdout | {{holdout.pairs}} | `results/holdout.json`: `q2.pairs` | `python scripts/run_study.py holdout` |
| Reduction in hedging-error variance, minimum-variance against Black delta | {{holdout.P2}}: {{holdout.claim}} | `q2.P2`, `q2.claim` | same |
| SSVI and SVI fits of one snapshot, C++ against SciPy, one thread | {{speed_fit}} times faster ({{fit_cpp}} against {{fit_scipy}}) | `results/benchmark.json`: `ssvi_and_svi_fit_us` | `python scripts/benchmark.py` |

† Added after the holdout had been scored: exploratory and not part of the plan (change 5 in `PLAN.md`). The gain over linear
interpolation is not to be quoted without the smaller gain over PCHIP and Akima.

The speed figure is for the SSVI and SVI fits, which both sides compute. The arbitrage-free fit has no SciPy counterpart. Timings
depend on the machine ({{cpu}}); the other numbers do not.
