# volsurf: pricing and hedging Bitcoin options with an arbitrage-free volatility surface

A C++20 engine (Black-76 and coin-settled prices, Greeks, implied volatility, Heston, SVI and SSVI surfaces) with
Python bindings, tested on **{{trades}} real Deribit BTC option trades**. The study was planned in advance
([PLAN.md](PLAN.md)) and its last six months were scored once.

@@FINDINGS@@

## Q1. How well does the surface price options it has not seen?

![Error on held-out strikes and share of smiles with arbitrage](docs/q1_accuracy.png)

Six times a day, every expiry's strikes are split into five parts; each part is priced by a surface fitted to the
other four. Holdout, 27 June to 26 December 2026: {{holdout.snapshots}} snapshots, {{holdout.strikes_inside}} held-out
strikes, {{holdout.trades_scored}} trades.

{{q1_table}}

Errors are mean absolute errors on traded prices, for strikes inside the fitted range unless stated. The noise of a
single trade is {{holdout.noise}} points, so nothing can score much below that. Deribit's mark is a yardstick, not a
competitor: it sees the order book of the very option being priced.

@@Q1TEXT@@

Interior error by time to expiry and by strike (`z`, at-the-money standard deviations from the forward), constrained
SVI / linear interpolation, in volatility points:

{{q1_buckets}}

## Q2. Does a smile-aware hedge beat the Black delta?

![Change in hedging-error variance by period, with two test worlds](docs/q2_hedging.png)

Each option is bought at its first trade after 14:00 UTC, hedged with the perpetual, and closed at its first trade after
14:00 the next day, after fees and spread. The score is the reduction in the variance of the hedging error.

{{q2_table}}

@@Q2TEXT@@

## Speed

{{bench_table}}

Medians on an {{cpu}} in Docker, {{compiler}}, `{{flags}}`. Both sides do the same work and agree on the answers;
the surface row averages {{bench_expiries}} expiries and {{bench_cells}} strikes per snapshot. @@SPEEDTEXT@@

## How it works

- **Coin-settled contracts.** A call pays `max(S - K, 0) / S` bitcoin, so its price in coin is `N(d1) - (K/F) N(d2)`, parity
  is `c - p = 1 - K/F`, and the hedge is the premium-adjusted delta `N(d1) - c`. Interest rates cancel.
- **Forward.** The index stamped on each trade times the median basis of that expiry's future over the previous hour.
  It is within {{fwd_median}} basis points (median) of the forward implied by the exchange's own volatilities, against
  {{fwd_index}} for the bare index.
- **Constrained SVI.** All expiries are fitted together with penalties for butterfly, calendar and wing violations, then
  checked on a fine grid (butterflies and spreads out to 40 standard deviations, calendar out to 6) and, where a check fails, blended towards SSVI, which is arbitrage-free by
  construction ({{holdout.blended}} of holdout smiles).
- **Implied volatility.** Halley steps on a transformed price inside a shrinking bracket, using the out-of-the-money side.
- **Heston** by a Fourier integral with a Black control variate, checked against published prices and a Monte Carlo
  simulation. Neither study uses it.
- **Intervals.** Whole days are resampled in blocks of five, because options on the same day share one price path.

| Folder | Content |
|---|---|
| `cpp/`, `bindings/` | engine, GoogleTest and Google Benchmark suites, pybind11 module |
| `python/volsurf/data` | public Deribit client, forwards, filters |
| `python/volsurf/study` | the two studies, bootstrap and controls |
| `python/volsurf/reference.py` | independent NumPy/SciPy version, the speed baseline |
| `results/` | every number above, written by `scripts/run_study.py` and `scripts/benchmark.py` |

## Checks

- Prices to 12 digits in the far wings against 40-digit arithmetic; Greeks against finite differences; property tests for
  parity, monotonicity and price-volatility round trips; address, undefined-behaviour and thread sanitizers.
- {{instruments}} instruments, {{missing}} missing trades: the exchange numbers each instrument's trades, and none is absent.
- Before the holdout: a synthetic surface is recovered to {{control_error}} points; the hedging test finds nothing in a world
  with constant volatility ({{control_constant}}) and finds a planted effect ({{control_planted}}); deleting later data
  changes no earlier forward, coefficient or hedge.
- Every change to the plan, and what had been seen when it was made, is listed at the end of [PLAN.md](PLAN.md).

## Limitations

@@LIMITS@@

## Reproduce

```
docker build -t volsurf-dev .
docker run --rm --cpus 8 --memory 8g -v "$PWD:/work" volsurf-dev bash scripts/reproduce.sh
```

This builds and tests the engine, recomputes every stored number and compares it, then redraws the figures and this
page. The first run downloads the trades from Deribit's public history server, which takes hours; raw data is not in
the repository.

As a library: `pip install .`, then

```python
from volsurf import _core

price = _core.inverse_price([100_000.0], [110_000.0], [0.1], [0.55], [1])  # forward, strike, years, vol, is_call
vol = _core.implied_vol([100_000.0], [110_000.0], [0.1], price, [1])
```

## Sources

Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces*; Lee (2004) on wing slopes; Hull and White (2017),
*Optimal delta hedging for options*; Jaeckel (2015), *Let's be rational*; Lewis (2001) and Andersen (2008) for Heston.
The block bootstrap follows [nifty50-portfolio-construction](https://github.com/ishaanseth/nifty50-portfolio-construction),
and the build and binding setup follows [tickforge](https://github.com/ishaanseth/tickforge). Data: Deribit public API.
MIT license.
