# volsurf: pricing and hedging Bitcoin options with an arbitrage-free volatility surface

A C++20 engine (Black-76 and coin-settled prices, Greeks, implied volatility, Heston, SVI and SSVI surfaces) with
Python bindings, and a study built on **9,586,235 real Deribit BTC option trades**, 1,089,780 of them scored as prices held
out of the fit. The study was planned in advance
([PLAN.md](PLAN.md)) and its last six months were scored once. Two stronger baselines were added after that; they are marked †.

**Findings on the holdout**

1. **The arbitrage-constrained surface prices unseen strikes to 0.614 volatility points: 20% better than linear
   interpolation (0.764), but only 7% better than PCHIP† (0.663) and 6% better than Akima†
   (0.652), two standard smooth interpolations.** The planned comparison is the gap to linear interpolation, 0.150 points (97.5% interval 0.129 to 0.174).
   The gaps to PCHIP, 0.049 (0.033 to 0.068), and to Akima, 0.038 (0.021 to 0.060), were measured after the holdout had been scored and are
   exploratory. They show that linear interpolation is a weak baseline: PCHIP alone gets 68% of the surface's lead over
   it, Akima 75%. The fitted SVI curve adds the rest. Removing arbitrage adds no accuracy between the fitted strikes: SVI without constraints scores 0.608, and SSVI, which
   is arbitrage-free too but stiffer, scores 0.861 and loses to all three interpolations.
2. **Removing arbitrage costs almost nothing where strikes trade**: 0.005 (-0.002 to 0.014) points against unconstrained SVI. Linear
   interpolation has arbitrage between the traded strikes in 77.4% of fits (worth more than half a price tick in
   32.9%), PCHIP† in 75.7% (32.7%), Akima† in 75.9% (32.9%), unconstrained SVI in
   6.3% (3.5%), the constrained surface in none.
3. **No evidence that a smile-aware hedge helps.** With the minimum-variance delta the variance of the daily hedging error was
   6% higher than with the plain Black delta (97.5% interval: 8% lower to 84% higher). A reduction was not detected at this sample size. The sticky-smile
   delta was worse than Black in every period.

This is a measurement study, not a trading strategy.

## Q1. How well does the surface price options it has not seen?

![Error on held-out strikes and share of smiles with arbitrage](docs/q1_accuracy.png)

The lines are 95% intervals of each error on its own. All methods are scored on the same days, so the differences between them, given
below, are known more precisely than the overlap suggests.

Six times a day, the strikes of every expiry with at least 8 traded strikes in the past hour are split into five parts; each part is
priced by a surface fitted to the other four. Holdout, 27 June 2026 to 26 December 2026: 731 snapshots, 40,113 held-out
strikes (35,996 inside the fitted range), 151,451 trades.

| Method | Error, vol points | Error, 0.0001 BTC | Outside the fitted strikes, vol points | Arbitrage between traded strikes | Arbitrage within 4 sd |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 3.128 | 20.26 | 5.733 | 0.3% | 0.3% |
| SSVI | 0.861 | 5.66 | 1.340 | 0 | 0 |
| Linear interpolation | 0.764 | 4.91 | 2.929 | 77.4% | 98.0% |
| PCHIP † | 0.663 | 3.88 | 2.929 | 75.7% | 98.4% |
| Akima † | 0.652 | 3.79 | 2.929 | 75.9% | 98.4% |
| SVI | 0.608 | 3.47 | 5.512 | 6.3% | 58.0% |
| Constrained SVI | 0.614 | 3.55 | 1.196 | 0 | <0.1% |
| Deribit mark (sees the order book) | 0.426 | 2.41 | 0.409 |  |  |

† Smooth curves through the implied volatilities of the fitted strikes of an expiry, held flat beyond them. They were added after the
holdout had been scored, are exploratory and not part of the plan, tuned nothing and changed no planned result (change 5 in
[PLAN.md](PLAN.md)).

Errors are mean absolute errors on traded prices, for strikes inside the fitted range unless stated. A single
trade is 0.25 to 0.35 points from fair value on average, roughly the lowest score to expect (less for long expiries). Deribit's mark is a yardstick, not a
competitor: it sees the order book of the very option being priced.

- The interior ranking of the planned methods is the same in all three periods. Constrained SVI minus linear interpolation, in points: -0.110 (-0.119 to -0.101)
  in development, -0.123 (-0.143 to -0.104) in the rehearsal, -0.150 (-0.174 to -0.129) in the holdout.
- Against the smooth baselines† the lead is smaller, and in every period the 97.5% interval excludes zero. Constrained SVI minus PCHIP:
  -0.038 (-0.045 to -0.031), -0.049 (-0.061 to -0.037), -0.049 (-0.068 to -0.033). Minus Akima: -0.033 (-0.041 to -0.025),
  -0.066 (-0.126 to -0.034), -0.038 (-0.060 to -0.021). One strike distorts the rehearsal: there Akima's curve
  overshoots by 1,553 points. Without it Akima scores 0.595 instead of 0.615 (PCHIP 0.598), and
  constrained SVI minus Akima is -0.046 (-0.060 to -0.032).
- The share of the lead over linear interpolation that a smooth curve gets too, in development, rehearsal and holdout: PCHIP 65%,
  60% and 68%, Akima 70%, 47% and 75%. The planned linear interpolation joins the squared
  volatilities, which makes straight lines worse: straight lines between the volatilities themselves, also added after scoring, get
  0.710 in the holdout, 36% of the lead.
- SSVI minus linear interpolation (95% intervals): +0.116 (0.092 to 0.142), +0.025 (-0.002 to 0.054), +0.097 (0.049 to 0.145).
- Outside the fitted strikes the constraints matter: unconstrained SVI is off by 5.512 points, the constrained
  surface by 1.196.
- The errors are for pricing within the same hour. One hour later they rise to 0.971 points (linear 1.082, PCHIP† 1.015,
  Akima† 1.009).
- "Within 4 sd" extends the test to strikes that did not trade. There the constrained surface failed in
  1 of 18,600 fits (3,720 smiles, each fitted five times), on the calendar
  test, at a strike beyond the range of the repair.
- The test counts any violation above 1e-9 of the forward, however small; finding 2 also gives the share worth more than half a price tick.

Interior error by time to expiry and by strike (`z`, at-the-money standard deviations from the forward), constrained
SVI / the better of PCHIP† and Akima† in that cell / linear interpolation, in volatility points:

| Days to expiry | z < -1.5 | -1.5 to -0.5 | -0.5 to 0.5 | 0.5 to 1.5 | z > 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-3 |  | 1.36 / 1.42 / 1.45 | 1.30 / 1.40 / 1.39 | 1.30 / 1.38 / 1.39 |  |
| 3-10 | 0.95 / 1.09 / 1.16 | 0.90 / 0.99 / 1.07 | 0.79 / 0.84 / 0.89 | 0.85 / 0.88 / 0.99 | 1.17 / 1.08 / 1.28 |
| 10-35 | 0.65 / 0.69 / 0.91 | 0.60 / 0.63 / 0.89 | 0.50 / 0.51 / 0.58 | 0.51 / 0.57 / 0.66 | 0.78 / 0.90 / 1.00 |
| 35-400 | 0.63 / 0.60 / 1.12 | 0.43 / 0.47 / 0.88 | 0.28 / 0.31 / 0.46 | 0.32 / 0.32 / 0.44 | 0.79 / 0.71 / 0.89 |

The surface loses to the better smooth curve in 4 of 18 cells, 3 of them at the outer strikes; the other one is a tie at the two
decimals shown.

## Q2. Does a smile-aware hedge beat the Black delta?

![Change in hedging-error variance by period, with two test worlds](docs/q2_hedging.png)

Each option is bought at its first trade after 14:00 UTC, hedged with the perpetual, and closed at its first trade after
14:00 the next day. Costs are the fee and spread of the hedge; the option's own are the same for every rule and left out. The score is the
reduction in the variance of the hedging error.

| Period | Pairs | Days | Minimum variance (97.5% interval) | Without its most influential day | Same prices, constant volatility | Smile delta (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 38,862 | 339 | 4.3% (-9.0 to 17.9) | -0.2% | 3.0% | -9.3% (-15.4 to -4.8) |
| Rehearsal | 18,544 | 181 | 3.3% (-38.5 to 35.3) | 15.3% | -2.8% | -28.3% (-45.1 to -6.4) |
| Holdout | 14,050 | 182 | -6.3% (-84.4 to 7.7) | -34.6% | -6.6% | -47.2% (-57.2 to -5.0) |

The smile delta is compared with Black on the 87%, 79% and 69% of pairs whose expiry had a
fitted smile.

- **A few days decide this result.** In the holdout five days hold 85% of the squared hedging error. The largest alone holds
  55%: from 4 December 2026 to the next day Bitcoin fell 17%, from 51,608 to 42,841 dollars. About
  35% of that day's error is curvature alone, the price move at an unchanged volatility; the rest involves the jump in implied
  volatility.
- On a typical day the minimum-variance hedge was worse than Black in the holdout: the mean daily log ratio of squared errors is
  0.259 (0.158 to 0.364), where above zero means worse.
- **The same rule in a world with constant volatility, on the same prices,** gives 3.0% in development, -2.8% in
  the rehearsal and -6.6% in the holdout. The real result cannot be told apart from it in any period.
- The delta itself does the work: it removes 81% of the variance of the unhedged option.
- In simulations with the two hedges swapped at random each day, a true reduction of 23% is found 70% of the time and one of 27% 80%, so a smaller benefit could
  have been missed.

## Extension: Heston on the same strikes

Heston has five parameters for all expiries of a snapshot together, where SSVI also has one level per expiry. On the 14:00 snapshot of
397 of the 401 development days (the others had too few strikes at that hour; the holdout was not used), with the cells, folds and scoring of Q1:

| Error, vol points | All | 1-3 days | 3-10 days | 10-35 days | 35-400 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heston | 1.194 | 2.40 | 1.31 | 0.96 | 1.04 |
| SSVI | 0.749 | 1.20 | 0.80 | 0.61 | 0.70 |
| Constrained SVI | 0.517 | 1.04 | 0.65 | 0.44 | 0.30 |

- Heston minus SSVI: +0.445 (0.393 to 0.499) points (95% interval), +0.370 (0.329 to 0.413) without expiries under three days.
- `kappa` ends at its upper bound of 50 in 41% of the fits. With the bound raised to 1,000 (and
  that of `xi` to 200) the difference is +0.394 (0.358 to 0.432).
- The parameters are not stable: from one day to the next `kappa` typically moves by 38%, `xi` by 25%.
- Heston, like SSVI, is free of static arbitrage by construction.

## Speed

| Work | NumPy/SciPy | C++, 1 thread | C++, 8 threads |
| --- | ---: | ---: | ---: |
| Price one option | 34 ns | 36 ns | 8 ns |
| Implied volatility of one price | 471 ns | 277 ns | 53 ns |
| SSVI and SVI fits of one snapshot | 109.55 ms | 1.98 ms | 0.52 ms |
| The same plus the arbitrage-free fit | not run | 6.31 ms | 1.68 ms |

Medians on a 12th Gen Intel(R) Core(TM) i5-12450H in Docker, g++-13 (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, `-O3 -DNDEBUG (CMake Release, no -march)`. Both sides do the same work and agree on the answers.
The surface row averages 5.7 expiries and 82 strikes per snapshot. **The gain is in the surface fit
(55 times faster on one thread).** For single prices NumPy is as fast, because its array functions already run
compiled code. The SciPy surface time above is one run. A second
benchmark with 3 runs, later the same night when the laptop ran everything slower, gave 140.3 ms against 2.2 ms, 64 times; the lower
figure is the one quoted.

## How it works

- **Coin-settled contracts.** A call pays `max(S - K, 0) / S` bitcoin, so its price in coin is `N(d1) - (K/F) N(d2)`, parity
  is `c - p = 1 - K/F`, and the hedge is the premium-adjusted delta `N(d1) - c`. Interest rates cancel.
- **Forward.** The index stamped on each trade times the median basis of that expiry's future over the previous hour.
  It is within 1.2 basis points (median) of the forward implied by the exchange's own volatilities, against
  23 for the bare index.
- **Constrained SVI.** All expiries are fitted together with penalties for butterfly, calendar and wing violations, then
  checked on a fine grid (butterflies and spreads out to 40 standard deviations, calendar out to 6) and, where a check fails, blended towards SSVI, which is arbitrage-free by
  construction (14.8% of holdout smiles).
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
| `results/` | every number above, written by the scripts in `scripts/`; [FACTS.md](FACTS.md) maps the main ones to their source |

## Checks

- Prices to 12 digits in the far wings against 40-digit arithmetic; Greeks against finite differences; property tests for
  parity, monotonicity and price-volatility round trips; address, undefined-behaviour and thread sanitizers.
- 34,164 instruments, 0 missing trades: the exchange numbers each instrument's trades, and there is no gap between the first and
  the last one downloaded.
- Before the holdout: a synthetic surface is recovered to 0.005 points; the hedging test finds nothing in a world
  with constant volatility (3% (-10 to 12)) and finds a planted effect (34% (19 to 44)); deleting later data
  changes no earlier forward, coefficient or hedge.
- Every change to the plan, and what had been seen when it was made, is listed at the end of [PLAN.md](PLAN.md).

## Limitations

- One asset, one exchange, two years. The holdout has a crash in it; other periods may look different.
- The planned baseline for pricing, linear interpolation, was too weak. PCHIP and Akima were chosen when every holdout result was known, so
  that comparison is exploratory. Both pass through every fitted strike, noise included; a method that averages the noise without a
  model was not tried and could come closer to the surface.
- Trades, not quotes. Trade prices include half a spread and are not simultaneous. Each is moved to its own forward, but the smile
  is assumed fixed within the hour.
- An expiry needs 8 traded strikes and a snapshot two such expiries, so quiet hours drop out: 731 of 1,098 snapshots on
  173 of 183 holdout days qualified.
- Only options that traded are scored, and a hedged pair needs a trade on both days: 52% of entries have one, and
  those are shorter dated than the rest.
- The hedge is set once a day, funding payments are ignored, and the futures half-spread (0.5 basis points) is an assumption.
- The 97.5% interval for the hedging result is too narrow. In simulations it covers 96% when there is no effect and 85% on
  resampled development days, but only 64% on resampled holdout days, where a few days dominate. Stretched by half, it runs
  -143% to 14%, and the conclusion stays the same.
- Constrained SVI is arbitrage-free on a grid, not at every strike. 51% of its fits meet the stopping
  rule; the rest end at the iteration limit in a flat valley, which hardly moves the error (see [PLAN.md](PLAN.md)).
- The rule that picks the main surface would have chosen SSVI until the repair was corrected on development data. The
  whole story is in change 3 of [PLAN.md](PLAN.md), and SSVI is in the main table.

## Reproduce

```
docker build --platform linux/amd64 -t volsurf-dev .
docker run --rm --platform linux/amd64 --cpus 8 --memory 8g -v "$PWD:/work" volsurf-dev bash scripts/reproduce.sh
```

This builds and tests the engine, recomputes and compares every number of both studies, then redraws the figures and this
page. The benchmark is not rerun. On other processors rounding differs, and with it the last digits of the constrained fits; the script stops at a
relative difference above 1e-6 and prints it. The first run downloads the trades from Deribit's public history server, which takes hours; raw data is not in
the repository.

As a library, on Linux with GCC 13 or Clang 18: `pip install .`, then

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
