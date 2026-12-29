# volsurf: pricing and hedging Bitcoin options with an arbitrage-free volatility surface

A C++20 engine (Black-76 and coin-settled prices, Greeks, implied volatility, Heston, SVI and SSVI surfaces) with
Python bindings, and a study built on **{{trades}} real Deribit BTC option trades**, {{trades_scored}} of them scored as prices held
out of the fit. The study was planned in advance
([PLAN.md](PLAN.md)) and its last six months were scored once. Two stronger baselines were added after that; they are marked †.

**Findings on the holdout**

1. **The arbitrage-constrained surface prices unseen strikes to {{holdout.inside.constrained}} volatility points: {{holdout.P1_cut}} better than linear
   interpolation ({{holdout.inside.linear}}), but only {{holdout.pchip_cut}} better than PCHIP† ({{holdout.inside.pchip}}) and {{holdout.akima_cut}} better than Akima†
   ({{holdout.inside.akima}}), two standard smooth interpolations.** The planned comparison is the gap to linear interpolation, {{holdout.P1_size}}.
   The gaps to PCHIP, {{holdout.pchip_size}}, and to Akima, {{holdout.akima_size}}, were measured after the holdout had been scored and are
   exploratory. They show that linear interpolation is a weak baseline: PCHIP alone gets {{holdout.pchip_share}} of the surface's lead over
   it, Akima {{holdout.akima_share}}. The fitted SVI curve adds the rest. Removing arbitrage adds no accuracy between the fitted strikes: SVI without constraints scores {{holdout.inside.svi}}, and SSVI, which
   is arbitrage-free too but stiffer, scores {{holdout.inside.ssvi}} and loses to all three interpolations.
2. **Removing arbitrage costs almost nothing where strikes trade**: {{holdout.vs_svi}} points against unconstrained SVI. Linear
   interpolation has arbitrage between the traded strikes in {{holdout.arb.linear}} of fits (worth more than half a price tick in
   {{holdout.material.linear}}), PCHIP† in {{holdout.arb.pchip}} ({{holdout.material.pchip}}), Akima† in {{holdout.arb.akima}} ({{holdout.material.akima}}), unconstrained SVI in
   {{holdout.arb.svi}} ({{holdout.material.svi}}), the constrained surface in none.
3. **No evidence that a smile-aware hedge helps.** With the minimum-variance delta the variance of the daily hedging error was
   {{holdout.G_side}} than with the plain Black delta (97.5% interval: {{holdout.G_sides}}). A reduction was {{holdout.claim}}. The sticky-smile
   delta was worse than Black in every period.

This is a measurement study, not a trading strategy.

## Q1. How well does the surface price options it has not seen?

![Error on held-out strikes and share of smiles with arbitrage](docs/q1_accuracy.png)

The lines are 95% intervals of each error on its own. All methods are scored on the same days, so the differences between them, given
below, are known more precisely than the overlap suggests.

Six times a day, the strikes of every expiry with at least 8 traded strikes in the past hour are split into five parts; each part is
priced by a surface fitted to the other four. Holdout, {{holdout_dates}}: {{holdout.snapshots}} snapshots, {{holdout.strikes_scored}} held-out
strikes ({{holdout.strikes_inside}} inside the fitted range), {{holdout.trades_scored}} trades.

{{q1_table}}

† Smooth curves through the implied volatilities of the fitted strikes of an expiry, held flat beyond them. They were added after the
holdout had been scored, are exploratory and not part of the plan, tuned nothing and changed no planned result (change 5 in
[PLAN.md](PLAN.md)).

Errors are mean absolute errors on traded prices, for strikes inside the fitted range unless stated. A single
trade is {{holdout.noise}} points from fair value on average, roughly the lowest score to expect (less for long expiries). Deribit's mark is a yardstick, not a
competitor: it sees the order book of the very option being priced.

- The interior ranking of the planned methods is the same in all three periods. Constrained SVI minus linear interpolation, in points: {{development.P1}}
  in development, {{rehearsal.P1}} in the rehearsal, {{holdout.P1}} in the holdout.
- Against the smooth baselines† the lead is smaller, and in every period the 97.5% interval excludes zero. Constrained SVI minus PCHIP:
  {{development.vs_pchip}}, {{rehearsal.vs_pchip}}, {{holdout.vs_pchip}}. Minus Akima: {{development.vs_akima}},
  {{rehearsal.vs_akima}}, {{holdout.vs_akima}}. One strike distorts the rehearsal: there Akima's curve
  overshoots by {{rehearsal.largest.akima}} points. Without it Akima scores {{rehearsal.akima_rest}} instead of {{rehearsal.inside.akima}} (PCHIP {{rehearsal.inside.pchip}}), and
  constrained SVI minus Akima is {{rehearsal.vs_akima_rest}}.
- The share of the lead over linear interpolation that a smooth curve gets too, in development, rehearsal and holdout: PCHIP {{development.pchip_share}},
  {{rehearsal.pchip_share}} and {{holdout.pchip_share}}, Akima {{development.akima_share}}, {{rehearsal.akima_share}} and {{holdout.akima_share}}. The planned linear interpolation joins the squared
  volatilities, which makes straight lines worse: straight lines between the volatilities themselves, also added after scoring, get
  {{holdout.inside.linear_vol}} in the holdout, {{holdout.linear_vol_share}} of the lead.
- SSVI minus linear interpolation (95% intervals): {{development.ssvi_diff}}, {{rehearsal.ssvi_diff}}, {{holdout.ssvi_diff}}.
- Outside the fitted strikes the constraints matter: unconstrained SVI is off by {{holdout.outside.svi}} points, the constrained
  surface by {{holdout.outside.constrained}}.
- The errors are for pricing within the same hour. One hour later they rise to {{holdout.next.constrained}} points (linear {{holdout.next.linear}}, PCHIP† {{holdout.next.pchip}},
  Akima† {{holdout.next.akima}}).
- "Within 4 sd" extends the test to strikes that did not trade. There the constrained surface failed in
  {{holdout.wide_count}} of {{holdout.slices}} fits ({{holdout.smiles}} smiles, each fitted five times), on the calendar
  test, at a strike beyond the range of the repair.
- The test counts any violation above 1e-9 of the forward, however small; finding 2 also gives the share worth more than half a price tick.

Interior error by time to expiry and by strike (`z`, at-the-money standard deviations from the forward), constrained
SVI / the better of PCHIP† and Akima† in that cell / linear interpolation, in volatility points:

{{q1_buckets}}

The surface loses to the better smooth curve in {{cells_lost}} of {{cells}} cells, {{cells_lost_outer}} of them at the outer strikes; the other one is a tie at the two
decimals shown.

## Q2. Does a smile-aware hedge beat the Black delta?

![Change in hedging-error variance by period, with two test worlds](docs/q2_hedging.png)

Each option is bought at its first trade after 14:00 UTC, hedged with the perpetual, and closed at its first trade after
14:00 the next day. Costs are the fee and spread of the hedge; the option's own are the same for every rule and left out. The score is the
reduction in the variance of the hedging error.

{{q2_table}}

The smile delta is compared with Black on the {{development.smile_share}}, {{rehearsal.smile_share}} and {{holdout.smile_share}} of pairs whose expiry had a
fitted smile.

- **A few days decide this result.** In the holdout five days hold {{holdout.top5}} of the squared hedging error. The largest alone holds
  {{crash_share}}: from {{crash_day}} to the next day Bitcoin fell {{crash_fall}}, from {{crash_from}} to {{crash_to}} dollars. About
  {{crash_curvature}} of that day's error is curvature alone, the price move at an unchanged volatility; the rest involves the jump in implied
  volatility.
- On a typical day the minimum-variance hedge was worse than Black in the holdout: the mean daily log ratio of squared errors is
  {{holdout.daily}}, where above zero means worse.
- **The same rule in a world with constant volatility, on the same prices,** gives {{development.same_path}} in development, {{rehearsal.same_path}} in
  the rehearsal and {{holdout.same_path}} in the holdout. The real result cannot be told apart from it in any period.
- The delta itself does the work: it removes {{holdout.hedged_share}} of the variance of the unhedged option.
- In simulations with the two hedges swapped at random each day, a true reduction of 23% is found {{power_23}} of the time and one of 27% {{power_27}}, so a smaller benefit could
  have been missed.

## Extension: Heston on the same strikes

Heston has five parameters for all expiries of a snapshot together, where SSVI also has one level per expiry. On the 14:00 snapshot of
{{heston.days}} of the {{development.all_days}} development days (the others had too few strikes at that hour; the holdout was not used), with the cells, folds and scoring of Q1:

{{heston_table}}

- Heston minus SSVI: {{heston.diff}} points (95% interval), {{heston.diff3}} without expiries under three days.
- `kappa` ends at its upper bound of 50 in {{heston.kappa_bound}} of the fits. With the bound raised to 1,000 (and
  that of `xi` to 200) the difference is {{heston.wider_diff}}.
- The parameters are not stable: from one day to the next `kappa` typically moves by {{heston.kappa_change}}, `xi` by {{heston.xi_change}}.
- Heston, like SSVI, is free of static arbitrage by construction.

## Speed

{{bench_table}}

Medians on a {{cpu}} in Docker, {{compiler}}, `{{flags}}`. Both sides do the same work and agree on the answers.
The surface row averages {{bench_expiries}} expiries and {{bench_cells}} strikes per snapshot. **The gain is in the surface fit
({{speed_fit}} times faster on one thread).** For single prices NumPy is as fast, because its array functions already run
compiled code. The SciPy surface time above is one run. A second
benchmark with {{repeat_runs}} runs, later the same night when the laptop ran everything slower, gave {{repeat_scipy}} against {{repeat_cpp}}, {{repeat_fit}} times; the lower
figure is the one quoted.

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
| `results/` | every number above, written by the scripts in `scripts/`; [FACTS.md](FACTS.md) maps the main ones to their source |

## Checks

- Prices to 12 digits in the far wings against 40-digit arithmetic; Greeks against finite differences; property tests for
  parity, monotonicity and price-volatility round trips; address, undefined-behaviour and thread sanitizers.
- {{instruments}} instruments, {{missing}} missing trades: the exchange numbers each instrument's trades, and there is no gap between the first and
  the last one downloaded.
- Before the holdout: a synthetic surface is recovered to {{control_error}} points; the hedging test finds nothing in a world
  with constant volatility ({{control_constant}}) and finds a planted effect ({{control_planted}}); deleting later data
  changes no earlier forward, coefficient or hedge.
- Every change to the plan, and what had been seen when it was made, is listed at the end of [PLAN.md](PLAN.md).

## Limitations

- One asset, one exchange, two years. The holdout has a crash in it; other periods may look different.
- The planned baseline for pricing, linear interpolation, was too weak. PCHIP and Akima were chosen when every holdout result was known, so
  that comparison is exploratory. Both pass through every fitted strike, noise included; a method that averages the noise without a
  model was not tried and could come closer to the surface.
- Trades, not quotes. Trade prices include half a spread and are not simultaneous. Each is moved to its own forward, but the smile
  is assumed fixed within the hour.
- An expiry needs 8 traded strikes and a snapshot two such expiries, so quiet hours drop out: {{holdout.snapshots}} of {{holdout.scheduled}} snapshots on
  {{holdout.days}} of {{holdout.all_days}} holdout days qualified.
- Only options that traded are scored, and a hedged pair needs a trade on both days: {{holdout.paired}} of entries have one, and
  those are shorter dated than the rest.
- The hedge is set once a day, funding payments are ignored, and the futures half-spread (0.5 basis points) is an assumption.
- The 97.5% interval for the hedging result is too narrow. In simulations it covers {{cover_null}} when there is no effect and {{cover_dev}} on
  resampled development days, but only {{cover_holdout}} on resampled holdout days, where a few days dominate. Stretched by half, it runs
  {{holdout.G_wide}}, and the conclusion stays the same.
- Constrained SVI is arbitrage-free on a grid, not at every strike. {{holdout.converged.constrained}} of its fits meet the stopping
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
