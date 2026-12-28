# Research plan

Written on 28 December 2026, before any result was computed on the full fit period and before any
holdout result of any kind. Changes after the first commit of this file are listed at the end.

## Questions

**Q1.** How accurately can an arbitrage-free volatility surface price options it was not fitted to,
compared with simpler methods?

**Q2.** Does a smile-aware hedge reduce the variance of the out-of-sample hedging error compared with
a Black-76 delta, after costs?

This is a measurement study. It does not search for a trading strategy and makes no profitability claim.
A null result is an acceptable answer to either question and will be reported as such.

## Data

- Every BTC option trade on Deribit from 21 November 2024 (the oldest the public history server still
  serves) to 26 December 2026, one-minute candles of the perpetual and of all dated BTC futures, and hourly
  DVOL. Completeness is checked with `trade_seq`, which numbers the trades of each instrument consecutively.
- **Fit period:** 21 November 2024 to 26 June 2026, split into *development* (to 26 December 2025), where every
  choice is made, and *rehearsal* (27 December 2025 to 26 June 2026), where the exact holdout command is run once.
- **Holdout:** 27 June 2026 to 26 December 2026 (183 UTC days), scored once. It is stored in its own folder, and
  the command refuses to run if a holdout result already exists or if the code or this file has uncommitted
  changes. It stores the commit and hashes of the configuration and data. A crash before any metric is written may
  be fixed and rerun; if a rerun is needed after metrics exist, both results are published.

### Contract

A call pays `max(S - K, 0) / S` bitcoin. With `F` the forward of the option's expiry, `s = sigma sqrt(T)`,
`k = ln(K/F)`, its coin price is `c = N(d1) - (K/F) N(d2)` and put-call parity is `c - p = 1 - K/F`. The coin
discount factor is 1. Time is `(expiry - trade) / 365 days`, and expiry is 08:00 UTC.

### Forward

`F_T(t) = index(t) x b_T(t)`. `index(t)` is the index stamped on the option trade. `b_T(t)` is the median over
the previous 60 minutes of (futures one-minute close / index in that minute), using only candles that had
closed by `t` and that contain a trade, with at least 5 observations, or else the last value if it is at most
6 hours old. Expiries with no listed future use a log-basis interpolated linearly in time to expiry,
anchored at zero.

The forward is accepted if its median distance to the forward implied by the exchange's own implied volatilities
is at most 5 basis points and the 95th percentile at most 25. That implied forward is never an input.

### Filters

Drop block, combo and liquidation trades. Merge fills with the same instrument, millisecond and direction
(volume-weighted price). Keep trades with `mark_price >= 0.0005` BTC: the filter uses the mark, not the trade
price, so that it does not select on the noisy quantity being scored.

## Q1: pricing options the surface has not seen

**Snapshots.** 02, 06, 10, 14, 18 and 22 UTC every day, using trades from the previous 60 minutes. Each trade is
converted to `(k, implied volatility)` with its own forward and time to expiry. The assumption is that the smile,
as a function of `k`, does not move within the hour. An expiry needs 1 to 400 days to expiry and at least 8
distinct strikes; a snapshot needs at least 2 such expiries.

**Holdout of strikes.** Within each snapshot and expiry the strikes are ordered by a hash of
(snapshot, expiry, strike) and dealt into 5 folds. A fold's strikes are removed from all expiries at once, call and
put together, every method is fitted to the rest, and the removed trades are priced at their own forward and
time. This measures pricing across strikes, not forecasting.

**Input to every method.** One cell per strike: median `k`, median implied volatility, and weight
`min(sqrt(n), 3) x phi(d1)/phi(0)`.

**Methods.**

1. *Flat*: weighted median volatility per expiry.
2. *Linear*: total variance linear in `k`, flat volatility beyond the end strikes.
3. *SVI*: raw SVI per expiry with admissibility bounds only (positive variance, `b > 0`, `|rho| < 1`).
4. *SSVI*: one surface across expiries, arbitrage-free at every strike by construction.
5. *Constrained SVI*: SVI slices fitted with butterfly, calendar and wing-slope penalties, then checked on a
   193-point grid out to 6 at-the-money standard deviations and blended towards SSVI where the check fails.

3, 4 and 5 share the optimiser, the loss (pseudo-Huber, 1 volatility point) and the iteration cap; 3 and 5 share
their three starting points. Nothing is tuned. The *arbitrage-free entrant* is constrained SVI if, in the
development period, it has no violation on the test grid below and a lower error than SSVI; otherwise it is SSVI.

**Score.** Absolute error in implied volatility on held-out strikes strictly inside the range of the fitted
strikes, for trades with `phi(z) sqrt(T) >= 0.01`, where `z = k / (sigma_ATM sqrt(T))` and `sigma_ATM` is the
fitted-cell volatility at the money (this removes options whose price hardly depends on volatility). A trade
priced outside the no-arbitrage bounds has no implied volatility: it is never fitted, is scored as price error over
vega, and is counted. Errors are averaged within strike, then over the strikes of a day, then equally over days.
The same table shows all held-out strikes and those outside the fitted range. Also reported: BTC price error,
RMSE, and tables by time to expiry (1-3, 3-10, 10-35, over 35 days) and `z` (cuts at -1.5, -0.5, 0.5, 1.5); a cell
with fewer than 30 days is left blank. One secondary row prices the held-out strikes in the hour *after* the
snapshot with the same fits.

**Yardsticks, not competitors.** Deribit's own mark, which sees the held-out option's order book; and trade noise,
from pairs of trades in one instrument 3 seconds to 5 minutes apart, winsorised at 10 volatility points. With a
trade at mid plus side times half-spread plus noise, the noise RMSE is `sqrt((E d^2_opposite + E d^2_same) / 4)`,
and the mean absolute noise lies between `mean|d_opposite| / 2` and `mean|d_opposite| / sqrt(2)`.

**Arbitrage.** All five methods are tested the same way on the fits that are scored: 101 values of `k`, offset from
the grid used by the repair, across the traded range of each expiry and across 4 at-the-money standard
deviations. Butterfly: the weighted butterfly `L c(K1) + (1 - L) c(K3) - c(K2)`, `L = (K3 - K2)/(K3 - K1)`, below
-1e-9 of the forward. Calendar: total variance below that of the previous expiry at the same `k` by more than 1e-8.
A *material* violation is a butterfly on adjacent traded strikes, or a calendar gap in price at a traded
strike, worse than half a minimum tick (0.00005 BTC). Reported as shares of expiry-snapshots.

## Q2: hedging

**Pairs.** Entry: each instrument's first trade between 14:00 and 16:00 UTC with at least 2 days to expiry that
passes the filters, has `phi(d1) sqrt(T) >= 0.01` and an implied volatility. Exit: the instrument's first trade
between 14:00 and 16:00 on the next day, excluding only block, combo and liquidation trades: filtering exits on
price would select on the outcome. One pair per instrument and day. An entry whose exit falls in another period is
dropped, so holdout entries run from 27 June to 25 December 2026. The share of entries that trade again is
reported, with a comparison of paired and unpaired entries.

**Hedge.** The perpetual, filled at the open of the first one-minute candle that starts at or after the option
trade and contains a trade, within 5 minutes. No rebalancing within the day. Funding is omitted.

**Hedging error, in coin, long one option and short `D` coins of the perpetual:**

`e = (c1 - c0) - theta - D (1 - H0/H1) - cost`

`c0`, `c1` are traded prices and `H0`, `H1` the hedge fills. `theta` is the Black price change from the passage of
time alone, at entry forward and volatility, identical for all rules. In USD, holding `D + c0` instead, the error
is the index at exit times `e` before costs when the hedge equals the index.

**Rules** (`w` = +1 call, -1 put; `d1` at the entry trade's own implied volatility):

- *Black*: `D_B = w N(w d1) - c0`, the premium-adjusted delta.
- *Minimum variance* (after Hull and White 2017): `D_MV = D_B + phi(d1) (a + b x + c x^2)`, `x = N(d1)`. Every day
  `a, b, c` and an intercept (not used in the hedge) come from an ordinary least-squares regression of the
  cost-free Black error on `phi(d1) (1 - H0/H1) {1, x, x^2}` over the previous 120 days (at least 60), using only
  pairs that exited before the start of the day being hedged. In the holdout the window reaches back into the fit
  period. This form is fixed; nothing is tuned.
- *Smile* (secondary): `D_S = D_B - phi(d1) sqrt(T) dsigma/dk`, the delta if the smile is a fixed function of `k`, with
  the slope of the arbitrage-free entrant fitted to trades from 13:00 to 14:00. It is compared with Black on the
  pairs that have a slope.

**Costs.** Taker fee 0.05% of notional plus a half-spread of 0.5 basis points (assumed, since candles carry no
quotes; 0 and 2 as sensitivity), paid on `|D|` when opening and closing. The option's fee and spread are the same for
every rule.

**One sensitivity on the hedge:** the expiry's own future where both fills exist, against the perpetual on the same
pairs.

## Inference

Two primary endpoints, each judged on a 97.5% interval (Bonferroni):

- **P1:** day-equal mean absolute volatility error on interior held-out strikes, arbitrage-free entrant minus
  linear interpolation.
- **P2:** `G = 1 - Var(net e_MV) / Var(net e_B)`, pooled over pairs, with the interval formed on the log ratio.

Everything else gets a 95% interval and no significance language, including the arbitrage-free entrant minus free
SVI, which is reported as the accuracy cost of removing arbitrage.

Intervals are percentile intervals from a circular block bootstrap of whole UTC days in blocks of 5 (10,000 draws,
fixed seed, the same days for all methods; blocks of 1 and 10 as sensitivity). 183 days is only about 37 blocks.
Also shown: `G` without its most influential day, the share of squared error in the 5 largest days, and the
day-equal mean of the log ratio of squared errors. "Reduces variance" is claimed only if the interval for P2
excludes zero and the sign survives removing the most influential day. If an interval includes zero the statement is
"not detected at this sample size".

## Controls that must pass before the holdout is run

1. Synthetic SSVI prices with noise, on real trade times and strikes: the error against the noiseless surface is
   close to zero and the noise yardstick is recovered.
2. A synthetic constant-volatility world on real forwards: the interval for `G` covers zero.
3. Truncation: deleting all data after a time `t` leaves every forward, coefficient and hedge dated `t` or earlier
   unchanged.

## Seen before this plan was written

Exploratory prototypes on parts of the fit period (21 November 2024 to 5 March 2025, at most 71 days) were used to
size and correct the design. They are not results, but they were seen:

- Interior held-out error in volatility points, 71 days: flat 2.93, linear 0.74, SVI 0.62, SSVI 0.93, constrained SVI
  0.70. On all held-out strikes constrained SVI was better than free SVI by 0.43.
- Trade noise between 0.38 and 0.53 points in mean absolute terms.
- Minimum-variance gain `G` between -3.1% and +0.4% over 16 variants; smile delta 1.06 times Black's variance in one
  version. Five days held about half of all squared hedging error.
- The futures-basis forward was within 1 to 5 basis points (median) of the exchange-implied one.
- From the holdout: the number of trades returned by one-day endpoint probes, and two index prints.

## Changes after the first commit

The text above is unchanged. Every change is listed here with what had been seen when it was made.

**1. Before the development run** (28 December 2026), after test runs of the code on the first 7 and 70 days of
Q1 and the first 150 days of Q2 in the development period:

- *Constrained SVI is fitted jointly across expiries*, not one expiry at a time. In the 70-day test the
  one-at-a-time fit let a steep short-expiry wing push every later expiry above its own quotes (interior error 5.3
  points; 38% of slices needed the repair). It now starts from the SSVI surface and from the free SVI fits, instead
  of the three starting points per slice.
- *The repair's check grid* also covers all traded strikes of the expiry and the grid of the previous expiry, so
  the calendar check is as fine as the shorter smile needs.
- *Numerical safeguards in the shared optimiser:* `|m|` and `s` of an SVI slice stay within 25 at-the-money
  standard deviations, steps are capped, the iteration cap is 200, and a residual that overflowed to zero is fixed.
  Free SVI and SSVI are affected only where they had diverged.
- *One control added:* a synthetic world where volatility falls when the price rises. There the minimum-variance
  rule must show a gain, so a null result on real data cannot come from code that is unable to find one.

Seen at that point, interior error over 70 days with the final code: flat 2.52, linear 0.82, SVI 0.68, SSVI 0.97,
constrained SVI 0.67. Q2 over 88 scored days: `G` = 1.4%, 97.5% interval -6.8% to 6.8%.

**2. After the development run, before the rehearsal** (28 December 2026):

- *Entrant:* constrained SVI, by the rule above (no violation in 63,580 expiry-snapshots; interior error 0.544
  against 0.779 for SSVI).
- *Control 1 is tested without and with noise.* "Close to zero" was first coded as "below half the noise of one
  trade" on noisy prices, and constrained SVI missed it (0.291 against 0.283 points). That limit was wrong: five
  parameters fitted to about ten noisy strikes have an estimation error of about that size. The control now
  requires an error below 0.02 points on noiseless prices, and below the noise of one trade on noisy ones.
- *Control 2 uses the whole development period.* It was first run on 200 days to save time; the constant world
  passed, and the added world with a planted effect showed `G` = 30% with an interval that still touched zero.
- *Power.* On 339 development days the standard error of the log variance ratio is 0.061. For 182 holdout days that
  scales to about 0.083, so the 97.5% interval will be about +-0.19 wide and only a variance reduction of roughly
  23% would be found with 80% probability. A null result for Q2 is therefore weak evidence of no effect.

**3. After an independent check of the mathematics, data flow, statistics and C++, before the rehearsal**
(28 December 2026). The check included a separate implementation in plain Python, written from this plan without
reading the engine: it found the same 46,012 hedged pairs with identical prices and fills, `G` = 4.4% against
4.3%, and the interior errors of flat, linear and SVI within 0.022 points on 41 days. The data were then
prepared again and the forward check, the development run and all controls repeated with the corrected code.

*Defects corrected*

- *Implied-volatility solver.* For total volatility below about 0.04 one iteration step could overflow, and a value
  up to 99% too low was returned as if it had converged. It affected 497 of 4,573,491 development volatilities
  (1 in 9,000) and moved P1 by 0.0003 points. The correction was checked on 11.8 million round trips and against
  40-digit arithmetic, and has its own tests.
- *Futures candles priced at zero.* A newly listed future can start with candles that have volume but a price of
  zero. Three of them gave one development trade a forward of zero; the holdout could have had more. The basis and
  the hedge fills now ignore them.
- *Interpolated basis.* For expiries without a listed future it was refreshed at the start of each hour, not at the
  minute of the trade as planned (median effect 0.4 basis points).
- *Vertical spreads were not tested.* A call must not cost more than one with a lower strike. On a finite range
  convexity does not imply this, and about 0.4% of constrained SVI slices failed it far from the money while passing
  every other test. The repair now checks it, and the arbitrage test reports it for every method and counts it in
  the total. "Material" includes it for adjacent traded strikes.
- *The calendar test on the wide range* only used the strikes within 4 standard deviations of the earlier expiry.
  It now uses both expiries' ranges, which raises the violation shares of the methods that are not
  arbitrage-free.
- *The traded range* in the arbitrage test ran over the fitted strikes only. It now includes the strikes held out in
  that fold, as planned.
- *The holdout guard* now also requires that the forward check, development, controls and rehearsal were run with the
  same source, compiled module and settings, and records hashes of the look-back days and of the futures. The
  rehearsal cannot be repeated either.
- *Convergence flag.* A fit that could not compute any step was reported as converged.

*The entrant, and a repair that did not reach far enough*

With the corrected test constrained SVI no longer passed: 11 of 63,580 development smiles (27 when strikes whose
trades have no implied volatility are included, as they now are) had a violation. By the rule above **the
entrant would have been SSVI**, which has a higher interior error than linear interpolation (0.778 against
0.663). All but one violation were butterflies or spreads, worth at most 4e-6 BTC on the test grid and once 6e-5
BTC between two traded strikes, at held-out strikes 7 to 34 standard deviations from the money, where the
repair, which stopped at 6, had not looked. The last was a calendar dip between two points of the repair's grid.
As every choice is made on the development period, the repair was corrected rather than the entrant changed:
butterflies and spreads are now checked out to 40 standard deviations, all grids have 577 points instead of 193,
and a margin of 1e-4 covers what lies between them. The calendar check stays at 6 standard deviations of either
expiry: at 40 it would force the wings of all expiries into order at strikes that do not exist, and 77% of
smiles would be pulled towards SSVI. The correction was made to remove the violations and not to lower the
error. It leaves none in the development period and pulls 12% of smiles towards SSVI instead of 5%. The
difference between SSVI and linear interpolation is reported next to P1 in every period.

*Statements agreed before the rehearsal*

- *P1.* Allowed: "constrained SVI had a lower (or higher) interior error than linear interpolation by X points",
  with free SVI and SSVI in the same table. On development data free SVI gains as much and SSVI, which is
  arbitrage-free too, loses to linear interpolation. The gain therefore comes from the shape of SVI and not from
  removing arbitrage, and will not be described otherwise. It is interpolation within the hour, not forecasting.
- *P2.* The script writes one of five sentences: interval below zero, "increased variance"; covering zero, "not
  detected at this sample size"; above zero but not without the most influential day, "depends on one day; no
  claim"; above zero, but no better than on the same prices with constant volatility, exactly that; otherwise
  "reduced variance in this period". Development and rehearsal are never pooled with the holdout or put in its place.

*Additions, all descriptive*

- *Same price path, constant volatility.* `G` depends on the path of the price: on development data a world whose
  volatility never moves gives about 3%, against 4.3% for the real prices. The same calculation is now made for every
  period next to P2, with the interval of the difference (same days resampled).
- *Coverage.* In simulations built from development days, the 97.5% interval of P2 covers about 95% if there is
  no effect and 82 to 88% if the days are like development, because a few days carry most of the variance. The
  planned interval is kept; one stretched by 1.5 on the log scale is shown beside it.
- *Power, corrected.* The same simulations give 71% power at a 23% reduction; 80% needs 26 to 27%.
- *Noise yardstick* also averaged by day, like the errors it is compared with.

*Points where the text above was not exact*

- "A fold's strikes are removed from all expiries at once": the folds are dealt separately for each expiry, so the
  same strike of a neighbouring expiry can be in the fit. Dealing whole strikes instead gave P1 = -0.134 instead of
  -0.112 on 45 development days, so this does not flatter the result.
- "Arbitrage-free" means, for constrained SVI, no butterfly or spread arbitrage out to 40 standard deviations and no
  calendar arbitrage out to 6, on the check grids. Beyond them nothing is guaranteed. Only SSVI is free of arbitrage
  at every strike.
- The 120 training days of the minimum-variance rule are counted by the day of the exit.
- Not listed in change 1: the repair step went from 0.1 to 0.05, a pull of the constrained fit towards SSVI that this
  plan never mentioned was removed, and the cost tolerance of all three SVI-type fits went from 1e-10 to 1e-8.
- About half of the constrained fits stop at the cap of 200 iterations in a flat valley of the cost. With 2,000
  iterations 96% converge, and the interior error over 20 development days changes from 0.5523 to 0.5522.

*Seen at that point* (corrected development run, 401 days for Q1 and 339 for Q2):

- P1 = -0.110 points, 97.5% interval -0.119 to -0.101. Interior error: flat 2.205, linear 0.663, SVI 0.545, SSVI
  0.778, constrained SVI 0.552. SSVI minus linear +0.116. Constrained minus free SVI +0.007 (95%: 0.004 to 0.010) on
  interior strikes and -0.344 on all held-out strikes. Before the longer repair these were 0.544 and about zero.
- `G` = 4.3%, 97.5% interval -9.0% to 17.9%; -0.2% without 20 November 2025. On a typical day the minimum-variance
  hedge was worse (mean daily log ratio of squared errors +0.051, 95%: 0.005 to 0.097). With constant volatility on the same
  prices `G` = 3.0%, and the difference is not distinguishable from zero. The smile delta raised the variance by 9.3%.
- By the sentences above, the development result for P2 is "not detected at this sample size".

**4. The holdout run** (28 December 2026). Scored once, with the source, compiled module and settings of the rehearsal.
Nothing was changed afterwards. Two things to know when reading it:

- Constrained SVI failed the calendar test in 1 of 18,600 fits, within 4 standard deviations but not between traded
  strikes. The test measures its range with the interpolated at-the-money volatility and the repair with that of SSVI. For
  this expiry the two disagreed so much that the test reached beyond the 6 standard deviations of the repair.
- Counts of "smiles" in changes 3 and 4 are fits: each smile is fitted five times, once per fold (3,720 smiles in the
  holdout, 12,716 in development).
- The margin of 1e-4 in the repair makes a violation between grid points unlikely, not impossible.
- `scripts/diagnostics.py` was added after the run. It describes the largest day of the hedging result and simulates how
  often the P2 interval is right. It changes no result and no sentence chosen in advance.

**5. Two stronger baselines, added after the holdout was scored** (29 December 2026). Linear interpolation is a weak baseline for a
curved smile, and the plan did not see that. `scripts/baselines.py` now scores PCHIP and Akima, two standard smooth interpolations,
on the same strikes in all three periods and writes `results/baselines.json`.

- *Status.* Exploratory. This was not pre-registered: every holdout result was known when the two methods were chosen. It tuned nothing,
  both being used as SciPy defines them, and it changed no planned result: the planned methods, the entrant, P1, P2 and `results/holdout.json`
  are as they were. The script computes all planned Q1 numbers again beside the new ones and stops if one differs from the stored value.
- *Method.* For each expiry, a curve through the implied volatilities of the fitted strikes as a function of `k`, held flat beyond the end
  strikes, as for linear interpolation. Cells, folds, filters, scoring and arbitrage tests are those of Q1. The intervals are 97.5%
  ones like that of P1, without a correction for the number of comparisons. Akima can fall below zero between noisy strikes; such a
  volatility counts as zero. A first trial squared it instead, which makes a negative volatility look valid; over all three periods that changed
  Akima's error by 0.0003, 0.0037 and less than 0.0001 points.

| Interior error, points | Development | Rehearsal | Holdout |
| --- | ---: | ---: | ---: |
| Linear interpolation (planned) | 0.663 | 0.673 | 0.764 |
| PCHIP | 0.591 | 0.598 | 0.663 |
| Akima | 0.585 | 0.615 | 0.652 |
| Constrained SVI (planned) | 0.552 | 0.550 | 0.614 |
| Constrained SVI minus PCHIP | -0.038 (-0.045 to -0.031) | -0.049 (-0.061 to -0.037) | -0.049 (-0.068 to -0.033) |
| Constrained SVI minus Akima | -0.033 (-0.041 to -0.025) | -0.066 (-0.126 to -0.034) | -0.038 (-0.060 to -0.021) |

- *What it changes in the reading of P1.* In the holdout constrained SVI is 20% better than linear interpolation but only 7% better than PCHIP
  and 6% better than Akima, which get 68% and 75% of its lead over linear interpolation there (65% and 70% in development, 60% and 47% in the
  rehearsal). The statement agreed in change 3, that the gain comes
  from the shape of SVI, was too strong and is replaced: most of the gain over linear interpolation is available to a standard smooth
  interpolation of the same strikes, and the fitted SVI curve adds the rest. The other half of that statement stands, since free SVI gains as
  much as constrained SVI: none of it comes from removing arbitrage. The 20% is not quoted without the 7% and 6%.
- *Arbitrage.* Smoothness does not remove it: between traded strikes 75.7% of PCHIP smiles and 75.9% of Akima smiles have some in the
  holdout, against 77.4% for linear interpolation and none for constrained SVI.
- *One strike in the rehearsal.* Two fitted strikes lie almost at the same `k`, Akima's curve between their neighbours overshoots, and it is off by 1,553
  points. That strike alone puts Akima behind PCHIP: without it Akima scores 0.595, and constrained SVI minus Akima is -0.046 (-0.060 to -0.032)
  instead of -0.066. With it, the interval of linear interpolation minus Akima includes zero in that period (0.057, -0.006 to 0.096).
- *Variance or volatility.* The planned linear interpolation joins squared volatilities, while the two curves join volatilities. A check of
  this change asked how much of the gap that explains, so the script also scores straight lines between the volatilities: 0.626, 0.629 and
  0.710, which is 33%, 35% and 36% of the lead over the planned version. The smooth curves get more. For them the quantity hardly
  matters: in a side check on 200 development days, PCHIP through the squared volatilities is within 0.002 points of PCHIP through the
  volatilities. The surface is 13% better than straight lines in volatility in the holdout.

## Extension: Heston against SSVI (written before any Heston fit to this data)

*Question.* How well does the Heston model, with five constant parameters for a whole snapshot, price held-out strikes compared
with SSVI? This uses development days only. The holdout is not read again, and no result above depends on it.

- **Data:** the 14:00 UTC snapshot of every development day, one of the six used in Q1, to keep the calibration affordable. Cells,
  folds, weights, robust loss (scale one volatility point) and scoring are those of Q1.
- **Fit:** `v0, kappa, vbar, xi, rho` by least squares in implied volatility over all expiries together, within the bounds 0.01 to 4 for
  both variances, 0.05 to 50 for `kappa`, 0.05 to 20 for `xi`, and -0.95 to 0.95 for `rho`. Two fixed starting points (slow and fast mean
  reversion); the lower training cost wins. No start uses another fold or snapshot.
- **Primary number:** Heston minus SSVI, mean absolute error in volatility points on interior held-out strikes, averaged by day, with a
  95% interval from the 5-day block bootstrap. If the interval excludes zero, the README says which is better and by how much; otherwise
  that they cannot be told apart.
- **Also reported:** the other methods on the same strikes, the error by time to expiry, the share of fits at a bound, the share that breaks
  the Feller condition, and the day-to-day change of the parameters.
- **Expected:** worse than SSVI, which has one free level per expiry where Heston has none, and most of all below three days, where a
  diffusion cannot make a steep smile.

*Added after the run* (28 December 2026). Heston minus SSVI is +0.445 points (95%: 0.393 to 0.499) over 397 days. The sign and the
larger gap at short expiries were expected; the reason given above was not confirmed. In a side check on 105 days, Heston fitted to a 1-3 day
expiry alone priced its held-out strikes about as well as SSVI, so the cause is the sharing of parameters across expiries. `kappa` ended at
its bound in 41% of the fits, so the run was repeated once with the bounds of `kappa` and `xi` raised to 1,000 and 200: +0.394 (0.358 to 0.432).
The planned fit stays the reported one. In `results/heston.json` 0.16% of Heston slices are flagged in the arbitrage test: their
furthest strikes, 12 or more standard deviations out, have prices too small to invert. No scored trade is affected. Trial runs on every 15th to 50th day, made to test the script, came after this section was
written and changed nothing in it.
