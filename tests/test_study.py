"""The study's building blocks on small hand-made inputs."""

import numpy as np
import pandas as pd
import pytest
from volsurf import _core, reference
from volsurf.data import prepare as P
from volsurf.data.prepare import DAY_MS, HOUR_MS, MIN_MS
from volsurf.study import controls, q1, q2, stats
from volsurf.study import trades as T


def snapshot(noise=0.0, seed=0, strikes=14):
    """Cells of one snapshot (hour 482402) drawn from a known SSVI surface."""
    rng = np.random.default_rng(seed)
    rows = []
    for days in (3, 10, 30, 90):
        t = days / 365
        k = np.sort(rng.uniform(-2, 2, strikes)) * 0.55 * np.sqrt(t)
        vol = controls.ssvi_vol(k, np.full(strikes, t)) + noise * rng.standard_normal(strikes)
        rows.append(
            pd.DataFrame(
                {
                    "snap": 482402,
                    "expiry": 482402 * HOUR_MS + days * DAY_MS,
                    "strike": np.exp(k) * 1e5,
                    "k": k,
                    "vol": vol,
                    "n": 1,
                    "t": t,
                }
            )
        )
    c = pd.concat(rows, ignore_index=True)
    c["weight"] = T.weight(c["k"].to_numpy(), c["vol"].to_numpy(), c["t"].to_numpy(), c["n"].to_numpy())
    return c


def test_every_method_reproduces_a_smooth_surface_between_its_strikes():
    c = snapshot()
    fit = T.fit_cells(c, _core.FitConfig())
    row = np.repeat(np.arange(4), 50)
    first, last = fit.slices["first"].to_numpy(), fit.slices["last"].to_numpy() - 1
    k = np.concatenate([np.linspace(fit.cells_k[a], fit.cells_k[b], 50) for a, b in zip(first, last, strict=True)])
    t = fit.slices["t"].to_numpy()[row]
    truth = controls.ssvi_vol(k, t)
    # the strikes are random, so linear interpolation has some wide gaps to cross
    for method, tolerance in (("ssvi", 1e-5), ("svi", 1e-4), ("constrained", 1e-3), ("linear", 0.06)):
        w, _ = T.total_variance(fit, method, row, k)
        assert np.abs(np.sqrt(w / t) - truth).max() < tolerance, method


def test_slopes_match_finite_differences():
    fit = T.fit_cells(snapshot(0.01), _core.FitConfig())
    row = np.repeat(np.arange(4), 5)
    k = np.tile(np.linspace(-0.1, 0.1, 5), 4)
    for method in ("svi", "ssvi", "constrained"):
        _, d = T.total_variance(fit, method, row, k)
        up, down = (T.total_variance(fit, method, row, k + h)[0] for h in (1e-6, -1e-6))
        np.testing.assert_allclose(d, (up - down) / 2e-6, atol=1e-7)


def test_arbitrage_test_passes_clean_surfaces_and_catches_planted_violations():
    c = snapshot(0.0)
    fit = T.fit_cells(c, _core.FitConfig())
    v = q1.violations(fit, c)
    for m in ("flat", "ssvi", "constrained"):
        assert not v[[f"{m}_{g}_{x}" for g in ("traded", "wide") for x in ("fly", "spr", "cal")]].to_numpy().any(), m

    def planted(row, slice_):
        ssvi = fit.raw["ssvi_slice"].copy()
        ssvi[row] = slice_
        raw = fit.raw | {"ssvi_slice": ssvi}
        return q1.violations(T.Fitted(fit.slices, fit.cells_k, fit.cells_vol, raw), c)

    kink = planted(1, [-0.004, 0.6, -0.7, 0.0, 0.01])  # negative density on the left of a sharp corner
    assert kink["ssvi_wide_fly"].tolist() == [False, True, False, False]
    steep = planted(3, [0.06, 1.95, 0.0, 0.0, 0.05])  # calls get dearer with the strike in the far wing
    assert steep["ssvi_wide_spr"].tolist() == [False, False, False, True]
    falls = planted(3, fit.raw["ssvi_slice"][2] * np.array([0.5, 0.5, 1, 1, 1]))  # less variance than expiry 2
    assert falls["ssvi_traded_cal"].tolist() == [False, False, False, True]


def test_folds_are_balanced_deterministic_and_cover_each_strike_once():
    c = snapshot()
    f = T.assign_folds(c, 5)
    assert np.array_equal(f, T.assign_folds(c, 5))
    counts = pd.crosstab(c["expiry"], f)
    assert counts.to_numpy().min() >= 2 and counts.to_numpy().max() <= 3


def test_cells_ignore_prices_without_volatility_but_keep_the_strike():
    t = pd.DataFrame(
        {
            "timestamp": 100 * HOUR_MS - 5,
            "expiry": 100 * HOUR_MS + 10 * DAY_MS,
            "k": [0.0, 0.0, 0.1, 0.2],
            "strike": [1.0, 1.0, 1.1, 1.2],
            "vol": [0.5, 0.7, np.nan, 0.6],
        }
    )
    c = T.build_cells(t, 2, 1, (1.0, 400.0))
    assert c["snap"].tolist() == [100] * 3
    np.testing.assert_allclose(c["vol"], [0.6, np.nan, 0.6])
    assert T.build_cells(t, 3, 1, (1.0, 400.0)).empty  # only two strikes have a volatility


def test_merge_fills_uses_the_volume_weighted_price():
    t = pd.DataFrame(
        {
            "instrument_name": "X",
            "timestamp": [1, 1, 2],
            "taker_buy": True,
            "price": [1.0, 2.0, 5.0],
            "amount": [3.0, 1.0, 1.0],
        }
    )
    m = T.merge_fills(t)
    assert m["price"].tolist() == [1.25, 5.0] and m["amount"].tolist() == [4.0, 1.0]


def test_snapshot_window_is_open_on_the_left_and_closed_on_the_right():
    ms = np.array([9 * HOUR_MS, 9 * HOUR_MS + 1, 10 * HOUR_MS])
    assert T.snapshot_hour(ms).tolist() == [9, 10, 10]


def test_hedge_fill_is_the_first_traded_bar_at_or_after_the_trade():
    bars = pd.DataFrame(
        {
            "bar_start": np.arange(12) * MIN_MS,
            "open": np.arange(12.0) + 100,
            "volume": [1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
        }
    )
    got = q2.next_open(bars, np.array([0, 1, 2 * MIN_MS, 3 * MIN_MS + 1, 9 * MIN_MS, 11 * MIN_MS + 1]))
    np.testing.assert_array_equal(got, [100, 102, 102, np.nan, 110, np.nan])


def test_candles_priced_at_zero_are_ignored():
    minutes = np.arange(8)
    index = pd.Series(100.0, index=minutes)
    price = np.array([0.0, 0, 0, 101, 101, 101, 101, 101])
    bars = pd.DataFrame({"bar_start": minutes * MIN_MS, "open": price, "close": price, "volume": 1.0})
    basis = P.basis_series(bars, index)
    assert basis.index.tolist() == [8] and basis.tolist() == [1.01]  # five good bars are needed
    assert q2.next_open(bars, np.array([0])).tolist() == [101.0]


def test_interpolated_basis_is_the_one_known_at_the_minute_of_the_trade():
    near, far = 40 * DAY_MS, 80 * DAY_MS
    steps = pd.Series([1.01, 1.03], index=[600, 610])  # the far future's basis changes at minute 610
    basis = {near: pd.Series([1.005], index=[600]), far: steps}
    t = pd.DataFrame({"timestamp": np.array([609, 610]) * MIN_MS + 5, "expiry": 60 * DAY_MS, "index_price": 100.0})
    got = P.add_forwards(t, basis)["basis"].to_numpy()
    want = [np.exp(np.interp(60.0, [40, 80], np.log([1.005, b]))) for b in (1.01, 1.03)]
    np.testing.assert_allclose(got, want, rtol=1e-12)
    tomorrow = t.assign(expiry=near + DAY_MS)  # an expired future is skipped
    assert np.isfinite(P.add_forwards(tomorrow, {60_000: steps} | basis)["basis"]).all()


def pairs(days=100, per_day=30, seed=0):
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    d1 = rng.normal(0, 1, n)
    move = np.repeat(rng.normal(0, 0.02, days), per_day)
    p = pd.DataFrame({"day": day, "x": q2._cdf(d1), "phi": q2._pdf(d1), "move": move})
    r = p["phi"] * p["move"]
    p["raw_black"] = r * (0.1 - 0.3 * p["x"] + 0.05 * p["x"] ** 2) + 0.001 + rng.normal(0, 1e-4, n)
    return p


def test_minimum_variance_coefficients_use_only_pairs_already_closed():
    p = pairs()
    m = q2.minimum_variance(p)
    assert m["day"].min() == q2.MIN_TRAIN_DAYS + 1  # entries of days 0..59 have exited by day 60
    d = 80
    past = p[p["day"] <= d - 2]
    r = past["phi"] * past["move"]
    design = np.column_stack([r, r * past["x"], r * past["x"] ** 2, np.ones(len(past))])
    want = np.linalg.lstsq(design, past["raw_black"], rcond=None)[0]
    np.testing.assert_allclose(m.loc[m["day"] == d, ["a", "b", "c"]].to_numpy()[0], want[:3], rtol=1e-6)
    changed = p.copy()
    changed.loc[changed["day"] >= d - 1, "raw_black"] = 99.0
    after = q2.minimum_variance(changed)
    pd.testing.assert_frame_equal(m[m["day"] <= d], after[after["day"] <= d])


def test_hedging_error_is_the_marked_to_market_result_of_the_position():
    """Rebuild one pair by hand: option bought at c0 and sold at c1, inverse future sold at H0 and bought at H1."""
    f, k, tau, c1, h0, h1 = 1e5, 1.05e5, 0.1, 0.031, 100_200.0, 103_100.0
    vol = 0.6
    call = np.array([1], dtype=np.uint8)
    c0 = _core.inverse_price(np.array([f]), np.array([k]), np.array([tau]), np.array([vol]), call)[0]
    s = vol * np.sqrt(tau)
    p = pd.DataFrame(
        {
            "paired": [True],
            "h0": h0,
            "h1": h1,
            "is_call": True,
            "forward": f,
            "strike": k,
            "tau": tau,
            "vol": vol,
            "d1": np.log(f / k) / s + s / 2,
            "price": c0,
            "price_exit": c1,
            "timestamp": 0,
            "timestamp_exit": DAY_MS,
            "slope": -0.2,
        }
    )
    e = q2.add_errors(p).iloc[0]
    contracts_usd = e["delta_black"] * h0  # notional of the short, fixed in USD
    future = contracts_usd * (1 / h1 - 1 / h0)  # coin result of a short inverse future
    decay = _core.inverse_price(np.array([f]), np.array([k]), np.array([tau - 1 / 365]), np.array([vol]), call)[0] - c0
    assert e["raw_black"] == pytest.approx((c1 - c0) + future - decay, abs=1e-15)
    # sticky moneyness: bump the forward and let the volatility follow the smile
    bump = 1e-5

    def price(ff):
        v = vol - 0.2 * (np.log(k / ff) - np.log(k / f))
        return _core.inverse_price(np.array([ff]), np.array([k]), np.array([tau]), np.array([v]), call)[0]

    slope = (price(f * np.exp(bump)) - price(f * np.exp(-bump))) / (2 * bump)
    assert e["delta_smile"] == pytest.approx(slope, abs=1e-8)


def test_block_bootstrap_interval():
    x = np.random.default_rng(1).normal(2.0, 1.0, 400)
    r = stats.bootstrap(np.column_stack([np.ones(400), x]), stats.mean_of_days, block=1, draws=4000)
    assert r["estimate"] == pytest.approx(x.mean())
    assert r["se"] == pytest.approx(x.std() / 20, rel=0.05)
    assert r["hi"] - r["lo"] == pytest.approx(2 * 1.96 * x.std() / 20, rel=0.06)
    idx = stats.block_index(10, 5, 3, 0)
    assert ((np.diff(idx.reshape(3, 2, 5), axis=2) % 10) == 1).all()  # whole blocks, wrapping


def test_variance_ratio_from_day_sums():
    rng = np.random.default_rng(2)
    day, a, b = rng.integers(0, 50, 1000), rng.normal(0.1, 1, 1000), rng.normal(0, 2, 1000)
    _, sums = stats.day_sums(day, [a, a * a, b, b * b])
    assert stats.log_variance_ratio(sums.sum(axis=0)) == pytest.approx(np.log(a.var() / b.var()))
    assert q2.compare(day, a, b)["estimate"] == pytest.approx(1 - a.var() / b.var())


def test_surface_fits_reach_the_same_cost_as_scipy():
    c = snapshot(0.008, seed=3)
    fit = T.fit_cells(c, _core.FitConfig())
    owner = np.repeat(np.arange(4), 14)
    t, k, vol, w = (c[x].to_numpy() for x in ("t", "k", "vol", "weight"))
    p, cost = reference.fit_ssvi(owner, t, k, vol, w)
    rho, eta, gamma, theta = reference.ssvi_decode(p)
    np.testing.assert_allclose(fit.raw["theta"], theta, rtol=1e-4)
    np.testing.assert_allclose(fit.raw["ssvi"][0], [rho, eta, gamma], atol=1e-3)
    for i in range(4):
        s = owner == i
        start, th = reference.ssvi_slice(p, i)
        _, best = reference.fit_svi(t[s][0], k[s], vol[s], w[s], start, th)
        model = np.sqrt(T.svi_jet(np.tile(fit.raw["free_svi"][i], (14, 1)), k[s])[0] / t[s])
        mine = 0.5 * (reference._robust(model - vol[s], w[s])[0] ** 2).sum()
        assert mine <= best * (1 + 1e-4)


def test_reference_volatility_solver_agrees():
    rng = np.random.default_rng(5)
    n = 5000
    f, t, v = np.full(n, 1e5), rng.uniform(1 / 365, 1, n), rng.uniform(0.2, 1.5, n)
    k = f * np.exp(rng.uniform(-3, 3, n) * v * np.sqrt(t))
    call = k > f
    p = _core.inverse_price(f, k, t, v, call.astype(np.uint8))
    np.testing.assert_allclose(reference.inverse_price(f, k, t, v, call), p, atol=1e-14)
    np.testing.assert_allclose(reference.implied_vol(p, f, k, t, call), v, atol=1e-9)


def test_claim_covers_every_outcome():
    beyond, within = {"lo": -0.3, "hi": -0.1}, {"lo": -0.3, "hi": 0.1}
    assert q2.claim({"lo": -0.2, "hi": -0.1}, -0.1, within) == "increased variance"
    assert q2.claim({"lo": -0.2, "hi": 0.1}, 0.1, beyond) == "not detected at this sample size"
    assert q2.claim({"lo": 0.1, "hi": 0.2}, -0.1, beyond) == "depends on one day; no claim"
    assert "constant volatility" in q2.claim({"lo": 0.1, "hi": 0.2}, 0.1, within)
    assert q2.claim({"lo": 0.1, "hi": 0.2}, 0.1, beyond) == "reduced variance in this period"


def test_widened_interval_scales_on_the_log_ratio():
    g = {"estimate": 0.2, "lo": 0.1, "hi": 0.3}
    same = q2.widened(g, 1.0)
    assert np.allclose([same["lo"], same["hi"]], [0.1, 0.3])
    wide = q2.widened(g, 2.0)
    assert np.allclose(np.log((1 - wide["hi"]) / 0.8), 2 * np.log(0.7 / 0.8))
    assert wide["lo"] < 0.1 < 0.3 < wide["hi"]
