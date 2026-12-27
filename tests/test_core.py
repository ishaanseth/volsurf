"""Properties of the compiled pricing functions, checked against SciPy and finite differences."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import ndtr

from volsurf import _core

FORWARD = st.floats(1e3, 5e5)
LOG_STRIKE = st.floats(-3.0, 3.0)  # in standard deviations
TAU = st.floats(1 / 365, 2.0)
VOL = st.floats(0.05, 3.0)
settings.register_profile("study", max_examples=200, deadline=None)
settings.load_profile("study")


def one(fn, f, k, t, v, call, **kw):
    return fn(np.array([f]), np.array([k]), np.array([t]), np.array([v]), np.array([call], dtype=np.uint8), **kw)[0]


def reference(f, k, t, v, call):
    """The coin price written straight from the payoff max(w (S - K), 0) / S."""
    s = v * np.sqrt(t)
    d1 = np.log(f / k) / s + s / 2
    w = 1 if call else -1
    return w * (ndtr(w * d1) - k / f * ndtr(w * (d1 - s)))


@given(FORWARD, LOG_STRIKE, TAU, VOL, st.booleans())
def test_price_matches_scipy(f, z, t, v, call):
    k = f * np.exp(z * v * np.sqrt(t))
    assert abs(one(_core.inverse_price, f, k, t, v, call) - reference(f, k, t, v, call)) < 1e-13 * max(1, k / f)


@given(FORWARD, LOG_STRIKE, TAU, VOL)
def test_inverse_put_call_parity(f, z, t, v):
    k = f * np.exp(z * v * np.sqrt(t))
    gap = one(_core.inverse_price, f, k, t, v, True) - one(_core.inverse_price, f, k, t, v, False)
    assert abs(gap - (1 - k / f)) < 1e-13 * max(1, k / f)


@given(FORWARD, LOG_STRIKE, TAU, VOL, st.booleans())
def test_price_rises_with_volatility_and_time_and_is_monotone_in_strike(f, z, t, v, call):
    k = f * np.exp(z * v * np.sqrt(t))
    p = one(_core.inverse_price, f, k, t, v, call)
    eps = 1e-15 * max(1, k / f)
    assert one(_core.inverse_price, f, k, t, v * 1.05, call) >= p - eps
    assert one(_core.inverse_price, f, k, t * 1.05, v, call) >= p - eps
    higher = one(_core.inverse_price, f, k * 1.01, t, v, call)
    assert higher <= p + eps if call else higher >= p - eps


@given(FORWARD, st.floats(0.0, 4.0), TAU, VOL, st.booleans())
def test_price_to_vol_to_price_round_trip(f, z, t, v, call):
    k = f * np.exp((z if call else -z) * v * np.sqrt(t))  # out of the money, where the price holds the information
    p = one(_core.inverse_price, f, k, t, v, call)
    if p > 1e-12:
        back = one(_core.implied_vol, f, k, t, p, call)
        assert abs(back - v) < 1e-7
        assert abs(one(_core.inverse_price, f, k, t, back, call) - p) < 1e-13


def test_prices_outside_the_no_arbitrage_bounds_have_no_volatility():
    f, k, t = np.full(4, 1e5), np.array([8e4, 8e4, 1.2e5, 1.2e5]), np.full(4, 0.1)
    price = np.array([0.1999, 1.0, 0.1999, 1.2])  # below intrinsic and at the upper bound, call then put
    call = np.array([1, 1, 0, 0], dtype=np.uint8)
    assert np.isnan(_core.implied_vol(f, k, t, price, call)).all()


@given(st.floats(-2.0, 2.0), st.floats(5 / 365, 1.0), st.floats(0.2, 1.5), st.booleans())
def test_coin_greeks_match_finite_differences(z, t, v, call):
    f = 1e5
    k = f * np.exp(z * v * np.sqrt(t))
    g = dict(zip(_core.GREEKS, one(_core.greeks, f, k, t, v, call), strict=True))
    h = 1e-4

    def price(ff=f, vv=v):
        return reference(ff, k, t, vv, call)

    dlog = (price(f * np.exp(h)) - price(f * np.exp(-h))) / (2 * h)
    dvol = (price(vv=v + h) - price(vv=v - h)) / (2 * h)
    assert abs(g["premium_delta"] - dlog) < 1e-6
    assert abs(g["coin_vega"] - dvol) < 1e-6
    # premium-adjusted delta = Black delta minus the premium
    assert abs(g["premium_delta"] - (g["delta"] - g["coin_price"])) < 1e-12


def test_threads_do_not_change_results():
    rng = np.random.default_rng(0)
    n = 50_000
    f, t, v = np.full(n, 1e5), rng.uniform(0.01, 1, n), rng.uniform(0.2, 1.5, n)
    k = f * np.exp(rng.normal(0, 0.3, n))
    call = rng.integers(0, 2, n).astype(np.uint8)
    p1, p8 = (_core.inverse_price(f, k, t, v, call, threads=m) for m in (1, 8))
    assert np.array_equal(p1, p8)
    v1, v8 = (_core.implied_vol(f, k, t, p1, call, threads=m) for m in (1, 8))
    assert np.array_equal(v1, v8, equal_nan=True)
