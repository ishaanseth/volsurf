"""Forward construction: contract parsing, no look-ahead, stale handling and interpolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from volsurf.data import prepare as P


def bars(minutes, closes, volumes):
    return pd.DataFrame({"bar_start": np.array(minutes) * P.MIN_MS, "close": closes, "volume": volumes})


def test_contract_terms():
    t = P.parse_instruments(pd.Series(["BTC-28MAR25-100000-C", "BTC-7FEB25-94500-P"], index=[7, 3]))
    assert list(t.index) == [7, 3]
    assert t.strike.tolist() == [100000.0, 94500.0] and t.is_call.tolist() == [True, False]
    assert pd.Timestamp(t.expiry[7], unit="ms") == pd.Timestamp("2025-03-28 08:00")


def test_bar_is_unknown_until_it_closes():
    idx = pd.Series(100.0, index=range(10))
    s = P.basis_series(bars(range(10), np.linspace(101, 110, 10), [1.0] * 10), idx)
    # the first value needs BASIS_MIN_OBS bars: minutes 0..4, the last of which closes at minute 5
    assert s.index[0] == P.BASIS_MIN_OBS
    assert s.iloc[0] == pytest.approx(np.median([1.01, 1.02, 1.03, 1.04, 1.05]))
    assert np.isnan(P.asof(s, np.array([4]))[0])


def test_future_bars_never_change_past_forwards():
    rng = np.random.default_rng(0)
    m = np.arange(500)
    idx = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-4, 500))), index=m)
    close = idx.to_numpy() * 1.01 * np.exp(rng.normal(0, 1e-4, 500))
    full = P.basis_series(bars(m, close, np.ones(500)), idx)
    shocked = close.copy()
    shocked[300:] *= 2
    cut = P.basis_series(bars(m, shocked, np.ones(500)), idx)
    q = np.arange(301)
    np.testing.assert_array_equal(P.asof(full, q), P.asof(cut, q))


def test_filled_minutes_are_ignored():
    idx = pd.Series(100.0, index=range(12))
    s = P.basis_series(bars(range(12), [101.0] * 6 + [500.0] * 6, [1.0] * 6 + [0.0] * 6), idx)
    assert s.max() == pytest.approx(1.01)


def test_stale_basis_is_dropped():
    s = pd.Series([1.01], index=[100])
    assert P.asof(s, np.array([100 + P.BASIS_STALE_MIN]))[0] == 1.01
    assert np.isnan(P.asof(s, np.array([101 + P.BASIS_STALE_MIN]))[0])


def test_interpolation_is_anchored_at_spot():
    taus, logs = np.array([0.1, 0.5]), np.array([0.01, 0.03])
    assert P.interpolate_log_basis(0.05, taus, logs) == pytest.approx(0.005)
    assert P.interpolate_log_basis(0.3, taus, logs) == pytest.approx(0.02)
    assert P.interpolate_log_basis(1.0, taus, logs) == pytest.approx(0.06)
    assert np.isnan(P.interpolate_log_basis(0.1, taus, np.array([np.nan, np.nan])))


def test_sequence_gaps_counts_holes():
    a = pd.DataFrame({"instrument_name": ["x", "x", "y"], "trade_seq": [4, 5, 1]})
    b = pd.DataFrame({"instrument_name": ["x", "y"], "trade_seq": [7, 2]})
    g = P.sequence_gaps([a, b])
    assert (g["missing"], g["duplicated"], g["instruments_with_gaps"]) == (1, 0, 1)
