"""The added interpolations of scripts/baselines.py, on made-up trades that go through the code of Q1."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator, interp1d
from volsurf import _core
from volsurf.data.prepare import DAY_MS, HOUR_MS, YEAR_MS
from volsurf.study import controls, q1
from volsurf.study import trades as T

# after volsurf, so that the installed package is tested and not the source folder
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import baselines  # noqa: E402
import report  # noqa: E402

SNAP = 482402  # 02:00 UTC
SCIPY = {"pchip": PchipInterpolator, "akima": Akima1DInterpolator, "linear_vol": interp1d}


def trades(seed: int = 0, strikes: int = 13) -> pd.DataFrame:
    """One trade per strike of three expiries in the hour before a snapshot, and again in the hour after it."""
    rng = np.random.default_rng(seed)
    rows = []
    for hours_later in (0, 1):
        for days in (3, 12, 40):
            expiry = SNAP * HOUR_MS + days * DAY_MS
            stamp = (SNAP + hours_later) * HOUR_MS - np.arange(strikes) * 1000 - 1
            tau = (expiry - stamp) / YEAR_MS
            k = np.linspace(-1.8, 1.8, strikes) * 0.55 * np.sqrt(tau)
            vol = controls.ssvi_vol(k, tau) + 0.01 * rng.standard_normal(strikes)
            strike = np.round(1e5 * np.exp(k))
            rows.append(
                pd.DataFrame(
                    {
                        "timestamp": stamp,
                        "instrument_name": [f"{days}-{x:.0f}" for x in strike],
                        "expiry": expiry,
                        "strike": strike,
                        "is_call": True,
                        "tau": tau,
                        "forward": 1e5,
                        "taker_buy": True,
                        "k": np.log(strike / 1e5),
                        "vol": vol,
                        "vol_mark": vol,
                    }
                )
            )
    t = pd.concat(rows, ignore_index=True)
    return priced(t)


def priced(t: pd.DataFrame) -> pd.DataFrame:
    args = (t[c].to_numpy() for c in ("forward", "strike", "tau", "vol"))
    price = _core.inverse_price(*args, t["is_call"].to_numpy().astype(np.uint8))
    return t.assign(price=price, mark_price=price)


def score(monkeypatch: pytest.MonkeyPatch, t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    monkeypatch.setattr(T, "load", lambda files: t.copy())
    return q1.run_days([Path("one day")])


@pytest.fixture
def fitted() -> T.Fitted:
    cells = T.build_cells(trades().iloc[:39], q1.MIN_STRIKES, q1.MIN_EXPIRIES, q1.TAU_DAYS)
    with baselines.registered():
        return T.fit_cells(cells, _core.FitConfig())


@pytest.mark.parametrize("curve", list(SCIPY))
def test_curves_are_scipys_between_the_strikes_and_flat_beyond_them(fitted, curve):
    rng = np.random.default_rng(1)
    row = rng.integers(0, 3, 600)  # slices in any order, as in the study
    ends = [(a, b - 1) for a, b in zip(fitted.slices["first"], fitted.slices["last"], strict=True)]
    k = np.array([rng.uniform(1.3 * fitted.cells_k[ends[r][0]], 1.3 * fitted.cells_k[ends[r][1]]) for r in row])
    want = np.empty(600)
    for r, (a, b) in enumerate(ends):
        x, v = fitted.cells_k[a : b + 1], fitted.cells_vol[a : b + 1]
        want[row == r] = SCIPY[curve](x, v)(np.clip(k[row == r], x[0], x[-1]))
        assert (k[row == r] < x[0]).any() and (k[row == r] > x[-1]).any()
    np.testing.assert_allclose(baselines.curve_vol(fitted, curve, row, k), want, rtol=1e-12)
    own = np.repeat(np.arange(3), 13)
    np.testing.assert_allclose(baselines.curve_vol(fitted, curve, own, fitted.cells_k), fitted.cells_vol, rtol=1e-12)


def test_a_curve_below_zero_is_no_variance_and_not_its_square(fitted):
    vol = fitted.cells_vol.copy()
    vol[4:9] = [0.9, 0.01, 0.011, 0.9, 0.9]  # Akima dips below zero next to such a step
    bad = T.Fitted(fitted.slices, fitted.cells_k, vol, dict(fitted.raw))
    bad.raw["akima"] = baselines.coefficients(bad, "akima")
    k = np.linspace(fitted.cells_k[5], fitted.cells_k[6], 101)
    row = np.zeros(101, dtype=int)
    below = baselines.curve_vol(bad, "akima", row, k) < 0
    with baselines.registered():
        w, _ = T.total_variance(bad, "akima", row, k)
    assert below.any() and (w[below] == 0).all() and (w[~below] > 0).all()


def test_planned_methods_are_unchanged_next_to_the_curves(monkeypatch):
    before = (T.fit_cells, T.total_variance, q1.METHODS)
    planned = score(monkeypatch, trades())
    with baselines.registered():
        both = score(monkeypatch, trades())
    assert (T.fit_cells, T.total_variance, q1.METHODS) == before
    for name in ("strikes", "later", "checks"):
        pd.testing.assert_frame_equal(both[name][planned[name].columns], planned[name], check_exact=True)
        assert {c.removeprefix("vol_") for c in both["strikes"] if c.startswith("vol_")} >= set(SCIPY)


@pytest.mark.parametrize("curve", list(SCIPY))
def test_a_held_out_strike_never_reaches_the_curve_that_prices_it(monkeypatch, curve):
    """Moving the trades of one strike must move its own errors by exactly that much: the curve stays where it was."""
    t = trades()
    strike = t["strike"].iloc[13 + 5]
    ours = (t["strike"] == strike) & (t["expiry"] == t["expiry"].iloc[13])
    moved = priced(t.assign(vol=t["vol"] + 0.5 * ours, vol_mark=t["vol"]))
    with baselines.registered():
        old, new = (score(monkeypatch, x)["strikes"].set_index(["expiry", "strike"]) for x in (t, moved))
    key = (t["expiry"].iloc[13], strike)
    assert old.loc[key, "inside"]
    gap = new.loc[key, f"vol_{curve}"] - 0.5
    assert abs(gap) == pytest.approx(old.loc[key, f"vol_{curve}"], abs=1e-12)
    # the test can fail: neighbours in other folds are fitted to the moved strike
    others = (new[f"vol_{curve}"] - old[f"vol_{curve}"]).drop(key).abs()
    assert others.max() > 0.01


def test_a_changed_planned_result_stops_the_run():
    stored = {"inside_vol": {"linear": {"estimate": 0.7}}, "buckets": [{"vol": {"linear": 1.0}}], "days": 3}
    new = {
        "inside_vol": {"linear": {"estimate": 0.7}, "pchip": {"estimate": 0.6}},
        "buckets": [{"vol": {"linear": 1.0, "pchip": 0.9}}],
        "days": 3,
    }
    assert baselines.check_planned(new, stored) == (3, 0.0)
    new["buckets"][0]["vol"]["linear"] = 1.001
    with pytest.raises(SystemExit, match="linear"):
        baselines.check_planned(new, stored)


def test_the_summary_is_the_day_equal_difference_on_interior_strikes(monkeypatch):
    t = trades()
    days = [
        trades(seed).assign(
            timestamp=t["timestamp"] + seed * DAY_MS, expiry=t["expiry"] + seed * DAY_MS, k=t["k"] * (1 + 0.01 * seed)
        )
        for seed in range(21)
    ]
    monkeypatch.setattr(q1, "MIN_DAYS_PER_CELL", 5)
    monkeypatch.setattr(T, "load", lambda files: priced(pd.concat(days, ignore_index=True)))
    planned = q1.summarise(q1.run_days([Path("days")]), "constrained")
    stored = {"entrant": "constrained", "q1": baselines.study.plain(planned)}
    monkeypatch.setattr(baselines.study, "read", lambda period: stored)
    r = baselines.run([Path("days")])
    got = baselines.summarise("development", r)

    s = r["strikes"][r["strikes"]["inside"]]
    assert 0 < len(s) < len(r["strikes"])
    error = {m: s.groupby(s["snap"] // 24)[f"vol_{m}"].mean() * 100 for m in ("constrained", "linear", "akima")}
    assert got["days"] == 21 and got["inside_vol"]["akima"]["estimate"] == pytest.approx(error["akima"].mean())
    for m in ("constrained", "linear"):
        d = got["differences_inside"][f"{m}_minus_akima"]
        gap = (error[m] - error["akima"]).to_numpy()
        assert d["estimate"] == pytest.approx(gap.mean()) and d["level"] == 0.975
        assert (d["lo"], d["hi"]) == pytest.approx([q1._interval(gap, level=0.975)[x] for x in ("lo", "hi")])
    rest = s.drop(index=s["vol_akima"].idxmax())
    without = got["akima_without_its_worst_strike"]
    assert len(rest) == len(s) - 1
    assert without["error"] == pytest.approx(100 * rest.groupby(rest["snap"] // 24)["vol_akima"].mean().mean())
    left = 100 * rest.groupby(rest["snap"] // 24)[["vol_constrained", "vol_akima"]].mean()
    gap = without["differences_inside"]["constrained_minus_akima"]["estimate"]
    assert gap == pytest.approx((left["vol_constrained"] - left["vol_akima"]).mean())
    assert got["largest_error_inside"]["akima"] == pytest.approx(100 * s["vol_akima"].max())
    with baselines.registered():
        cells = [b["vol"] for b in q1.summarise(r, "constrained")["buckets"] if "vol" in b]
    assert cells and [b["vol"] for b in got["buckets"]] == [{c: x[c] for c in baselines.CURVES} for x in cells]


def test_the_pages_compare_the_stored_errors_correctly():
    results = {p: report.load(p) for p in report.PERIODS}
    v = report.values(results)
    later = report.load("baselines")
    for p, r in results.items():
        table = r["q1"]["inside_vol"]
        ours, linear = table["constrained"]["estimate"], table["linear"]["estimate"]
        for c in ("pchip", "akima", "linear_vol"):
            curve = later[p]["inside_vol"][c]["estimate"]
            assert v[f"{p}.{c}_cut"] == f"{100 * (1 - ours / curve):.0f}%"
            assert v[f"{p}.{c}_share"] == f"{100 * (linear - curve) / (linear - ours):.0f}%"
            assert v[f"{p}.vs_{c}"].startswith(f"{ours - curve:+.3f} (")
            d = later[p]["differences_inside"][f"constrained_minus_{c}"]
            assert v[f"{p}.{c}_size"] == f"{-d['estimate']:.3f} ({-d['hi']:.3f} to {-d['lo']:.3f})"
        d = later[p]["akima_without_its_worst_strike"]["differences_inside"]["constrained_minus_akima"]
        assert v[f"{p}.vs_akima_rest"] == f"{d['estimate']:+.3f} ({d['lo']:.3f} to {d['hi']:.3f})"
    cells = {(b["tau"][0], b["z"][0]): b["vol"] for b in results["holdout"]["q1"]["buckets"] if "vol" in b}
    curves = {(b["tau"][0], b["z"][0]): b["vol"] for b in later["holdout"]["buckets"]}
    lost = [k for k, x in cells.items() if any(curves[k][c] < x["constrained"] for c in ("pchip", "akima"))]
    outer = [k for k in lost if k[1] in (None, 1.5)]
    want = (len(cells), len(lost), len(outer))
    assert (v["cells"], v["cells_lost"], v["cells_lost_outer"]) == tuple(map(str, want))
