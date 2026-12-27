"""The pager must neither drop nor repeat trades that share a millisecond across a page boundary."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from volsurf.data.deribit import PagingStall, page_trades


def server(trades):
    """A stand-in for the exchange: inclusive bounds, ascending order, ``has_more`` when truncated."""

    def fetch(_method, p):
        hit = [t for t in trades if p["start_timestamp"] <= t["timestamp"] <= p["end_timestamp"]]
        return {"trades": hit[: p["count"]], "has_more": len(hit) > p["count"]}

    return fetch


def make(times):
    return [{"trade_id": str(i), "timestamp": t} for i, t in enumerate(sorted(times))]


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(0, 40), max_size=120), st.integers(2, 12))
def test_every_trade_exactly_once(times, page):
    trades = make(times)
    crowded = max((times.count(t) for t in set(times)), default=0) >= page
    try:
        got = page_trades(server(trades), {}, 0, 40, page=page)
    except PagingStall:
        assert crowded
        return
    assert [t["trade_id"] for t in got] == [t["trade_id"] for t in trades]


def test_boundary_inside_a_shared_millisecond():
    got = page_trades(server(make([1, 2, 2, 2, 3])), {}, 0, 9, page=4)
    assert [t["timestamp"] for t in got] == [1, 2, 2, 2, 3]


def test_stall_is_reported_not_silently_truncated():
    with pytest.raises(PagingStall):
        page_trades(server(make([5] * 9)), {}, 0, 9, page=4)
