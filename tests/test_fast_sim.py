import numpy as np
import pandas as pd
import pytest

from vectorbt.portfolio import fast_sim

PT = 0.01
T0 = pd.Timestamp("2024-01-01")
M15 = pd.Timedelta(minutes=15)


def _bars(rows):
    """rows: (open, high, low, close, spread) in price units."""
    idx = pd.date_range(T0, periods=len(rows), freq="15min")
    return pd.DataFrame(
        rows, columns=["open", "high", "low", "close", "spread"], index=idx
    )


def _req(side, stop, tp=np.nan, exit_bar=9, **kw):
    return pd.DataFrame(
        [
            {
                "entry_time": T0,
                "exit_time": T0 + pd.Timedelta(minutes=15 * exit_bar),
                "side": side,
                "entry_price": np.nan,
                "stop_points": stop,
                "target_points": tp,
                **kw,
            }
        ]
    )


FLAT = (100.0, 100.0, 100.0, 100.0, 10)


def _one(rows, **kw):
    return fast_sim.simulate(_bars(rows), _req(**kw), PT).iloc[0]


def test_buy_stop_hit_at_ask_entry():
    r = _one([FLAT, (100, 100.2, 99.5, 99.6, 10), FLAT], side=1, stop=30, tp=100)
    assert (r.exit_reason, r.points) == ("stop", -30)
    assert (r.entry_price, r.exit_price) == pytest.approx((100.1, 99.8))


def test_sell_target_hit():
    r = _one([FLAT, (100, 100.1, 99.4, 99.5, 10), FLAT], side=-1, stop=100, tp=50)
    assert (r.exit_reason, r.points) == ("target", 50)
    assert (r.entry_price, r.exit_price) == pytest.approx((100.0, 99.5))


def test_both_hit_in_one_bar_stop_first():
    r = _one([FLAT, (100, 101, 99, 100.5, 10), FLAT], side=-1, stop=50, tp=50)
    assert r.exit_reason == "target"  # rising bar, sell: low first, so target
    r = _one([FLAT, (100, 101, 99, 100.5, 10), FLAT], side=1, stop=50, tp=50)
    assert r.exit_reason == "stop"  # rising bar, buy: low first, so stop


def test_time_exit_at_open():
    r = _one(
        [FLAT, FLAT, (100.2, 100.2, 100.2, 100.2, 10)], side=1, stop=50, exit_bar=2
    )
    assert (r.exit_reason, r.points) == ("time", 10)
    assert r.exit_price == pytest.approx(100.2)


def test_breakeven_then_stop_at_entry():
    rows = [
        FLAT,
        (100.1, 100.3, 100.1, 100.3, 10),
        (100.3, 100.3, 100.0, 100.0, 10),
        FLAT,
    ]
    r = _one(rows, side=1, stop=50, breakeven_points=15)
    assert r.exit_reason == "breakeven"
    assert r.exit_price == pytest.approx(100.1)


def test_trail_stops_out():
    rows = [
        FLAT,
        (100.1, 100.5, 100.1, 100.5, 10),
        (100.5, 100.5, 100.2, 100.2, 10),
        FLAT,
    ]
    r = _one(rows, side=1, stop=100, trail_start_points=10, trail_points=20)
    assert r.exit_reason == "trail"
    assert r.exit_price == pytest.approx(100.3)


def _ticks(*bids, spread=0.1):
    """Ticks one minute apart inside bar 1 (from T0 + 15 min)."""
    idx = T0 + pd.Timedelta(minutes=15) + pd.to_timedelta(range(len(bids)), "min")
    return pd.DataFrame({"bid": bids, "ask": np.add(bids, spread)}, index=idx)


def _m1(*rows):
    """M1 sub-bars inside bar 1: rows (open, high, low, close), spread 10 points."""
    idx = T0 + pd.Timedelta(minutes=15) + pd.to_timedelta(range(len(rows)), "min")
    return pd.DataFrame(
        [r + (10,) for r in rows],
        columns=["open", "high", "low", "close", "spread"],
        index=idx,
    )


def _fine(rows, fine, **kw):
    return fast_sim.simulate(_bars(rows), _req(**kw), PT, fine, bar_length=M15).iloc[0]


def test_long_stop_jumped_inside_bar():
    rows = [FLAT, (100, 100.2, 99.0, 99.6, 10), FLAT]
    assert _one(rows, side=1, stop=30).exit_price == pytest.approx(99.8)  # bars only
    r = _fine(rows, _ticks(100.0, 99.9, 99.3, 99.0), side=1, stop=30)
    assert (r.exit_reason, r.exit_price) == ("stop", pytest.approx(99.3))  # first past
    m1 = _m1((100, 100.2, 99.9, 99.9), (99.5, 99.6, 99.0, 99.6))  # gap at the open
    assert _fine(rows, m1, side=1, stop=30).exit_price == pytest.approx(99.5)
    m1 = _m1((100, 100.2, 99.9, 99.9), (99.9, 99.9, 99.0, 99.6))  # crosses: the level
    assert _fine(rows, m1, side=1, stop=30).exit_price == pytest.approx(99.8)


def test_jump_inside_m1_row_fills_at_its_close():
    rows = [FLAT, (100, 100.2, 99.0, 99.6, 10), FLAT]
    m1 = _m1((100, 100.2, 99.9, 99.9), (99.9, 99.9, 99.0, 99.6))  # range 90 points
    run = lambda j: fast_sim.simulate(_bars(rows), _req(1, 30), PT, m1, j, M15).iloc[0]
    assert run(50).exit_price == pytest.approx(99.6)  # wider than 50: at the close
    assert run(100).exit_price == pytest.approx(99.8)  # not wider: at the level


def test_short_stop_jumped_fills_at_ask():
    rows = [FLAT, (100, 101, 99.9, 100.5, 10), FLAT]
    assert _one(rows, side=-1, stop=30).exit_price == pytest.approx(100.3)
    r = _fine(rows, _ticks(100.0, 100.1, 100.6), side=-1, stop=30)
    assert (r.exit_reason, r.exit_price) == ("stop", pytest.approx(100.7))


def test_target_jumped_fills_better():
    rows = [FLAT, (100.1, 101, 100.1, 100.9, 10), FLAT]
    assert _one(rows, side=1, stop=100, tp=50).exit_price == pytest.approx(100.6)
    r = _fine(rows, _ticks(100.2, 100.9), side=1, stop=100, tp=50)
    assert (r.exit_reason, r.exit_price) == ("target", pytest.approx(100.9))


def _ticks_at(minutes, bids, spread=0.1):
    idx = T0 + pd.to_timedelta(minutes, "min")
    return pd.DataFrame({"bid": bids, "ask": np.add(bids, spread)}, index=idx)


def test_fine_quotes_decide_covered_bars():
    # asks stay 101: the coarse bid + 10.0 spread must not create a short stop at 105
    rows = [FLAT, (100, 100, 100, 100, 1000), FLAT]
    r = _fine(rows, _ticks(100.0, 100.0, spread=1.0), side=-1, stop=500, exit_bar=2)
    assert r.exit_reason == "time"
    # real ask 93 hits the 95 target although coarse low + spread (96.1) does not
    rows = [FLAT, (100, 100, 96, 96, 10), FLAT]
    r = _fine(rows, _ticks(100.0, 92.9), side=-1, stop=1000, tp=500, exit_bar=2)
    assert (r.exit_reason, r.exit_price) == ("target", pytest.approx(93.0))


@pytest.mark.parametrize(
    ("opens", "tick"), [([0, 15, 60, 75], 45), ([0, 15, 60], 40), ([0, 15, 20, 35], 22)]
)
def test_fine_slice_ends_at_bar_close_or_next_open(opens, tick):
    # a quote after the 15-minute bar's close (or after the next open) never fills it
    bars = pd.DataFrame(
        [FLAT, (100, 100, 99, 99, 10)] + [FLAT] * (len(opens) - 2),
        columns=["open", "high", "low", "close", "spread"],
        index=T0 + pd.to_timedelta(opens, "min"),
    )
    r = fast_sim.simulate(
        bars, _req(1, 30, exit_bar=5), PT, _ticks_at([tick], [80.0]), bar_length=M15
    ).iloc[0]
    assert (r.exit_reason, r.exit_price) == ("stop", pytest.approx(99.8))


def test_fine_needs_bar_length():
    with pytest.raises(ValueError, match="bar_length"):
        fast_sim.simulate(_bars([FLAT, FLAT]), _req(1, 30), PT, _ticks_at([2], [80.0]))


def test_gap_only_suppressed_for_entry_observation():
    bars = _bars([(100, 100, 80, 85, 0), FLAT, FLAT])
    run = lambda m: fast_sim.simulate(
        bars, _req(1, 500), PT, _ticks_at([m], [80.0]), bar_length=M15
    )
    r = run(2).iloc[0]
    assert (r.exit_reason, r.exit_price) == ("stop", pytest.approx(80.0))
    r = run(0).iloc[0]
    assert r.exit_price == pytest.approx(95.0)  # the entry quote itself is no gap


@pytest.mark.parametrize(
    ("side", "quotes", "fill"), [(1, [100.0, 80.0], 80.0), (-1, [100.0, 120.0], 120.1)]
)
def test_second_quote_in_the_entry_millisecond_is_a_new_price(side, quotes, fill):
    bars = _bars([(100, 120, 80, 100, 0), FLAT, FLAT])
    fine = pd.DataFrame({"bid": quotes, "ask": np.add(quotes, 0.1)}, index=[T0, T0])
    r = fast_sim.simulate(bars, _req(side, 500), PT, fine, bar_length=M15).iloc[0]
    assert (r.exit_reason, r.exit_price) == ("stop", pytest.approx(fill))


def test_extra_bid_column_in_bars_is_ignored():
    rows = [FLAT, (100, 100.2, 99.0, 99.6, 10), FLAT]
    plain = _one(rows, side=1, stop=30)
    bars = _bars(rows).assign(bid=100.0)
    r = fast_sim.simulate(bars, _req(1, 30), PT).iloc[0]
    assert (r.exit_reason, r.exit_price) == (plain.exit_reason, plain.exit_price)


def test_end_of_data_exit():
    rows = [FLAT, (100, 100.2, 99.9, 100.1, 10), (100.1, 100.3, 100.0, 100.2, 10)]
    t = fast_sim.simulate(_bars(rows), _req(1, 500, exit_bar=50), PT)
    r = t.iloc[0]
    assert (r.exit_reason, r.exit_time) == ("end_of_data", _bars(rows).index[-1])
    assert r.exit_price == pytest.approx(100.1)
