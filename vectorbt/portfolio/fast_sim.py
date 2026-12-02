# Licensed under Apache 2.0 with Commons Clause, like the rest of vectorbt (see LICENSE.md).
"""Fast trade simulator for market-entry requests (one numba loop, one row per request).

Fill rules:

* A buy fills at the ask (bar open + spread) and a sell at the bid (bar open) on the entry bar.
* Stop and target are checked from the entry bar on; the entry bar's own high/low can hit them.
* Stop before target when both hit in one bar, unless a gap decides (a gap fills at the bar open).
  Otherwise the bar direction decides (MT5 tick order: a rising bar goes low first).
* Breakeven and trail use the best price up to the previous bar, then move the stop.
* A time exit fills at the exit bar's open; an exit time past the data fills at the last bar
  (reason "end_of_data").
* Optional `fine` data resolves only a bar where a stop, trail, breakeven or target level is hit:
  its sub-rows inside that bar are walked in time order with the same rules, and the first one
  that hits decides. A sub-row that opens beyond the level fills at its open (a jump: the first
  price past the level, worse for a stop, better for a target); otherwise it fills at the level.
  Ticks (columns bid, ask; prices) are the exact path: a long exits at the bid, a short at the
  ask. M1 bars (open, high, low, close, spread in points) are the fallback; an M1 bar can still
  hide a jump inside it. Without `fine` the results are the bar-only results above.
* Optional `jump_points` (default off): an M1 sub-row that crosses the level without opening
  beyond it, and whose high - low is above `jump_points` points, is taken as a jump inside the
  minute and fills at its close (bid for a long, ask for a short) when that close is beyond the
  level, else at the level. Range Break 100 (ticks about 1 point of 0.1 apart, jumps of 500+
  points): 300, calibrated on January 2025 ticks (810 stop exits: median fill difference 2.0
  price, p90 10.0, net per 1 lot within 0.5% of the tick result). Ticks are never affected.

Input: `bars` (index = bar open time; columns open, high, low, close, spread in points) and
`requests` (entry_time, exit_time, side, stop_points, target_points, optional trail_start_points,
trail_points, breakeven_points). Output columns: entry_time, exit_time, side, entry_price,
exit_price, stop_points, exit_reason, points.
"""

import numpy as np
import pandas as pd
from numba import njit

_COLUMNS = [
    "entry_time", "exit_time", "side", "entry_price", "exit_price",
    "stop_points", "exit_reason", "points",
]  # fmt: skip
_REASONS = np.array(["stop", "target", "time", "end_of_data", "trail", "breakeven"])


@njit(cache=True)
def _q(x, pt):
    return np.rint(x / pt) * pt


@njit(cache=True)
def _trail(k, i, buy, h, lo, sp, pt, spx, trs, trl, be, best, ent, sk):
    """After bar i (no exit): update the best price, then tighten the stop for the next bar."""
    if buy:
        best[k] = max(best[k], h[i])
        gain = best[k] - ent[k]
    else:
        best[k] = min(best[k], _q(lo[i] + sp[i], pt))
        gain = ent[k] - best[k]
    sgn = 1.0 if buy else -1.0
    if (
        not np.isnan(be[k])
        and gain >= be[k] * pt - 1e-9
        and sgn * (ent[k] - spx[k]) > 0
    ):
        spx[k] = ent[k]
        sk[k] = 5
    if not np.isnan(trl[k]):
        start = 0.0 if np.isnan(trs[k]) else trs[k]
        new = _q(best[k] - sgn * trl[k] * pt, pt)
        if gain >= start * pt - 1e-9 and sgn * (new - spx[k]) > 0:
            spx[k] = new
            sk[k] = 4


@njit(cache=True)
def _hit(buy, o, h, lo, c, sp, pt, s, t, own):
    """(stop hit, target hit, by a gap at the open) for one bar or sub-bar; stop before target."""
    if buy:
        sh, th = lo <= s, h >= t
        sg, tg = o <= s, o >= t
    else:
        sh = _q(h + sp, pt) >= s
        th = _q(lo + sp, pt) <= t
        sg = _q(o + sp, pt) >= s
        tg = _q(o + sp, pt) <= t
    if own:  # a gap at the fill bar's own open is not a gap
        sg = tg = False
    if sh and th:
        if sg:
            th = False
        elif tg:
            sh = False
        elif (c > o) == buy:
            th = False
        else:
            sh = False
    return sh, th, tg if th else sg


@njit(cache=True)
def _run(
    o, h, lo, c, sp, pt, side, i0, xs, stop, tp, trs, trl, be, fo, fh, fl, fc, fsp, fb,
    jump,
):  # fmt: skip
    r = len(side)
    ex = np.zeros(r, np.int64)
    ep = np.zeros(r)
    xp = np.zeros(r)
    rs = np.zeros(r, np.int64)
    spx = np.zeros(1)
    best = np.zeros(1)
    ent = np.zeros(1)
    sk = np.zeros(1, np.int64)
    trs1 = np.zeros(1)
    trl1 = np.zeros(1)
    be1 = np.zeros(1)
    for k in range(r):
        buy = side[k] > 0
        i = i0[k]
        p = _q(o[i] + sp[i], pt) if buy else o[i]
        ep[k] = p
        stp = _q(p - stop[k] * pt if buy else p + stop[k] * pt, pt)
        tpx = np.nan
        if not np.isnan(tp[k]):
            tpx = _q(p + tp[k] * pt if buy else p - tp[k] * pt, pt)
        spx[0] = stp
        best[0] = ent[0] = p
        sk[0] = 0
        trs1[0], trl1[0], be1[0] = trs[k], trl[k], be[k]
        j = i  # the fill bar's own high/low count too (fx_sim does the same)
        while True:
            if j >= xs[k]:  # time exit (or last bar) at the bar's open
                ex[k] = xs[k]
                xp[k] = o[xs[k]] if buy else _q(o[xs[k]] + sp[xs[k]], pt)
                rs[k] = 2
                break
            sh, th, g = _hit(
                buy, o[j], h[j], lo[j], c[j], sp[j], pt, spx[0], tpx, j == i
            )
            if th or sh:
                gap = o[j] if buy else _q(o[j] + sp[j], pt)
                # finer data: the first sub-row inside this bar that hits decides
                for m in range(fb[j], fb[j + 1]):
                    s2, t2, g2 = _hit(
                        buy, fo[m], fh[m], fl[m], fc[m], fsp[m], pt, spx[0], tpx,
                        j == i and m == fb[j],
                    )  # fmt: skip
                    if s2 or t2:
                        sh, th, g = s2, t2, g2
                        gap = fo[m] if buy else _q(fo[m] + fsp[m], pt)
                        if not g2 and fh[m] - fl[m] > jump * pt + 1e-9:
                            # a crossing row wider than `jump` points hides a jump: its close
                            gap = fc[m] if buy else _q(fc[m] + fsp[m], pt)
                            lvl = tpx if t2 else spx[0]
                            g = gap > lvl if buy == t2 else gap < lvl  # beyond it
                        break
                ex[k] = j
                if th:
                    rs[k] = 1
                    xp[k] = gap if g else tpx
                else:
                    rs[k] = sk[0]
                    xp[k] = gap if g else spx[0]
                break
            if j > i:
                _trail(0, j, buy, h, lo, sp, pt, spx, trs1, trl1, be1, best, ent, sk)
            j += 1
    return ex, ep, xp, rs


def _prices(df, point):
    """(open, high, low, close, spread) arrays in price units on the point grid; ticks: bid, ask."""
    if "bid" in df:
        b = np.rint(df["bid"].to_numpy(float) / point) * point
        return b, b, b, b, np.rint(df["ask"].to_numpy(float) / point) * point - b
    o, h, lo, c = (
        np.rint(df[k].to_numpy(float) / point) * point
        for k in ("open", "high", "low", "close")
    )
    return o, h, lo, c, df["spread"].to_numpy(float) * point


def simulate(
    bars: pd.DataFrame,
    requests: pd.DataFrame,
    point: float,
    fine: pd.DataFrame | None = None,
    jump_points: float = np.inf,
) -> pd.DataFrame:
    """Trade list (fx_sim's columns) for market-entry requests; same drops and exit rules as fx_sim.

    `fine` (optional, time-sorted, index = time): ticks (bid, ask) or M1 bars (open, high, low,
    close, spread) that resolve the bars where a stop or target is hit (see the module notes).
    `jump_points` (default off): with M1 `fine`, a crossing sub-row wider than this many points
    fills at its close (see the module notes; Range Break 100: 300).
    """
    idx, n = bars.index, len(bars)
    o, h, lo, c, sp = _prices(bars, point)
    fine = bars.iloc[:0] if fine is None else fine
    fb = np.append(fine.index.searchsorted(idx), len(fine)).astype(np.int64)
    req = requests.reset_index(drop=True)
    i0 = idx.searchsorted(req["entry_time"]).astype(np.int64)
    ok = (req["entry_time"] >= idx[0]).to_numpy() & (i0 < n - 1)
    req, i0 = req[ok], i0[ok]
    xs = np.minimum(np.maximum(idx.searchsorted(req["exit_time"]), i0 + 1), n - 1)
    nan = np.full(len(req), np.nan)
    opt = [req[k].to_numpy(float) if k in req else nan for k in
           ("trail_start_points", "trail_points", "breakeven_points")]  # fmt: skip
    side = req["side"].to_numpy(float)
    ex, ep, xp, rs = _run(
        o, h, lo, c, sp, float(point), side, i0, xs.astype(np.int64),
        req["stop_points"].to_numpy(float), req["target_points"].to_numpy(float), *opt,
        *_prices(fine, point), fb, float(jump_points),
    )  # fmt: skip
    rs = np.where((rs == 2) & (req["exit_time"] > idx[-1]).to_numpy(), 3, rs)
    return pd.DataFrame(
        {
            "entry_time": idx[i0],
            "exit_time": idx[ex],
            "side": np.where(side > 0, 1, -1),
            "entry_price": ep,
            "exit_price": xp,
            "stop_points": req["stop_points"].to_numpy(),
            "exit_reason": _REASONS[rs],
            "points": np.round(side * (xp - ep) / point, 6),
        },
        columns=_COLUMNS,
    )
