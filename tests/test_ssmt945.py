"""09:45 micro SSMT across QQQ / SPY / DIA, reclaim, trades SPY (quarterly/ssmt945.py)."""
from __future__ import annotations

from datetime import date

import pandas as pd

from quarterly.config import Pair, QuarterlyConfig, Ssmt945Config
from quarterly.execution import PREFIXES, sizing
from quarterly.notify import entry_windows
from quarterly.signals import LONG, SHORT, Bar
from quarterly.ssmt945 import Ssmt945Engine
from quarterly.timemodel import NY
from quarterly.triad import make_engine

DAY = date(2026, 11, 3)            # Tuesday
QUIET = {"QQQ": (600.5, 599.5, 600), "SPY": (700.5, 699.5, 700), "DIA": (500.5, 499.5, 500)}


def ny(hhmm: str, day: date = DAY) -> pd.Timestamp:
    h, m = map(int, hhmm.split(":"))
    return pd.Timestamp(day.year, day.month, day.day, h, m, tz=NY)


def cfg(**kw) -> QuarterlyConfig:
    pairs = [Pair("QQQ", "SPY"), Pair("QQQ", "DIA"), Pair("SPY", "DIA")]
    return QuarterlyConfig(strategy="ssmt945", pairs=pairs, ssmt945=Ssmt945Config(**kw))


def minute(e, hhmm, **hlc):
    """Feed one minute: QQQ / SPY / DIA = (high, low, close), open = close; omitted symbols get a quiet bar,
    None leaves the symbol out of the minute."""
    ts = ny(hhmm)
    bars = {}
    for sym in ("QQQ", "SPY", "DIA"):
        v = hlc.get(sym, QUIET[sym])
        if v is not None:
            h, l, c = v
            bars[sym] = Bar(sym, ts, c, h, l, c, 1000)
    return [d for d in e.on_minute(ts, bars) if d.action]


def setup_day(e, spy_tdo=690.0):
    """00:00 bar (SPY True Day Open = spy_tdo), then the 09:23-09:44 micro quarter: QQQ 598-602, SPY 698-702,
    DIA 498-502."""
    ts = ny("00:00")
    e.on_minute(ts, {"QQQ": Bar("QQQ", ts, 590, 590, 590, 590), "SPY": Bar("SPY", ts, spy_tdo, spy_tdo, spy_tdo, spy_tdo),
                     "DIA": Bar("DIA", ts, 490, 490, 490, 490)})
    for t in ("09:23", "09:30", "09:44"):
        assert minute(e, t, QQQ=(602, 598, 600), SPY=(702, 698, 700), DIA=(502, 498, 500)) == []


def test_bearish_ssmt_reclaim_shorts_spy_at_4r():
    e = Ssmt945Engine(cfg())
    setup_day(e)
    # 09:45: QQQ takes its 602 high and closes above it; SPY / DIA do not -> SMT, not reclaimed yet
    assert minute(e, "09:45", QQQ=(602.5, 600.5, 602.3), SPY=(701.5, 700.5, 701.2)) == []
    # 09:46: QQQ closes back below 602 -> short SPY, stop at SPY's window high, target 4R
    decs = minute(e, "09:46", QQQ=(602.4, 601.0, 601.5), SPY=(701.2, 700.8, 701.0))
    assert len(decs) == 1
    d = decs[0]
    assert d.symbol == "SPY" and d.action == SHORT and d.entry == 701.0 and d.stop == 701.5
    assert abs(d.risk_per_share - 0.5) < 1e-9 and d.target == 699.0
    # one signal a day
    assert minute(e, "09:50", QQQ=(603, 597, 597.5), SPY=(703, 697, 697.5), DIA=(503, 497, 497.5)) == []


def test_short_needs_premium_over_the_true_day_open():
    e = Ssmt945Engine(cfg())
    setup_day(e, spy_tdo=705.0)                           # SPY trades below its TDO: no sells
    minute(e, "09:45", QQQ=(602.5, 600.5, 602.3), SPY=(701.5, 700.5, 701.2))
    assert minute(e, "09:46", QQQ=(602.4, 601.0, 601.5), SPY=(701.2, 700.8, 701.0)) == []
    assert e.done                                         # the day's signal was used
    e2 = Ssmt945Engine(cfg(premium="none"))
    setup_day(e2, spy_tdo=705.0)
    minute(e2, "09:45", QQQ=(602.5, 600.5, 602.3), SPY=(701.5, 700.5, 701.2))
    assert len(minute(e2, "09:46", QQQ=(602.4, 601.0, 601.5), SPY=(701.2, 700.8, 701.0))) == 1


def test_all_three_sweeping_is_no_smt():
    e = Ssmt945Engine(cfg())
    setup_day(e)
    assert minute(e, "09:45", QQQ=(602.5, 600, 601), SPY=(702.5, 700, 701), DIA=(502.5, 500, 501)) == []


def test_bullish_same_bar_reclaim_by_dia_buys_spy():
    e = Ssmt945Engine(cfg(), verbose=False)
    setup_day(e, spy_tdo=710.0)                           # SPY below its TDO: buys allowed
    # DIA wicks below its 498 low and closes back above it on the same bar -> buy SPY, stop at SPY's window low
    decs = minute(e, "09:47", DIA=(499.0, 497.5, 498.6), SPY=(700.2, 699.0, 700.0))
    assert len(decs) == 1 and decs[0].action == LONG and decs[0].symbol == "SPY"
    assert decs[0].stop == 699.0 and decs[0].target == 704.0


def test_missing_sweeper_bar_uses_its_last_close():
    e = Ssmt945Engine(cfg())
    setup_day(e)
    assert minute(e, "09:45", DIA=(502.5, 501, 502.4)) == []       # DIA above 502, not reclaimed
    assert minute(e, "09:46", DIA=None) == []                       # no DIA print: still 502.4
    assert len(minute(e, "09:47", DIA=(502.3, 501.0, 501.2))) == 1


def test_no_trade_outside_the_window():
    e = Ssmt945Engine(cfg())
    setup_day(e)
    minute(e, "10:08", QQQ=(602.5, 600.5, 602.3))
    assert minute(e, "10:09", QQQ=(602.4, 601.0, 601.5)) == []


def test_wiring():
    c = cfg()
    assert isinstance(make_engine(c, verbose=False), Ssmt945Engine)
    assert PREFIXES["ssmt945"] == "qtms" and sizing(c) == (1.0, 4.0)
    q = QuarterlyConfig(strategy="ssmt945", strategies=("ssmt945",))
    ws = [w for w in entry_windows(q, DAY) if w.strategy == "ssmt945"]
    assert [(f"{w.start:%H:%M}", f"{w.end:%H:%M}") for w in ws] == [("09:46", "10:08")]
