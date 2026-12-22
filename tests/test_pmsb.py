"""PM silver bullet with QQQ / SPY SMT (quarterly/pmsb.py)."""
from __future__ import annotations

from datetime import date

import pandas as pd

from quarterly.config import Pair, PmsbConfig, QuarterlyConfig
from quarterly.execution import PREFIXES, sizing
from quarterly.notify import entry_windows
from quarterly.pmsb import PmsbEngine
from quarterly.signals import LONG, SHORT, Bar
from quarterly.timemodel import NY
from quarterly.triad import make_engine

DAY = date(2026, 11, 3)            # Tuesday


def ny(hhmm: str, day: date = DAY) -> pd.Timestamp:
    h, m = map(int, hhmm.split(":"))
    return pd.Timestamp(day.year, day.month, day.day, h, m, tz=NY)


def cfg(**kw) -> QuarterlyConfig:
    pairs = [Pair("QQQ", "SPY"), Pair("QQQ", "DIA"), Pair("SPY", "DIA")]
    return QuarterlyConfig(strategy="pmsb", pairs=pairs, pmsb=PmsbConfig(**kw))


def minute(e, hhmm, q, s, day=DAY):
    """Feed one minute: q / s are (high, low, close) for QQQ / SPY (open = close)."""
    ts = ny(hhmm, day)
    bars = {sym: Bar(sym, ts, c, h, l, c, 1000) for sym, (h, l, c) in (("QQQ", q), ("SPY", s))}
    return [d for d in e.on_minute(ts, bars) if d.action]


def lunch(e, day=DAY):
    """12:00-13:29 range: QQQ 598-602, SPY 698-702; quiet bars 13:30-13:59."""
    for t in ("12:00", "12:45", "13:29"):
        assert minute(e, t, (602, 598, 600), (702, 698, 700), day) == []
    for t in ("13:55", "13:56", "13:57", "13:58", "13:59"):
        assert minute(e, t, (600.5, 599.5, 600), (700.5, 699.5, 700), day) == []


def test_bearish_smt_mss_shorts_qqq_to_the_range_low():
    e = PmsbEngine(cfg())
    lunch(e)
    # 14:00-14:01: QQQ rises above its 602 range high, SPY stays below 702 -> bearish SMT, no MSS yet
    assert minute(e, "14:00", (601.5, 600.2, 601.4), (701.2, 700.2, 701.1)) == []
    assert minute(e, "14:01", (602.6, 601.3, 602.4), (701.6, 701.0, 701.5)) == []
    # 14:02: close above the lowest low of the 5 bars before the 14:01 high (599.5): no MSS
    assert minute(e, "14:02", (602.4, 600.0, 600.1), (701.5, 700.0, 700.1)) == []
    # 14:03: QQQ closes below 599.5 -> MSS: short QQQ, stop at its window high, target its range low
    decs = minute(e, "14:03", (600.1, 599.0, 599.2), (700.1, 699.0, 699.2))
    assert len(decs) == 1
    d = decs[0]
    assert d.symbol == "QQQ" and d.action == SHORT and d.stop == 602.6 and d.target == 598 and d.entry == 599.2
    assert abs(d.risk_per_share - 3.4) < 1e-9
    # one signal a day
    assert minute(e, "14:30", (603, 597, 597.5), (703, 697, 697.5)) == []


def test_both_markets_sweep_is_no_smt():
    e = PmsbEngine(cfg())
    lunch(e)
    minute(e, "14:00", (602.6, 600, 602.4), (702.6, 700, 702.4))      # both take their highs
    assert minute(e, "14:01", (600, 599, 599.2), (700, 699, 699.2)) == []


def test_bullish_smt_on_spy_sweep_buys_qqq():
    e = PmsbEngine(cfg())
    lunch(e)
    for t in ("14:05", "14:06", "14:07", "14:08", "14:09"):
        assert minute(e, t, (600.5, 599.5, 600), (700.5, 699.5, 700)) == []
    # SPY takes its 698 low, QQQ holds above 598: bullish SMT led by SPY; MSS when SPY closes above 700.5
    assert minute(e, "14:10", (599.8, 598.6, 598.8), (699.5, 697.5, 697.8)) == []
    decs = minute(e, "14:11", (600.8, 599.0, 600.7), (700.8, 698.5, 700.7))
    assert len(decs) == 1 and decs[0].action == LONG and decs[0].symbol == "QQQ"
    assert decs[0].stop == 598.6 and decs[0].target == 602


def test_sweep_before_the_window_does_not_count_and_no_trade_outside_it():
    e = PmsbEngine(cfg())
    lunch(e)
    minute(e, "15:00", (603, 600, 602.8), (701, 700, 700.5))
    assert minute(e, "15:01", (601, 599, 599.1), (700, 699, 699.1)) == []


def test_target_already_reached_is_not_traded():
    e = PmsbEngine(cfg())
    lunch(e)
    minute(e, "14:00", (602.6, 600, 602.4), (701, 700, 700.5))
    assert minute(e, "14:01", (600, 597, 597.5), (700, 699, 699.1)) == []


def test_wiring():
    c = cfg()
    assert isinstance(make_engine(c, verbose=False), PmsbEngine)
    assert PREFIXES["pmsb"] == "qtpm" and sizing(c) == (1.0, 4.0)
    ws = [w for w in entry_windows(QuarterlyConfig(strategy="pmsb", strategies=("pmsb",)), DAY) if w.strategy == "pmsb"]
    assert [(f"{w.start:%H:%M}", f"{w.end:%H:%M}") for w in ws] == [("14:01", "15:00")]
