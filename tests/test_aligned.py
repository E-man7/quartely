"""Aligned-quarter SSMT strategy (quarterly/aligned.py)."""
from __future__ import annotations

import dataclasses
from datetime import date

import pandas as pd

from quarterly.aligned import AlignedEngine, aligned_session
from quarterly.config import AlignedConfig, Pair, QuarterlyConfig, load_config
from quarterly.notify import entry_windows
from quarterly.signals import SHORT, Bar
from quarterly.timemodel import NY

DAY = date(2026, 11, 3)            # Tuesday


def ny(hhmm: str, day: date = DAY) -> pd.Timestamp:
    h, m = map(int, hhmm.split(":"))
    return pd.Timestamp(day.year, day.month, day.day, h, m, tz=NY)


def cfg(**kw) -> QuarterlyConfig:
    pairs = [Pair("QQQ", "SPY"), Pair("QQQ", "DIA"), Pair("SPY", "DIA")]
    return QuarterlyConfig(strategy="aligned", pairs=pairs, aligned=AlignedConfig(**kw))


def test_aligned_windows():
    assert aligned_session(ny("09:44")) == 0 and aligned_session(ny("09:45")) == 3
    assert aligned_session(ny("10:07")) == 3 and aligned_session(ny("10:08")) == 0
    assert aligned_session(ny("01:53")) == 2 and aligned_session(ny("01:52")) == 0
    assert aligned_session(ny("18:00", date(2026, 11, 2))) == 1
    assert aligned_session(ny("17:38")) == 4 and aligned_session(ny("17:37")) == 0


def minute(e, hhmm, q, s, d):
    """Feed one minute: q / s / d are (high, low, close) for QQQ / SPY / DIA (open = close)."""
    ts = ny(hhmm)
    bars = {sym: Bar(sym, ts, c, h, l, c, 1000) for sym, (h, l, c) in (("QQQ", q), ("SPY", s), ("DIA", d))}
    return e.on_minute(ts, bars)


def test_bearish_ssmt_in_ny_window_trades_all_three_at_1r():
    e = AlignedEngine(cfg())
    for t in ("09:30", "09:35", "09:44"):         # previous micro quarter (09:23-09:44)
        assert minute(e, t, (600, 598, 599), (700, 698, 699), (500, 498, 499)) == []
    # 09:45 (window): QQQ and SPY take their previous highs, DIA does not -> divergence, not yet confirmed
    assert [d for d in minute(e, "09:45", (601, 599, 600.5), (701, 699, 700.5), (499.5, 498.5, 499)) if d.action] == []
    # 09:46: both sweepers close back below the previous highs -> confirmed bearish SSMT, entry on the 09:47 bar
    decs = [d for d in minute(e, "09:46", (600.2, 599, 599.2), (700.2, 699, 699.2), (499.4, 498.6, 499)) if d.action]
    assert {d.symbol for d in decs} == {"QQQ", "SPY", "DIA"} and all(d.action == SHORT for d in decs)
    q = next(d for d in decs if d.symbol == "QQQ")
    assert q.stop == 601 and q.entry == 599.2 and abs(q.target - (599.2 - 1.8)) < 1e-9      # 1R
    # once per window
    assert not [d for d in minute(e, "09:50", (600, 599, 599.1), (700, 699, 699.1), (499, 498.5, 498.8)) if d.action]
    # exit at market from 10:19: the signal fires on the bar before (next bar opens 10:19)
    minute(e, "10:17", (599, 598, 598.5), (699, 698, 698.5), (499, 498, 498.5))
    assert e.exit_signal("QQQ", SHORT) is None
    minute(e, "10:18", (599, 598, 598.5), (699, 698, 698.5), (499, 498, 498.5))
    assert e.exit_signal("QQQ", SHORT) == "aligned exit by 10:19"


def test_pick_widest_stop_trades_one_market():
    e = AlignedEngine(cfg(pick="widest_stop"))
    for t in ("09:30", "09:35", "09:44"):
        minute(e, t, (600, 598, 599), (700, 698, 699), (500, 498, 499))
    minute(e, "09:45", (601, 599, 600.5), (701, 699, 700.5), (499.5, 498.5, 499))
    # stops: QQQ 1.8/599.2 = 0.30%, SPY 1.8/699.2 = 0.26%, DIA 0.5/499 = 0.10% -> QQQ only
    decs = [d for d in minute(e, "09:46", (600.2, 599, 599.2), (700.2, 699, 699.2), (499.4, 498.6, 499)) if d.action]
    assert [(d.symbol, d.action) for d in decs] == [("QQQ", SHORT)]
    assert e.exit_signal("SPY", SHORT) is None and "SPY" not in e.open_trades


def test_ssmt_outside_the_window_is_ignored():
    e = AlignedEngine(cfg())
    for t in ("10:10", "10:20", "10:29"):         # micro 10:08-10:29, previous for the 10:30 quarter
        minute(e, t, (600, 598, 599), (700, 698, 699), (500, 498, 499))
    minute(e, "10:31", (601, 599, 600.5), (701, 699, 700.5), (499.5, 498.5, 499))
    assert not [d for d in minute(e, "10:32", (600.2, 599, 599.2), (700.2, 699, 699.2), (499.4, 498.6, 499)) if d.action]


def test_all_three_sweeping_is_not_an_smt():
    e = AlignedEngine(cfg())
    for t in ("09:30", "09:44"):
        minute(e, t, (600, 598, 599), (700, 698, 699), (500, 498, 499))
    minute(e, "09:45", (601, 599, 600.5), (701, 699, 700.5), (501, 499, 500.5))
    assert not [d for d in minute(e, "09:46", (600.2, 599, 599.2), (700.2, 699, 699.2), (500.2, 499, 499.2)) if d.action]


def test_exit_times():
    e = AlignedEngine(cfg())
    assert e.exit_time(ny("09:47")) == ny("10:19")
    assert e.exit_time(ny("01:55")) == ny("09:28")                          # London: flat before nyopen
    assert e.exit_time(ny("18:05", date(2026, 11, 2))) == ny("09:28")       # Asia: next morning


def test_config_and_alert_windows():
    c = load_config()
    assert "aligned" in c.strategies and c.strategies.index("aligned") > c.strategies.index("silverbullet")
    assert c.aligned.target_rr == 1.0 and c.aligned.sessions == (3,) and c.aligned.pick == "widest_stop"
    ws = [w for w in entry_windows(c, DAY) if w.strategy == "aligned"]
    assert [(f"{w.start:%H:%M}", f"{w.end:%H:%M}") for w in ws] == [("09:45", "10:07")]
    london = dataclasses.replace(c, aligned=dataclasses.replace(c.aligned, sessions=(1, 2, 3)))
    got = [f"{w.start:%H:%M}" for w in entry_windows(london, DAY) if w.strategy == "aligned"]
    assert got == ["18:00", "01:53", "09:45"]
