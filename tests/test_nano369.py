"""Nano 3/6/9 strategy: quarter labels (as the chart indicator draws them), SSMT narrative, entries, exits."""
from __future__ import annotations

import dataclasses
from datetime import date

import pandas as pd
import pytest

from quarterly.backtest import Backtester
from quarterly.config import Nano369Config, Pair, QuarterlyConfig, load_config
from quarterly.data import iter_minutes
from quarterly.nano369 import Nano369Engine, digit_root, is369, labels, quarter_key
from quarterly.signals import LONG, Bar
from quarterly.timemodel import NY
from quarterly.triad import make_engine

DAY = date(2026, 7, 15)            # Wednesday


def ny(y, mo, d, h, mi) -> pd.Timestamp:
    return pd.Timestamp(y, mo, d, h, mi, tz=NY)


def test_labels_match_the_chart():
    # 26 Nov 2026 23:15 belongs to trading day Friday 27 Nov (day 0): micro 1-4-3, 90m 0-1-4 on the chart
    t = ny(2026, 11, 26, 23, 15)
    lab = labels(t)
    assert lab["micro"] == (1, 4, 3) and lab["90m"] == (0, 1, 4)
    assert digit_root(4 + 4 + 4) == 3 and is369((4, 4, 4)) and is369((1, 1, 4)) and not is369((0, 1, 1))
    # a nano quarter is 5.625 minutes: 18:00, 18:05:37.5, ... -> bars opening 18:00-18:05 are nano 1
    assert labels(ny(2026, 7, 14, 18, 5))["nano"] == (1, 1, 1)
    assert labels(ny(2026, 7, 14, 18, 6))["nano"] == (1, 1, 2)


def aligned_start(day=DAY, after=(10, 0)) -> pd.Timestamp:
    """First minute after `after` that opens a nano quarter labelled 3/6/9 on nano, micro and 90m."""
    t = ny(day.year, day.month, day.day, *after)
    while True:
        if quarter_key("nano", t) != quarter_key("nano", t - pd.Timedelta(minutes=1)) and \
                all(is369(v) for v in labels(t).values()):
            return t
        t += pd.Timedelta(minutes=1)


def cfg(**nano) -> QuarterlyConfig:
    return QuarterlyConfig(strategy="nano369", pairs=[Pair("AAA", "BBB")],
                           nano369=Nano369Config(symbol="AAA", partner="BBB", **{"avoid": (), **nano}))


def frame(start: pd.Timestamp, sweep: bool = True, minutes_after: int = 40) -> pd.DataFrame:
    """Flat bars from 09:00; with `sweep`, AAA takes the previous micro low 3 minutes before `start` and closes
    back above it while BBB does not: a confirmed bullish micro SSMT."""
    rows = []
    t = start.normalize() + pd.Timedelta(hours=9)
    while t < start + pd.Timedelta(minutes=minutes_after):
        lo = 99.5 if sweep and t == start - pd.Timedelta(minutes=3) else 99.9
        rows.append(Bar("AAA", t, 100.0, 100.1, lo, 100.0))
        rows.append(Bar("BBB", t, 50.0, 50.05, 49.95, 50.0))
        t += pd.Timedelta(minutes=1)
    return pd.DataFrame([dataclasses.asdict(b) for b in rows]).sort_values(["ts", "symbol"]).reset_index(drop=True)


def test_long_at_the_aligned_nano_quarter_after_a_bullish_micro_ssmt():
    start = aligned_start()
    e = Nano369Engine(cfg(), verbose=False)
    taken = []
    exit_at = None
    for ts, minute in iter_minutes(frame(start)):
        taken += [d for d in e.on_minute(ts, minute) if d.action]
        if taken and exit_at is None and e.exit_signal("AAA", LONG):
            exit_at = ts + pd.Timedelta(minutes=1)
    # the SSMT stays fresh for two micro quarters: the next aligned nano quarter (stop at its own previous
    # nano low) is a second trade when not already in a position
    assert len(taken) == 2 and taken[1].stop == pytest.approx(99.9)
    d = taken[0]
    assert d.action == LONG and d.ts == start - pd.Timedelta(minutes=1)      # decided at the previous bar's close
    assert d.stop == pytest.approx(99.5) and d.risk_per_share == pytest.approx(0.5)
    # exit at the first minute of the next micro quarter
    assert exit_at is not None and quarter_key("micro", exit_at) != quarter_key("micro", start)
    assert quarter_key("micro", exit_at - pd.Timedelta(minutes=1)) == quarter_key("micro", start)


def test_no_trade_without_ssmt_or_outside_hours_or_alignment():
    start = aligned_start()
    e = Nano369Engine(cfg(), verbose=False)
    assert not [d for ts, m in iter_minutes(frame(start, sweep=False)) for d in e.on_minute(ts, m) if d.action]
    e = Nano369Engine(cfg(entry_start=(9, 30), entry_end=(10, 0)), verbose=False)
    assert not [d for ts, m in iter_minutes(frame(start)) for d in e.on_minute(ts, m) if d.action]
    e = Nano369Engine(cfg(allow_longs=False), verbose=False)
    assert not [d for ts, m in iter_minutes(frame(start)) for d in e.on_minute(ts, m) if d.action]


def test_backtest_exits_at_the_micro_quarter_end():
    start = aligned_start()
    bt = Backtester(cfg(), 100_000.0)
    trades = bt.run(frame(start))
    assert len(trades) == 1
    t = trades[0]
    assert t.side == LONG and t.entry_ts == start and t.exit_reason == "opt_out"
    assert quarter_key("micro", t.exit_ts) != quarter_key("micro", start)


def test_config_and_factory():
    c = load_config(env={})
    assert "nano369" not in c.strategies                                        # off since 2026-12-17
    assert c.nano369.risk_pct == 0.25 and c.nano369.max_leverage == 0.5
    assert c.nano369.align == ("nano", "micro", "90m") and c.nano369.entry_start == (9, 30)
    assert isinstance(make_engine(dataclasses.replace(c, strategy="nano369", strategies=("nano369",))), Nano369Engine)
    with pytest.raises(ValueError):
        Nano369Config(align=("weekly",))
    with pytest.raises(ValueError):
        Nano369Config(entry_start=None)


def test_stays_out_of_the_silverbullet_and_nyopen_windows():
    # the 14:15 trade would be open until the micro quarter ends at 14:37:30, inside the 14:20 macro window
    start = aligned_start()
    assert start.hour == 14 and start.minute == 15
    from quarterly.config import SilverBulletConfig
    c = dataclasses.replace(cfg(avoid=("silverbullet",)), silverbullet=SilverBulletConfig(sessions=((10, 0), (14, 0))))
    e = Nano369Engine(c, verbose=False)
    decs = [d for ts, m in iter_minutes(frame(start)) for d in e.on_minute(ts, m)]
    assert not [d for d in decs if d.action]
    assert any("another strategy's entry window" in " ".join(d.reasons) for d in decs)
    # nyopen at 09:30: a trade from 09:28 to 09:37 is refused, one at 09:50 is not
    e = Nano369Engine(cfg(avoid=("nyopen",)), verbose=False)
    e._new_day(DAY)
    assert e.clashes(ny(2026, 7, 15, 9, 28)) and not e.clashes(ny(2026, 7, 15, 9, 50))   # default nyopen: 09:30 + 09:45


def test_own_sizing_leaves_the_other_strategies_untouched():
    from quarterly.execution import sizing
    c = load_config(env={})
    assert sizing(dataclasses.replace(c, strategy="nano369", strategies=("nano369",))) == (0.25, 0.5)
    for s in ("nyopen", "silverbullet"):
        assert sizing(dataclasses.replace(c, strategy=s, strategies=(s,))) == (c.risk_pct, c.max_leverage)


def test_runs_beside_nyopen_and_silverbullet():
    from quarterly.multi import MultiEngine
    c = load_config(env={})
    c = dataclasses.replace(c, strategies=c.strategies + ("nano369",))        # last: the others win a same-minute clash
    m = make_engine(c, verbose=False)
    assert isinstance(m, MultiEngine) and list(m.engines) == ["nyopen", "silverbullet", "aligned", "pmsb", "ssmt945", "nano369"]
    assert isinstance(m.engines["nano369"], Nano369Engine)
