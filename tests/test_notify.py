"""Trade alerts and the dashboard status file (quarterly/notify.py, quarterly/dashboard.py)."""
from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

from quarterly.config import NotificationsConfig, load_config
from quarterly.live import QuarterlyBot
from quarterly.notify import Notifier, Window, entry_windows

from test_quarterly import DAY, StubBars, broker_settings, cfg, ny, scenario  # noqa: F401


def notifier(tmp_path, **kw) -> Notifier:
    nc = NotificationsConfig(status_file=str(tmp_path / "status.json"), events_file=str(tmp_path / "events.jsonl"),
                             desktop=False, **kw)
    return Notifier(nc)


@pytest.fixture
def live_cfg():
    return load_config()       # config/quarterly.yaml: nyopen, silverbullet, aligned


@pytest.fixture
def nano_cfg(live_cfg):
    """The live config with nano369 switched back on (off since 2026-12-17)."""
    return dataclasses.replace(live_cfg, strategies=live_cfg.strategies + ("nano369",))


def test_live_config_has_no_nano_windows(live_cfg):
    assert not [w for w in entry_windows(live_cfg, DAY) if w.strategy == "nano369"]


def test_entry_windows_match_strategy_times(nano_cfg):
    ws = entry_windows(nano_cfg, DAY)
    by = {s: [w for w in ws if w.strategy == s] for s in ("nyopen", "silverbullet", "nano369")}
    assert [(w.start, w.end) for w in by["nyopen"]] == [(ny(DAY, "09:30"), ny(DAY, "09:30"))]
    # bars closing in (S+20, S+40] and (S+50, S+70]: first possible order on the bar closing at S+21
    assert [(f"{w.start:%H:%M}", f"{w.end:%H:%M}") for w in by["silverbullet"]] == [
        ("10:21", "10:40"), ("10:51", "11:10"), ("14:21", "14:40"), ("14:51", "15:10")]
    nano = by["nano369"]
    assert nano and all(ny(DAY, "09:30") <= w.start < ny(DAY, "15:45") for w in nano)
    # nano369 stays out of the other strategies' windows
    assert not any(ny(DAY, "09:26") <= w.start <= ny(DAY, "09:32") for w in nano)
    assert ws == sorted(ws, key=lambda w: (w.start, w.strategy))


def test_nano_windows_are_the_quarters_nano369_would_judge(nano_cfg):
    """Every quarter the engine says is in hours, clash-free and 3/6/9 is a window, and nothing else."""
    from quarterly.multi import sub_config
    from quarterly.nano369 import Nano369Engine, is369, labels, quarter_key

    eng = Nano369Engine(sub_config(nano_cfg, "nano369"), verbose=False)
    expect, ts = [], ny(DAY, "09:00")
    while ts < ny(DAY, "16:00"):
        if quarter_key("nano", ts) != quarter_key("nano", ts - pd.Timedelta(minutes=1)) and eng.in_hours(ts) \
                and not eng.clashes(ts) and all(is369(labels(ts)[lv]) for lv in nano_cfg.nano369.align):
            expect.append(ts)
        ts += pd.Timedelta(minutes=1)
    assert [w.start for w in entry_windows(nano_cfg, DAY) if w.strategy == "nano369"] == expect


def test_heads_up_once_per_lead(tmp_path, live_cfg):
    n = notifier(tmp_path, heads_up=("nyopen",))
    at = lambda hhmm, s=5: ny(DAY, hhmm) + pd.Timedelta(seconds=s)    # noqa: E731 (the loop wakes at :05)
    assert n.heads_up(live_cfg, DAY, at("09:20")) == []
    first = n.heads_up(live_cfg, DAY, at("09:25"))
    assert len(first) == 1 and "in 5 min" in first[0]["title"]
    assert n.heads_up(live_cfg, DAY, at("09:26")) == []                    # same lead: once
    last = n.heads_up(live_cfg, DAY, at("09:29"))
    assert len(last) == 1 and "in 1 min" in last[0]["title"]
    assert n.heads_up(live_cfg, DAY, at("09:30")) == []                    # window started


def test_heads_up_late_start_sends_only_the_nearest(tmp_path, live_cfg):
    n = notifier(tmp_path, heads_up=("nyopen",))
    sent = n.heads_up(live_cfg, DAY, ny(DAY, "09:29") + pd.Timedelta(seconds=5))
    assert len(sent) == 1 and "in 1 min" in sent[0]["title"]


def test_nano_heads_up_needs_a_fresh_ssmt(tmp_path, nano_cfg):
    from types import SimpleNamespace

    live_cfg = nano_cfg
    w = next(w for w in entry_windows(live_cfg, DAY) if w.strategy == "nano369")
    before = w.start - pd.Timedelta(minutes=1) + pd.Timedelta(seconds=5)
    sub = SimpleNamespace(narr=SimpleNamespace(last_event=None), nc=live_cfg.nano369)
    engine = SimpleNamespace(engines={"nano369": sub})
    n = notifier(tmp_path, heads_up=("nano369",))
    assert n.heads_up(live_cfg, DAY, before, engine) == []
    n = notifier(tmp_path, heads_up=("nano369",))
    sub.narr.last_event = (w.start - pd.Timedelta(minutes=10), -1)
    sent = n.heads_up(live_cfg, DAY, before, engine)
    assert len(sent) == 1 and "SELL bias" in sent[0]["message"]


def test_events_persist_and_survive_restart(tmp_path):
    n = notifier(tmp_path)
    n.event("heads_up", "a", "b", ny(DAY, "09:25"))
    n.event("entering", "c", "d", ny(DAY, "09:30"))
    again = notifier(tmp_path)
    assert [e["id"] for e in again.events] == [1, 2]
    assert again.event("filled", "e", "f", ny(DAY, "09:30"))["id"] == 3


def test_disabled_notifier_is_silent(tmp_path):
    n = Notifier.disabled()
    assert n.event("entering", "x", "y") is None and n.heads_up(load_config(), DAY, ny(DAY, "09:29")) == []
    n.write_status({"a": 1})


def _client(broker_settings):
    from types import SimpleNamespace

    from broker.alpaca_client import AlpacaClient
    from test_broker import CREDS, FakeTradingClient

    fake = FakeTradingClient(price=101.9)
    fake.get_asset = lambda s: SimpleNamespace(tradable=True, shortable=True, easy_to_borrow=True, fractionable=True)
    return AlpacaClient(broker_settings, CREDS, client_factory=lambda: fake), fake


def test_live_alerts_before_the_order_and_trades_unchanged(broker_settings, tmp_path):
    """The 'entering' alert is recorded before the order is sent; the order itself is what it was without alerts."""
    orders = {}
    for alerts in (False, True):
        client, fake = _client(broker_settings)
        n = notifier(tmp_path / str(alerts)) if alerts else None
        seen_at_alert = []
        if n:
            real = n.event
            n.event = lambda kind, *a, **k: (seen_at_alert.append((kind, len(fake.submitted))), real(kind, *a, **k))[1]
        now = [ny(DAY, "10:49") + pd.Timedelta(seconds=30)]
        bot = QuarterlyBot(cfg(), {}, client=client, bars=StubBars(scenario()), now_fn=lambda: now[0], notifier=n)
        bot.connect()
        bot.rebuild()
        now[0] = ny(DAY, "10:50") + pd.Timedelta(seconds=5)
        assert bot.step() == 1
        bot.tick_notifications()
        orders[alerts] = [(r.symbol, r.qty, str(r.side), r.client_order_id, r.take_profit.limit_price,
                           r.stop_loss.stop_price) for r in fake.submitted]
        if n:
            assert seen_at_alert[:2] == [("entering", 0), ("filled", 1)]
            status = json.loads((tmp_path / "True" / "status.json").read_text())
            assert status["mode"] == "PAPER" and [e["kind"] for e in status["events"]] == ["entering", "filled"]
            assert "SELL AAA now" in status["events"][0]["title"]
    assert orders[True] == orders[False] and len(orders[True]) == 1


def test_dashboard_snapshot_reads_bot_files(tmp_path):
    from quarterly.dashboard import snapshot

    n = notifier(tmp_path)
    n.event("heads_up", "NY open 09:30 in 1 min", "x", ny(DAY, "09:29"))
    n.write_status({"mode": "PAPER", "windows": [Window("nyopen", ny(DAY, "09:30"), ny(DAY, "09:30"), "NY").as_dict()]})
    snap = snapshot(n.nc)
    assert snap["status"]["mode"] == "PAPER" and "events" not in snap["status"]
    assert [e["title"] for e in snap["events"]] == ["NY open 09:30 in 1 min"]


def test_notifications_config_validation():
    with pytest.raises(ValueError):
        NotificationsConfig(lead_minutes=(0,))
    with pytest.raises(ValueError):
        NotificationsConfig(heads_up=("nope",))
    assert dataclasses.replace(NotificationsConfig(), lead_minutes=(3,)).lead_minutes == (3,)
