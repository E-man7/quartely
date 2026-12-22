"""Trade alerts for the live quarterly bot, and the status file the dashboard reads.

Read-only with respect to trading: the live loop calls these hooks around what it
already does, every hook swallows its own errors, and nothing here can change a
decision, an order or its timing beyond a few milliseconds.

Alerts (each one is also an event on the dashboard):
    heads_up   `lead_minutes` before an entry window opens (nyopen 09:30, a silver bullet
               macro window, a nano 3/6/9 quarter that has a fresh SSMT behind it)
    entering   an entry decision, just before its order is sent
    filled / skipped / rejected / dry_run   what became of that order
    exit       opt-out, backup stop, flatten time
    error      the live step failed (data feed / broker), at most once every 15 minutes

Delivery: macOS notification centre (osascript, non-blocking), optional webhook
(ALERT_WEBHOOK_URL, in a background thread), and the events file + status file
that `python -m quarterly dashboard` serves to the browser.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd

from config import PROJECT_ROOT
from monitoring.logger import get_logger
from quarterly.config import NotificationsConfig, QuarterlyConfig
from quarterly.timemodel import clock, to_ny

log = get_logger(__name__)

MINUTE = pd.Timedelta(minutes=1)
MAX_EVENTS = 300
ERROR_EVERY = pd.Timedelta(minutes=15)
LEVEL = {"heads_up": "info", "entering": "trade", "filled": "trade", "dry_run": "trade", "skipped": "warn",
         "rejected": "bad", "exit": "warn", "error": "bad", "online": "info", "offline": "info"}


@dataclass(frozen=True)
class Window:
    """When a strategy may enter. The order goes out a few seconds after `start` at the earliest."""
    strategy: str
    start: pd.Timestamp
    end: pd.Timestamp                    # last minute an order can go out
    label: str

    def as_dict(self) -> Dict[str, Any]:
        return {"strategy": self.strategy, "start": self.start.isoformat(), "end": self.end.isoformat(),
                "label": self.label}


def entry_windows(cfg: QuarterlyConfig, day: date) -> List[Window]:
    """Every window today in which one of the running strategies can send an entry order, by start time."""
    out: List[Window] = []
    if "nyopen" in cfg.strategies:
        for t in cfg.nyopen.entry_times:     # judged on the bar closing at t
            at = clock(day, t)
            out.append(Window("nyopen", at, at, f"NY open {at:%H:%M}"))
    if "silverbullet" in cfg.strategies:
        sc = cfg.silverbullet
        for s in sc.sessions:                # bars closing inside (S+a, S+b]
            for a, b in sc.macros:
                st, en = clock(day, s) + pd.Timedelta(minutes=a), clock(day, s) + pd.Timedelta(minutes=b)
                out.append(Window("silverbullet", st + MINUTE, en, f"Silver bullet {st:%H:%M}-{en:%H:%M}"))
    if "nano369" in cfg.strategies:
        out += nano_windows(cfg, day)
    if "aligned" in cfg.strategies:
        out += aligned_windows(cfg, day)
    if "pmsb" in cfg.strategies and day.weekday() < 5:
        pc = cfg.pmsb                        # signals on bars opening in the window, entries a minute later
        st, en = clock(day, pc.window_start) + MINUTE, clock(day, pc.window_end)
        out.append(Window("pmsb", st, en, f"PM silver bullet SMT {st - MINUTE:%H:%M}-{en:%H:%M} ({pc.trade})"))
    if "ssmt945" in cfg.strategies and day.weekday() < 5:
        sc = cfg.ssmt945                     # signals on bars opening in the window, entries a minute later
        st, en = clock(day, sc.window_start) + MINUTE, clock(day, sc.window_end)
        out.append(Window("ssmt945", st, en, f"09:45 micro SSMT {st - MINUTE:%H:%M}-{en:%H:%M} ({sc.trade})"))
    return sorted(out, key=lambda w: (w.start, w.strategy))


def nano_windows(cfg: QuarterlyConfig, day: date) -> List[Window]:
    """nano369 quarter opens that are 3/6/9 on every `align` cycle, in hours and clear of the other strategies."""
    from quarterly.multi import sub_config
    from quarterly.nano369 import Nano369Engine, is369, labels, quarter_key

    eng = Nano369Engine(sub_config(cfg, "nano369"), verbose=False)
    nc = cfg.nano369
    if day.weekday() >= 5:
        return []
    out, ts = [], clock(day, (0, 0)) - pd.Timedelta(hours=6)          # 18:00 the evening before
    end = ts + pd.Timedelta(days=1)
    prev = quarter_key("nano", ts - MINUTE)
    while ts < end:
        key = quarter_key("nano", ts)
        if key != prev and eng.in_hours(ts) and not eng.clashes(ts):
            lab = labels(ts)
            if all(is369(lab[lv]) for lv in nc.align):
                out.append(Window("nano369", ts, ts, f"Nano 3/6/9 {ts:%H:%M} ({nc.symbol})"))
        prev, ts = key, ts + MINUTE
    return out


def aligned_windows(cfg: QuarterlyConfig, day: date) -> List[Window]:
    """The aligned quarter (session = 90m = micro number) of each enabled session: entry bars inside it."""
    from quarterly.aligned import SESSION_NAMES, aligned_session

    if day.weekday() >= 5:
        return []
    out, ts = [], clock(day, (0, 0)) - pd.Timedelta(hours=6)          # 18:00 the evening before
    end, first = ts + pd.Timedelta(days=1), None
    while ts <= end:
        s = aligned_session(ts) if ts < end else 0
        if s and first is None:
            first = (ts, s)
        elif not s and first is not None:
            st, n = first
            if n in cfg.aligned.sessions:
                out.append(Window("aligned", st, ts - MINUTE,
                                  f"Aligned {n}-{n}-{n} {SESSION_NAMES[n]} {st:%H:%M}-{ts - MINUTE:%H:%M}"))
            first = None
        ts += MINUTE
    return out


def nano_bias(engine, start: pd.Timestamp) -> Optional[str]:
    """BUY / SELL when nano369's narrative SSMT would still be fresh at `start`, else None."""
    try:
        sub = engine.engines["nano369"] if hasattr(engine, "engines") else engine
        from quarterly.nano369 import LENGTH

        ev = sub.narr.last_event
        if ev is None:
            return None
        fresh = pd.Timedelta(minutes=LENGTH[sub.nc.narrative] * sub.nc.fresh_quarters)
        return ("BUY" if ev[1] == 1 else "SELL") if start - ev[0] <= fresh else None
    except Exception:
        return None


def _path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Notifier:
    """Sends alerts and keeps the dashboard's status file. Never raises."""

    def __init__(self, nc: Optional[NotificationsConfig] = None, credentials: Optional[Dict] = None,
                 write_files: bool = True, deliver: bool = True):
        self.nc = nc or NotificationsConfig()
        self.enabled = self.nc.enabled
        self.deliver = deliver and self.enabled
        self.webhook_url = ((credentials or {}).get("webhook") or {}).get("url") if self.nc.webhook else None
        self.status_file = _path(self.nc.status_file) if write_files else None
        self.events_file = _path(self.nc.events_file) if write_files else None
        self.events: Deque[Dict[str, Any]] = deque(maxlen=MAX_EVENTS)
        self._seq = 0
        self._sent_heads_up: set = set()
        self._last_error: Optional[pd.Timestamp] = None
        self._windows: Tuple[Optional[date], List[Window]] = (None, [])
        self._osascript = shutil.which("osascript") if sys.platform == "darwin" else None
        self._load_events()

    @classmethod
    def disabled(cls) -> "Notifier":
        return cls(NotificationsConfig(enabled=False), write_files=False)

    # ------------------------------------------------------------- events
    def _load_events(self) -> None:
        if not self.events_file or not self.events_file.exists():
            return
        try:
            lines = self.events_file.read_text().splitlines()
            if len(lines) > 2 * MAX_EVENTS:          # keep the file short: the dashboard re-reads it every 2 s
                lines = lines[-MAX_EVENTS:]
                self.events_file.write_text("\n".join(lines) + "\n")
            for line in lines[-MAX_EVENTS:]:
                ev = json.loads(line)
                self.events.append(ev)
                self._seq = max(self._seq, int(ev.get("id", 0)))
        except Exception as exc:
            log.warning("could not read the events file", extra={"error": str(exc)})

    def event(self, kind: str, title: str, message: str, now: Optional[pd.Timestamp] = None,
              details: Optional[Dict[str, Any]] = None, alert: bool = True) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            now = to_ny(now if now is not None else pd.Timestamp.now(tz="UTC"))
            self._seq += 1
            ev = {"id": self._seq, "ts": now.isoformat(), "kind": kind, "level": LEVEL.get(kind, "info"),
                  "title": title, "message": message, "alert": alert, "details": details or {}}
            self.events.append(ev)
            log.warning("notification", extra={"kind": kind, "title": title, "alert_msg": message})
            if self.events_file:
                self.events_file.parent.mkdir(parents=True, exist_ok=True)
                with self.events_file.open("a") as f:
                    f.write(json.dumps(ev, default=str) + "\n")
            if alert and self.deliver:
                self._desktop(title, message)
                self._webhook(f"{title}: {message}", ev)
            return ev
        except Exception as exc:
            log.error("notification failed", extra={"kind": kind, "error": str(exc)})
            return None

    def _desktop(self, title: str, message: str) -> None:
        if not (self.nc.desktop and self._osascript):
            return
        q = lambda s: str(s).replace("\\", "\\\\").replace('"', '\\"')       # noqa: E731
        script = f'display notification "{q(message)}" with title "Quarterly bot" subtitle "{q(title)}"'
        if self.nc.sound:
            script += f' sound name "{q(self.nc.sound)}"'
        try:     # fire and forget: never wait on the notification centre
            subprocess.Popen([self._osascript, "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            log.warning("desktop notification failed", extra={"error": str(exc)})

    def _webhook(self, text: str, ev: Dict[str, Any]) -> None:
        if not self.webhook_url:
            return
        body = json.dumps({"text": text, "content": text, "event": ev}, default=str).encode()

        def post() -> None:
            try:
                req = urllib.request.Request(self.webhook_url, data=body, headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).close()
            except Exception as exc:
                log.warning("webhook notification failed", extra={"error": str(exc)})

        threading.Thread(target=post, daemon=True).start()

    # ------------------------------------------------------------ windows
    def windows(self, cfg: QuarterlyConfig, day: date) -> List[Window]:
        if self._windows[0] != day:
            try:
                self._windows = (day, entry_windows(cfg, day))
            except Exception as exc:
                log.error("could not compute entry windows", extra={"error": str(exc)})
                self._windows = (day, [])
        return self._windows[1]

    def heads_up(self, cfg: QuarterlyConfig, day: date, now: pd.Timestamp, engine=None) -> List[Dict]:
        """Alert once per window, at the shortest `lead_minutes` that has been reached (a late start
        skips the longer leads instead of firing them all at once)."""
        if not self.enabled:
            return []
        sent = []
        try:
            now = to_ny(now)
            leads = sorted({int(m) for m in self.nc.lead_minutes}, reverse=True)
            for w in self.windows(cfg, day):
                if w.strategy not in self.nc.heads_up or not (now < w.start <= now + leads[0] * MINUTE):
                    continue
                due = [m for m in leads if now >= w.start - m * MINUTE]
                if not due:
                    continue
                key = (w.strategy, w.start, min(due))
                if key in self._sent_heads_up:
                    continue
                self._sent_heads_up.update((w.strategy, w.start, m) for m in leads if m >= min(due))
                mins = max(1, round((w.start - now) / MINUTE))
                hint = ""
                if w.strategy == "nano369":
                    bias = nano_bias(engine, w.start)
                    if bias is None:
                        continue             # no fresh SSMT: nano369 cannot trade this quarter
                    hint = f" {bias} bias from a fresh SSMT."
                ev = self.event("heads_up", f"{w.label} in {mins} min",
                                f"{w.strategy} may enter from {w.start:%H:%M}.{hint} Get ready.", now,
                                {**w.as_dict(), "minutes": mins})
                if ev:
                    sent.append(ev)
        except Exception as exc:
            log.error("heads-up failed", extra={"error": str(exc)})
        return sent

    def error(self, message: str, now: pd.Timestamp) -> None:
        if self._last_error is not None and now - self._last_error < ERROR_EVERY:
            return
        self._last_error = now
        self.event("error", "Bot step failed", message, now)

    # ------------------------------------------------------------- status
    def write_status(self, status: Dict[str, Any]) -> None:
        if not self.enabled or not self.status_file:
            return
        try:
            status = {**status, "events": list(self.events)[-100:]}
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.status_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(status, default=str))
            os.replace(tmp, self.status_file)        # atomic: the dashboard never reads half a file
        except Exception as exc:
            log.error("status file write failed", extra={"error": str(exc)})


def describe(dec, strategy: str) -> Tuple[str, str, Dict[str, Any]]:
    """Title, message and details of an entry decision for the 'entering' alert."""
    from quarterly.signals import SHORT

    side = "SELL" if dec.action == SHORT else "BUY"
    fmt = lambda x: "-" if x is None else f"{x:,.2f}"                 # noqa: E731
    rr = None
    if dec.entry is not None and dec.stop is not None and dec.target is not None and dec.entry != dec.stop:
        rr = abs(dec.target - dec.entry) / abs(dec.entry - dec.stop)
    title = f"{side} {dec.symbol} now ({strategy})"
    msg = (f"Entry ~{fmt(dec.entry)}  stop {fmt(dec.stop)}  target {fmt(dec.target)}"
           + (f"  ({rr:.1f}R)" if rr else ""))
    details = {"strategy": strategy, "symbol": dec.symbol, "side": side, "entry": dec.entry, "stop": dec.stop,
               "target": dec.target, "rr": rr, "bar": str(dec.ts)}
    return title, msg, details
