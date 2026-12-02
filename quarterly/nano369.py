"""Nano 3/6/9 strategy (strategy: nano369): trade nano quarters whose sequence label reduces to 3, 6 or 9,
in the direction of a fresh SSMT on a higher cycle.

Quarter clock (America/New_York, trading day from 18:00, as the Quarter Sequences SSMT indicator):
    session = 6 h, 90m = 90 min, micro = 22.5 min, nano = 5.625 min, all counted from 18:00.
    Labels are grandparent-parent-own quarter numbers:
        nano  = q90-micro-nano      micro = session-q90-micro      90m = day-session-q90
    with day Mon..Thu = 1..4 and Friday = 0. A label is "369" when its digit sum reduces to 3, 6 or 9.

Rules, on 1-minute bars of `symbol` (traded) and `partner` (SSMT), only minutes where both have a bar:
* narrative: the latest confirmed SSMT on the `narrative` cycle (default micro), no older than
  `fresh_quarters` of that cycle. SSMT = in the current quarter exactly one of the two markets has traded
  beyond the previous quarter's high (bearish) or low (bullish); confirmed = the one that broke the level
  has closed back inside the previous quarter's range.
* entry: at the open of a nano quarter whose labels on every cycle in `align` are 3/6/9 (default nano,
  micro and 90m), in the narrative's direction. The decision is made at the close of the previous nano
  quarter's last bar and fills at the next bar open (the quarter's first bar).
* stop: the previous nano quarter's low (longs) / high (shorts) of `symbol`, +/- stop_buffer.
* exit: at the end of the `exit_at` quarter that holds the entry (default micro), through exit_signal
  (market order at the next bar open), unless the stop is hit first. target_rr > 0 adds a fixed target.
* runs beside nyopen / silverbullet without changing them: listed after them (they win a same-minute clash),
  its own sizing (risk_pct / max_leverage), and no trade that would still be open in a nyopen entry minute or
  a silverbullet macro window (`avoid`). An index already held by any strategy is skipped.

Backtest (Jan 5 - Nov 27 2026, QQQ vs SPY, all hours, research script): ~1,400 trades, profit factor
about 1.18 (Jan-May) and 0.97 (Jun-Nov) after $0.01/share: no consistent edge. Keep it on paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from monitoring.logger import get_logger
from quarterly.config import QuarterlyConfig
from quarterly.signals import LONG, SHORT, Bar, Decision
from quarterly.timemodel import clock, to_ny, trading_day

log = get_logger(__name__)

MINUTE = pd.Timedelta(minutes=1)
LENGTH = {"nano": 5.625, "micro": 22.5, "90m": 90.0, "session": 360.0}   # minutes


def minutes_into_day(ts: pd.Timestamp) -> int:
    """Wall-clock minutes since 18:00 NY (the trading day start)."""
    return ((ts.hour * 60 + ts.minute) - 18 * 60) % 1440


def quarter_key(level: str, ts: pd.Timestamp) -> Tuple[date, int]:
    return trading_day(ts), int(minutes_into_day(ts) // LENGTH[level])


def digit_root(n: int) -> int:
    return 0 if n == 0 else 1 + (n - 1) % 9


def labels(ts: pd.Timestamp) -> Dict[str, Tuple[int, int, int]]:
    """Grandparent-parent-own quarter numbers of the bar opening at ts, per cycle."""
    m = minutes_into_day(ts)
    session = m // 360 + 1
    q90 = (m % 360) // 90 + 1
    micro = int((m % 90) // 22.5) + 1
    nano = int((m % 22.5) // 5.625) + 1
    wd = trading_day(ts).weekday()
    dow = wd + 1 if wd < 4 else 0
    return {"nano": (q90, micro, nano), "micro": (session, q90, micro), "90m": (dow, session, q90)}


def is369(label: Tuple[int, int, int]) -> bool:
    return digit_root(sum(label)) in (3, 6, 9)


@dataclass
class Range:
    high: float
    low: float

    def add(self, bar: Bar) -> None:
        self.high, self.low = max(self.high, bar.high), min(self.low, bar.low)


@dataclass
class SsmtTracker:
    """Previous / current quarter ranges of two markets on one cycle, and the confirmed SSMT events."""
    level: str
    key: Optional[Tuple[date, int]] = None
    prev: Optional[Dict[str, Range]] = None
    cur: Optional[Dict[str, Range]] = None
    fired: bool = False
    last_event: Optional[Tuple[pd.Timestamp, int]] = None     # (known at, +1 bullish / -1 bearish)

    def update(self, a: Bar, b: Bar) -> Optional[int]:
        """Feed one minute of both markets; returns the direction of an SSMT confirmed on this bar."""
        key = quarter_key(self.level, a.ts)
        if key != self.key:
            self.key, self.prev, self.fired = key, self.cur, False
            self.cur = {a.symbol: Range(a.high, a.low), b.symbol: Range(b.high, b.low)}
        else:
            self.cur[a.symbol].add(a)
            self.cur[b.symbol].add(b)
        if self.fired or self.prev is None:
            return None
        pa, pb, ca, cb = self.prev[a.symbol], self.prev[b.symbol], self.cur[a.symbol], self.cur[b.symbol]
        bear = (ca.high > pa.high) != (cb.high > pb.high)
        bull = (ca.low < pa.low) != (cb.low < pb.low)
        if bear == bull:
            return None
        if bear:      # the market that took its previous high has closed back below it
            ok = a.close < pa.high if ca.high > pa.high else b.close < pb.high
        else:
            ok = a.close > pa.low if ca.low < pa.low else b.close > pb.low
        if not ok:
            return None
        self.fired = True
        d = -1 if bear else 1
        self.last_event = (a.ts + MINUTE, d)
        return d


@dataclass
class NanoDay:
    trades: int = 0


class Nano369Engine:
    def __init__(self, cfg: QuarterlyConfig, verbose: bool = True):
        self.cfg = cfg
        self.nc = cfg.nano369
        self.verbose = verbose
        self.symbol, self.partner = self.nc.symbol, self.nc.partner
        self.day: Optional[date] = None
        self.days: Dict[str, NanoDay] = {}
        self.last_ts: Optional[pd.Timestamp] = None
        self.narr = SsmtTracker(self.nc.narrative)
        self.nano_key: Optional[Tuple[date, int]] = None
        self.nano_range: Optional[Range] = None                  # current nano quarter of `symbol`
        self.exit_key: Dict[str, Tuple[date, int]] = {}
        self.context: Dict[str, Dict] = {}

    # --------------------------------------------------------------- clock
    def _new_day(self, day: date) -> None:
        self.day = day
        self.days = {self.symbol: NanoDay()}
        log.info("new trading day", extra={"day": str(day), "strategy": "nano369", "symbol": self.symbol,
                                           "partner": self.partner, "align": list(self.nc.align),
                                           "narrative": self.nc.narrative, "exit_at": self.nc.exit_at})

    @property
    def flatten_at(self) -> Optional[pd.Timestamp]:
        return clock(self.day, self.nc.flat_at) if self.day is not None and self.nc.flat_at else None

    def set_trades(self, symbol: str, n: int) -> None:
        if symbol in self.days:
            self.days[symbol].trades = n

    def record_trade(self, symbol: str) -> None:
        self.days[symbol].trades += 1

    def quarter_end(self, level: str, ts: pd.Timestamp) -> pd.Timestamp:
        """End of the `level` quarter that holds the bar opening at ts."""
        m = minutes_into_day(ts)
        end = (m // LENGTH[level] + 1) * LENGTH[level]
        return ts + pd.Timedelta(minutes=end - m)

    def avoid_windows(self, day: date) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Times the other strategies may enter: nyopen entry times (decided on the bar before) and the
        silverbullet macro windows. nano369 trades must be over before one starts."""
        out = []
        if "nyopen" in self.nc.avoid:
            for t in self.cfg.nyopen.entry_times:
                at = clock(day, t)
                out.append((at - 2 * MINUTE, at + 2 * MINUTE))
        if "silverbullet" in self.nc.avoid:
            sc = self.cfg.silverbullet
            for s in sc.sessions:
                for a, b in sc.macros:
                    out.append((clock(day, s) + pd.Timedelta(minutes=a) - 2 * MINUTE,
                                clock(day, s) + pd.Timedelta(minutes=b) + MINUTE))
        return out

    def clashes(self, start: pd.Timestamp) -> Optional[str]:
        """A trade from `start` to its exit_at quarter end overlaps a window another strategy needs."""
        end = self.quarter_end(self.nc.exit_at, start) + MINUTE      # exit fills on the next bar
        for a, b in self.avoid_windows(trading_day(start)):
            if start < b and end > a:
                return f"would still be open at {a + 2 * MINUTE:%H:%M} (another strategy's entry window)"
        return None

    def in_hours(self, ts: pd.Timestamp) -> bool:
        if self.nc.entry_start is None or self.nc.entry_end is None:
            return True
        hm = (ts.hour, ts.minute)
        return self.nc.entry_start <= hm < self.nc.entry_end

    # ---------------------------------------------------------------- step
    def on_minute(self, ts, bars: Dict[str, Bar], has_position: Callable[[str], bool] = lambda s: False
                  ) -> List[Decision]:
        ts = to_ny(ts)
        if self.last_ts is not None and ts <= self.last_ts:
            return []
        self.last_ts = ts
        day = trading_day(ts)
        if day != self.day:
            self._new_day(day)
        a, b = bars.get(self.symbol), bars.get(self.partner)
        if a is None or b is None:            # SSMT compares minutes where both markets traded
            return []
        self.narr.update(a, b)
        key = quarter_key("nano", ts)
        if key != self.nano_key:
            self.nano_key, self.nano_range = key, Range(a.high, a.low)
        else:
            self.nano_range.add(a)
        nxt = ts + MINUTE
        if quarter_key("nano", nxt) == key:   # the next bar is still in this nano quarter
            return []
        return [self._decide(a, nxt, has_position(self.symbol))]

    def _decide(self, a: Bar, start: pd.Timestamp, in_position: bool) -> Decision:
        nc = self.nc
        lab = labels(start)
        dec = Decision(self.symbol, a.ts, None, in_window=self.in_hours(start),
                       levels={"close": a.close, "nano_high": self.nano_range.high, "nano_low": self.nano_range.low})
        tag = " ".join(f"{lv} {'-'.join(map(str, lab[lv]))}({digit_root(sum(lab[lv]))})" for lv in ("nano", "micro", "90m"))
        r: List[str] = []
        if trading_day(start).weekday() >= 5:
            r.append("weekend")
        if not dec.in_window:
            r.append("outside the entry hours")
        clash = self.clashes(start)
        if clash:
            r.append(clash)
        missing = [lv for lv in nc.align if not is369(lab[lv])]
        if missing:
            r.append("not 3/6/9 on " + ", ".join(missing))
        ev = self.narr.last_event
        fresh = pd.Timedelta(minutes=LENGTH[nc.narrative] * nc.fresh_quarters)
        d = ev[1] if ev is not None and start - ev[0] <= fresh else None
        if d is None:
            r.append(f"no fresh {nc.narrative} SSMT")
        else:
            dec.bias = "BUY" if d == 1 else "SELL"
            dec.smt_bull, dec.smt_bear = d == 1, d == -1
            if (d == 1 and not nc.allow_longs) or (d == -1 and not nc.allow_shorts):
                r.append("side disabled")
        if not r:
            entry = a.close                    # estimate; fills at the next bar open
            stop = self.nano_range.low - nc.stop_buffer if d == 1 else self.nano_range.high + nc.stop_buffer
            risk = d * (entry - stop)
            if risk <= 0:
                r.append(f"close {entry:.2f} already through the stop {stop:.2f}")
            if in_position:
                r.append("already in a position")
            if self.days[self.symbol].trades >= nc.max_trades_per_day:
                r.append(f"trade limit reached ({nc.max_trades_per_day} today)")
        if r:
            dec.reasons = [f"nano quarter at {start:%H:%M} ({tag}) not traded"] + r
            log.debug("decision", extra=dec.as_dict())
            return dec
        target_rr = nc.target_rr if nc.target_rr > 0 else 100.0   # 0: exit at quarter end, target out of reach
        target = max(0.01, entry + d * target_rr * risk)
        side = LONG if d == 1 else SHORT
        dec.action, dec.entry, dec.stop, dec.target, dec.risk_per_share = side, entry, stop, round(target, 4), risk
        self.exit_key[self.symbol] = quarter_key(nc.exit_at, start)
        self.context[self.symbol] = {"smt_ts": ev[0], "model": tag}
        dec.reasons = [f"{side} at the {start:%H:%M} nano quarter ({tag}): {nc.narrative} SSMT "
                       f"{'bullish' if d == 1 else 'bearish'} at {ev[0]:%H:%M}, stop {stop:.2f}, "
                       f"exit at the end of the {nc.exit_at} quarter"]
        (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
        return dec

    def exit_signal(self, symbol: str, side: str) -> Optional[str]:
        """Close at the end of the exit_at quarter that holds the entry."""
        k = self.exit_key.get(symbol)
        if k is None or self.last_ts is None:
            return None
        if quarter_key(self.nc.exit_at, self.last_ts + MINUTE) != k:
            self.exit_key.pop(symbol, None)
            return f"end of the {self.nc.exit_at} quarter"
        return None

    # ------------------------------------------------------------- reports
    def trade_context(self, dec: Decision) -> Dict:
        ctx = self.context.get(dec.symbol, {})
        return dict(partner=self.partner, smt_ts=ctx.get("smt_ts"), model=ctx.get("model"))

    def state_summary(self) -> Dict:
        ev = self.narr.last_event
        return {"nano369": {"symbol": self.symbol, "partner": self.partner,
                            "last_ssmt": f"{'bull' if ev[1] == 1 else 'bear'} {ev[0]}" if ev else None,
                            "trades": {s: d.trades for s, d in self.days.items()}}}
