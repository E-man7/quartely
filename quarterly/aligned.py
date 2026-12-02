"""Aligned-quarter SSMT (strategy: aligned): trade a sequential SMT across the index triad inside the quarter
where the session, 90-minute and micro quarter numbers are the same (Asia 1-1-1, London 2-2-2, NY 3-3-3,
PM 4-4-4: digit sums 3 / 6 / 9 / 12->3).

Quarter clock as quarterly/nano369.py (America/New_York, from 18:00): session 6 h, 90m, micro 22.5 min,
nano 5.625 min. The aligned windows (bar open times):
    Asia 18:00-18:22   London 01:53-02:14   NY 09:45-10:07   PM 17:38-17:59

Rules, on 1-minute bars of the group (QQQ / SPY / DIA):
* SSMT on `cycle` (default micro): in the current quarter, one or two of the three markets have traded beyond
  the previous quarter's high (bearish) or low (bullish) while the rest have not. Confirmed on the bar where
  every market that swept has closed back inside the previous quarter's range. One SSMT per side per quarter,
  judged only on minutes where all three markets have a bar.
* entry: when the next bar opens inside the aligned window of an enabled session, every market in `trade`
  is entered in the SSMT's direction (market order at the next bar open), unless it is already held.
* stop: that market's own high (shorts) / low (longs) of the current quarter up to the signal (the sweep
  extreme), +/- stop_buffer. Target: target_rr x risk (default 1R).
* pick (default all): widest_stop trades only the market whose stop is the largest % of its price
  (Jun-Nov 2026 ETFs, 1R: ~58% wins, +0.15 to +0.17R per trade vs +0.02 to +0.09R for all three).
* exit: target, stop, or at market from the first `exit_by` time after the entry (default 09:28 and 10:19 NY),
  so nothing is still open at the nyopen 09:30 entry or when the silver bullet macro windows start at 10:21:
  it never changes what nyopen / silverbullet trade.

Research (scripts/aligned_ssmt_study.py, NQ / ES / YM futures, Nov 2026, 1R, no costs): micro SSMT in the
NY window 39 trades, 59% wins, +0.18R; 90m into London 60%, +0.20R; small samples. Live ETF data overnight is
16 minutes late on the free plan, so only the NY window is enabled by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from monitoring.logger import get_logger
from quarterly.config import QuarterlyConfig
from quarterly.nano369 import LENGTH, minutes_into_day
from quarterly.signals import LONG, SHORT, Bar, Decision
from quarterly.timemodel import clock, to_ny, trading_day

log = get_logger(__name__)

MINUTE = pd.Timedelta(minutes=1)
SESSION_NAMES = {1: "Asia", 2: "London", 3: "NY", 4: "PM"}


def aligned_session(ts: pd.Timestamp) -> int:
    """1-4 when the bar opening at ts is in its session's aligned quarter (session = 90m = micro number), else 0."""
    m = minutes_into_day(to_ny(ts))
    session, q90, micro = m // 360 + 1, (m % 360) // 90 + 1, int((m % 90) // 22.5) + 1
    return session if session == q90 == micro else 0


def quarter_key(cycle: str, ts: pd.Timestamp) -> Tuple[date, int]:
    return trading_day(ts), int(minutes_into_day(ts) // LENGTH[cycle])


@dataclass
class AlignedDay:
    trades: int = 0


class AlignedEngine:
    def __init__(self, cfg: QuarterlyConfig, verbose: bool = True):
        self.cfg = cfg
        self.ac = cfg.aligned
        self.verbose = verbose
        self.symbols = list(cfg.symbols)
        self.day: Optional[date] = None
        self.days: Dict[str, AlignedDay] = {}
        self.last_ts: Optional[pd.Timestamp] = None
        self.key: Optional[Tuple[date, int]] = None
        self.prev: Optional[Dict[str, List[float]]] = None      # symbol -> [high, low] of the previous quarter
        self.cur: Optional[Dict[str, List[float]]] = None
        self.fired = {"bear": False, "bull": False}
        self.open_trades: Dict[str, pd.Timestamp] = {}           # symbol -> entry bar (for the exit_by exit)
        self.windows_taken: set = set()
        self.context: Dict[str, Dict] = {}
        self.open_0730: Dict[str, float] = {}                   # symbol -> open of its first bar at/after 07:30

    # --------------------------------------------------------------- clock
    def _new_day(self, day: date) -> None:
        self.day = day
        self.days = {s: AlignedDay() for s in self.symbols}
        self.windows_taken = set()
        self.open_0730 = {}
        log.info("new trading day", extra={"day": str(day), "strategy": "aligned", "cycle": self.ac.cycle,
                                           "sessions": [SESSION_NAMES[s] for s in self.ac.sessions]})

    @property
    def flatten_at(self) -> Optional[pd.Timestamp]:
        return clock(self.day, self.ac.flat_at) if self.day is not None and self.ac.flat_at else None

    def set_trades(self, symbol: str, n: int) -> None:
        if symbol in self.days:
            self.days[symbol].trades = n

    def record_trade(self, symbol: str) -> None:
        self.days[symbol].trades += 1

    def exit_time(self, start: pd.Timestamp) -> Optional[pd.Timestamp]:
        """The first exit_by time after a trade entered on the bar opening at `start`."""
        start = to_ny(start)
        for d in (start.date(), start.date() + pd.Timedelta(days=1)):
            for t in sorted(self.ac.exit_by):
                at = clock(d, t)
                if at > start:
                    return at
        return None

    # ---------------------------------------------------------------- step
    def _update(self, ts: pd.Timestamp, bars: Dict[str, Bar]) -> None:
        key = quarter_key(self.ac.cycle, ts)
        if key != self.key:
            nxt = (self.key[0], self.key[1] + 1) if self.key is not None else None
            self.prev = self.cur if key == nxt else None          # no previous quarter across a gap / new day
            self.key, self.fired = key, {"bear": False, "bull": False}
            self.cur = {}
        for s, b in bars.items():
            if s in self.symbols:
                r = self.cur.get(s)
                self.cur[s] = [b.high, b.low] if r is None else [max(r[0], b.high), min(r[1], b.low)]

    def _ssmt(self, bars: Dict[str, Bar]) -> Optional[Tuple[int, List[str]]]:
        if self.prev is None or any(s not in self.prev or s not in self.cur or s not in bars for s in self.symbols):
            return None
        up = [s for s in self.symbols if self.cur[s][0] > self.prev[s][0]]
        dn = [s for s in self.symbols if self.cur[s][1] < self.prev[s][1]]
        n = len(self.symbols)
        if 0 < len(up) < n and not self.fired["bear"] and all(bars[s].close < self.prev[s][0] for s in up):
            self.fired["bear"] = True
            return -1, up
        if 0 < len(dn) < n and not self.fired["bull"] and all(bars[s].close > self.prev[s][1] for s in dn):
            self.fired["bull"] = True
            return 1, dn
        return None

    def on_minute(self, ts, bars: Dict[str, Bar], has_position: Callable[[str], bool] = lambda s: False
                  ) -> List[Decision]:
        ts = to_ny(ts)
        if self.last_ts is not None and ts <= self.last_ts:
            return []
        self.last_ts = ts
        day = trading_day(ts)
        if day != self.day:
            self._new_day(day)
        self._update(ts, bars)
        if (ts.hour, ts.minute) >= (7, 30) and ts.hour < 17:
            for s, b in bars.items():
                self.open_0730.setdefault(s, b.open)
        sig = self._ssmt(bars)
        if sig is None:
            return []
        d, swept = sig
        start = ts + MINUTE                          # the entry bar
        session = aligned_session(start)
        if session == 0 or session not in self.ac.sessions or day.weekday() >= 5:
            log.debug("ssmt outside the aligned windows", extra={"bar": str(ts), "dir": d, "swept": swept})
            return []
        decs = [self._decide(s, bars[s], ts, start, d, swept, session, has_position(s)) for s in self.ac.trade
                if s in bars]
        return self._pick(decs, start, session) if self.ac.pick == "widest_stop" else decs

    def _pick(self, decs: List[Decision], start: pd.Timestamp, session: int) -> List[Decision]:
        """Keep only the market whose stop is the widest as a % of its price; the others are not traded."""
        live = [d for d in decs if d.action]
        if len(live) < 2:
            return decs
        best = max(live, key=lambda d: d.risk_per_share / d.entry)
        for d in live:
            if d is best:
                continue
            self.windows_taken.discard((d.symbol, start.date(), session))
            self.open_trades.pop(d.symbol, None)
            self.context.pop(d.symbol, None)
            pct = 100 * d.risk_per_share / d.entry
            d.reasons = [f"{d.symbol} not traded: picked {best.symbol} (stop {100 * best.risk_per_share / best.entry:.3f}% "
                         f"of price vs {pct:.3f}%)"]
            d.action = d.entry = d.stop = d.target = d.risk_per_share = None
        log.info("aligned pick", extra={"picked": best.symbol, "over": [d.symbol for d in live if d is not best],
                                        "stop_pct": round(100 * best.risk_per_share / best.entry, 4)})
        best.reasons.append(f"picked over {', '.join(d.symbol for d in live if d is not best)}: widest stop % of price")
        return decs

    def _decide(self, sym: str, b: Bar, ts: pd.Timestamp, start: pd.Timestamp, d: int, swept: List[str],
                session: int, in_position: bool) -> Decision:
        ac = self.ac
        dec = Decision(sym, ts, None, bias="BUY" if d == 1 else "SELL", in_window=True,
                       smt_bull=d == 1, smt_bear=d == -1,
                       levels={"close": b.close, "prev_high": self.prev[sym][0], "prev_low": self.prev[sym][1],
                               "quarter_high": self.cur[sym][0], "quarter_low": self.cur[sym][1]})
        entry = b.close                               # estimate; fills at the next bar open
        stop = self.cur[sym][0] + ac.stop_buffer if d == -1 else self.cur[sym][1] - ac.stop_buffer
        risk = d * (entry - stop)
        window = (sym, start.date(), session)
        r: List[str] = []
        if (d == 1 and not ac.allow_longs) or (d == -1 and not ac.allow_shorts):
            r.append("side disabled")
        if risk <= 0:
            r.append(f"close {entry:.2f} already through the stop {stop:.2f}")
        if ac.open_0730_filter:
            o = self.open_0730.get(sym)
            dec.levels["open_0730"] = o
            if o is None:
                r.append("no 07:30 open yet")
            elif d == -1 and entry <= o:
                r.append(f"bearish SSMT but {entry:.2f} is below the 07:30 open {o:.2f}")
            elif d == 1 and entry >= o:
                r.append(f"bullish SSMT but {entry:.2f} is above the 07:30 open {o:.2f}")
        if in_position:
            r.append("already in a position")
        if window in self.windows_taken:
            r.append("already traded this window")
        if self.days[sym].trades >= ac.max_trades_per_day:
            r.append(f"trade limit reached ({ac.max_trades_per_day} today)")
        tag = f"{SESSION_NAMES[session]} {session}-{session}-{session}, {ac.cycle} SSMT " \
              f"{'bullish' if d == 1 else 'bearish'} (swept: {'+'.join(swept)})"
        if r:
            dec.reasons = [f"{tag}: {sym} not traded"] + r
            log.debug("decision", extra=dec.as_dict())
            return dec
        side = LONG if d == 1 else SHORT
        target = max(0.01, entry + d * ac.target_rr * risk)
        dec.action, dec.entry, dec.stop, dec.target, dec.risk_per_share = side, entry, stop, round(target, 4), risk
        self.windows_taken.add(window)
        self.open_trades[sym] = start
        self.context[sym] = {"smt_ts": ts, "model": tag}
        dec.reasons = [f"{side} {sym}: {tag}, stop {stop:.2f}, target {target:.2f} ({ac.target_rr:g}R)"]
        (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
        return dec

    def exit_signal(self, symbol: str, side: str) -> Optional[str]:
        """Close at market once the next bar opens at/after the trade's exit_by time."""
        start = self.open_trades.get(symbol)
        if start is None or self.last_ts is None:
            return None
        at = self.exit_time(start)
        if at is not None and self.last_ts + MINUTE >= at:
            self.open_trades.pop(symbol, None)
            return f"aligned exit by {at:%H:%M}"
        return None

    # ------------------------------------------------------------- reports
    def trade_context(self, dec: Decision) -> Dict:
        ctx = self.context.get(dec.symbol, {})
        return dict(smt_ts=ctx.get("smt_ts"), model=ctx.get("model"))

    def state_summary(self) -> Dict:
        return {"aligned": {"cycle": self.ac.cycle, "quarter": str(self.key),
                            "trades": {s: d.trades for s, d in self.days.items()}}}
