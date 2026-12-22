"""PM silver bullet with QQQ / SPY SMT (strategy: pmsb).

From the research in scripts/ict_smt_research.py (setup sb_pm_lunch, SMT on QQQ vs SPY, confirm mss, pick QQQ,
no bias filter, target liq, hold to 15:55). Times are America/New_York, bar open times:

* liquidity: each market's high / low of the bars 12:00-13:29 (`range_start` .. `range_end`);
* window: bars 14:00-14:59 (`window_start` .. `window_end`); from its first bar, each market's window high / low;
* SMT: exactly one of the two markets (`smt` = QQQ, SPY) has traded above its own range high (bearish) or below
  its range low (bullish) since the window began;
* confirmation (market structure shift): the market that swept first closes below the lowest low (bearish) /
  above the highest high (bullish) of the `mss_bars` bars before its window extreme, after that extreme;
* the first confirmed signal of the day, on either side, is the only one: `trade` (QQQ) is entered at the next
  bar open, stop at its own window high (shorts) / low (longs) so far + stop_buffer, target the other side of its
  12:00-13:30 range (sells: range low, buys: range high). No trade if the close is already through the stop or
  the target;
* open trades close at `flat_at` (15:55).

Research (QQQ / SPY / DIA 1-minute bars, Nov 2024 - Dec 2026, entry at next open, stop first on a two-sided bar,
1c/share slippage): SIP 101 trades, 47% wins, +0.43R, PF 2.05; IEX (the live feed) 78 trades, 44%, +0.40R, every
half-year positive. About 0.8-0.9 trades a week.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional

import pandas as pd

from monitoring.logger import get_logger
from quarterly.config import QuarterlyConfig
from quarterly.signals import LONG, SHORT, Bar, Decision
from quarterly.timemodel import clock, to_ny, trading_day

log = get_logger(__name__)

MINUTE = pd.Timedelta(minutes=1)


@dataclass
class PmsbDay:
    trades: int = 0


class PmsbEngine:
    def __init__(self, cfg: QuarterlyConfig, verbose: bool = True):
        self.cfg = cfg
        self.pc = cfg.pmsb
        self.verbose = verbose
        self.symbols = list(cfg.symbols)
        self.day: Optional[date] = None
        self.days: Dict[str, PmsbDay] = {}
        self.last_ts: Optional[pd.Timestamp] = None
        self.context: Dict[str, Dict] = {}
        self._reset()

    def _reset(self) -> None:
        self.rng: Dict[str, List[float]] = {}           # symbol -> [high, low] of the liquidity range
        self.win: Dict[str, List] = {}                  # symbol -> [high, high_ts, low, low_ts] in the window
        self.first_h: Dict[str, pd.Timestamp] = {}      # first bar beyond the range high / low, in the window
        self.first_l: Dict[str, pd.Timestamp] = {}
        self.hist: Dict[str, Dict[pd.Timestamp, Bar]] = {}   # bars from mss_bars before the window on
        self.done = False                               # the day's signal has fired

    # --------------------------------------------------------------- clock
    def _new_day(self, day: date) -> None:
        self.day = day
        self.days = {s: PmsbDay() for s in self.symbols}
        self.context = {}
        self._reset()
        log.info("new trading day", extra={"day": str(day), "strategy": "pmsb", "smt": list(self.pc.smt),
                                           "trade": self.pc.trade})

    @property
    def flatten_at(self) -> Optional[pd.Timestamp]:
        return clock(self.day, self.pc.flat_at) if self.day is not None and self.pc.flat_at else None

    def set_trades(self, symbol: str, n: int) -> None:
        if symbol in self.days:
            self.days[symbol].trades = n

    def record_trade(self, symbol: str) -> None:
        self.days[symbol].trades += 1

    # ---------------------------------------------------------------- step
    def _times(self):
        d = self.day
        return (clock(d, self.pc.range_start), clock(d, self.pc.range_end),
                clock(d, self.pc.window_start), clock(d, self.pc.window_end))

    def on_minute(self, ts, bars: Dict[str, Bar], has_position: Callable[[str], bool] = lambda s: False
                  ) -> List[Decision]:
        ts = to_ny(ts)
        if self.last_ts is not None and ts <= self.last_ts:
            return []
        self.last_ts = ts
        day = trading_day(ts)
        if day != self.day:
            self._new_day(day)
        if day.weekday() >= 5:
            return []
        r0, r1, w0, w1 = self._times()
        watch = set(self.pc.smt) | {self.pc.trade}
        for s, b in bars.items():
            if s not in watch:
                continue
            if r0 <= ts < r1:
                r = self.rng.get(s)
                self.rng[s] = [b.high, b.low] if r is None else [max(r[0], b.high), min(r[1], b.low)]
            if w0 - self.pc.mss_bars * MINUTE <= ts < w1:
                self.hist.setdefault(s, {})[ts] = b
            if w0 <= ts < w1:
                w = self.win.get(s)
                if w is None:
                    self.win[s] = [b.high, ts, b.low, ts]
                else:
                    if b.high > w[0]:
                        w[0], w[1] = b.high, ts
                    if b.low < w[2]:
                        w[2], w[3] = b.low, ts
                rg = self.rng.get(s)
                if rg is not None:
                    if s not in self.first_h and b.high > rg[0]:
                        self.first_h[s] = ts
                    if s not in self.first_l and b.low < rg[1]:
                        self.first_l[s] = ts
        if self.done or not (w0 <= ts < w1):
            return []
        sig = self._signal(ts, bars)
        if sig is None:
            return []
        self.done = True
        d, lead = sig
        return [self._decide(ts, bars, d, lead, has_position(self.pc.trade))]

    def _mss_level(self, s: str, extreme_ts: pd.Timestamp, high: bool) -> Optional[float]:
        """Lowest low (bearish) / highest high (bullish) of the mss_bars bars before the extreme bar."""
        w0 = self._times()[2]
        start = max(w0 - self.pc.mss_bars * MINUTE, extreme_ts - self.pc.mss_bars * MINUTE)
        prior = [b for t, b in self.hist.get(s, {}).items() if start <= t < extreme_ts]
        if not prior:
            return None
        return min(b.low for b in prior) if high else max(b.high for b in prior)

    def _signal(self, ts: pd.Timestamp, bars: Dict[str, Bar]):
        smt = list(self.pc.smt)
        if any(s not in self.rng or s not in self.win for s in smt):
            return None
        for d, firsts in ((-1, self.first_h), (1, self.first_l)):
            swept = [s for s in smt if s in firsts]
            if not 0 < len(swept) < len(smt):
                continue
            lead = min(swept, key=lambda s: (firsts[s], smt.index(s)))
            b = bars.get(lead)
            if b is None:
                continue
            w = self.win[lead]
            ext_ts = w[1] if d == -1 else w[3]
            if ts <= ext_ts:
                continue
            level = self._mss_level(lead, ext_ts, high=d == -1)
            if level is None:
                continue
            if (d == -1 and b.close < level) or (d == 1 and b.close > level):
                return d, lead
        return None

    def _decide(self, ts: pd.Timestamp, bars: Dict[str, Bar], d: int, lead: str, in_position: bool) -> Decision:
        pc, sym = self.pc, self.pc.trade
        smt = list(pc.smt)
        swept = [s for s in smt if s in (self.first_h if d == -1 else self.first_l)]
        tag = (f"PM silver bullet {'bearish' if d == -1 else 'bullish'} SMT "
               f"({'+'.join(swept)} took the {pc.range_start[0]:02d}:{pc.range_start[1]:02d}-"
               f"{pc.range_end[0]:02d}:{pc.range_end[1]:02d} {'high' if d == -1 else 'low'}, "
               f"{'+'.join(s for s in smt if s not in swept)} did not), MSS on {lead}")
        dec = Decision(sym, ts, None, bias="BUY" if d == 1 else "SELL", in_window=True,
                       smt_bull=d == 1, smt_bear=d == -1, mss_bull=d == 1, mss_bear=d == -1)
        b, rg, w = bars.get(sym), self.rng.get(sym), self.win.get(sym)
        r: List[str] = []
        if b is None or rg is None or w is None:
            r.append(f"no {sym} bar / range")
        else:
            entry = b.close                               # estimate; fills at the next bar open
            stop = w[0] + pc.stop_buffer if d == -1 else w[2] - pc.stop_buffer
            target = rg[1] if d == -1 else rg[0]
            risk = d * (entry - stop)
            dec.levels = {"close": entry, "range_high": rg[0], "range_low": rg[1],
                          "window_high": w[0], "window_low": w[2]}
            if (d == 1 and not pc.allow_longs) or (d == -1 and not pc.allow_shorts):
                r.append("side disabled")
            if risk <= 0:
                r.append(f"close {entry:.2f} already through the stop {stop:.2f}")
            if d * (target - entry) <= 0:
                r.append(f"close {entry:.2f} already beyond the target {target:.2f}")
        if in_position:
            r.append("already in a position")
        if sym in self.days and self.days[sym].trades >= pc.max_trades_per_day:
            r.append(f"trade limit reached ({pc.max_trades_per_day} today)")
        if r:
            dec.reasons = [f"{tag}: {sym} not traded"] + r
            (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
            return dec
        side = LONG if d == 1 else SHORT
        dec.action, dec.entry, dec.stop, dec.target, dec.risk_per_share = side, entry, stop, round(target, 4), risk
        self.context[sym] = {"smt_ts": ts, "model": tag}
        dec.reasons = [f"{side} {sym}: {tag}, stop {stop:.2f}, target {target:.2f} "
                       f"({d * (target - entry) / risk:.1f}R)"]
        (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
        return dec

    # ------------------------------------------------------------- reports
    def trade_context(self, dec: Decision) -> Dict:
        ctx = self.context.get(dec.symbol, {})
        lv = dec.levels or {}
        return dict(smt_ts=ctx.get("smt_ts"), model=ctx.get("model"),
                    range_high=lv.get("range_high"), range_low=lv.get("range_low"))

    def state_summary(self) -> Dict:
        return {"pmsb": {"range": {s: [round(x, 2) for x in v] for s, v in self.rng.items()},
                         "swept_high": sorted(self.first_h), "swept_low": sorted(self.first_l),
                         "fired": self.done, "trades": {s: d.trades for s, d in self.days.items()}}}
