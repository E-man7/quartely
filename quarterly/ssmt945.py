"""09:45 micro sequential SMT across the index triad, reclaim confirmation, trades SPY (strategy: ssmt945).

From the research in scripts/ict_smt_research.py (setup ssmtM_0945, SMT on QQQ / SPY / DIA, confirm reclaim,
pick SPY, bias tdo, exit 4R_eod). Times are America/New_York, bar open times:

* previous micro quarter (liquidity): each market's high / low of the bars 09:23-09:44 (`range_start` ..
  `range_end`);
* current micro quarter (window): bars 09:45-10:07 (`window_start` .. `window_end`); from its first bar, each
  market's window high / low;
* SMT: some but not all of `smt` (QQQ, SPY, DIA) have traded above their previous-quarter high (bearish) or below
  their low (bullish) since the window began;
* confirmation (reclaim): on the same or a later bar, every market that swept closes back inside its range (below
  the high / above the low). The first confirmed signal of the day, on either side, is the only one;
* `trade` (SPY) is entered at the next bar open: sells only above its True Day Open, buys only below (`premium`:
  tdo). Stop at SPY's window high (sells) / low (buys) so far + stop_buffer, target `target_rr` (4) x risk. No
  trade if the close is already through the stop;
* open trades close at `flat_at` (15:55).

Research (1-minute bars, Nov 2024 - Dec 2026, entry at next open, stop first on a two-sided bar, 1c/share
slippage): SIP 215 trades, 29% wins, +0.35R, PF 1.9 (equity-weighted), every half-year positive; IEX (the live
feed) PF 1.44. About 1.5-2 trades a week.

The range / window / first-sweep bookkeeping is the PM silver bullet engine's (quarterly/pmsb.py); this engine
swaps its MSS signal for the reclaim and adds the True Day Open filter and the R-multiple target.
"""
from __future__ import annotations

from datetime import date
from typing import Callable, Dict, List, Optional

import pandas as pd

from monitoring.logger import get_logger
from quarterly.config import QuarterlyConfig
from quarterly.pmsb import PmsbDay, PmsbEngine
from quarterly.signals import LONG, SHORT, Bar, Decision, SymbolDay, update_tdo
from quarterly.timemodel import session_times, to_ny, trading_day

log = get_logger(__name__)


class Ssmt945Engine(PmsbEngine):
    def __init__(self, cfg: QuarterlyConfig, verbose: bool = True):
        self.tdo: Dict[str, SymbolDay] = {}
        self.last_close: Dict[str, float] = {}
        super().__init__(cfg, verbose=verbose)
        self.pc = cfg.ssmt945

    def _new_day(self, day: date) -> None:
        self.day = day
        self.days = {s: PmsbDay() for s in self.symbols}
        self.context = {}
        self.tdo = {}
        self.last_close = {}
        self._reset()
        log.info("new trading day", extra={"day": str(day), "strategy": "ssmt945", "smt": list(self.pc.smt),
                                           "trade": self.pc.trade})

    def on_minute(self, ts, bars: Dict[str, Bar], has_position: Callable[[str], bool] = lambda s: False
                  ) -> List[Decision]:
        ts = to_ny(ts)
        fresh = self.last_ts is None or ts > self.last_ts
        out = super().on_minute(ts, bars, has_position)
        if fresh and self.day == trading_day(ts):
            t = session_times(self.day, self.cfg.session_start_hour)
            for s, b in bars.items():
                update_tdo(self.tdo.setdefault(s, SymbolDay()), b, t, self.cfg)
                self.last_close[s] = b.close
        return out

    def _close(self, s: str, bars: Dict[str, Bar]) -> Optional[float]:
        b = bars.get(s)
        return b.close if b is not None else self.last_close.get(s)   # no print this minute: last close

    def _signal(self, ts: pd.Timestamp, bars: Dict[str, Bar]):
        smt = list(self.pc.smt)
        if any(s not in self.rng or s not in self.win for s in smt):
            return None
        for d, firsts in ((-1, self.first_h), (1, self.first_l)):
            swept = [s for s in smt if s in firsts]
            if not 0 < len(swept) < len(smt):
                continue
            closes = [self._close(s, bars) for s in swept]
            if any(c is None for c in closes):
                continue
            if all((c < self.rng[s][0]) if d == -1 else (c > self.rng[s][1]) for s, c in zip(swept, closes)):
                lead = min(swept, key=lambda s: (firsts[s], smt.index(s)))
                return d, lead
        return None

    def _decide(self, ts: pd.Timestamp, bars: Dict[str, Bar], d: int, lead: str, in_position: bool) -> Decision:
        pc, sym = self.pc, self.pc.trade
        smt = list(pc.smt)
        swept = [s for s in smt if s in (self.first_h if d == -1 else self.first_l)]
        tag = (f"09:45 micro {'bearish' if d == -1 else 'bullish'} SSMT "
               f"({'+'.join(swept)} took the {pc.range_start[0]:02d}:{pc.range_start[1]:02d}-"
               f"{pc.range_end[0]:02d}:{pc.range_end[1]:02d} {'high' if d == -1 else 'low'} and closed back inside, "
               f"{'+'.join(s for s in smt if s not in swept)} did not)")
        dec = Decision(sym, ts, None, bias="BUY" if d == 1 else "SELL", in_window=True,
                       smt_bull=d == 1, smt_bear=d == -1)
        b, rg, w = bars.get(sym), self.rng.get(sym), self.win.get(sym)
        tdo = self.tdo.get(sym).tdo if sym in self.tdo else None
        r: List[str] = []
        if b is None or rg is None or w is None:
            r.append(f"no {sym} bar / range")
        else:
            entry = b.close                               # estimate; fills at the next bar open
            stop = w[0] + pc.stop_buffer if d == -1 else w[2] - pc.stop_buffer
            risk = d * (entry - stop)
            dec.levels = {"close": entry, "range_high": rg[0], "range_low": rg[1],
                          "window_high": w[0], "window_low": w[2], "tdo": tdo}
            if (d == 1 and not pc.allow_longs) or (d == -1 and not pc.allow_shorts):
                r.append("side disabled")
            if risk <= 0:
                r.append(f"close {entry:.2f} already through the stop {stop:.2f}")
            if pc.premium == "tdo":
                if tdo is None:
                    r.append(f"no True Day Open for {sym}")
                elif d * (entry - tdo) >= 0:
                    r.append(f"close {entry:.2f} {'below' if d == -1 else 'above'} the True Day Open {tdo:.2f} "
                             f"({'sells need premium' if d == -1 else 'buys need discount'})")
        if in_position:
            r.append("already in a position")
        if sym in self.days and self.days[sym].trades >= pc.max_trades_per_day:
            r.append(f"trade limit reached ({pc.max_trades_per_day} today)")
        if r:
            dec.reasons = [f"{tag}: {sym} not traded"] + r
            (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
            return dec
        side = LONG if d == 1 else SHORT
        target = max(0.01, entry + d * pc.target_rr * risk)
        dec.action, dec.entry, dec.stop, dec.target, dec.risk_per_share = side, entry, stop, round(target, 4), risk
        self.context[sym] = {"smt_ts": ts, "model": tag}
        dec.reasons = [f"{side} {sym}: {tag}, stop {stop:.2f}, target {target:.2f} ({pc.target_rr:g}R)"]
        (log.info if self.verbose else log.debug)("decision", extra=dec.as_dict())
        return dec

    def state_summary(self) -> Dict:
        return {"ssmt945": {"range": {s: [round(x, 2) for x in v] for s, v in self.rng.items()},
                            "tdo": {s: v.tdo for s, v in self.tdo.items()},
                            "swept_high": sorted(self.first_h), "swept_low": sorted(self.first_l),
                            "fired": self.done, "trades": {s: d.trades for s, d in self.days.items()}}}

