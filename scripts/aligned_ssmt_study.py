"""Research: sequential SMT (SSMT) across NQ / ES / YM futures, entries only in the "aligned" quarter of each
session, where the session, 90-minute and micro quarter numbers are the same (1-1-1 Asia, 2-2-2 London,
3-3-3 NY, 4-4-4 PM; digit sums 3 / 6 / 9 / 12->3).

    python scripts/aligned_ssmt_study.py                         # data/cache/futures/*_1m_2026-11.csv
    python scripts/aligned_ssmt_study.py --cost 0.25             # points of slippage per side, NQ-equivalent

Quarter clock as quarterly/nano369.py: from 18:00 NY, session 6 h, 90m, micro 22.5 min, nano 5.625 min.
Windows (bar open times):  Asia 18:00-18:22  London 01:53-02:14  NY 09:45-10:07  PM 17:38-17:59 (CME closed).

SSMT on cycle C (nano / micro / 90m): in the current C quarter, one or two of the three markets trade beyond
the previous C quarter's high (bearish) or low (bullish) while the rest do not. Confirmed when every market
that swept has closed back inside the previous quarter's range. Only one SSMT per quarter per side.

Trade: the first confirmed SSMT whose confirmation falls inside the aligned window (for the 90m cycle, any
confirmation earlier in the same 90m quarter also counts and is entered at the first window bar).
Entry at the next bar open, stop at the traded market's own extreme of the current C quarter (the sweep high
for shorts / low for longs), targets at 1R / 2R / 3R, otherwise closed at the session end (or 16:59 NY).
A bar that touches both stop and target counts as the stop (conservative). One trade per window per market.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quarterly.nano369 import LENGTH, minutes_into_day  # noqa: E402
from quarterly.timemodel import trading_day  # noqa: E402

MARKETS = ("NQ", "ES", "YM")
SESSIONS = {1: "Asia", 2: "London", 3: "NY", 4: "PM"}
RS = (1.0, 2.0, 3.0)
CYCLES = ("nano", "micro", "90m")


def load(month: str) -> pd.DataFrame:
    frames = {}
    for m in MARKETS:
        df = pd.read_csv(ROOT / f"data/cache/futures/{m}_1m_{month}.csv", index_col=0, parse_dates=True)
        frames[m] = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    joined = pd.concat(frames, axis=1, join="inner").dropna()          # minutes all three traded
    joined.index = pd.DatetimeIndex(joined.index).tz_convert("America/New_York")
    return joined


@dataclass
class Trade:
    cycle: str
    session: str
    market: str
    side: str
    signal_ts: str
    entry_ts: str
    entry: float
    stop: float
    risk: float
    swept: str
    r_1: float
    r_2: float
    r_3: float
    hold_r: float            # R at session end with no target (stop still active)


def quarter_ids(idx: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    m = np.array([minutes_into_day(t) for t in idx], dtype=float)
    day = np.array([trading_day(t).toordinal() for t in idx])
    out = {c: day * 1000 + (m // LENGTH[c]).astype(int) for c in ("nano", "micro", "90m", "session")}
    session = (m // 360).astype(int) + 1
    q90 = ((m % 360) // 90).astype(int) + 1
    micro = ((m % 90) // 22.5).astype(int) + 1
    out["aligned"] = np.where((session == q90) & (q90 == micro), session, 0)
    return out


def find_signals(df: pd.DataFrame, cycle: str, q: Dict[str, np.ndarray]) -> List[dict]:
    """Confirmed SSMTs on `cycle`: bar index of confirmation, direction, the markets that swept."""
    hi = {m: df[(m, "high")].to_numpy() for m in MARKETS}
    lo = {m: df[(m, "low")].to_numpy() for m in MARKETS}
    cl = {m: df[(m, "close")].to_numpy() for m in MARKETS}
    ids = q[cycle]
    sigs: List[dict] = []
    prev = cur = None
    fired = {"bear": False, "bull": False}
    key = None
    for i in range(len(df)):
        if ids[i] != key:
            # previous quarter must be the one right before (no gap over a closed market / weekend)
            prev = cur if (cur is not None and key is not None and ids[i] == key + 1) else None
            key = ids[i]
            cur = {m: [hi[m][i], lo[m][i], i] for m in MARKETS}
            fired = {"bear": False, "bull": False}
        else:
            for m in MARKETS:
                cur[m][0] = max(cur[m][0], hi[m][i])
                cur[m][1] = min(cur[m][1], lo[m][i])
        if prev is None:
            continue
        up = [m for m in MARKETS if cur[m][0] > prev[m][0]]
        dn = [m for m in MARKETS if cur[m][1] < prev[m][1]]
        bear, bull = 0 < len(up) < 3, 0 < len(dn) < 3
        if bear and not fired["bear"] and all(cl[m][i] < prev[m][0] for m in up):
            fired["bear"] = True
            sigs.append({"i": i, "dir": -1, "swept": "+".join(up), "qstart": cur[MARKETS[0]][2], "qkey": key})
        if bull and not fired["bull"] and all(cl[m][i] > prev[m][1] for m in dn):
            fired["bull"] = True
            sigs.append({"i": i, "dir": 1, "swept": "+".join(dn), "qstart": cur[MARKETS[0]][2], "qkey": key})
    return sigs


def simulate(df: pd.DataFrame, i_entry: int, market: str, d: int, stop: float, end: int, cost: float) -> Optional[dict]:
    o = df[(market, "open")].to_numpy()
    h = df[(market, "high")].to_numpy()
    lo = df[(market, "low")].to_numpy()
    c = df[(market, "close")].to_numpy()
    entry = o[i_entry] - d * cost
    risk = d * (entry - stop)
    if risk <= 0:
        return None
    res = {}
    for r in RS:
        tgt = entry + d * r * risk
        out = None
        for j in range(i_entry, end + 1):
            hit_stop = lo[j] <= stop if d == 1 else h[j] >= stop
            hit_tgt = h[j] >= tgt if d == 1 else lo[j] <= tgt
            if hit_stop:
                out = -1.0 - cost / risk
                break
            if hit_tgt:
                out = r - cost / risk
                break
        if out is None:
            out = d * (c[end] - cost * d - entry) / risk
        res[r] = out
    hold = None
    for j in range(i_entry, end + 1):
        if (lo[j] <= stop if d == 1 else h[j] >= stop):
            hold = -1.0 - cost / risk
            break
    if hold is None:
        hold = d * (c[end] - cost * d - entry) / risk
    return {"entry": entry, "risk": risk, "r": res, "hold": hold}


def run(df: pd.DataFrame, cost: float) -> pd.DataFrame:
    q = quarter_ids(df.index)
    idx = df.index
    aligned = q["aligned"]
    sess_id = q["session"]
    mins = np.array([t.hour * 60 + t.minute for t in idx])
    trades: List[Trade] = []
    for cycle in CYCLES:
        sigs = find_signals(df, cycle, q)
        taken = set()
        for s in sigs:
            i = s["i"]
            e = i + 1
            if e >= len(df):
                continue
            if aligned[e] == 0:
                if cycle != "90m":
                    continue
                # 90m: an SSMT confirmed earlier in the aligned 90m quarter is entered at the first window bar
                k = e
                while k < len(df) and q["90m"][k] == s["qkey"] and aligned[k] == 0:
                    k += 1
                if k >= len(df) or q["90m"][k] != s["qkey"] or aligned[k] == 0:
                    continue
                e = k
            sess = int(aligned[e])
            if q["90m"][e] != q["90m"][i] and cycle == "90m":
                continue
            # session end: last bar of this session that is before the 17:00 CME close
            end = e
            while end + 1 < len(df) and sess_id[end + 1] == sess_id[e] and mins[end + 1] != 17 * 60:
                end += 1
            for m in MARKETS:
                win_key = (cycle, sess_id[e], m)
                if win_key in taken:
                    continue
                qs = s["qstart"]
                hs = df[(m, "high")].to_numpy()[qs:e]
                ls = df[(m, "low")].to_numpy()[qs:e]
                stop = hs.max() if s["dir"] == -1 else ls.min()
                sim = simulate(df, e, m, s["dir"], stop, end, cost)
                if sim is None:
                    continue
                taken.add(win_key)
                trades.append(Trade(cycle, SESSIONS[sess], m, "SELL" if s["dir"] == -1 else "BUY",
                                    str(idx[i]), str(idx[e]), round(sim["entry"], 2), round(stop, 2),
                                    round(sim["risk"], 2), s["swept"], *(round(sim["r"][r], 3) for r in RS),
                                    round(sim["hold"], 3)))
    return pd.DataFrame([asdict(t) for t in trades])


def summarise(t: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    g = t.groupby(by)
    out = g.size().rename("trades").to_frame()
    for r in RS:
        col = f"r_{r:g}"
        out[f"win%_{r:g}R"] = g[col].apply(lambda x: 100 * (x > 0).mean()).round(1)
        out[f"avgR_{r:g}R"] = g[col].mean().round(2)
    out["win%_hold"] = g["hold_r"].apply(lambda x: 100 * (x > 0).mean()).round(1)
    out["avgR_hold"] = g["hold_r"].mean().round(2)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--month", default="2026-11")
    p.add_argument("--cost", type=float, default=0.0, help="slippage per side in price points")
    args = p.parse_args()
    df = load(args.month)
    t = run(df, args.cost)
    out = ROOT / "results" / "research"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"aligned_ssmt_trades_{args.month}.csv"
    t.to_csv(path, index=False)
    days = len({trading_day(x) for x in df.index})
    print(f"{args.month}: {len(df):,} common minutes, {days} trading days, NQ/ES/YM, cost {args.cost} pts/side\n")
    if t.empty:
        print("No trades.")
        return 0
    pd.set_option("display.width", 200)
    print("By SSMT cycle x session (all three markets traded):")
    print(summarise(t, ["cycle", "session"]).to_string(), "\n")
    print("By SSMT cycle x market:")
    print(summarise(t, ["cycle", "market"]).to_string(), "\n")
    print("By SSMT cycle x session x market:")
    print(summarise(t, ["cycle", "session", "market"]).to_string(), "\n")
    print(f"Trades: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
