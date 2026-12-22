"""Research: ICT / Quarterly Theory SMT setups on QQQ / SPY / DIA 1-minute bars (Alpaca boats + SIP cache).

Stands alone: it reads the bar cache only and does not touch the bot's strategies.

    python scripts/ict_smt_research.py                  # build candidates + grid, write results/research/ict_*
    python scripts/ict_smt_research.py --split 2026-01-01

Stage 1 - setups. A setup is a reference range (the liquidity) and a trade window, NY time, bar open times:
  fixed windows   o930_*  (09:30 open), o945_* (after the 09:30-09:45 opening range), sb_am_* / sb_pm_* (silver
                  bullet hours 10-11 / 14-15)
  sequential SMT  ssmt90_* (90-minute quarter vs the one before), ssmtH_* (hour vs hour), ssmtM_* (22.5-minute
                  micro quarter vs the one before), on the Quarterly Theory clock from 18:00 NY.
Inside the window, SMT = some but not all of the three indices have traded beyond their own reference high
(bearish) / low (bullish) since the window began. Confirmation of the sweep, per mode:
  reclaim  every index that swept has closed back inside its reference range
  cisd     the first sweeper closes beyond the open of the run of candles that delivered its extreme
  mss      the first sweeper closes beyond the low (high) of the 5 bars before its extreme bar
The first confirmed signal of the window (either side) is the setup of the day. Each index gives a candidate:
entry at the next bar open, stop at its own extreme in the window so far.

Stage 2 - exits. Targets 1 / 1.5 / 2 / 2.5 / 3 / 4 R or 'liq' (the opposite side of the reference range), held to
15:55 or at most 60 minutes. A bar touching stop and target counts as the stop. Costs: adverse slippage of
$0.01 (QQQ / SPY) or $0.02 (DIA) a share on the entry and on stop / time exits.

Stage 3 - filters and picks, Quarterly Theory first: premium / discount against the True Day Open (00:00),
the NY true open (07:30) or the 09:30 open; previous day's direction. Pick the sweeper, the laggard (the index
that failed to sweep), QQQ or SPY. Minimum stop size. Every combination is scored in sample (before --split)
and out of sample (after), so the choice is made on the first period and checked on the second.
"""
from __future__ import annotations

import argparse
import glob
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "quarterly" / "boats+sip" / "DIA-QQQ-SPY"
OUT = ROOT / "results" / "research"
SYMS = ("QQQ", "SPY", "DIA")
SLIP = {"QQQ": 0.01, "SPY": 0.01, "DIA": 0.02}
RRS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
SMT_IDX = (0, 1, 2)                 # indices compared for SMT; (0, 1) = QQQ vs SPY only
N = 1440


def ix(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return ((h * 60 + m) - 18 * 60) % 1440


def lbl(i: int) -> str:
    t = (i + 18 * 60) % 1440
    return f"{t // 60:02d}{t % 60:02d}"


FLAT = ix("15:55")


def setups():
    s = {
        # 09:30 open
        "o930_pre":    (ix("08:00"), ix("09:30"), ix("09:30"), ix("10:00")),
        "o930_h9":     (ix("09:00"), ix("09:30"), ix("09:30"), ix("10:00")),
        "o930_q2":     (ix("07:30"), ix("09:00"), ix("09:30"), ix("10:00")),
        # 09:45, after the opening range
        "o945_or":     (ix("09:30"), ix("09:45"), ix("09:45"), ix("10:15")),
        "o945_or15":   (ix("09:30"), ix("09:45"), ix("09:45"), ix("10:00")),
        "o945_pre":    (ix("08:00"), ix("09:45"), ix("09:45"), ix("10:15")),
        # silver bullet
        "sb_am_930":   (ix("09:30"), ix("10:00"), ix("10:00"), ix("11:00")),
        "sb_am_pre":   (ix("08:00"), ix("10:00"), ix("10:00"), ix("11:00")),
        "sb_pm_lunch": (ix("12:00"), ix("13:30"), ix("14:00"), ix("15:00")),
    }
    # sequential SMT: current quarter vs previous quarter
    for a, b in (("07:30", "09:00"), ("09:00", "10:30"), ("12:00", "13:30")):
        r0, r1 = ix(a), ix(b)
        s[f"ssmt90_{lbl(r1)}"] = (r0, r1, r1, r1 + 90)
    for h in ("09:00", "10:00", "13:00", "14:00"):
        r0 = ix(h)
        s[f"ssmtH_{lbl(r0 + 60)}"] = (r0, r0 + 60, r0 + 60, r0 + 120)
    q = 22.5
    for k in range(int(ix("09:00") // q), int(ix("11:00") // q) + 1):
        s[f"ssmtM_{lbl(int(np.ceil(k * q)))}"] = (int(np.ceil((k - 1) * q)), int(np.ceil(k * q)),
                                                  int(np.ceil(k * q)), int(np.ceil((k + 1) * q)))
    for k in range(int(np.ceil(ix("13:30") / q)), int(ix("15:00") // q)):
        s[f"ssmtM_{lbl(int(np.ceil(k * q)))}"] = (int(np.ceil((k - 1) * q)), int(np.ceil(k * q)),
                                                  int(np.ceil(k * q)), int(np.ceil((k + 1) * q)))
    return s


# ------------------------------------------------------------------ data
def load_days():
    days = []
    for f in sorted(glob.glob(str(CACHE / "*.csv"))):
        d = pd.read_csv(f)
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.tz_convert("America/New_York")
        d["i"] = ((d.ts.dt.hour * 60 + d.ts.dt.minute) - 1080) % 1440
        arr = np.full((4, 3, N), np.nan)
        for k, s in enumerate(SYMS):
            g = d[d.symbol == s]
            for j, c in enumerate(("open", "high", "low", "close")):
                arr[j, k, g.i.values] = g[c].values
        # RTH must be complete enough
        rth = slice(ix("09:30"), ix("16:00"))
        if np.isnan(arr[3, :, rth]).mean(axis=1).max() > 0.05:
            continue
        # forward fill gaps with flat bars
        for k in range(3):
            c = pd.Series(arr[3, k]).ffill().bfill().values
            miss = np.isnan(arr[3, k])
            for j in range(4):
                arr[j, k, miss] = c[miss]
        days.append((pd.Timestamp(Path(f).stem).date(), arr))
    return days


# ------------------------------------------------------------------ stage 1
def cisd_level(O, C, j, up):
    """Open of the run of up-close (up) / down-close candles that delivered the extreme at bar j: the last such
    candle at or before j, back to the first of its run. No such candle within 10 bars: the open of bar j."""
    same = (lambda i: C[i] > O[i]) if up else (lambda i: C[i] < O[i])
    i = j
    while i > j - 10 and not same(i):
        i -= 1
    if not same(i):
        return O[j]
    while i - 1 > j - 30 and same(i - 1):
        i -= 1
    return O[i]


def scan(day, arr, name, r0, r1, w0, w1, confirm):
    O, H, L, C = arr
    refH, refL = H[:, r0:r1].max(1), L[:, r0:r1].min(1)
    wh = np.full(3, -np.inf); wl = np.full(3, np.inf)
    whi = np.zeros(3, int); wli = np.zeros(3, int)
    first_h = [None] * 3; first_l = [None] * 3
    for t in range(w0, min(w1, FLAT - 1)):
        for k in range(3):
            if H[k, t] > wh[k]:
                wh[k], whi[k] = H[k, t], t
            if L[k, t] < wl[k]:
                wl[k], wli[k] = L[k, t], t
            if first_h[k] is None and H[k, t] > refH[k]:
                first_h[k] = t
            if first_l[k] is None and L[k, t] < refL[k]:
                first_l[k] = t
        for side in ("S", "L"):
            firsts = first_h if side == "S" else first_l
            swept = [k for k in SMT_IDX if firsts[k] is not None]
            if not (0 < len(swept) < len(SMT_IDX)):
                continue
            lead = min(swept, key=lambda k: firsts[k])
            if side == "S":
                if confirm == "reclaim":
                    ok = all(C[k, t] < refH[k] for k in swept)
                elif confirm == "cisd":
                    ok = t > whi[lead] and C[lead, t] < cisd_level(O[lead], C[lead], whi[lead], up=True)
                else:
                    a = max(w0 - 5, whi[lead] - 5)
                    ok = t > whi[lead] and C[lead, t] < L[lead, a:whi[lead]].min() if whi[lead] > a else False
            else:
                if confirm == "reclaim":
                    ok = all(C[k, t] > refL[k] for k in swept)
                elif confirm == "cisd":
                    ok = t > wli[lead] and C[lead, t] > cisd_level(O[lead], C[lead], wli[lead], up=False)
                else:
                    a = max(w0 - 5, wli[lead] - 5)
                    ok = t > wli[lead] and C[lead, t] > H[lead, a:wli[lead]].max() if wli[lead] > a else False
            if ok:
                return t, side, swept, refH, refL, wh.copy(), wl.copy()
    return None


def exits(arr, k, side, e, entry, stop, liq, sym):
    """R per target (RRS + liq) for holds eod / 60 minutes, net of slippage."""
    H, L, C = arr[1, k], arr[2, k], arr[3, k]
    risk = abs(entry - stop)
    sl = SLIP[sym]
    out = {}
    for hold, end in (("eod", FLAT), ("60", min(FLAT, e + 60))):
        hh, ll = H[e:end + 1], L[e:end + 1]
        if side == "S":
            sh = np.nonzero(hh >= stop)[0]
        else:
            sh = np.nonzero(ll <= stop)[0]
        js = sh[0] if len(sh) else 10 ** 6
        targets = {f"{r:g}R": (entry - r * risk if side == "S" else entry + r * risk) for r in RRS}
        targets["liq"] = liq
        for name, tg in targets.items():
            if tg is None or (side == "S" and tg >= entry) or (side == "L" and tg <= entry):
                out[f"{name}_{hold}"] = np.nan
                continue
            th = np.nonzero(ll <= tg)[0] if side == "S" else np.nonzero(hh >= tg)[0]
            jt = th[0] if len(th) else 10 ** 6
            if jt < js:
                pnl = abs(tg - entry) - sl
            elif js < 10 ** 6:
                pnl = -risk - 2 * sl
            else:
                px = C[min(end, len(C) - 1)]
                pnl = (entry - px if side == "S" else px - entry) - 2 * sl
            out[f"{name}_{hold}"] = pnl / risk
    return out


def candidates(days):
    rows = []
    S = setups()
    rth_oc = {d: (a[0, :, ix("09:30")], a[3, :, ix("15:59")]) for d, a in days}
    prev = {}
    for (d0, _), (d1, _) in zip(days, days[1:]):
        prev[d1] = d0
    for day, arr in days:
        O, H, L, C = arr
        tdo, nyto, o930 = O[:, ix("00:00")], O[:, ix("07:30")], O[:, ix("09:30")]
        pd_dir = None
        if day in prev:
            po, pc = rth_oc[prev[day]]
            pd_dir = np.sign(pc - po)
        for name, (r0, r1, w0, w1) in S.items():
            for confirm in ("reclaim", "cisd", "mss"):
                sig = scan(day, arr, name, r0, r1, w0, w1, confirm)
                if sig is None:
                    continue
                t, side, swept, refH, refL, wh, wl = sig
                e = t + 1
                for k, sym in enumerate(SYMS):
                    entry = O[k, e]                    # slippage is charged in exits()
                    stop = wh[k] if side == "S" else wl[k]
                    if (side == "S" and stop <= entry) or (side == "L" and stop >= entry):
                        continue
                    liq = refL[k] if side == "S" else refH[k]
                    sgn = 1 if side == "S" else -1     # premium for shorts = price above the level
                    row = dict(day=day, setup=name, confirm=confirm, sym=sym, side=side,
                               role="sweeper" if k in swept else "laggard", n_swept=len(swept),
                               sig=lbl(t), entry=entry, stop=stop, risk_pct=100 * abs(entry - stop) / entry,
                               tdo_ok=sgn * (entry - tdo[k]) > 0, nyto_ok=sgn * (entry - nyto[k]) > 0,
                               o930_ok=sgn * (entry - o930[k]) > 0 if e > ix("09:30") else np.nan,
                               pd_ok=(pd_dir is not None and pd_dir[k] == (-1 if side == "S" else 1)),
                               dow=pd.Timestamp(day).dayofweek)
                    row.update(exits(arr, k, side, e, entry, stop, liq, sym))
                    rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ stage 3
BIAS = {"none": None, "tdo": ["tdo_ok"], "nyto": ["nyto_ok"], "tdo+nyto": ["tdo_ok", "nyto_ok"],
        "o930": ["o930_ok"], "pd": ["pd_ok"], "tdo+pd": ["tdo_ok", "pd_ok"]}
PICKS = ("sweeper", "laggard", "QQQ", "SPY")
MINRISK = (0.0, 0.05, 0.1, 0.15)


def pick(df, how):
    if how in ("QQQ", "SPY"):
        return df[df.sym == how]
    d = df[df.role == how]
    return d.sort_values("risk_pct", ascending=False).drop_duplicates(["day", "setup", "confirm"])


def stats(r: pd.Series, days: pd.Series):
    r = r.dropna()
    if len(r) == 0:
        return dict(n=0)
    eq = r.cumsum()
    dd = (eq - eq.cummax().clip(lower=0)).min()
    m = r.groupby(pd.to_datetime(days[r.index]).dt.to_period("M")).sum()
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(r), win=(r > 0).mean(), avgR=r.mean(), totR=r.sum(), pf=w / l if l else np.inf,
                maxdd=dd, pos_months=(m > 0).mean())


def grid(cand, split):
    split = pd.Timestamp(split).date()
    res = []
    cols = [c for c in cand.columns if c.endswith("_eod") or c.endswith("_60")]
    for (setup, confirm), g in cand.groupby(["setup", "confirm"]):
        for how in PICKS:
            p = pick(g, how)
            for bname, bcols in BIAS.items():
                b = p if not bcols else p[p[bcols].fillna(False).all(axis=1)]
                for mr in MINRISK:
                    f = b[b.risk_pct >= mr].sort_values("day")
                    if len(f) < 20:
                        continue
                    ins, oos = f.day < split, f.day >= split
                    for col in cols:
                        a = stats(f.loc[ins, col], f.day)
                        o = stats(f.loc[oos, col], f.day)
                        t = stats(f[col], f.day)
                        if t.get("n", 0) < 20:
                            continue
                        res.append(dict(setup=setup, confirm=confirm, pick=how, bias=bname, min_risk=mr,
                                        exit=col, **{f"is_{k}": v for k, v in a.items()},
                                        **{f"oos_{k}": v for k, v in o.items()},
                                        **{f"all_{k}": v for k, v in t.items()}))
    return pd.DataFrame(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2026-01-01")
    ap.add_argument("--reuse", action="store_true", help="reuse results/research/ict_candidates.parquet")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cpath = OUT / "ict_candidates.pkl"
    if args.reuse and cpath.exists():
        cand = pd.read_pickle(cpath)
    else:
        days = load_days()
        print(f"{len(days)} days {days[0][0]} .. {days[-1][0]}")
        cand = candidates(days)
        cand.to_pickle(cpath)
    print(f"{len(cand)} candidates")
    g = grid(cand, args.split)
    g.to_csv(OUT / "ict_grid.csv", index=False)
    print(f"{len(g)} configurations -> {OUT / 'ict_grid.csv'}")


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ final report
# Families that stayed positive across most filter / exit variants in both periods (see ict_grid_equity.csv).
FAMILIES = {
    "0930 open (07:30-09:00 range), MSS, QQQ": ("o930_q2", "mss", "QQQ"),
    "0930 open (09:00-09:30 range), CISD, sweeper": ("o930_h9", "cisd", "sweeper"),
    "09:22-09:45 micro SSMT, MSS, SPY": ("ssmtM_0923", "mss", "SPY"),
    "09:45 micro SSMT, reclaim, SPY": ("ssmtM_0945", "reclaim", "SPY"),
    "PM silver bullet 14-15, MSS, QQQ": ("sb_pm_lunch", "mss", "QQQ"),
}
QT_BIAS = ("none", "tdo", "nyto", "tdo+nyto")


def weight(df):
    """% of equity per 1R as the bot sizes: 1% risk, position value <= 4x equity."""
    return np.minimum(1.0, 4 * df.risk_pct)


def choose(cand, setup, confirm, how, split):
    """Pick bias and exit on the in-sample period only (mean % equity per trade, at least 40 trades)."""
    p = pick(cand[(cand.setup == setup) & (cand.confirm == confirm)], how)
    best = None
    for b in QT_BIAS:
        f = p if not BIAS[b] else p[p[BIAS[b]].fillna(False).astype(bool).all(axis=1)]
        f = f[f.day < split]
        for ex in [c for c in f.columns if c.endswith("_eod") or c.endswith("_60")]:
            r = (f[ex] * weight(f)).dropna()
            if len(r) >= 40 and (best is None or r.mean() > best[0]):
                best = (r.mean(), b, ex)
    return best


def trades_for(cand, setup, confirm, how, bias, ex):
    p = pick(cand[(cand.setup == setup) & (cand.confirm == confirm)], how)
    f = p if not BIAS[bias] else p[p[BIAS[bias]].fillna(False).astype(bool).all(axis=1)]
    f = f.dropna(subset=[ex]).sort_values("day").copy()
    f["R"] = f[ex]
    f["eq_pct"] = f[ex] * weight(f)
    return f


def summarize(f, split):
    r, e = f.R, f.eq_pct
    eq = e.cumsum()
    half = pd.to_datetime(f.day).dt.year.astype(str) + np.where(pd.to_datetime(f.day).dt.month <= 6, "H1", "H2")
    m = e.groupby(pd.to_datetime(f.day).dt.to_period("M")).sum()
    return dict(trades=len(f), win=(r > 0).mean(), avg_R=r.mean(), eq_per_trade=e.mean(), total_eq=e.sum(),
                pf=e[e > 0].sum() / -e[e < 0].sum(), max_dd_eq=(eq - eq.cummax().clip(lower=0)).min(),
                pos_months=(m > 0).mean(), is_eq=e[f.day < split].sum(), oos_eq=e[f.day >= split].sum(),
                halves=" ".join(f"{h}:{v:+.1f}" for h, v in e.groupby(half).sum().items()))


def report(split="2026-01-01"):
    split = pd.Timestamp(split).date()
    cand = pd.read_pickle(OUT / "ict_candidates.pkl")
    rows, books = [], []
    for label, (s, c, how) in FAMILIES.items():
        _, b, ex = choose(cand, s, c, how, split)
        f = trades_for(cand, s, c, how, b, ex)
        f["strategy"] = label
        books.append(f)
        rows.append(dict(strategy=label, bias=b, exit=ex, **summarize(f, split)))
    rep = pd.DataFrame(rows)
    allt = pd.concat(books)
    allt.to_csv(OUT / "ict_final_trades.csv", index=False)
    rep.to_csv(OUT / "ict_final_report.csv", index=False)
    return rep, allt
