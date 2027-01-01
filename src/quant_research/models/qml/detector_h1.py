"""Advanced H1 QML detector — dual retest-target variants (body vs wick).

Sequence (Master assignment §4, user-confirmed geometry):
  shoulder (confirmed k=3 fractal swing) -> head (first higher high / lower
  low within `head_deadline` bars) -> intervening opposite swing -> MSS
  (candle CLOSE beyond it, within `mss_deadline` bars of the head) -> retest
  of the shoulder target within `retest_deadline` bars -> rejection close
  (VALID QML, entry) or invalidation close (failed retest).

Retest targets (compared empirically):
  body : bearish max(open,close) / bullish min(open,close) of the shoulder candle
  wick : the shoulder swing extreme

Causality: swings confirm k bars after their extreme; the MSS search starts
only after the head's confirmation bar. Features use bars <= entry only.
One event per head (dedup); both variants scanned per candidate.

Labels: rejected (valid) / failed_retest / confirmed_retest / no_retest;
counts also record no_mss / no_head / no_intervening_low.

Day handling is boundary-driven (works for uniform 23-bar days and ragged
test frames alike): daily levels attach to bars via the calendar index.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

DEFAULTS = dict(
    k=3, head_deadline=60, mss_deadline=60, retest_deadline=48,
    retest_tol=0.15, invalidation_tol=0.10,
)


def atr14(df: pd.DataFrame) -> np.ndarray:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().to_numpy()


def fractal_swings(high: np.ndarray, low: np.ndarray, k: int):
    from numpy.lib.stride_tricks import sliding_window_view

    n = len(high)
    if n < 2 * k + 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    hw = sliding_window_view(high, 2 * k + 1)
    is_hi = (hw[:, k] >= hw[:, :k].max(1)) & (hw[:, k] > hw[:, k + 1:].max(1))
    lw = sliding_window_view(low, 2 * k + 1)
    is_lo = (lw[:, k] <= lw[:, :k].min(1)) & (lw[:, k] < lw[:, k + 1:].min(1))
    return np.flatnonzero(is_hi) + k, np.flatnonzero(is_lo) + k


def day_boundaries(h1: pd.DataFrame):
    dates = pd.DatetimeIndex(h1.index).normalize()
    uniq, day_of_bar = np.unique(dates, return_inverse=True)
    n_days = len(uniq)
    day_start = np.searchsorted(day_of_bar, np.arange(n_days))
    day_end = np.append(day_start[1:], len(dates))
    return day_of_bar, day_start, day_end, n_days


def build_level_book(daily: pd.DataFrame, c: np.ndarray, day_of_bar, day_start, day_end, n_days):
    """SBR/RBS: daily lows/highs broken within 10 days, active 30 days after."""
    lows = daily["low"].to_numpy()
    highs = daily["high"].to_numpy()
    per_day: list[list] = [[] for _ in range(n_days)]
    for j in range(n_days - 1):
        e = day_end[j + 10] if j + 10 < n_days else len(c)
        seg = c[day_start[j + 1]: e]
        if not len(seg):
            continue
        brk = np.flatnonzero(seg < lows[j])
        if len(brk):
            fb = day_start[j + 1] + int(brk[0])
            for d in range(day_of_bar[fb], min(day_of_bar[fb] + 30, n_days)):
                per_day[d].append((float(lows[j]), "SBR"))
        brk = np.flatnonzero(seg > highs[j])
        if len(brk):
            fb = day_start[j + 1] + int(brk[0])
            for d in range(day_of_bar[fb], min(day_of_bar[fb] + 30, n_days)):
                per_day[d].append((float(highs[j]), "RBS"))
    return per_day


def _nearest_level(i, c, atr, day, per_day, dph, dpl, dpo, dpc, at_cut=0.5):
    cands = []
    if day >= 1:
        cands += [(dph[day], "PDH"), (dpl[day], "PDL"), (dpo[day], "PDO"), (dpc[day], "PDC")]
    cands += per_day[day]
    best, btype = np.inf, ""
    for price, typ in cands:
        if price != price:  # NaN
            continue
        d = abs(c[i] - price) / atr[i]
        if d < best:
            best, btype = d, typ
    return best, btype, int(best <= at_cut)


def detect_events(h1: pd.DataFrame, daily: pd.DataFrame, cfg: dict | None = None) -> tuple[list[dict], dict]:
    cfg = {**DEFAULTS, **(cfg or {})}
    k = cfg["k"]
    o = h1["open"].to_numpy()
    h = h1["high"].to_numpy()
    l = h1["low"].to_numpy()
    c = h1["close"].to_numpy()
    n = len(c)
    atr = atr14(h1)
    atr_med = pd.Series(atr).rolling(500, min_periods=100).mean().to_numpy()
    hi_idx, lo_idx = fractal_swings(h, l, k)
    hi_p, lo_p = h[hi_idx], l[lo_idx]
    day_of_bar, day_start, day_end, n_days = day_boundaries(h1)
    per_day = build_level_book(daily, c, day_of_bar, day_start, day_end, n_days)
    dph = np.concatenate(([np.nan], daily["high"].to_numpy()[:-1]))
    dpl = np.concatenate(([np.nan], daily["low"].to_numpy()[:-1]))
    dpo = np.concatenate(([np.nan], daily["open"].to_numpy()[:-1]))
    dpc = np.concatenate(([np.nan], daily["close"].to_numpy()[:-1]))

    counts: Counter = Counter()
    events: list[dict] = []

    for bearish in (True, False):
        if bearish:
            sh_idx, sh_p = hi_idx, hi_p
            op_idx, op_p = lo_idx, lo_p
        else:
            sh_idx, sh_p = lo_idx, lo_p
            op_idx, op_p = hi_idx, hi_p
        used: set[int] = set()
        direction = "bearish" if bearish else "bullish"
        for a in range(len(sh_idx)):
            i1 = int(sh_idx[a])
            p1 = float(sh_p[a])
            if i1 < 60 or i1 >= n - 10 or np.isnan(atr[i1]):
                continue
            bslot, i2, p2 = -1, -1, 0.0
            bb = a + 1
            while bb < len(sh_idx) and sh_idx[bb] - i1 <= cfg["head_deadline"]:
                better = sh_p[bb] > p1 if bearish else sh_p[bb] < p1
                if better:
                    bslot, i2, p2 = bb, int(sh_idx[bb]), float(sh_p[bb])
                    break
                bb += 1
            if i2 < 0:
                counts["no_head"] += 1
                continue
            if bslot in used:
                continue
            o0 = int(np.searchsorted(op_idx, i1, "right"))
            o1 = int(np.searchsorted(op_idx, i2, "left"))
            if o1 <= o0:
                counts["no_intervening_low"] += 1
                continue
            ref = float(op_p[o0:o1].min() if bearish else op_p[o0:o1].max())
            s2c = i2 + k
            end = min(i2 + cfg["mss_deadline"], n)
            if s2c >= end:
                continue
            seg = c[s2c:end]
            broke = np.flatnonzero(seg < ref if bearish else seg > ref)
            if len(broke) == 0:
                counts["no_mss"] += 1
                continue
            mss = s2c + int(broke[0])
            used.add(bslot)
            targets = (
                ("body", max(o[i1], c[i1]) if bearish else min(o[i1], c[i1])),
                ("wick", p1),
            )
            for variant, target in targets:
                w0, w1 = mss + 1, min(mss + 1 + cfg["retest_deadline"], n)
                if w0 >= w1:
                    continue
                if bearish:
                    touch = h[w0:w1] >= target - cfg["retest_tol"] * atr[w0:w1]
                    inv = c[w0:w1] > target + cfg["invalidation_tol"] * atr[w0:w1]
                    rej_of = c[w0:w1] < target
                else:
                    touch = l[w0:w1] <= target + cfg["retest_tol"] * atr[w0:w1]
                    inv = c[w0:w1] < target - cfg["invalidation_tol"] * atr[w0:w1]
                    rej_of = c[w0:w1] > target
                t_idx = np.flatnonzero(touch)
                i_idx = np.flatnonzero(inv)
                r_idx = np.flatnonzero(rej_of)
                ti = int(t_idx[0]) if len(t_idx) else -1
                ii = int(i_idx[0]) if len(i_idx) else -1
                label, entry_i, touch_i = "no_retest", -1, -1
                if ti >= 0:
                    touch_i = ti
                    ri = r_idx[r_idx >= ti]
                    rj = int(ri[0]) if len(ri) else -1
                    if rj >= 0 and (ii < 0 or rj <= ii):
                        label, entry_i = "rejected", rj
                    elif ii >= 0:
                        label, entry_i = "failed_retest", ii
                    else:
                        label = "confirmed_retest"
                elif ii >= 0:
                    label, entry_i = "failed_retest", ii
                events.append({
                    "direction": direction, "variant": variant, "label": label,
                    "i_shoulder": i1, "i_head": i2, "p_head": round(p2, 4),
                    "p_ref": round(ref, 4), "i_mss": mss, "target": round(target, 4),
                    "i_touch": mss + 1 + touch_i if touch_i >= 0 else -1,
                    "i_entry": mss + 1 + entry_i if entry_i >= 0 else -1,
                })
                if label == "rejected":
                    i = mss + 1 + entry_i
                    entry_price = c[i]
                    day = int(day_of_bar[i])
                    ldist, ltype, latlvl = _nearest_level(
                        i, c, atr, day, per_day, dph, dpl, dpo, dpc)
                    prev = i2 - 1
                    uw_cur = h[i2] - max(o[i2], c[i2])
                    uw_prev = h[prev] - max(o[prev], c[prev])
                    lw_cur = l[i2] - min(o[i2], c[i2])
                    lw_prev = l[prev] - min(o[prev], c[prev])
                    if bearish:
                        ts_flag = (c[prev] > o[prev]) and (c[i2] < o[i2]) and uw_cur > uw_prev
                        sweep = c[i2] < p1
                        rej_str = (o[i] - c[i]) / atr[i]
                    else:
                        ts_flag = (c[prev] < o[prev]) and (c[i2] > o[i2]) and lw_cur < lw_prev
                        sweep = c[i2] > p1
                        rej_str = (c[i] - o[i]) / atr[i]
                    mday = int(day_of_bar[mss])
                    if bearish:
                        bos = 0 if np.isnan(dpl[mday]) else int(c[mss] < dpl[mday])
                    else:
                        bos = 0 if np.isnan(dph[mday]) else int(c[mss] > dph[mday])
                    ti_abs = touch_i + mss + 1
                    ev = events[-1]
                    ev.update({
                        "entry_price": round(float(entry_price), 4),
                        "atr_entry": round(float(atr[i]), 4),
                        "level_dist_atr": round(float(ldist), 3), "level_type": ltype,
                        "at_level": latlvl,
                        "sweep": int(sweep), "ts": int(ts_flag), "bos": bos,
                        "mss_disp_atr": round(float((ref - c[mss]) / atr[mss] if bearish
                                                    else (c[mss] - ref) / atr[mss]), 3),
                        "trend48": int(np.sign(c[i] - c[i - 48])) if i >= 48 else 0,
                        "atr_ratio": round(float(atr[i] / atr_med[i]), 3) if not np.isnan(atr_med[i]) else np.nan,
                        "retest_q": round(float((target - h[ti_abs]) / atr[ti_abs]), 3) if bearish
                                    else round(float((l[ti_abs] - target) / atr[ti_abs]), 3),
                        "rej_str": round(float(rej_str), 3),
                        "dir_int": -1 if bearish else 1,
                    })
    return events, dict(counts)
