"""QML (Quasimodo) detector v0.1 — event state machine.

Implements the sequence from the Master Spec (Part III) with all thresholds
from config/qml.yaml. Every stage is timestamped, and detection is causal:

  HTF interaction -> left-shoulder swing -> MSS -> retest of the head
  reference (the left-shoulder extreme, per our model) -> rejection or
  invalidation.

Statuses (real-time, no future info):
  confirmed    MSS has occurred (the pre-MSS 'developing' state is implicit:
               a shoulder that never gets an MSS is not recorded as an event)
  retested     price returned to the head reference within tolerance
  rejected     close back on the reversal side after the retest   (terminal)
  invalidated  closed beyond the reference by the invalidation tolerance (terminal)
  expired      the retest deadline passed while data was still arriving (terminal)
  (open)       data ended before the deadline -> status stays confirmed/retested

The outcome engine (events/outcomes.py) is the only component that reads
forward, and only after a terminal status.

Assumption IDs A-1..A-6 in docs/RESEARCH_SPECIFICATION.md §4.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd

from ...market_structure.key_levels import active_levels_at
from ...market_structure.mss import mss_break
from ...market_structure.swings import Swing, detect_swings


def atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tr = pd.concat(
        [df["high"] - df["low"],
         (df["high"] - df["close"].shift(1)).abs(),
         (df["low"] - df["close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period).mean()


@dataclass
class QMLEvent:
    event_id: str
    instrument: str
    direction: str                       # bearish | bullish
    status: str
    htf_level_type: str = ""
    htf_level_price: float = np.nan
    interaction_time: Optional[str] = None
    left_shoulder_id: str = ""
    left_shoulder_time: Optional[str] = None
    left_shoulder_price: float = np.nan
    head_reference: float = np.nan       # = left-shoulder extreme (our model, A-12 note)
    mss_time: Optional[str] = None
    mss_reference_id: str = ""
    mss_reference_price: float = np.nan
    retest_time: Optional[str] = None
    retest_extreme: float = np.nan
    rejection_time: Optional[str] = None
    invalidation_time: Optional[str] = None
    expiry_time: Optional[str] = None

    def as_dict(self):
        return asdict(self)


def _resolve_level(levels: pd.DataFrame, shoulder: Swing, a: float,
                   prox: float, max_sweep: float, bearish: bool):
    """A-1: nearest active level the shoulder interacts with (touch or sweep)."""
    lv = active_levels_at(levels, shoulder.index)
    if lv.empty or np.isnan(a):
        return None
    dist = shoulder.price - lv["price"].astype(float)
    if bearish:   # resistance: near-touch from below, or swept above within cap
        near = dist.between(-prox * a, max_sweep * a)
    else:        # support: near-touch from above, or swept below within cap
        near = dist.between(-max_sweep * a, prox * a)
    if not near.any():
        return None
    return lv.loc[dist[near].abs().idxmin()]


def _advance_retest(df, atr, ev, head, b, retest_tol, retest_max, inv_tol, bearish):
    """Stages 4-5 after MSS at position b. Mutates ev; returns True if terminal."""
    terminal = retested = False
    end = min(b + 1 + retest_max, len(df))
    for u in range(b + 1, end):
        au = atr.iloc[u]
        if bearish:
            hi, cl = df["high"].iat[u], df["close"].iat[u]
            invalid = cl > head + inv_tol * au
            touched = hi >= head - retest_tol * au
            rejected = cl < head
        else:
            lo, cl = df["low"].iat[u], df["close"].iat[u]
            invalid = cl < head - inv_tol * au
            touched = lo <= head + retest_tol * au
            rejected = cl > head
        if invalid:
            ev.status = "invalidated"
            ev.invalidation_time = str(df.index[u].date())
            return True
        if touched and not retested:
            retested = True
            ev.status = "retested"
            ev.retest_time = str(df.index[u].date())
            ev.retest_extreme = float(hi if bearish else lo)
        if retested and rejected:
            ev.status = "rejected"
            ev.rejection_time = str(df.index[u].date())
            return True
    if not terminal and end < len(df):
        # deadline passed with data still arriving -> expired; if data simply
        # ended, the event stays open (confirmed/retested) — live semantics.
        ev.status = "expired"
        ev.expiry_time = str(df.index[end - 1].date())
    return False


class QMLDetector:
    def __init__(
        self,
        instrument: str,
        swing_sensitivity: int = 2,
        htf_proximity_atr: float = 0.25,
        htf_max_sweep_atr: float = 1.0,
        mss_mode: str = "close",
        mss_max_bars: int = 40,
        retest_tolerance_atr: float = 0.15,
        retest_max_bars: int = 20,
        invalidation_tolerance_atr: float = 0.10,
    ):
        self.instrument = instrument
        self.k = swing_sensitivity
        self.prox = htf_proximity_atr
        self.max_sweep = htf_max_sweep_atr
        self.mss_mode = mss_mode
        self.mss_max = mss_max_bars
        self.retest_tol = retest_tolerance_atr
        self.retest_max = retest_max_bars
        self.inv_tol = invalidation_tolerance_atr

    def _find(self, df: pd.DataFrame, swings: list[Swing], levels: pd.DataFrame,
              atr: pd.Series, counter: list, bearish: bool) -> list[QMLEvent]:
        events: list[QMLEvent] = []
        shoulders = [s for s in swings if s.kind == ("high" if bearish else "low")]
        opposites = sorted((s for s in swings if s.kind != ("high" if bearish else "low")),
                           key=lambda s: s.index)
        pos = {ts: i for i, ts in enumerate(df.index)}
        for shoulder in shoulders:
            i = pos[shoulder.index]
            level = _resolve_level(levels, shoulder, atr.iloc[i], self.prox,
                                   self.max_sweep, bearish)
            if level is None:
                continue
            # A-2: most recent opposite swing before the shoulder
            prior = [s for s in opposites if s.index < shoulder.index]
            if not prior:
                continue
            mss_ref = prior[-1]
            brk = mss_break(df, mss_ref, "bearish" if bearish else "bullish",
                            mode=self.mss_mode, start_pos=pos[shoulder.confirmed_at])
            if brk is None:
                continue
            b, _ = brk
            if b - i > self.mss_max:
                continue
            ev = QMLEvent(
                event_id=f"QML-{counter[0]:06d}", instrument=self.instrument,
                direction="bearish" if bearish else "bullish", status="confirmed",
                htf_level_type=str(level["level_type"]), htf_level_price=float(level["price"]),
                interaction_time=str(shoulder.index.date()),
                left_shoulder_id=shoulder.swing_id,
                left_shoulder_time=str(shoulder.index.date()),
                left_shoulder_price=shoulder.price, head_reference=shoulder.price,
                mss_time=str(df.index[b].date()),
                mss_reference_id=mss_ref.swing_id, mss_reference_price=mss_ref.price,
            )
            counter[0] += 1
            _advance_retest(df, atr, ev, shoulder.price, b, self.retest_tol,
                            self.retest_max, self.inv_tol, bearish)
            events.append(ev)
        return events

    def detect(self, df: pd.DataFrame, levels: pd.DataFrame) -> list[QMLEvent]:
        swings = detect_swings(df, k=self.k)
        atr = atr_series(df)
        counter = [1]
        out = self._find(df, swings, levels, atr, counter, bearish=True)
        out += self._find(df, swings, levels, atr, counter, bearish=False)
        return out
