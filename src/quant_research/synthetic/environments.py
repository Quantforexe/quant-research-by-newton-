"""Five pre-registered synthetic environments (docs/QML_EDGE_SPEC.md).

Identical detector runs on all five. None contains any inserted QML reward.
The mean-reverting environment mechanically favours reversal patterns; that
environment-specific result must not be confused with a portable edge.
"""

from __future__ import annotations

HPY = 261 * 23  # 6003 hourly bars per year

ENVIRONMENTS = {
    "no_edge": dict(vol="const"),
    "trend": dict(drifts=(0.12 / HPY, -0.12 / HPY), switch_p=1.0 / 6000, vol="const"),
    "meanrev": dict(kappa=0.025, theta_step=1e-4, vol="const"),   # half-life ~28 bars ≈ 1.2 days
    "volcluster": dict(vol="garch"),
    "mixed": dict(drifts=(0.10 / HPY, 0.0, -0.10 / HPY), switch_p=1.0 / 5000,
                  kappa=0.0012, theta_step=8e-5, vol="garch", jumps=True),
}
