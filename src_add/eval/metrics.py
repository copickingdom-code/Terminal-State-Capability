
"""
Utility metrics for slice/run-level evaluation.
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from ..utils.quantiles import clopper_pearson

def summarize_runlevel_kpis(per_run: pd.DataFrame) -> dict:
    """
    Args:
        per_run: DataFrame with columns [is_event_run, alarmed, early_warning, lead_time]

    Returns:
        dict with FPR (safe-run false alarm rate), Early-warning rate, mean lead time on EW runs
    """
    # FPR on safe runs
    safe = per_run.loc[per_run["is_event_run"] == 0]
    n_safe = int(safe.shape[0])
    n_fa = int((safe["alarmed"] == 1).sum())
    fpr = n_fa / n_safe if n_safe > 0 else np.nan
    fpr_lo, fpr_hi = clopper_pearson(n_fa, n_safe, alpha=0.05)

    # Early-warning on event runs
    ev = per_run.loc[per_run["is_event_run"] == 1].copy()
    n_ev = int(ev.shape[0])
    n_ew = int((ev["early_warning"] == 1).sum()) if "early_warning" in ev.columns else 0
    ew_rate = n_ew / n_ev if n_ev > 0 else np.nan
    ew_lo, ew_hi = clopper_pearson(n_ew, n_ev, alpha=0.05)

    # Lead time: mean over EW==1 runs
    if "lead_time" in ev.columns and n_ew > 0:
        mean_lead = float(ev.loc[ev["early_warning"] == 1, "lead_time"].mean())
    else:
        mean_lead = np.nan

    return {
        "n_safe_runs": n_safe,
        "n_event_runs": n_ev,
        "false_alarm_rate": fpr,
        "false_alarm_ci95": [fpr_lo, fpr_hi],
        "early_warning_rate": ew_rate,
        "early_warning_ci95": [ew_lo, ew_hi],
        "mean_lead_time": mean_lead,
    }
