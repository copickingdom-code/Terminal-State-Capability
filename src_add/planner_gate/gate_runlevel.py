
"""
Run-level gate for closed-loop use.

Given slice-level scores and a dict of run-level thresholds (per group),
trigger an alarm if any slice score in a run exceeds the corresponding
run-level threshold T_{alpha_run}. This aligns the statistical unit (run)
with the operational unit (run) and yields distribution-free run-level FPR
control (under exchangeability) when thresholds are computed by block conformal.
See Sec. IV-G, Algorithm 2 in the paper.

Expected input DataFrame columns:
    run_id, vehicle_id, mu, v0_kmh, slice_t, score, hazard_{tau} (0/1) [for early-warning metrics]

Outputs:
    Per-run alarmed flag, first alarm time, early-warning flag, lead time.

Note: This module is model-agnostic; it consumes *scores* already produced by your model.
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd

from ..utils.grouping import GroupSpec, group_key

def _threshold_for_row(thresholds: Dict[Tuple, float], row: pd.Series, spec: GroupSpec) -> float:
    gk = group_key(row, spec)
    if gk in thresholds:
        return float(thresholds[gk])
    # backoff in case keys not present (should not happen if you used hierarchical_backoff_fill)
    if spec.mode == "vehicle_mu_v0":
        return float(thresholds.get(("vehicle", row["vehicle_id"]), thresholds.get(("global",))))
    if spec.mode == "vehicle":
        return float(thresholds.get(("vehicle", row["vehicle_id"]), thresholds.get(("global",))))
    return float(thresholds.get(("global",)))

def gate_runs(df: pd.DataFrame,
              thresholds: Dict[Tuple, float],
              spec: GroupSpec,
              hazard_col: Optional[str] = None,
              ) -> pd.DataFrame:
    """
    Apply run-level gate and compute per-run KPIs.

    Args:
        df: dataframe with slice-level scores (and hazard labels for early-warning/lead-time)
        thresholds: map group key -> run-level threshold
        spec: GroupSpec
        hazard_col: label column name for the given horizon, e.g., "hazard_tau_0.8s".
                    If None, early-warning metrics will be skipped.

    Returns:
        DataFrame with one row per run:
            run_id, is_event_run, alarmed, first_alarm_t, early_warning, lead_time
    """
    # sort by run_id and time
    if "slice_t" not in df.columns:
        raise ValueError("df must include 'slice_t' (seconds) column for timing.")
    df_sorted = df.sort_values(["run_id", "slice_t"]).copy()

    # compute is_event_run
    if hazard_col is not None and hazard_col in df_sorted.columns:
        by_run_event = df_sorted.groupby("run_id")[hazard_col].max().astype(int)
    else:
        by_run_event = pd.Series(0, index=df_sorted["run_id"].unique())

    results = []
    for run_id, sub in df_sorted.groupby("run_id"):
        sub = sub.copy()
        # compute per-slice threshold for group (constant within run for given spec)
        thr = sub.apply(lambda r: _threshold_for_row(thresholds, r, spec), axis=1).iloc[0]
        # alarm when any score exceeds thr
        above = sub["score"].values >= thr
        alarmed = bool(above.any())
        first_alarm_t = float(sub.loc[above, "slice_t"].iloc[0]) if alarmed else np.nan
        is_event_run = int(by_run_event.get(run_id, 0))

        early_warning = np.nan
        lead_time = np.nan
        if hazard_col is not None and hazard_col in sub.columns and is_event_run == 1:
            # event time proxy: earliest slice_t where hazard=1 (matches label definition)
            # event_mask = sub[hazard_col].values.astype(int) == 1
            y = pd.to_numeric(sub[hazard_col], errors="coerce").fillna(0).clip(0, 1)
            event_mask = (y.astype("int32") == 1).values
            if event_mask.any():
                tev = float(sub.loc[event_mask, "slice_t"].iloc[0])
                if alarmed and first_alarm_t <= tev:
                    early_warning = 1
                    lead_time = float(tev - first_alarm_t)
                else:
                    early_warning = 0
                    lead_time = 0.0 if alarmed else np.nan
            else:
                # labeled as event run by group max; but hazard column has no 1 -> treat as unknown
                early_warning = np.nan
                lead_time = np.nan

        results.append({
            "run_id": run_id,
            "is_event_run": is_event_run,
            "alarmed": int(alarmed),
            "first_alarm_t": first_alarm_t,
            "threshold": thr,
            "early_warning": early_warning,
            "lead_time": lead_time,
        })

    return pd.DataFrame(results)
