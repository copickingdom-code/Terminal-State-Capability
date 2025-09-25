
"""
Run-level (block) conformal calibration.

Given slice-level hazard scores on calibration *safe runs*, compute
per-group run-level thresholds by taking the (1 - alpha_run) *upper*
empirical quantile of the per-run maximum score S_r = max_t h_hat(x_{r,t}).

Implements Algorithm 2 in the paper (Sec. IV-G) and supports:
- Global, vehicle-level, and vehicle x mu-bin x v0-bin (Mondrian) thresholds
- Across-mu cumulative-maximum smoothing
- Hierarchical back-off when a cell has low support (n < nmin)

Expected input DataFrame columns (minimum):
    run_id, vehicle_id, mu, v0_kmh, slice_t, score, is_event (0/1) or hazard_{tau} label

You can also pass `hazard_col` to infer safe runs if `is_event` is missing.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import json
import numpy as np
import pandas as pd

from ..utils.quantiles import upper_empirical_quantile, upper_quantile_index
from ..utils.grouping import GroupSpec, group_key, cumulative_max_over_mu, hierarchical_backoff_fill

@dataclass
class RunLevelThresholds:
    spec: GroupSpec
    alpha_run: float
    thresholds: Dict[Tuple, float]  # map group key -> threshold
    support: Dict[Tuple, int]       # map group key -> number of calibration safe runs used
    stats: pd.DataFrame             # per-group summary

    def to_jsonable(self) -> dict:
        return {
            "alpha_run": self.alpha_run,
            "mode": self.spec.mode,
            "mu_bins": self.spec.mu_bins,
            "v0_bins_kmh": self.spec.v0_bins_kmh,
            "nmin": self.spec.nmin,
            "hierarchy": list(self.spec.hierarchy),
            "thresholds": {str(k): float(v) for k, v in self.thresholds.items()},
            "support": {str(k): int(v) for k, v in self.support.items()},
        }

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_jsonable(), f, indent=2)

def infer_is_event_run(df: pd.DataFrame, hazard_col: Optional[str]) -> pd.Series:
    if "is_event" in df.columns:
        return df["is_event"].astype(int)
    if hazard_col is None or hazard_col not in df.columns:
        raise ValueError("Either provide 'is_event' column or specify hazard_col present in df.")
    # A run is eventful if any slice has hazard=1
    return df.groupby("run_id")[hazard_col].transform("max")

def fit_runlevel_thresholds(
    df_cal: pd.DataFrame,
    spec: GroupSpec,
    alpha_run: float,
    hazard_col: Optional[str] = None,
    smooth_across_mu: bool = True,
) -> RunLevelThresholds:
    """
    Compute run-level thresholds.

    Args:
        df_cal: calibration dataframe with slice-level scores for safe runs.
        spec: GroupSpec
        alpha_run: target run-level FPR budget (e.g., 0.01 or 0.05)
        hazard_col: if provided, used to infer 'safe runs' when 'is_event' not present.
        smooth_across_mu: apply cumulative-maximum smoothing across mu bins

    Returns:
        RunLevelThresholds
    """
    if not 0.0 < alpha_run < 1.0:
        raise ValueError("alpha_run must be in (0,1)")
    # infer safe runs
    if "is_event" not in df_cal.columns:
        df_cal = df_cal.copy()
        df_cal["is_event"] = infer_is_event_run(df_cal, hazard_col)
    # build per-run maxima over safe runs only
    safe_runs = df_cal.loc[df_cal["is_event"] == 0, ["run_id", "vehicle_id", "mu", "v0_kmh", "score"]].copy()
    if safe_runs.empty:
        raise ValueError("No safe runs found in calibration data.")
    # compute S_r = max score per run
    df_max = safe_runs.groupby(["run_id", "vehicle_id"]).agg(
        mu_mean=("mu", "mean"),
        v0_kmh_mean=("v0_kmh", "mean"),
        S=("score", "max"),
        n_slices=("score", "size"),
    ).reset_index()
    # assign group keys
    df_max["mu"] = df_max["mu_mean"]
    df_max["v0_kmh"] = df_max["v0_kmh_mean"]
    df_max["group_key"] = df_max.apply(lambda r: group_key(r, spec), axis=1)

    # collect per-group S values
    thresholds: Dict[Tuple, Optional[float]] = {}
    support: Dict[Tuple, int] = {}
    for gk, sub in df_max.groupby("group_key"):
        S_vals = sub["S"].values
        n = S_vals.size
        support[gk] = int(n)
        if n >= spec.nmin:
            thr = upper_empirical_quantile(S_vals, 1.0 - alpha_run)
        else:
            thr = None  # mark for back-off
        thresholds[gk] = thr

    # add parents/global keys to dict for completeness
    thresholds.setdefault(("global",), None)
    support.setdefault(("global",), int(df_max.shape[0]))

    # smoothing across mu bins (conservative, cannot increase FPR)
    if smooth_across_mu and spec.mode == "vehicle_mu_v0":
        thresholds = cumulative_max_over_mu(thresholds, spec)

    # hierarchical back-off fill
    thresholds = hierarchical_backoff_fill(thresholds, spec, default_global=None)

    # prepare stats frame
    rows = []
    for gk, n in support.items():
        thr = thresholds.get(gk, None)
        rows.append({"group_key": str(gk), "support": int(n), "threshold": float(thr) if thr is not None else None})
    stats = pd.DataFrame(rows).sort_values("group_key")

    return RunLevelThresholds(spec=spec, alpha_run=alpha_run, thresholds=thresholds, support=support, stats=stats)
