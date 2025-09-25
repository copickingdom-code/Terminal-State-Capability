
"""
Ablation study helpers:
 - Toggle monotonicity constraints (on/off) for XGBoost models
 - Toggle across-mu smoothing (on/off) when computing (run-/slice-level) thresholds

Note: For run-level thresholds, smoothing is performed in the *threshold* layer.
"""
from __future__ import annotations
from typing import Optional, Dict, Tuple
import numpy as np
import pandas as pd

from ..utils.grouping import GroupSpec
from ..calibration.run_block_conformal import fit_runlevel_thresholds
from ..planner_gate.gate_runlevel import gate_runs
from ..eval.metrics import summarize_runlevel_kpis
from ..utils.grouping import cumulative_max_over_mu, hierarchical_backoff_fill

def ablate_runlevel_smoothing(df_cal: pd.DataFrame, df_test: pd.DataFrame,
                              spec: GroupSpec, alpha_run: float,
                              hazard_col: Optional[str], smooth_across_mu: bool) -> dict:
    rlt = fit_runlevel_thresholds(df_cal, spec=spec, alpha_run=alpha_run, hazard_col=hazard_col, smooth_across_mu=smooth_across_mu)
    per_run = gate_runs(df_test, thresholds=rlt.thresholds, spec=spec, hazard_col=hazard_col)
    return summarize_runlevel_kpis(per_run)
