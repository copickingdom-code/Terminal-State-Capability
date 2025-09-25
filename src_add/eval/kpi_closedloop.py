
"""
High-level orchestration for run-level calibration and gating KPIs.
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd

from ..utils.grouping import GroupSpec
from ..calibration.run_block_conformal import fit_runlevel_thresholds, RunLevelThresholds
from ..planner_gate.gate_runlevel import gate_runs
from .metrics import summarize_runlevel_kpis

def runlevel_pipeline(df_cal: pd.DataFrame,
                      df_test: pd.DataFrame,
                      spec: GroupSpec,
                      alpha_run: float,
                      hazard_col: Optional[str]) -> Tuple[RunLevelThresholds, pd.DataFrame, dict]:
    """
    End-to-end:
      1) Fit run-level thresholds on calibration safe runs
      2) Gate Test runs
      3) Summarize KPIs

    Returns:
      (thresholds_obj, per_run_results_df, summary_dict)
    """
    rlt = fit_runlevel_thresholds(df_cal, spec=spec, alpha_run=alpha_run, hazard_col=hazard_col, smooth_across_mu=True)
    per_run = gate_runs(df_test, thresholds=rlt.thresholds, spec=spec, hazard_col=hazard_col)
    summary = summarize_runlevel_kpis(per_run)
    return rlt, per_run, summary
