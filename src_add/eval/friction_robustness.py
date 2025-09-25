
"""
Friction (mu) robustness experiments:
 - multiplicative noise (±10%, ±20%)
 - additive bias
 - lagged estimate (use previous mu with time lag)
 - missing mu (trigger fallback / degrade grouping)

We support two modes:
  A) calib_clean_test_noisy: thresholds from clean Cal; evaluate on noisy Test
  B) calib_noisy_test_noisy: thresholds from noisy Cal; evaluate on noisy Test

Required columns: run_id, vehicle_id, mu, v0_kmh, slice_t, score, [hazard_*]
"""
from __future__ import annotations
from typing import Optional, Dict, Tuple, Callable
import numpy as np
import pandas as pd

from ..utils.grouping import GroupSpec
from ..eval.kpi_closedloop import runlevel_pipeline

def apply_mu_noise(df: pd.DataFrame, mode: str, lag_seconds: float = 0.0, rng: Optional[np.random.RandomState] = None) -> pd.DataFrame:
    rng = rng or np.random.RandomState(0)
    out = df.copy()
    if mode.startswith("mul"):
        # e.g., "mul_0.1" => ±10%
        perc = float(mode.split("_")[1])
        eps = rng.uniform(low=-perc, high=+perc, size=len(out))
        out["mu"] = out["mu"] * (1.0 + eps)
    elif mode.startswith("bias"):
        # e.g., "bias_0.05" => +0.05
        b = float(mode.split("_")[1])
        out["mu"] = out["mu"] + b
    elif mode.startswith("lag"):
        # e.g., "lag_0.2" seconds
        lag_seconds = float(mode.split("_")[1])
        # shift mu within each run by lag; we use nearest previous slice
        out = out.sort_values(["run_id", "slice_t"]).copy()
        def lag_one(sub: pd.DataFrame) -> pd.DataFrame:
            t = sub["slice_t"].values
            mu = sub["mu"].values
            mu_lag = np.empty_like(mu)
            mu_lag[0] = mu[0]
            j = 0
            for i in range(len(t)):
                while j < i and (t[i] - t[j]) > lag_seconds:
                    j += 1
                mu_lag[i] = mu[max(0, j-1)]
            sub = sub.copy()
            sub["mu"] = mu_lag
            return sub
        # out = out.groupby("run_id", group_keys=False).apply(lag_one)
        # 避开 groupby.apply 的未来行为变更，显式拼回 run_id
        parts = []
        for rid, g in out.groupby("run_id", sort=False):
            res = lag_one(g.copy())
            res["run_id"] = rid  # 关键：给每个子表加回 run_id
            parts.append(res)
        out = pd.concat(parts, ignore_index=True)
    elif mode == "missing":
        # mark mu as NaN
        out["mu"] = np.nan
    else:
        raise ValueError(f"Unknown mode: {mode}")
    # clip to [0.05, 1.5] to avoid extreme nonsense
    out["mu"] = out["mu"].clip(lower=0.05, upper=1.5)
    return out

def degrade_groups_for_missing_mu(spec: GroupSpec) -> GroupSpec:
    # drop mu from grouping if missing -> use vehicle or global
    if spec.mode == "vehicle_mu_v0":
        return GroupSpec(mode="vehicle", mu_bins=spec.mu_bins, v0_bins_kmh=spec.v0_bins_kmh, nmin=spec.nmin, hierarchy=("vehicle", "global"))
    return spec

def mu_robustness_sweep(df_cal: pd.DataFrame,
                        df_test: pd.DataFrame,
                        spec: GroupSpec,
                        hazard_col: Optional[str],
                        modes = ("mul_0.1", "mul_0.2", "bias_0.05", "lag_0.1", "lag_0.2", "missing"),
                        calibrate_on_noisy: bool = False) -> pd.DataFrame:
    """
    Returns a DataFrame with metrics for each mode.
    """
    rows = []
    for mode in modes:
        cal_noise = apply_mu_noise(df_cal, mode) if calibrate_on_noisy else df_cal
        test_noise = apply_mu_noise(df_test, mode)

        spec_eff = spec
        if mode == "missing":
            # degrade grouping if mu is missing
            spec_eff = degrade_groups_for_missing_mu(spec)

        rlt, per_run, summary = runlevel_pipeline(cal_noise, test_noise, spec_eff, alpha_run=0.05, hazard_col=hazard_col)
        row = dict(mode=mode)
        row.update(summary)
        rows.append(row)
    return pd.DataFrame(rows)
