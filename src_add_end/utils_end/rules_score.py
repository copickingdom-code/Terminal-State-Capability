
from __future__ import annotations
import os, re, json, math
from typing import Dict
import numpy as np
import pandas as pd
import yaml

G = 9.80665  # gravity

def _load_vehicle_params(repo_root: str):
    cfg_path = os.path.join(repo_root, "config", "vehicle_params.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    vehicles = {}
    for vid, vv in y["vehicles"].items():
        vehicles[vid] = dict(L=float(vv["L"]), t=float(vv["t"]), h=float(vv["h"]), s_r=float(vv["s_r"]))
    L0 = float(y.get("stats", {}).get("wheelbase_median_L0_m", np.nan))
    return vehicles, L0

def _run_id_to_raw_path(repo_root: str, run_id: str) -> str:
    """
    run_id example: vehicle_2_mu0.3_v0120.0_run_0000
    -> data/raw/vehicle_2_raw_runs_100Hz/0.3/120/run_0000.csv
    """
    m = re.match(r"^(vehicle_\d+)_mu([0-9.]+)_v0([0-9.]+)_run_(\d+)$", run_id)
    if not m:
        raise ValueError(f"Unrecognized run_id format: {run_id}")
    vehicle_id, mu, v0_kmh, run_idx = m.group(1), m.group(2), m.group(3), m.group(4)
    speed_folder = str(int(round(float(v0_kmh))))
    rel = os.path.join("data","raw", f"{vehicle_id}_raw_runs_100Hz", mu, speed_folder, f"run_{run_idx}.csv")
    return os.path.join(repo_root, rel)

def _pick_first_present(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            return df[c].to_numpy()
    raise KeyError(f"None of {cols} found in raw run file. Available: {list(df.columns)[:20]} ...")

def _compute_rule_score_series(df: pd.DataFrame, mu: float, vehicle: dict, L0: float,
                               gamma_r_quantile: float = 0.80,
                               vmin: float = 2.0, eta_L: float = 0.3, lambda_LTR: float = 0.8) -> pd.Series:
    """
    Build a *dimensionless* rule-based score s_rule(t) = max{s_fric, s_yaw, s_LTR}
    so that s_rule >= 1 means "violate".
    """
    vx = _pick_first_present(df, ["Vx_SM", "Speed (m/s)"])
    ay = _pick_first_present(df, ["Ay_SM", "Lat Accel (m/s^2)"])
    r_deg = _pick_first_present(df, ["Yaw Rate (deg/s)"])
    r = np.deg2rad(r_deg)
    theta_sw_deg = _pick_first_present(df, ["Steer_SW", "Steer Angle (deg)"])
    delta = np.deg2rad(theta_sw_deg) / max(1e-6, vehicle["s_r"])

    L = vehicle["L"]
    r_ref = (vx / max(L, 1e-6)) * delta

    s_fric = np.abs(ay) / max(mu * G, 1e-6)

    er = np.abs(r - r_ref)
    wheelbase_corr = 1.0 + eta_L * ((L - (L0 if not math.isnan(L0) else L)) / (L0 if not math.isnan(L0) else L))
    denom = (mu * G / np.maximum(vx, vmin)) * wheelbase_corr
    denom = np.maximum(denom, 1e-6)
    q = np.nanquantile(er / denom, gamma_r_quantile)
    gamma_r = float(np.clip(q, 0.5, 2.0))
    s_yaw = (er / denom) / max(gamma_r, 1e-6)

    LTR = (2.0 * vehicle["h"] / max(vehicle["t"], 1e-6)) * (np.abs(ay) / G)
    s_ltr = LTR / max(lambda_LTR, 1e-6)

    s_rule = np.maximum.reduce([s_fric, s_yaw, s_ltr])
    return pd.Series(s_rule, index=pd.RangeIndex(len(s_rule)), name="rule_score")

def build_rules_score_for_slices(repo_root: str, slices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Input must include columns: run_id, slice_t, vehicle_id, mu, v0_kmh (+ any others preserved).
    Returns the same rows with a new 'score' column (rule score at the slice time).
    """
    vehicles, L0 = _load_vehicle_params(repo_root)
    out_rows = []
    for rid, g in slices_df.groupby("run_id", sort=False):
        vehicle_id = str(g["vehicle_id"].iloc[0])
        mu = float(g["mu"].iloc[0])
        raw_path = _run_id_to_raw_path(repo_root, rid)
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Cannot find raw run file for {rid}: {raw_path}")
        df_raw = pd.read_csv(raw_path)
        s_rule = _compute_rule_score_series(df_raw, mu=mu, vehicle=vehicles[vehicle_id], L0=L0)
        time_col = "Time" if "Time" in df_raw.columns else ("time" if "time" in df_raw.columns else "timestamp_s")
        time_vals = df_raw[time_col].to_numpy()
        idx_by = {round(float(t), 2): i for i, t in enumerate(time_vals)}
        rows = []
        for _, row in g.iterrows():
            st = round(float(row["slice_t"]), 2)
            if st in idx_by:
                ii = idx_by[st]
            else:
                ii = int(np.argmin(np.abs(time_vals - st)))
            rows.append(float(s_rule.iloc[ii]))
        sub = g.copy()
        sub["score"] = np.array(rows, dtype=float)
        out_rows.append(sub)
    return pd.concat(out_rows, ignore_index=True)
