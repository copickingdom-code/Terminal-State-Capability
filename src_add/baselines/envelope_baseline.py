
"""
Physics envelope / threshold baseline.
Implements three predicates (Route-B in the paper):
 (i) |a_y| <= mu * g
 (ii) yaw-consistency with wheelbase L and friction/velocity scaling
 (iii) load-transfer pre-warning LTR_est = (2h/t)|a_y|/g <= lambda_LTR

We convert violations into a scalar *hazard proxy* score in (0,1)
using a smooth logistic on the max normalized violation.

Expected columns (configurable via kwargs):
 - ay: lateral acceleration (m/s^2)
 - r: yaw rate (rad/s)
 - v: speed (m/s) or vx
 - delta or theta_sw + sr  (road-wheel angle in rad; if not given, delta=theta_sw/sr)
 - mu: friction (unitless)
 - L: wheelbase (m), t: track (m), h: CG height (m)
"""
from __future__ import annotations
from typing import Optional, Dict
import numpy as np
import pandas as pd

G = 9.80665

def _get_col(df: pd.DataFrame, names):
    for n in ([names] if isinstance(names, str) else names):
        if n in df.columns:
            return df[n].values
    raise KeyError(f"None of columns {names} found.")

def compute_envelope_score(df: pd.DataFrame,
                           ay_col="ay_mean", r_col="yaw_rate_mean", v_col=("vx_mean","v_mean","speed"),
                           delta_col=None, theta_sw_col=None, sr_col="sr",
                           mu_col="mu", L_col="L", t_col="t", h_col="h",
                           gamma_r=0.80, vmin=2.0, eta_L=0.0, L0=None, lambda_LTR=0.8,
                           k_logit=5.0) -> np.ndarray:
    ay = _get_col(df, ay_col).astype(float)
    r = _get_col(df, r_col).astype(float)
    v = _get_col(df, v_col).astype(float)
    mu = _get_col(df, mu_col).astype(float)
    L = _get_col(df, L_col).astype(float)
    t = _get_col(df, t_col).astype(float)
    h = _get_col(df, h_col).astype(float)

    if delta_col is not None and delta_col in df.columns:
        delta = df[delta_col].astype(float).values
    else:
        if theta_sw_col is None or sr_col not in df.columns:
            raise KeyError("Provide either delta_col or both theta_sw_col and sr_col.")
        delta = (df[theta_sw_col].astype(float) / df[sr_col].astype(float)).values

    # (i) lateral envelope violation ratio
    v1 = np.maximum(0.0, np.abs(ay) - mu * G) / (np.maximum(1e-6, mu * G))

    # (ii) yaw consistency bound; r_ref ~ (v / L) * delta
    r_ref = (v / np.maximum(1e-6, L)) * delta
    er = np.abs(r - r_ref)
    if L0 is None:
        L0 = np.nanmedian(L)
    scale = (mu * G) / np.maximum(v, vmin)
    yaw_bound = (1.0 + eta_L * (L - L0) / max(1e-6, L0)) * np.maximum(1e-6, scale)
    # set gamma_r as multiplicative quantile factor (0.80 as in paper -> used during design)
    v2 = np.maximum(0.0, er - gamma_r * yaw_bound) / np.maximum(1e-6, gamma_r * yaw_bound)

    # (iii) load transfer pre-warning
    ltr_est = (2.0 * np.maximum(1e-6, h) / np.maximum(1e-6, t)) * (np.abs(ay) / G)
    v3 = np.maximum(0.0, ltr_est - lambda_LTR) / max(1e-6, lambda_LTR)

    # combine by max violation
    v_max = np.maximum.reduce([v1, v2, v3])  # >= 0

    # convert to smooth hazard score in (0,1): sigma(k*(v_max))
    score = 1.0 / (1.0 + np.exp(-k_logit * v_max))
    return score
