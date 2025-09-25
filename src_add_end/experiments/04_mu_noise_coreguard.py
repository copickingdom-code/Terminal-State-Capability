# -*- coding: utf-8 -*-
"""
04_mu_noise_coreguard.py  (Route A: score-space Core/Guard + run-level block-conformal)

What this script does
---------------------
1) 读取 cal/test 两个 CSV（至少包含: run_id, vehicle_id, mu, v0_kmh, slice_t(*)，hazard_col，score）。
   *slice_t 列名会自动在 {slice_t, slice_t_center, t_center_s, t_center} 中探测并重命名为 slice_t。
   *score 列名自动在 {"score","hazard_score","y_score","pred","prob","proba","p_hat","s"} 中探测。

2) 基于 cal 安全 run 的“组内最大分数”做 run-level block-conformal 阈值：
   - 分组：--group {global, vehicle, vehicle_mu_v0}；bins 由 --mu_bins / --v0_bins 给出；
   - 低样本组回退：--nmin（vehicle_mu_v0 -> vehicle -> global）；
   - 跨-μ 平滑（保守的 cumulative-maximum）：--smooth_across_mu true/false。

3) 在 test 上评估闭环指标（与论文口径一致）：
   - FAR（安全 run 中至少一次报警的比例）；
   - EWR（事件 run 出现“事前首次报警”的比例）；
   - Mean lead（事前首次报警到事件发生的平均提前量，秒）。

4) 可选：在“分数域”启用 Core/Guard 迟滞（不改变阈值，不重标定）：
   - --coreguard score --eps_score 0.02
   - 迟滞逻辑（Schmitt trigger）：lo = t - eps, hi = t + eps；
       OFF->ON 仅当 score >= hi；ON->OFF 仅当 score <= lo；带内保持状态。

5) 可选：在 test 端注入 μ 扰动做鲁棒性（阈值固定于 clean-cal）：
   - --noise {none, mul_0.1, mul_0.2, bias_0.05, lag_0.1, lag_0.2, missing}

Outputs
-------
- summary CSV（或你指定的 out_csv 路径）：FAR%、EWR%、MeanLead_s_approx、n_safe_runs、n_event_runs
- 同目录另存 per_run_metrics.csv：逐 run 统计（是否误报、是否事前预警、首次预警时刻、提前量等）

Author: drop-in replacement prepared for Route A
"""

import os, sys, argparse, json, math, random
from pathlib import Path
import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
SRC_ADD_END_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in [REPO_ROOT, SRC_ADD_END_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ----------------------------
# Utilities
# ----------------------------

def _find_time_and_minimal_columns(df: pd.DataFrame, hazard_col: str, need_score=True, debug=True):
    # unify time col
    time_cands = ["slice_t", "slice_t_center", "t_center_s", "t_center"]
    tcol = None
    for c in time_cands:
        if c in df.columns:
            tcol = c
            break
    if tcol is None:
        raise KeyError(f"Cannot find a slice time column among {time_cands}. Got: {list(df.columns)[:50]}")
    if tcol != "slice_t":
        df = df.rename(columns={tcol: "slice_t"})

    # hazard label
    if hazard_col not in df.columns:
        raise KeyError(f"Missing hazard_col='{hazard_col}'. Available: {list(df.columns)[:50]}")

    # score column autodetect
    score_col = None
    if need_score:
        score_cands = ["score","hazard_score","y_score","pred","prob","proba","p_hat","s"]
        for c in score_cands:
            if c in df.columns:
                score_col = c
                break
        if score_col is None:
            raise KeyError(f"Cannot find a score column among {score_cands}. Available: {list(df.columns)[:50]}")

    need_cols = ["run_id","vehicle_id","mu","v0_kmh","slice_t",hazard_col]
    if need_score:
        need_cols.append(score_col)
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns {missing}. Available: {list(df.columns)[:50]}")

    use = df[need_cols].copy()
    if debug:
        print(f"[DEBUG] use columns: {need_cols}", file=sys.stderr)
        print("[DEBUG] head:", use.head(3).to_dict(orient="records"), file=sys.stderr)
        if need_score:
            print(f"[DEBUG] score_col = {score_col}", file=sys.stderr)
    return use, score_col

def _bin_edges_to_labels(values, edges):
    # return bin index (0..K-2) for each value; None for NaN
    arr = values.values
    out = []
    for v in arr:
        if pd.isna(v):
            out.append(None)
        else:
            # edges like [0.2,0.4,0.65,1.0] -> bins: [0.2,0.4), [0.4,0.65), [0.65,1.0]
            k = None
            for i in range(len(edges)-1):
                lo, hi = edges[i], edges[i+1]
                # include rightmost edge for the last bin
                if (v >= lo) and (v < hi or (i == len(edges)-2 and v <= hi)):
                    k = i
                    break
            out.append(k)
    return out

def _assign_group_key(df, group, mu_bins, v0_bins):
    if group == "global":
        return pd.Series(["global"]*len(df), index=df.index)
    if group == "vehicle":
        return df["vehicle_id"].astype(str)

    # vehicle_mu_v0
    mu_idx = _bin_edges_to_labels(df["mu"], mu_bins)
    v0_idx = _bin_edges_to_labels(df["v0_kmh"], v0_bins)
    key = []
    for veh, mi, vi in zip(df["vehicle_id"].astype(str), mu_idx, v0_idx):
        key.append((veh, mi, vi))
    return pd.Series(key, index=df.index)

def _upper_empirical_quantile(x: np.ndarray, q: float):
    """
    Conservative upper empirical quantile:
    returns the value at index ceil(n*q)-1 of the sorted array (1-indexed).
    """
    x = np.asarray(list(x))
    if len(x) == 0:
        return None
    if q <= 0 or q >= 1:
        raise ValueError("q must be in (0,1)")
    xs = np.sort(x)
    k = int(math.ceil(len(xs)*q))
    k = max(1, min(k, len(xs)))  # guard
    return xs[k-1]

def _apply_mu_noise_inplace(df, mode: str, step_s: float = 0.1, rng=None):
    if mode == "none":
        return
    rng = rng or np.random.default_rng(123)
    if mode.startswith("mul_"):
        p = float(mode.split("_")[1])  # 0.1 or 0.2
        noise = rng.uniform(-p, p, size=len(df))
        df["mu"] = (df["mu"] * (1.0 + noise)).clip(lower=0.01, upper=1.5)
    elif mode.startswith("bias_"):
        b = float(mode.split("_")[1])  # e.g., 0.05
        df["mu"] = (df["mu"] + b).clip(lower=0.01, upper=1.5)
    elif mode.startswith("lag_"):
        L = float(mode.split("_")[1])  # seconds
        k = max(1, int(round(L/step_s)))
        # per-run shift forward (i.e., use previous value)
        def _shift_run(gr):
            return gr["mu"].shift(k).bfill()
        df["mu"] = df.sort_values(["run_id","slice_t"]).groupby("run_id", as_index=False).apply(_shift_run).reset_index(level=0, drop=True)
    elif mode == "missing":
        mask = rng.random(len(df)) < 0.10
        df.loc[mask, "mu"] = np.nan
    else:
        raise ValueError(f"Unknown noise mode: {mode}")

def _collect_run_event_time(df, hazard_col):
    # earliest slice_t with hazard==1 per run; None if never happens
    grp = df[df[hazard_col] == 1.0].groupby("run_id")["slice_t"].min()
    return grp.to_dict()  # run_id -> t_event

def _build_runlevel_thresholds(df_cal, hazard_col, score_col, group, mu_bins, v0_bins, alpha_run, nmin, smooth_across_mu):
    """
    For each group g, from calibration SAFE runs:
      S_{r,g} = max score over slices of run r that belong to group g
      T(g) = upper empirical quantile_{1-alpha_run} of {S_{r,g}}
    Low support: backoff (vehicle_mu_v0 -> vehicle -> global)
    Across-μ smoothing: cumulative-maximum along ascending μ-bins per (vehicle, v0_bin)
    """
    # Safe runs: no hazard in the whole run (conservative)
    by_run_ev = df_cal.groupby("run_id")[hazard_col].max()
    safe_runs = set(by_run_ev[by_run_ev == 0].index.tolist())

    # group keys for each slice
    df_cal = df_cal.copy()
    df_cal["group_key"] = _assign_group_key(df_cal, group, mu_bins, v0_bins)

    # per-group run maxima on safe runs
    per_group_runmax = {}
    for (rid, gkey), sub in df_cal.groupby(["run_id","group_key"]):
        if rid not in safe_runs:
            continue
        S_rg = sub[score_col].max()
        if pd.isna(S_rg):
            continue
        per_group_runmax.setdefault(gkey, []).append(float(S_rg))

    # vehicle-level & global backoffs
    # vehicle group
    veh_runmax = {}
    if group in ["vehicle","vehicle_mu_v0"]:
        for rid, sub in df_cal.groupby("run_id"):
            if rid not in safe_runs:
                continue
            veh = str(sub["vehicle_id"].iloc[0])
            smax = sub[score_col].max()
            veh_runmax.setdefault(veh, []).append(float(smax))
    # global
    global_runmax = [float(v) for rid, v in df_cal.groupby("run_id")[score_col].max().items() if rid in safe_runs]

    # compute thresholds with backoff
    def _thresh_for_g(gkey):
        xs = per_group_runmax.get(gkey, [])
        if len(xs) >= nmin:
            return _upper_empirical_quantile(xs, 1.0 - alpha_run), len(xs), "group"
        # backoff vehicle
        if isinstance(gkey, tuple):  # (veh, mu_bin, v0_bin)
            veh = gkey[0]
        elif group == "vehicle":
            veh = str(gkey)
        else:
            veh = None
        if veh is not None and veh in veh_runmax and len(veh_runmax[veh]) >= nmin:
            return _upper_empirical_quantile(veh_runmax[veh], 1.0 - alpha_run), len(veh_runmax[veh]), "vehicle"
        # backoff global
        if len(global_runmax) > 0:
            return _upper_empirical_quantile(global_runmax, 1.0 - alpha_run), len(global_runmax), "global"
        return None, 0, "none"

    # enumerate all group keys that appear in cal（或至少出现过切片）
    if group == "global":
        cand_keys = ["global"]
    elif group == "vehicle":
        cand_keys = sorted(df_cal["vehicle_id"].astype(str).unique().tolist())
    else:
        # vehicle_mu_v0: collect cartesian from data
        vehs = sorted(df_cal["vehicle_id"].astype(str).unique().tolist())
        muis = list(range(len(mu_bins)-1))
        v0is = list(range(len(v0_bins)-1))
        cand_keys = [(v, mi, vi) for v in vehs for mi in muis for vi in v0is]

    raw_T = {}
    meta = {}
    for g in cand_keys:
        t, n, src = _thresh_for_g(g)
        if t is not None:
            raw_T[g] = float(t)
            meta[g] = {"n": int(n), "src": src}

    # across-μ smoothing（仅对 vehicle_mu_v0 生效）
    if smooth_across_mu and group == "vehicle_mu_v0":
        smoothed_T = dict(raw_T)  # copy
        vehs = sorted({k[0] for k in raw_T.keys() if isinstance(k, tuple)})
        v0is = list(range(len(v0_bins)-1))
        muis = list(range(len(mu_bins)-1))  # ascending μ
        for veh in vehs:
            for v0i in v0is:
                # cumulative-maximum along μ
                acc = -np.inf
                for mi in muis:
                    g = (veh, mi, v0i)
                    if g in smoothed_T:
                        acc = max(acc, smoothed_T[g])
                        smoothed_T[g] = acc
        T = smoothed_T
    else:
        T = raw_T

    return T, meta

def _evaluate_runs_with_hysteresis(df_test, hazard_col, score_col, group, mu_bins, v0_bins, thresholds, coreguard, eps_score):
    """
    For each run, replay slice-by-slice in time order and apply:
      - crisp threshold: alarm if score >= t_g
      - score-space hysteresis: hi=t+eps, lo=t-eps (Schmitt trigger)
    Returns per-run metrics and aggregate summary.
    """
    df = df_test.copy()
    df["group_key"] = _assign_group_key(df, group, mu_bins, v0_bins)

    # event time per run
    t_event = _collect_run_event_time(df, hazard_col)

    rows = []
    for rid, sub in df.sort_values(["run_id","slice_t"]).groupby("run_id"):
        sub = sub.reset_index(drop=True)
        # earliest event time (if any)
        tev = t_event.get(rid, None)
        # state machine
        state_on = False
        first_alarm_t = None

        for i, r in sub.iterrows():
            g = r["group_key"]
            t_g = thresholds.get(g, None)
            # fallback: vehicle -> global
            if t_g is None:
                if isinstance(g, tuple):
                    veh = g[0]
                elif group == "vehicle":
                    veh = str(g)
                else:
                    veh = None
                if veh is not None:
                    t_g = thresholds.get(veh, thresholds.get("global", None))
                else:
                    t_g = thresholds.get("global", None)
            if t_g is None:
                # no threshold at all: skip alarming for this slice
                continue

            s = float(r[score_col])

            if coreguard == "score":
                hi = t_g + eps_score
                lo = t_g - eps_score
                if not state_on:
                    if s >= hi:
                        state_on = True
                        if first_alarm_t is None:
                            first_alarm_t = float(r["slice_t"])
                else:
                    if s <= lo:
                        state_on = False
            else:
                # crisp
                if not state_on and s >= t_g:
                    state_on = True
                    if first_alarm_t is None:
                        first_alarm_t = float(r["slice_t"])
                elif state_on and s < t_g:
                    state_on = False

        event_run = int(sub[hazard_col].max() > 0.0)
        false_alarm = int(event_run == 0 and first_alarm_t is not None)
        early_warning = 0
        lead = None
        if event_run == 1 and first_alarm_t is not None and tev is not None:
            # treat as "pre-event" if alarm strictly before first positive label time
            if first_alarm_t < float(tev) + 1e-9:
                early_warning = 1
                lead = float(tev) - float(first_alarm_t)

        rows.append({
            "run_id": rid,
            "event_run": event_run,
            "false_alarm": false_alarm,
            "early_warning": early_warning,
            "first_alarm_t": first_alarm_t,
            "event_time": tev,
            "lead_time": lead
        })

    per_run = pd.DataFrame(rows)
    n_safe = int((per_run["event_run"] == 0).sum())
    n_event = int((per_run["event_run"] == 1).sum())
    far = (per_run.query("event_run==0")["false_alarm"].mean() * 100.0) if n_safe > 0 else float("nan")
    ewr = (per_run.query("event_run==1")["early_warning"].mean() * 100.0) if n_event > 0 else float("nan")
    lead_mean = per_run.query("early_warning==1")["lead_time"].mean() if (per_run["early_warning"] == 1).any() else float("nan")

    summary = {
        "FAR%": far,
        "EWR%": ewr,
        "MeanLead_s_approx": lead_mean,
        "n_safe_runs": n_safe,
        "n_event_runs": n_event
    }
    return summary, per_run

# ----------------------------
# CLI
# ----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hazard_col", required=True)
    ap.add_argument("--alpha_run", type=float, default=0.05)
    ap.add_argument("--group", choices=["global","vehicle","vehicle_mu_v0"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300)

    # New flags
    ap.add_argument("--smooth_across_mu", type=str, default="false",
                    help="true/false; conservative cumulative-maximum smoothing across friction bins")
    ap.add_argument("--noise", choices=["none","mul_0.1","mul_0.2","bias_0.05","lag_0.1","lag_0.2","missing"], default="none")
    ap.add_argument("--coreguard", choices=["none","score"], default="none")
    ap.add_argument("--eps_score", type=float, default=0.02)

    ap.add_argument("--out_csv", required=True, help="summary CSV path OR a directory; per-run CSV will be placed alongside")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()

def _to_bool(x: str):
    return str(x).lower() in ["1","true","t","yes","y"]

def main():
    args = parse_args()
    smooth = _to_bool(args.smooth_across_mu)

    # IO
    out_path = Path(args.out_csv)
    if out_path.suffix.lower() == ".csv":
        out_dir = out_path.parent
        summary_csv = out_path
    else:
        out_dir = out_path
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_csv = out_dir / "summary.csv"
    per_run_csv = out_dir / "per_run_metrics.csv"
    thr_json = out_dir / "thresholds_run.json"

    # Read data
    df_cal_raw = pd.read_csv(args.cal)
    df_test_raw = pd.read_csv(args.test)

    # autodetect / standardize columns, ensure score exists
    df_cal, cal_score_col = _find_time_and_minimal_columns(df_cal_raw, args.hazard_col, need_score=True, debug=args.debug)
    df_test, test_score_col = _find_time_and_minimal_columns(df_test_raw, args.hazard_col, need_score=True, debug=args.debug)
    # align score col name
    if cal_score_col != test_score_col:
        # rename both to "score" for simplicity
        df_cal = df_cal.rename(columns={cal_score_col: "score"})
        df_test = df_test.rename(columns={test_score_col: "score"})
        score_col = "score"
    else:
        score_col = cal_score_col

    # Apply μ noise on test only (thresholds remain from clean-cal)
    _apply_mu_noise_inplace(df_test, mode=args.noise, step_s=0.1)

    # Build run-level thresholds (block-conformal) with backoffs and (optional) across-μ smoothing
    T_map, T_meta = _build_runlevel_thresholds(
        df_cal=df_cal,
        hazard_col=args.hazard_col,
        score_col=score_col,
        group=args.group,
        mu_bins=args.mu_bins,
        v0_bins=args.v0_bins,
        alpha_run=args.alpha_run,
        nmin=args.nmin,
        smooth_across_mu=smooth
    )

    # Save thresholds for traceability
    with open(thr_json, "w", encoding="utf-8") as f:
        json.dump({
            "alpha_run": args.alpha_run,
            "group": args.group,
            "mu_bins": args.mu_bins,
            "v0_bins": args.v0_bins,
            "nmin": args.nmin,
            "smooth_across_mu": smooth,
            "thresholds": {str(k): v for k, v in T_map.items()},
            "meta": {str(k): v for k, v in T_meta.items()}
        }, f, ensure_ascii=False, indent=2)

    # Evaluate with (optional) score-space hysteresis
    summary, per_run = _evaluate_runs_with_hysteresis(
        df_test=df_test,
        hazard_col=args.hazard_col,
        score_col=score_col,
        group=args.group,
        mu_bins=args.mu_bins,
        v0_bins=args.v0_bins,
        thresholds=T_map,
        coreguard=args.coreguard,
        eps_score=float(args.eps_score)
    )

    # Save outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    per_run.to_csv(per_run_csv, index=False)

    print(f"[Core/Guard Route-A] saved summary: {summary_csv}")
    print(f"[Core/Guard Route-A] saved per-run: {per_run_csv}")
    print("Summary:", json.dumps(summary, ensure_ascii=False))

if __name__ == "__main__":
    main()
