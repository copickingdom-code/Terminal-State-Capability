
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A1 (规则基线) 的“τ‑窗口前瞻 + 块式（run‑level）conformal”最小实现
===================================================
只依赖两个 CSV（cal/test），不读取 100Hz 原始日志；
将 CSV 中的 per-slice `score(t)` 视为“瞬时规则分数”，对每个 slice 中心 t 取
  s^(τ)(t) = max_{u in (t, t+τ]} s(u)
得到 τ‑前瞻分数，再按论文 §IV‑G 的 run‑level（块式）conformal 做门控，
支持 global / vehicle / vehicle×μ×v0 三种分组与 across‑μ 保守平滑（可选）。

输出：
- {out_dir}/per_run_metrics.csv       每个 run 的告警/早预警/提前量（approx）
- {out_dir}/summary.json              FAR/EWR/MeanLead（approx）与配置
- {out_dir}/thresholds_run.json       分组阈值与统计（raw & smoothed）

用法示例：
python src_add_end/experiments/01_rules_baseline_from_raw.py \
  --cal ./outputs/outputs_export_tau0.8/scores_cal.csv \
  --test ./outputs/outputs_export_tau0.8/scores_test.csv \
  --hazard_col hazard_tau_0.8s \
  --alpha_run 0.05 \
  --group vehicle_mu_v0 \
  --mu_bins 0.2 0.4 0.65 1.0 \
  --v0_bins 0 45 90 120 \
  --nmin 300 \
  --smooth_across_mu false \
  --out_dir ./artifacts_rules_tau0.8

注意：该脚本不重建物理规则本身，只做 τ‑窗口前瞻 + 运行级校准与闭环统计。
与论文 §III‑A/§IV‑G 的时间语义与 run‑level 口径一致；across‑μ 平滑为保守选项。

"""
import os, sys, argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hazard_col", required=True, help="e.g., hazard_tau_0.8s")
    ap.add_argument("--alpha_run", type=float, default=0.05)
    ap.add_argument("--group", choices=["global","vehicle","vehicle_mu_v0"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300, help="低支持回退阈值（按 cal 阴性切片数计）")
    ap.add_argument("--smooth_across_mu", type=str, default="false", help="true/false，是否做 across‑μ 累积最大平滑")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()

def _upper_empirical_quantile(arr, q):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n == 0: return None
    k = int(math.ceil(n*q)); k = max(1, min(k, n))
    s = np.sort(arr)
    return float(s[k-1])

def _estimate_dt(df):
    diffs = []
    for rid, g in df.groupby("run_id", sort=False):
        s = g.sort_values("slice_t")["slice_t"].values
        if len(s) >= 2:
            d = np.diff(s)
            if len(d): diffs.append(np.median(d))
    return float(np.median(diffs) if diffs else 0.1)

def _tau_from_hazard(hz):
    import re
    m = re.search(r"hazard_tau_([0-9]+(?:\.[0-9]+)?)s", hz)
    if not m: raise ValueError(f"无法从 hazard_col 解析 τ: {hz}")
    return float(m.group(1))

def _tau_window_on_slices(g, score_col, t_col, dt, tau):
    """对每个 slice t 取 (t, t+τ] 上的最大分数（基于 slice 网格，步长≈dt）。"""
    g = g.sort_values(t_col).copy()
    s = g[score_col].to_numpy(dtype=float)
    K = int(math.ceil(tau / max(dt, 1e-6)))
    n = len(s)
    pad = np.full(K, -np.inf, dtype=float)
    shifted = np.concatenate([s[1:], pad])
    out = np.empty(n, dtype=float)
    for i in range(n):
        out[i] = np.max(shifted[i : i+K])
    g["score_tauwin"] = out
    return g

def _bin_index(val, edges):
    i = int(np.searchsorted(edges, val, side="right") - 1)
    return max(0, min(i, len(edges)-2))

def _add_groups(df, mode, mu_edges, v0_edges):
    df = df.copy()
    if mode == "global":
        df["gkey"] = "global"
        df["mu_bin"] = -1; df["v0_bin"] = -1
    elif mode == "vehicle":
        df["gkey"] = df["vehicle_id"].astype(str)
        df["mu_bin"] = -1; df["v0_bin"] = -1
    else:
        mu_bin = np.array([_bin_index(x, mu_edges) for x in df["mu"].astype(float)], dtype=int)
        v0_bin = np.array([_bin_index(x, v0_edges) for x in df["v0_kmh"].astype(float)], dtype=int)
        df["mu_bin"] = mu_bin; df["v0_bin"] = v0_bin
        df["gkey"] = (df["vehicle_id"].astype(str) + "|mu|" + df["mu_bin"].astype(str) + "|v0|" + df["v0_bin"].astype(str))
    return df

def _block_conformal_thresholds(df_cal_w, alpha_run, hazard_col, nmin, mode):
    # 先确定“安全 run”（无 hazard=1）
    run_is_safe = df_cal_w.groupby("run_id")[hazard_col].max().eq(0.0)
    safe_runs = set(run_is_safe[run_is_safe].index.tolist())
    groups = sorted(df_cal_w["gkey"].unique().tolist())
    # group -> 该组内的“安全 run 的组内最大分数”集合
    from collections import defaultdict
    grp_runmax, grp_support_slices = defaultdict(list), defaultdict(int)
    for g in groups:
        gdf = df_cal_w[(df_cal_w["gkey"]==g) & (df_cal_w["run_id"].isin(safe_runs))]
        if gdf.empty: continue
        grp_support_slices[g] = int((gdf[hazard_col]==0).sum())
        vals = gdf.groupby("run_id")["score_tauwin"].max().values.tolist()
        grp_runmax[g] = vals

    # 父层级（vehicle/global）回退
    if mode == "vehicle_mu_v0":
        veh_ids = sorted(df_cal_w["vehicle_id"].unique().tolist())
        veh_runmax = {}
        for vid in veh_ids:
            gdf = df_cal_w[(df_cal_w["vehicle_id"]==vid) & (df_cal_w["run_id"].isin(safe_runs))]
            if gdf.empty: continue
            veh_runmax[vid] = gdf.groupby("run_id")["score_tauwin"].max().values.tolist()
    else:
        veh_runmax = {}

    global_vals = df_cal_w[df_cal_w["run_id"].isin(safe_runs)].groupby("run_id")["score_tauwin"].max().values.tolist()
    global_thr = _upper_empirical_quantile(global_vals, 1.0 - alpha_run)

    veh_thr = { vid: _upper_empirical_quantile(vals, 1.0 - alpha_run) for vid, vals in veh_runmax.items() }

    thresholds_raw, stats = {}, {}
    for g in groups:
        support = grp_support_slices.get(g, 0)
        vals = grp_runmax.get(g, [])
        if support >= nmin and len(vals) > 0:
            thr = _upper_empirical_quantile(vals, 1.0 - alpha_run); src = "group"
        else:
            if mode == "vehicle_mu_v0":
                vid = g.split("|")[0]
                thr = veh_thr.get(vid, global_thr); src = f"fallback::{('vehicle:'+vid) if vid in veh_thr else 'global'}"
            elif mode == "vehicle":
                thr = global_thr; src = "fallback::global"
            else:
                thr = global_thr; src = "global"
        thresholds_raw[g] = thr
        stats[g] = {"support_slices": support, "n_runs_used": len(vals), "src": src}
    return thresholds_raw, stats

def _smooth_across_mu(thr_dict, mode, mu_edges):
    if mode != "vehicle_mu_v0": return dict(thr_dict)
    thr_sm = dict(thr_dict)
    from collections import defaultdict
    table = defaultdict(dict)
    for k, v in thr_dict.items():
        vid, _, mub, _, v0b = k.split("|")
        table[(vid, int(v0b))][int(mub)] = v
    for (vid, v0_bin), mu_map in table.items():
        current = -np.inf
        for mub in range(len(mu_edges)-1):
            val = mu_map.get(mub, None)
            if val is None:
                thr_sm[f"{vid}|mu|{mub}|v0|{v0_bin}"] = None if current == -np.inf else current
            else:
                current = max(current, val)
                thr_sm[f"{vid}|mu|{mub}|v0|{v0_bin}"] = current
    return thr_sm

def _gate_test_runs(df_test_w, thr_map, hazard_col):
    res = []
    for rid, g in df_test_w.groupby("run_id", sort=False):
        g = g.sort_values("slice_t")
        thr = g["gkey"].map(thr_map).to_numpy()
        scr = g["score_tauwin"].to_numpy(dtype=float)
        # hz  = g[hazard_col].to_numpy(dtype=int)
        hz = pd.to_numeric(g[hazard_col], errors="coerce").fillna(0.0).astype(np.int8).to_numpy()
        alarms = np.zeros(len(g), dtype=bool)
        for i in range(len(g)):
            t = thr[i]
            alarms[i] = (False if (t is None or np.isnan(t)) else (scr[i] >= t))
        run_alarm = bool(alarms.any())
        is_event = bool(hz.any())
        early = bool(np.any(alarms & (hz==1)))
        # 近似提前量：事件时刻≈“最后一个 hazard=1 的 slice 的下一帧中心”
        lead = None
        if is_event and early:
            t_alarm = float(g.loc[(alarms & (hz==1)), "slice_t"].iloc[0])
            idx = np.where(hz==1)[0]
            t_last = float(g["slice_t"].iloc[idx[-1]])
            dt = float(np.median(np.diff(g["slice_t"])) if len(g)>1 else 0.1)
            t_ev = t_last + dt
            lead = max(0.0, t_ev - t_alarm)
        res.append({"run_id": rid, "is_event": is_event, "alarm": run_alarm, "early_warning": early, "lead_time": lead})
    per_run = pd.DataFrame(res)
    safe = per_run[~per_run["is_event"]]
    ev   = per_run[ per_run["is_event"]]
    FAR  = float(100.0 * safe["alarm"].mean()) if len(safe) else float("nan")
    EWR  = float(100.0 * ev["early_warning"].mean()) if len(ev) else float("nan")
    mlead= float(ev["lead_time"].dropna().mean()) if (len(ev) and ev["lead_time"].notna().any()) else float("nan")
    return per_run, {"FAR%": FAR, "EWR%": EWR, "MeanLead_s_approx": mlead, "n_safe_runs": int(len(safe)), "n_event_runs": int(len(ev))}

def _norm_cols(df, hazard_col):
    # 统一列名，且只保留用得到的字段
    use_t = "slice_t"
    if use_t not in df.columns:
        for c in ["slice_t_center","t_center_s","t_center"]:
            if c in df.columns: df = df.rename(columns={c: "slice_t"}); break
    need = ["run_id","slice_t","score","vehicle_id","mu","v0_kmh", hazard_col]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"CSV 缺少必要列: {missing}; 可用列: {list(df.columns)}")
    return df[need]

def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    smooth = str(args.smooth_across_mu).lower() in {"1","true","yes","y"}

    df_cal = pd.read_csv(args.cal)
    df_test = pd.read_csv(args.test)
    df_cal = _norm_cols(df_cal, args.hazard_col)
    df_test = _norm_cols(df_test, args.hazard_col)

    if args.hazard_col not in df_cal.columns or args.hazard_col not in df_test.columns:
        raise KeyError(f"hazard_col '{args.hazard_col}' 必须同时存在于 cal/test 两个 CSV 中。")

    tau = _tau_from_hazard(args.hazard_col)
    dt_cal = _estimate_dt(df_cal); dt_test = _estimate_dt(df_test)
    if args.debug:
        print(f"[DEBUG] τ={tau} s; dt_cal≈{dt_cal:.3f}s, dt_test≈{dt_test:.3f}s", file=sys.stderr)

    # τ‑窗口分数
    df_cal_w = pd.concat([_tau_window_on_slices(g, "score", "slice_t", dt_cal, tau) for _, g in df_cal.groupby("run_id", sort=False)], ignore_index=True)
    df_test_w= pd.concat([_tau_window_on_slices(g, "score", "slice_t", dt_test, tau) for _, g in df_test.groupby("run_id", sort=False)], ignore_index=True)

    # 分组键
    df_cal_w = _add_groups(df_cal_w, args.group, args.mu_bins, args.v0_bins)
    df_test_w= _add_groups(df_test_w, args.group, args.mu_bins, args.v0_bins)

    # run‑level（块式）阈值（raw）
    thr_raw, thr_stats = _block_conformal_thresholds(df_cal_w, args.alpha_run, args.hazard_col, args.nmin, args.group)
    thr_used = _smooth_across_mu(thr_raw, args.group, args.mu_bins) if smooth else thr_raw

    # 部署门控（Test）
    per_run, summary = _gate_test_runs(df_test_w, thr_used, args.hazard_col)
    # 保存
    per_run.to_csv(os.path.join(args.out_dir, "per_run_metrics.csv"), index=False)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "alpha_run": args.alpha_run,
            "group": args.group,
            "mu_bins": args.mu_bins,
            "v0_bins_kmh": args.v0_bins,
            "nmin": args.nmin,
            "smooth_across_mu": smooth,
            **summary
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(args.out_dir, "thresholds_run.json"), "w", encoding="utf-8") as f:
        json.dump({
            "thresholds_raw": thr_raw,
            "thresholds_smoothed": (_smooth_across_mu(thr_raw, args.group, args.mu_bins) if args.group=="vehicle_mu_v0" else thr_raw),
            "stats": thr_stats
        }, f, indent=2, ensure_ascii=False)

    print("[A1 τ‑window baseline from CSV] saved to:", args.out_dir)
    print("Summary:", json.dumps(summary, ensure_ascii=False))

if __name__ == "__main__":
    main()
