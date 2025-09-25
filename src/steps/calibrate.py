# -*- coding: utf-8 -*-
"""
calibrate.py — 统一分箱 + 全量覆盖诊断（Train/Cal/Test × 正/负）
结论用途：
- 若某 (vehicle, mu_bin, v0_bin) 在 Cal 的负样本 cal_neg=0，但 Train/Test 有负样本 ⇒ 高度怀疑 split 把负样本分空到 Cal。
- 若三 split 的负样本全为 0，但有正样本 ⇒ 原始数据本来就没有该组合的负样本（不是 split 的问题）。

输出：
  outputs/thresholds/bins.json                     —— 分箱（Evaluate 强制读取）
  outputs/thresholds/cal_coverage_table_tauX.csv  —— Cal 负样本覆盖明细（你已有）
  outputs/thresholds/split_label_coverage_tauX.csv —— 三 split × 正负覆盖总表（新增）
  outputs/thresholds/missing_cal_neg_but_present_elsewhere_tauX.csv —— Cal 负空但他处分到负样本
  outputs/thresholds/no_negatives_any_split_tauX.csv               —— 所有 split 负样本全空
  outputs/thresholds/thresholds_raw.csv / thresholds_smoothed.csv / calibrate_report.*
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x


# ----------------- 小工具 -----------------
def upper_quantile(scores: np.ndarray, q: float) -> float:
    """保守上分位：最多 ceil(n*q)-1 个分数 > t"""
    s = np.asarray(scores, dtype=float)
    n = s.size
    if n == 0: return np.nan
    k = int(np.ceil(n * q)) - 1
    k = min(max(k, 0), n - 1)
    return float(np.partition(s, k)[k])


def _read_all_slices(slices_dir: Path) -> pd.DataFrame:
    files = sorted(p for p in slices_dir.glob("*.parquet") if p.name != "slice_stats.parquet")
    dfs = []
    for f in tqdm(files, desc="read_slice_files(calibrate)"):
        df = pd.read_parquet(f).reset_index(drop=True)
        if "slice_file" not in df.columns:
            df["slice_file"] = f.name
        if "slice_idx" not in df.columns:
            df["slice_idx"] = np.arange(len(df))
        dfs.append(df)
    if not dfs:
        one = slices_dir / "slice_stats.parquet"
        if one.exists():
            df = pd.read_parquet(one).reset_index(drop=True)
            if "slice_file" not in df.columns:
                df["slice_file"] = "slice_stats.parquet"
            if "slice_idx" not in df.columns:
                df["slice_idx"] = np.arange(len(df))
            return df
        raise FileNotFoundError(f"[calibrate] No slice parquet under {slices_dir}")
    return pd.concat(dfs, ignore_index=True)


def _smart_merge(slices_dir: Path, labels_path: Path) -> pd.DataFrame:
    S = _read_all_slices(slices_dir)
    L = pd.read_parquet(labels_path)
    if {"slice_file", "slice_idx"}.issubset(L.columns):
        df = S.merge(L, on=["slice_file", "slice_idx"], how="inner", suffixes=("_s", "_l"))
    else:
        raise KeyError("[calibrate] labels must contain ['slice_file','slice_idx']")
    # 以 labels 的 split 为准，标准化
    if "split_l" in df.columns:
        df["split"] = (
            df["split_l"].astype(str).str.strip().str.lower()
            .replace({"validation": "cal", "valid": "cal", "val": "cal"})
        )
    elif "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower().replace({"validation":"cal","valid":"cal","val":"cal"})
    else:
        raise KeyError("[calibrate] merged frame missing 'split'")
    return df


def _coalesce_env_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把 vehicle_id / mu / v0_kmh 从 *_l/*_s 合并为规范列名。"""
    def coalesce(base):
        if base in df.columns: return
        s_col, l_col = base + "_s", base + "_l"
        if (l_col in df.columns) and (s_col in df.columns):
            df[base] = df[l_col].where(df[l_col].notna(), df[s_col])
        elif l_col in df.columns:
            df[base] = df[l_col]
        elif s_col in df.columns:
            df[base] = df[s_col]
        else:
            raise KeyError(f"[calibrate] {base} not found (tried {base}, {s_col}, {l_col})")
    for b in ("vehicle_id", "mu", "v0_kmh"):
        coalesce(b)
    df["vehicle_id"] = df["vehicle_id"].astype(str)
    df["mu"] = pd.to_numeric(df["mu"], errors="coerce")
    df["v0_kmh"] = pd.to_numeric(df["v0_kmh"], errors="coerce")
    return df


def _load_feature_cols(artifacts_dir: Path):
    p = artifacts_dir / "slice_feature_columns.json"
    cols = json.loads(p.read_text(encoding="utf-8"))
    # 去重仅用于打印诊断
    seen, out, dups = set(), [], []
    for c in cols:
        if c in seen: dups.append(c)
        else: seen.add(c); out.append(c)
    if dups:
        print(f"[calibrate][WARN] duplicate feature names in artifacts: {sorted(set(dups))}")
    print(f"[calibrate] feature_cols loaded from {p} | count={len(cols)} (dedup count={len(out)})")
    return out


def _debug_dump_frame_cols(title: str, df: pd.DataFrame, cols: list, head_n: int = 3):
    print(f"[DEBUG] {title}: df.shape={df.shape}")
    preview = cols[:10] + (["..."] if len(cols) > 10 else [])
    print("  feature_cols(first 10) =", preview)
    missing = [c for c in cols if c not in df.columns]
    numeric_cols = set(df.select_dtypes(include=[np.number]).columns.tolist())
    extras = sorted(list(numeric_cols - set(cols)))
    if missing: print("  MISSING features:", missing[:20])
    if extras:  print("  EXTRA numeric cols (unused):", extras[:20])
    dtypes_map, nan_counts = {}, {}
    for c in cols:
        if c not in df.columns: continue
        obj = df[c]
        if isinstance(obj, pd.DataFrame):
            dtypes_map[c] = tuple(str(t) for t in obj.dtypes.tolist())
            nan_counts[c] = int(obj.isna().sum().max())
        else:
            dtypes_map[c] = str(obj.dtype)
            nan_counts[c] = int(obj.isna().sum())
    print("  dtypes(first 10):", dict(list(dtypes_map.items())[:10]))
    print("  top-NaN:", sorted(nan_counts.items(), key=lambda x: x[1], reverse=True)[:10])
    try:
        cols_in_df = [c for c in cols if c in df.columns]
        print(df.loc[:, cols_in_df].head(head_n))
    except Exception as e:
        print("  head() failed:", e)


def _score_model_debug(df_feats: pd.DataFrame, feature_cols, model_path: Path) -> np.ndarray:
    X = df_feats[feature_cols].to_numpy(dtype=float)
    clf = xgb.XGBClassifier()
    clf.load_model(model_path)
    expected = None
    try:
        expected = clf.get_booster().num_features()
    except Exception:
        pass
    print(f"[calibrate] model_path={model_path}")
    print(f"[calibrate] X.shape={X.shape}, len(feature_cols)={len(feature_cols)}, model_expected_num_features={expected}")
    try:
        return clf.predict_proba(X)[:, 1]
    except Exception as e:
        print("[calibrate][ERROR] predict_proba failed:", repr(e))
        _debug_dump_frame_cols("D_feats[feature_cols] before predict", df_feats, feature_cols, head_n=3)
        raise


def _summarize_and_report_thresholds(raw_out, smt_out, mu_bins, v0_bins, horizons, alphas, out_dir: Path, nmin_low_support: int = 200):
    """打印并落盘阈值统计报告（与你现有输出一致）。"""
    report_lines = []
    rep = {"levels": {}}
    levels = ["global", "vehicle", "vehicle_mu_v0", "vehicle_mu_v0_smoothed"]
    rep["levels"] = {lv: {} for lv in levels}

    def _p(s):
        print(s); report_lines.append(s)

    def _basic_stats(x):
        x = np.asarray(x, dtype=float)
        x = x[~np.isnan(x)]
        if x.size == 0:
            return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
        return {"count": int(x.size), "min": float(np.min(x)), "mean": float(np.mean(x)),
                "median": float(np.median(x)), "max": float(np.max(x))}

    def _mono_violations_mu(raw_sel: pd.DataFrame) -> int:
        if raw_sel.empty: return 0
        t = raw_sel.copy()
        t[["vehicle_id", "mu_tok", "v0_tok"]] = t["group"].str.split("|", expand=True)
        t["mu_bin"] = t["mu_tok"].str.replace("mu", "", regex=False).astype(int)
        t["v0_bin"] = t["v0_tok"].str.replace("v0", "", regex=False).astype(int)
        bad = 0
        for (_, vid, vb), g in t.groupby(["tau", "vehicle_id", "v0_bin"]):
            g = g.sort_values("mu_bin")
            arr = g["threshold"].to_numpy(dtype=float)
            if np.any(np.diff(arr) < -1e-12):
                bad += 1
        return bad

    for tau in horizons:
        _p(f"[calibrate-report] tau={tau:.1f}s")
        for alpha in alphas:
            _p(f"  alpha={alpha:.3f}")
            for lv in levels:
                tbl = smt_out if lv.endswith("smoothed") else raw_out
                sel = tbl[(tbl["level"] == lv) & (tbl["tau"] == tau) & (tbl["alpha"] == alpha)].copy()
                nrows = len(sel)
                thr_vals = sel["threshold"].values if nrows else []
                thr_stat = _basic_stats(thr_vals)
                n_stat   = _basic_stats(sel["n"].values if ("n" in sel.columns and nrows) else [])
                low_n = int(((sel["n"] < nmin_low_support).sum()) if ("n" in sel.columns and nrows) else 0)
                _p(f"    [{lv:<24}] rows={nrows} | thr[min/mean/med/max]={thr_stat['min']}/{thr_stat['mean']}/{thr_stat['median']}/{thr_stat['max']} | low-n(<{nmin_low_support})={low_n}")
                if lv == "vehicle_mu_v0":
                    mono_bad = _mono_violations_mu(sel)
                    _p(f"      μ-monotonicity violations (by (vehicle,v0_bin)) = {mono_bad}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibrate_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    (out_dir / "calibrate_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    _p(f"[calibrate-report] wrote reports to {out_dir/'calibrate_report.txt'} and {out_dir/'calibrate_report.json'}")


# ----------------- 主流程（统一分箱 + 全覆盖诊断） -----------------
def calibrate_models(root: Path, cfg: dict):
    out_root = Path(cfg["outputs_root"])
    slices_dir = out_root / "features" / "slices"
    labels_path = out_root / "labels" / "slice_labels.parquet"
    artifacts = out_root / "artifacts"
    models_dir = artifacts / "models"
    thresholds_dir = out_root / "thresholds"
    thresholds_dir.mkdir(parents=True, exist_ok=True)

    # 统一分箱（来自 cfg；与 Evaluate 强一致）
    mu_bins = [float(x) for x in cfg["mu_bins"]]           # 例如 [0.2, 0.4, 0.65, 1.0]  => μ∈{0.3,0.5,0.8}
    v0_bins = [float(x) for x in cfg["v0_bins_kmh"]]       # 例如 [0.0, 45.0, 90.0, 120.0] => v0∈{30,60,120}
    right = True
    include_lowest = True
    bins_meta = {
        "mu":  {"name": "mu",     "edges": mu_bins, "right": right, "include_lowest": include_lowest},
        "v0":  {"name": "v0_kmh", "edges": v0_bins, "right": right, "include_lowest": include_lowest},
    }
    (thresholds_dir / "bins.json").write_text(json.dumps(bins_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[calibrate] wrote binning meta to", thresholds_dir / "bins.json")
    print("           mu.edges=", mu_bins)
    print("           v0.edges=", v0_bins)
    print(f"           flags: right={right}, include_lowest={include_lowest}")

    horizons = [float(x) for x in cfg["horizons_s"]]
    alphas   = [float(x) for x in cfg["alpha_list"]]

    print("[calibrate] merging slices + labels ...")
    df = _smart_merge(slices_dir, labels_path)
    df = _coalesce_env_columns(df)

    feature_cols = _load_feature_cols(artifacts)
    print(f"[calibrate] artifacts dir = {artifacts}")
    print(f"[calibrate] models dir    = {models_dir}")

    all_rows, all_rows_smt = [], []
    base_cols = ["vehicle_id", "mu", "v0_kmh"]
    print(f"[calibrate] base_cols={base_cols} | feature_cols={len(feature_cols)}")

    for tau in horizons:
        y_col = f"hazard_tau_{tau:.1f}s"
        if y_col not in df.columns:
            print(f"[WARN] missing {y_col} in labels; skip tau={tau}")
            continue

        # === (A) 三 split × 正负 样本覆盖（关键诊断） ===
        B = df.loc[~df[y_col].isna(), base_cols + [y_col, "split"]].copy()
        B["mu_bin"] = pd.cut(B["mu"],     bins=mu_bins, right=right, labels=False, include_lowest=include_lowest)
        B["v0_bin"] = pd.cut(B["v0_kmh"], bins=v0_bins, right=right, labels=False, include_lowest=include_lowest)
        B = B.dropna(subset=["mu_bin", "v0_bin"])
        B["label"] = (B[y_col] > 0).astype(int)  # 1=正样本, 0=负样本

        cov_all = (B.groupby(["vehicle_id", "mu_bin", "v0_bin", "split", "label"])
                     .size().reset_index(name="n"))
        # pivot 成六列
        piv = cov_all.pivot_table(index=["vehicle_id", "mu_bin", "v0_bin"],
                                  columns=["split", "label"], values="n",
                                  aggfunc="sum", fill_value=0)
        # 扁平化列名
        cols_map = {}
        for split_name in ["train", "cal", "test"]:
            for lab in [0, 1]:
                old = (split_name, lab)
                new = f"{split_name}_{'neg' if lab==0 else 'pos'}"
                if old in piv.columns:
                    cols_map[old] = new
        piv = piv.rename(columns=cols_map)
        # 保证缺列也存在
        for need in ["train_neg","train_pos","cal_neg","cal_pos","test_neg","test_pos"]:
            if need not in piv.columns:
                piv[need] = 0
        piv = piv.reset_index()
        out_cov_all = thresholds_dir / f"split_label_coverage_tau{tau:.1f}.csv"
        piv.to_csv(out_cov_all, index=False)
        print(f"[SPLIT-COV] wrote 3-split×label coverage → {out_cov_all} | cells={len(piv)}")

        # 定位两类关键 cell
        missing_cal_neg = piv[(piv["cal_neg"] == 0) & ((piv["train_neg"] + piv["test_neg"]) > 0)].copy()
        no_neg_any      = piv[(piv[["train_neg","cal_neg","test_neg"]].sum(axis=1) == 0) &
                              (piv[["train_pos","cal_pos","test_pos"]].sum(axis=1) > 0)].copy()

        miss_path = thresholds_dir / f"missing_cal_neg_but_present_elsewhere_tau{tau:.1f}.csv"
        noneg_path= thresholds_dir / f"no_negatives_any_split_tau{tau:.1f}.csv"
        missing_cal_neg.to_csv(miss_path, index=False)
        no_neg_any.to_csv(noneg_path, index=False)
        print(f"[SPLIT-COV] cells with cal_neg=0 but (train|test)_neg>0 → {len(missing_cal_neg)} rows → {miss_path}")
        print(f"[SPLIT-COV] cells with NO negatives in ANY split (but has positives) → {len(no_neg_any)} rows → {noneg_path}")

        # === (B) 仅 Cal 负样本（你已有的覆盖） ===
        mask_cal_neg = (df["split"] == "cal") & (~df[y_col].isna()) & (df[y_col] == 0)
        D_feats = df.loc[mask_cal_neg, feature_cols].copy()
        D_base  = df.loc[mask_cal_neg, base_cols].copy()
        print(f"[calibrate] tau={tau:.1f} | Cal negatives rows={len(D_feats)} | D_feats.shape={D_feats.shape}")

        mu_min, mu_max = float(D_base["mu"].min()), float(D_base["mu"].max())
        v0_min, v0_max = float(D_base["v0_kmh"].min()), float(D_base["v0_kmh"].max())
        print(f"[calibrate][coverage τ={tau:.1f}] mu[min,max]=[{mu_min},{mu_max}] | v0[min,max]=[{v0_min},{v0_max}]")
        print(f"[calibrate][coverage τ={tau:.1f}] out-of-bin counts: mu(<L)={int((D_base['mu']<mu_bins[0]).sum())}, "
              f"mu(>R)={int((D_base['mu']>=mu_bins[-1]).sum())}, v0(<L)={int((D_base['v0_kmh']<v0_bins[0]).sum())}, "
              f"v0(>R)={int((D_base['v0_kmh']>=v0_bins[-1]).sum())}")

        model_path = models_dir / f"xgb_slice_tau_{tau:.1f}.json"
        print(f"[calibrate] scoring tau={tau:.1f} on Cal negatives ...")
        _debug_dump_frame_cols("D_feats before scoring", D_feats, feature_cols, head_n=3)
        scores = _score_model_debug(D_feats, feature_cols, model_path)

        # 供分箱与阈值使用的干净表
        G = pd.DataFrame({
            "vehicle_id": D_base["vehicle_id"].astype(str).values,
            "mu":         D_base["mu"].values,
            "v0_kmh":     D_base["v0_kmh"].values,
            "score":      scores
        })
        print(f"[calibrate] G.shape={G.shape} (vehicle_id, mu, v0_kmh, score)")

        # Cal 负样本覆盖（已有）
        G_cov = pd.DataFrame({"vehicle_id": G["vehicle_id"], "mu": G["mu"], "v0_kmh": G["v0_kmh"]})
        G_cov["mu_bin"] = pd.cut(G_cov["mu"],     bins=mu_bins, right=right, labels=False, include_lowest=include_lowest)
        G_cov["v0_bin"] = pd.cut(G_cov["v0_kmh"], bins=v0_bins, right=right, labels=False, include_lowest=include_lowest)
        cov_tbl = (G_cov.dropna(subset=["mu_bin", "v0_bin"])
                   .groupby(["vehicle_id", "mu_bin", "v0_bin"])
                   .size().reset_index(name="n_cal_neg"))
        cov_path = thresholds_dir / f"cal_coverage_table_tau{tau:.1f}.csv"
        cov_tbl.to_csv(cov_path, index=False)
        print(f"[calibrate][coverage τ={tau:.1f}] wrote Cal-coverage table → {cov_path} | cells={len(cov_tbl)}")
        if not cov_tbl.empty:
            mu_ids = sorted(cov_tbl["mu_bin"].unique().tolist())
            v0_ids = sorted(cov_tbl["v0_bin"].unique().tolist())
            for vid in sorted(cov_tbl["vehicle_id"].unique()):
                sub_v = cov_tbl[cov_tbl["vehicle_id"] == vid]
                print(f"[calibrate][coverage τ={tau:.1f}] vehicle={vid}")
                for vb in v0_ids:
                    row = sub_v[sub_v["v0_bin"] == vb]
                    miss_mu = [int(mb) for mb in mu_ids if int(mb) not in row["mu_bin"].astype(int).tolist()]
                    if miss_mu:
                        print(f"  v0_bin={vb}: MISSING μ_bin → {miss_mu}")
                    else:
                        print(f"  v0_bin={vb}: OK（所有 μ_bin 均有 Cal 负样本）")
        else:
            print(f"[calibrate][coverage τ={tau:.1f}] Cal 负样本在所有 cell 上均为空（极不正常）")

        # ---------- 计算阈值 ----------
        # Global
        for alpha in alphas:
            t = upper_quantile(G["score"].values, 1.0 - alpha)
            all_rows.append({"level": "global", "tau": tau, "alpha": alpha, "group": "-", "threshold": t, "n": int(len(G))})

        # Vehicle
        for alpha in alphas:
            for vid, sub in G.groupby("vehicle_id"):
                t = upper_quantile(sub["score"].values, 1.0 - alpha)
                all_rows.append({"level": "vehicle", "tau": tau, "alpha": alpha, "group": str(vid), "threshold": t, "n": int(len(sub))})

        # Vehicle × mu_bin × v0_bin (raw)
        G["mu_bin"] = pd.cut(G["mu"],     bins=mu_bins, right=right, labels=False, include_lowest=include_lowest)
        G["v0_bin"] = pd.cut(G["v0_kmh"], bins=v0_bins, right=right, labels=False, include_lowest=include_lowest)
        grp = G.dropna(subset=["mu_bin", "v0_bin"]).groupby(["vehicle_id", "mu_bin", "v0_bin"])

        # 诊断：每 cell 的 Cal 负样本量
        cov = grp.size().reset_index(name="n_neg_cal")
        cov_cal_path = thresholds_dir / f"cal_coverage_tau{tau:.1f}.csv"
        cov.to_csv(cov_cal_path, index=False)
        print(f"[calibrate] wrote Cal-coverage (negatives) to {cov_cal_path} | cells={len(cov)}")

        for alpha in alphas:
            for (vid, mb, vb), sub in grp:
                t = upper_quantile(sub["score"].values, 1.0 - alpha)
                all_rows.append({
                    "level": "vehicle_mu_v0", "tau": tau, "alpha": alpha,
                    "group": f"{vid}|mu{int(mb)}|v0{int(vb)}", "threshold": t, "n": int(len(sub))
                })

        # μ 方向单调保守平滑
        raw_df = pd.DataFrame(all_rows)
        raw_sel = raw_df[(raw_df["level"] == "vehicle_mu_v0") & (raw_df["tau"] == tau)]
        if not raw_sel.empty:
            tmp = raw_sel.copy()
            tmp[["vehicle_id", "mu_token", "v0_token"]] = tmp["group"].str.split("|", expand=True)
            tmp["mu_bin"] = tmp["mu_token"].str.replace("mu", "", regex=False).astype(int)
            tmp["v0_bin"] = tmp["v0_token"].str.replace("v0", "", regex=False).astype(int)
            for alpha in alphas:
                sub = tmp[tmp["alpha"] == alpha].copy()
                if sub.empty: continue
                sub = sub.sort_values(["vehicle_id", "v0_bin", "mu_bin"])
                sub["threshold_smoothed"] = sub.groupby(["vehicle_id", "v0_bin"])["threshold"].cummax()
                for _, r in sub.iterrows():
                    all_rows_smt.append({
                        "level": "vehicle_mu_v0_smoothed",
                        "tau": float(r["tau"]), "alpha": float(r["alpha"]),
                        "group": f"{r['vehicle_id']}|mu{int(r['mu_bin'])}|v0{int(r['v0_bin'])}",
                        "threshold": float(r["threshold_smoothed"]), "n": int(r["n"])
                    })

    raw_out = pd.DataFrame(all_rows)
    smt_out = pd.DataFrame(all_rows_smt)
    raw_path = thresholds_dir / "thresholds_raw.csv"
    smt_path = thresholds_dir / "thresholds_smoothed.csv"
    raw_out.to_csv(raw_path, index=False)
    smt_out.to_csv(smt_path, index=False)
    print(f"[calibrate] wrote raw thresholds to {raw_path} (rows={len(raw_out)})")
    print(f"[calibrate] wrote smoothed thresholds to {smt_path} (rows={len(smt_out)})")

    # 报告
    _summarize_and_report_thresholds(
        raw_out=raw_out, smt_out=smt_out,
        mu_bins=mu_bins, v0_bins=v0_bins,
        horizons=horizons, alphas=alphas,
        out_dir=thresholds_dir,
        nmin_low_support=int(cfg.get("n_min_group", 200))
    )
