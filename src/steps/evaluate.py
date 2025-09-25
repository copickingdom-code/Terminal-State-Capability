# -*- coding: utf-8 -*-
"""
evaluate.py (UNIFIED BINNING + DEBUG)
- Test 集评分 + 计算各 operating 层级(global/vehicle/vehicle_mu_v0[/smoothed]) 的 FPR/TPR/AUC/ECE
- 阈值来自 thresholds_raw.csv / thresholds_smoothed.csv
- ★ 分箱从 outputs/thresholds/bins.json 读取（若不存在则回退 cfg），确保与 Calibrate 完全一致
- 对 vehicle/vehicle_mu_v0 层级输出“分组健康度”CSV与控制台诊断
- 若某组找不到阈值 → 阈值置 1.1（不报警）并标记 degenerate=1（这是保守策略）

输出:
  - outputs/eval/metrics_summary.csv
  - outputs/eval/degroups/degroups_tau*_alpha*_{level}.csv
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


def _read_all_slices(slices_dir: Path) -> pd.DataFrame:
    files = sorted(p for p in slices_dir.glob("*.parquet") if p.name != "slice_stats.parquet")
    dfs = []
    for f in tqdm(files, desc="read_slice_files(evaluate)"):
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
        raise FileNotFoundError(f"No slice parquet under {slices_dir}")
    return pd.concat(dfs, ignore_index=True)


def _smart_merge(slices_dir: Path, labels_path: Path) -> pd.DataFrame:
    S = _read_all_slices(slices_dir)
    L = pd.read_parquet(labels_path)
    if {"slice_file", "slice_idx"}.issubset(L.columns):
        df = S.merge(L, on=["slice_file", "slice_idx"], how="inner", suffixes=("_s", "_l"))
    else:
        raise KeyError("labels must contain ['slice_file','slice_idx']")
    if "split_l" in df.columns:
        df["split"] = (
            df["split_l"].astype(str).str.strip().str.lower()
            .replace({"validation": "val", "valid": "val"})
        )
    elif "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower()
    else:
        raise KeyError("merged frame missing 'split' column")
    return df


def _coalesce_env_columns(df: pd.DataFrame) -> pd.DataFrame:
    def coalesce(base):
        if base in df.columns:
            return
        s_col = base + "_s"
        l_col = base + "_l"
        if (l_col in df.columns) and (s_col in df.columns):
            df[base] = df[l_col].where(df[l_col].notna(), df[s_col])
        elif l_col in df.columns:
            df[base] = df[l_col]
        elif s_col in df.columns:
            df[base] = df[s_col]
        else:
            raise KeyError(f"{base} not found in merged frame (tried {base}, {s_col}, {l_col})")
    for b in ("vehicle_id", "mu", "v0_kmh"):
        coalesce(b)
    df["vehicle_id"] = df["vehicle_id"].astype(str)
    df["mu"] = pd.to_numeric(df["mu"], errors="coerce")
    df["v0_kmh"] = pd.to_numeric(df["v0_kmh"], errors="coerce")
    return df


def _load_feature_cols(artifacts_dir: Path):
    p = artifacts_dir / "slice_feature_columns.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _debug_dump_frame_cols(title: str, df: pd.DataFrame, cols: list, head_n: int = 3):
    print(f"[DEBUG] {title}: df.shape={df.shape}")
    preview = cols[:10] + (["..."] if len(cols) > 10 else [])
    print("  feature_cols(first 10) =", preview)
    missing = [c for c in cols if c not in df.columns]
    numeric_cols = set(df.select_dtypes(include=[np.number]).columns.tolist())
    extras = sorted(list(numeric_cols - set(cols)))
    if missing:
        print("  MISSING features:", missing[:20])
    if extras:
        print("  EXTRA numeric cols (unused):", extras[:20])
    dtypes_map, nan_counts = {}, {}
    for c in cols:
        if c not in df.columns:
            continue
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
    print(f"[evaluate] model={model_path.name} | X.shape={X.shape} | len(features)={len(feature_cols)} | expected={expected}")
    try:
        return clf.predict_proba(X)[:, 1]
    except Exception as e:
        print("[evaluate][ERROR] predict_proba failed:", repr(e))
        _debug_dump_frame_cols("E_feats before predict", df_feats, feature_cols, head_n=3)
        raise


def _roc_auc(y_true, y_score):
    try:
        from sklearn.metrics import roc_auc_score
        u = np.unique(y_true)
        if u.size < 2:
            return None
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return None



def _pr_auc(y_true, y_score):
    try:
        from sklearn.metrics import average_precision_score
        u = np.unique(y_true)
        if u.size < 2: return None
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return None


def _ece(y_true, y_score, n_bins=10):
    """
    Expected Calibration Error with equal-mass bins on predicted scores.
    Falls back to (near-)equal-width if quantile edges collapse due to ties.
    """
    y_true  = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    mask = ~np.isnan(y_true)
    y_true = y_true[mask]; y_score = y_score[mask]
    if y_true.size == 0:
        return None

    # 1) 计算等质量分位点；ties 多时做去重
    q = np.linspace(0.0, 1.0, num=n_bins + 1)
    try:
        edges = np.quantile(y_score, q, method="linear")
    except TypeError:
        edges = np.quantile(y_score, q)  # 兼容旧 numpy
    edges = np.unique(edges)

    # 2) 若大量 ties 导致边界坍缩，退回到“尽可能接近等宽”的边界
    if edges.size < 3:
        lo, hi = float(np.min(y_score)), float(np.max(y_score))
        k = min(n_bins, max(2, np.unique(y_score).size - 1))
        edges = np.linspace(lo, hi, num=k + 1)

    # 3) 分箱与 ECE
    # 注意：np.digitize 默认右开区间；我们令右边界闭合以覆盖最大值
    idx = np.digitize(y_score, edges[1:-1], right=True)
    ece = 0.0
    N = float(y_true.size)
    for b in range(edges.size - 1):
        m = (idx == b)
        if not np.any(m):
            continue
        conf = float(np.mean(y_score[m]))
        acc  = float(np.mean(y_true[m]))
        ece += (np.sum(m) / N) * abs(conf - acc)
    return float(ece)



def _debug_group_health(E: pd.DataFrame, y_col: str, level: str, tau: float, alpha: float,
                        T: np.ndarray, mask_nan: np.ndarray, out_dir: Path, max_show: int = 10):
    df = E.copy()
    df["thr"] = T
    df["unmatched"] = mask_nan.astype(int)
    df["pred"] = (df["score"].values >= T).astype(int)
    df["pos"] = (df[y_col].values == 1).astype(int)
    df["neg"] = (df[y_col].values == 0).astype(int)
    if level == "vehicle":
        df["gkey"] = df["vehicle_id"].astype(str)
    elif level.startswith("vehicle_mu_v0"):
        df["gkey"] = (
            df["vehicle_id"].astype(str) + "|mu" + df["mu_bin"].fillna(-1).astype(int).astype(str)
            + "|v0" + df["v0_bin"].fillna(-1).astype(int).astype(str)
        )
    else:
        return
    agg = df.groupby("gkey").agg(
        n=("gkey", "size"),
        n_pos=("pos", "sum"),
        n_neg=("neg", "sum"),
        n_pred1=("pred", "sum"),
        n_unmatched=("unmatched", "sum"),
        thr_min=("thr", "min"),
        thr_med=("thr", "median"),
        thr_max=("thr", "max"),
        score_med=("score", "median"),
    ).reset_index()
    n_groups = len(agg)
    g_unmatched = int((agg["n_unmatched"] > 0).sum())
    g_only_pos = int(((agg["n_pos"] > 0) & (agg["n_neg"] == 0)).sum())
    g_only_neg = int(((agg["n_neg"] > 0) & (agg["n_pos"] == 0)).sum())
    g_all_zero_pred = int((agg["n_pred1"] == 0).sum())
    g_all_one_pred  = int((agg["n_pred1"] == agg["n"]).sum())
    print(f"[DEBUG health] level={level} tau={tau:.1f} alpha={alpha:.2f} | "
          f"groups={n_groups} | unmatched_groups={g_unmatched} | "
          f"only_pos={g_only_pos} | only_neg={g_only_neg} | "
          f"all_zero_pred={g_all_zero_pred} | all_one_pred={g_all_one_pred}")
    if g_unmatched:
        bad = agg[agg["n_unmatched"] > 0].sort_values("n", ascending=False).head(max_show)
        print("  unmatched sample:", bad["gkey"].tolist())
    if g_all_zero_pred:
        bad = agg[agg["n_pred1"] == 0].sort_values("n", ascending=False).head(max_show)
        print("  all_zero_pred sample:", bad["gkey"].tolist())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"degroups_tau{tau:.1f}_alpha{alpha:.2f}_{level}.csv"
    agg.to_csv(out_csv, index=False)
    print(f"[DEBUG health] wrote per-group health to {out_csv}")


def evaluate_all(root: Path, cfg: dict):
    out_root = Path(cfg["outputs_root"])
    slices_dir = out_root / "features" / "slices"
    labels_path = out_root / "labels" / "slice_labels.parquet"
    artifacts = out_root / "artifacts"
    models_dir = artifacts / "models"
    thresholds_dir = out_root / "thresholds"

    # === 统一读取分箱：优先 bins.json，其次 cfg ===
    bins_path = thresholds_dir / "bins.json"
    if bins_path.exists():
        meta = json.loads(bins_path.read_text(encoding="utf-8"))
        mu_bins = [float(x) for x in meta["mu"]["edges"]]
        v0_bins = [float(x) for x in meta["v0"]["edges"]]
        right = bool(meta["mu"].get("right", False))
        include_lowest = bool(meta["mu"].get("include_lowest", True))
        print("[evaluate] loaded binning from", bins_path)
    else:
        mu_bins = [float(x) for x in cfg["mu_bins"]]
        v0_bins = [float(x) for x in cfg["v0_bins_kmh"]]
        right = False
        include_lowest = True
        print("[evaluate][WARN] bins.json not found; fallback to cfg bins.")

    horizons = [float(x) for x in cfg["horizons_s"]]
    alphas = [float(x) for x in cfg["alpha_list"]]

    print("[evaluate] merging slices + labels ...")
    df = _smart_merge(slices_dir, labels_path)
    df = _coalesce_env_columns(df)  # mu/v0_kmh 归一化

    feature_cols = _load_feature_cols(artifacts)

    thr_raw = pd.read_csv(thresholds_dir / "thresholds_raw.csv")
    thr_smt = pd.read_csv(thresholds_dir / "thresholds_smoothed.csv")

    metrics_rows = []

    for tau in horizons:
        y_col = f"hazard_tau_{tau:.1f}s"
        if y_col not in df.columns:
            print(f"[WARN] missing {y_col}; skip tau={tau}")
            continue

        # 仅 Test & 有效
        E = df[(df["split"] == "test") & (~df[y_col].isna())].copy()
        neg = int((E[y_col] == 0).sum()); pos = int((E[y_col] == 1).sum())
        print(f"[CHECK evaluate τ={tau:.1f}] Test rows={len(E)} | pos={pos} | neg={neg}")
        print("  by vehicle_id:",
              E.groupby("vehicle_id")[y_col].agg(total="size", pos="sum",
                                                 neg=lambda s: int((s == 0).sum())).to_dict())

        if E.empty:
            print(f"[WARN] no Test & valid rows for tau={tau}")
            continue

        # 模型打分
        model_path = models_dir / f"xgb_slice_tau_{tau:.1f}.json"
        print(f"[evaluate] scoring tau={tau:.1f} on Test ...")
        E_feats = E.loc[:, feature_cols].copy()
        _debug_dump_frame_cols("E_feats before scoring", E_feats, feature_cols, head_n=3)
        E["score"] = _score_model_debug(E_feats, feature_cols, model_path)

        # === 统一分箱（与 Calibrate 保持一致） ===
        E["mu_bin"] = pd.cut(E["mu"], bins=mu_bins, right=right, labels=False, include_lowest=include_lowest)
        E["v0_bin"] = pd.cut(E["v0_kmh"], bins=v0_bins, right=right, labels=False, include_lowest=include_lowest)

        # 诊断：分箱外情况
        mu_min, mu_max = float(E["mu"].min()), float(E["mu"].max())
        v0_min, v0_max = float(E["v0_kmh"].min()), float(E["v0_kmh"].max())
        n_mu_nan = int(E["mu_bin"].isna().sum()); n_v0_nan = int(E["v0_bin"].isna().sum())
        print(f"[evaluate][binning τ={tau:.1f}] mu[min,max]=[{mu_min},{mu_max}], v0[min,max]=[{v0_min},{v0_max}] | NaN bins: mu={n_mu_nan}, v0={n_v0_nan}")

        for alpha in alphas:
            for level in ("global", "vehicle", "vehicle_mu_v0", "vehicle_mu_v0_smoothed"):
                tbl = thr_smt if level.endswith("smoothed") else thr_raw
                sub = tbl[(tbl["level"] == level) & (tbl["tau"] == tau) & (tbl["alpha"] == alpha)]
                if sub.empty:
                    print(f"[WARN] no thresholds for level={level}, tau={tau}, alpha={alpha}")
                    continue

                if level == "global":
                    T = np.full(len(E), float(sub.iloc[0]["threshold"]), dtype=float)
                    mask_nan = np.zeros(len(E), dtype=bool)
                elif level == "vehicle":
                    vm = {row["group"]: float(row["threshold"]) for _, row in sub.iterrows()}
                    T = E["vehicle_id"].map(vm).values
                    mask_nan = pd.isna(T); T = np.where(mask_nan, 1.1, T.astype(float))
                else:
                    vm = {row["group"]: float(row["threshold"]) for _, row in sub.iterrows()}
                    key = E["vehicle_id"].astype(str) + "|mu" + E["mu_bin"].fillna(-1).astype(int).astype(str) \
                          + "|v0" + E["v0_bin"].fillna(-1).astype(int).astype(str)
                    T = key.map(vm).values
                    mask_nan = pd.isna(T); T = np.where(mask_nan, 1.1, T.astype(float))
                    # 若有 unmatched，打印样本 key（最多 5 个）
                    nan_cnt = int(np.isnan(T).sum())
                    if nan_cnt > 0:
                        miss_keys = key[np.isnan(T)]
                        print(f"[DEBUG thresholds] level={level} tau={tau} alpha={alpha} unmatched={nan_cnt}; sample={list(miss_keys.unique()[:5])}")

                pred = E["score"].values >= T
                neg_mask  = (E[y_col].values == 0); pos_mask = (E[y_col].values == 1)
                fpr = float((pred & neg_mask).sum() / max(neg_mask.sum(), 1))
                tpr = float((pred & pos_mask).sum() / max(pos_mask.sum(), 1))
                degenerate = int(((fpr < 1e-12) and (tpr < 1e-12)) or mask_nan.any())
                if degenerate:
                    print(f"[WARN] degenerate metrics (level={level}, tau={tau}, alpha={alpha}): "
                          f"TPR≈0 & FPR≈0 或存在 unmatched cells/groups.")

                metrics_rows.append({
                    "tau": tau, "alpha": alpha, "operating": level,
                    "FPR": fpr, "TPR": tpr,
                    "AUROC": _roc_auc(E[y_col].values, E["score"].values),
                    "AUPRC": _pr_auc(E[y_col].values, E["score"].values),
                    "ECE": _ece(E[y_col].values, E["score"].values, n_bins=10),
                    "n_test": int(len(E)), "n_neg": int(neg_mask.sum()), "n_pos": int(pos_mask.sum()),
                    "degenerate": degenerate
                })

                # 分组健康度输出
                debug_dir = out_root / "eval" / "degroups"
                if level in ("vehicle", "vehicle_mu_v0", "vehicle_mu_v0_smoothed"):
                    _debug_group_health(E, y_col, level, tau, alpha, T, mask_nan, debug_dir, max_show=10)

    out_dir = out_root / "eval"; out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics_summary.csv"
    pd.DataFrame(metrics_rows).to_csv(out_path, index=False)
    print(f"[evaluate] wrote metrics to {out_path} (rows={len(metrics_rows)})")
