# -*- coding: utf-8 -*-
from pathlib import Path
import json
import pandas as pd
import numpy as np
import xgboost as xgb

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

# 一定不是特徵（訓練用）
META_COLS = {
    'split','vehicle_id','mu','v0_kmh',
    'slice_file','run_id','slice_idx','slice_t_center','t_center',
    't_ev','stable'
}

# ---------------- helpers ----------------

def _ensure_env_columns(df: pd.DataFrame) -> pd.DataFrame:
    """確保 df 里有裸名 'mu' 與 'v0_kmh'，否則從 *_s/*_l 回填。"""
    for base in ('mu', 'v0_kmh'):
        if base not in df.columns:
            for sfx in ('_s', '_l'):
                col = base + sfx
                if col in df.columns:
                    df[base] = df[col]
                    break
    return df

def _read_all_slices_with_filecol(slices_dir: Path) -> pd.DataFrame:
    files = sorted([p for p in slices_dir.glob("*.parquet") if p.name != "slice_stats.parquet"])
    big = []
    if not files:
        one = slices_dir / "slice_stats.parquet"
        if not one.exists():
            raise FileNotFoundError(f"No slice parquet found under {slices_dir}")
        df = pd.read_parquet(one).reset_index(drop=True)
        if "slice_file" not in df.columns:
            df["slice_file"] = "slice_stats.parquet"
        if "slice_idx" not in df.columns:
            df["slice_idx"] = np.arange(len(df))
        big = [df]
    else:
        for f in tqdm(files, desc="read_slice_files"):
            try:
                df = pd.read_parquet(f)
            except Exception as e:
                print(f"[WARN] failed to read {f.name}: {e}; skip")
                continue
            df = df.reset_index(drop=True)
            df["slice_file"] = f.name
            if "slice_idx" not in df.columns:
                df["slice_idx"] = np.arange(len(df))
            else:
                if not np.issubdtype(df["slice_idx"].dtype, np.integer):
                    df["slice_idx"] = df["slice_idx"].astype(int)
                if not df["slice_idx"].is_monotonic_increasing:
                    df = df.sort_values("slice_idx").reset_index(drop=True)
                    df["slice_idx"] = np.arange(len(df))
            big.append(df)
    return pd.concat(big, ignore_index=True)

def _auto_make_slice_idx_in_labels(labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.copy()
    if "slice_idx" not in lab.columns and "slice_file" in lab.columns:
        if "slice_t_center" in lab.columns:
            lab = lab.sort_values(["slice_file","slice_t_center"]).reset_index(drop=True)
        elif "t_center" in lab.columns:
            lab = lab.sort_values(["slice_file","t_center"]).reset_index(drop=True)
        else:
            lab = lab.sort_values(["slice_file"]).reset_index(drop=True)
        lab["slice_idx"] = lab.groupby("slice_file").cumcount()
    return lab

def _smart_merge_slices_labels(slices_dir: Path, labels: pd.DataFrame) -> pd.DataFrame:
    slices = _read_all_slices_with_filecol(slices_dir)

    # 1) slice_file + slice_idx
    if "slice_file" in labels.columns:
        lab = _auto_make_slice_idx_in_labels(labels)
        if "slice_idx" in lab.columns:
            print("[INFO] join on (slice_file, slice_idx)")
            return slices.merge(lab, on=["slice_file","slice_idx"], how="inner", suffixes=("_s","_l"))

    # 2) run_id + slice_idx
    if {"run_id","slice_idx"}.issubset(labels.columns) and {"run_id","slice_idx"}.issubset(slices.columns):
        print("[INFO] join on (run_id, slice_idx)")
        return slices.merge(labels, on=["run_id","slice_idx"], how="inner", suffixes=("_s","_l"))

    # 3) run_id + slice_t_center
    if {"run_id","slice_t_center"}.issubset(labels.columns) and {"run_id","slice_t_center"}.issubset(slices.columns):
        print("[INFO] join on (run_id, slice_t_center)")
        return slices.merge(labels, on=["run_id","slice_t_center"], how="inner", suffixes=("_s","_l"))

    print("[ERROR] cannot find a usable join key.")
    print(f"  slices columns: {sorted(list(slices.columns))[:40]} ...")
    print(f"  labels columns: {sorted(list(labels.columns))[:40]} ...")
    raise KeyError(
        "Cannot align slices and labels; need either "
        "(slice_file + slice_idx) or (run_id + slice_idx) or (run_id + slice_t_center)."
    )

def _ensure_split(df: pd.DataFrame, labels: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    """
    合并后，强制以 labels 的 split（split_l）为准，fallback 到 split_s，再 fallback 到 splits.csv。
    并做规范化: 去空格、小写化、validation→val。
    打印一次 crosstab 便于排查。
    """
    cols = set(df.columns)

    def _normalize_split(s: pd.Series) -> pd.Series:
        s = s.astype(str).str.strip().str.lower()
        s = s.replace({'validation': 'val', 'valid': 'val'})
        return s

    chosen = None
    if 'split_l' in cols:
        df['split'] = _normalize_split(df['split_l'])
        chosen = 'split_l'
    elif 'split_s' in cols:
        df['split'] = _normalize_split(df['split_s'])
        chosen = 'split_s'
    elif 'split' in cols:
        df['split'] = _normalize_split(df['split'])
        chosen = 'split'
    else:
        # 最后兜底：从 splits.csv 反推
        splits = pd.read_csv(out_root/'splits'/'runs_splits.csv')
        splits['rawstem'] = splits['path'].map(lambda p: Path(p).stem)
        key = df[['slice_file']].drop_duplicates().copy()
        def _parse_vid(sfile: str):
            stem = Path(sfile).stem
            pos = stem.find('_mu')
            return stem[:pos] if pos!=-1 else stem
        def _parse_rawstem(sfile: str):
            stem = Path(sfile).stem
            core = stem[:-len('_slices')] if stem.endswith('_slices') else stem
            pos  = core.rfind('_')
            return core[pos+1:] if pos!=-1 else core
        key['vehicle_id'] = key['slice_file'].map(_parse_vid)
        key['rawstem']    = key['slice_file'].map(_parse_rawstem)
        m = key.merge(splits[['vehicle_id','rawstem','split']], on=['vehicle_id','rawstem'], how='left')
        df = df.merge(m[['slice_file','split']], on='slice_file', how='left')
        df['split'] = _normalize_split(df['split'])
        chosen = 'splits.csv (fallback)'

    # 诊断：看看 split_s vs split_l 与最终 split 的一致性
    if 'split_s' in cols or 'split_l' in cols:
        try:
            tab = pd.crosstab(df.get('split_s', pd.Series(index=df.index)),
                              df.get('split_l', pd.Series(index=df.index)),
                              dropna=False)
            print("[DIAG] split_s vs split_l crosstab:\n", tab)
        except Exception:
            pass

    vc = df['split'].value_counts(dropna=False).to_dict()
    print(f"[INFO] using {chosen} → final split counts: {vc}")

    # 基本合法性
    if not df['split'].isin(['train','val','cal','test']).all():
        bad = df.loc[~df['split'].isin(['train','val','cal','test']), 'split'].unique().tolist()
        print(f"[WARN] unexpected split labels: {bad}")
        df.loc[~df['split'].isin(['train','val','cal','test']), 'split'] = 'train'

    return df


def _monotone_constraints(feature_cols):
    cons = []
    for c in feature_cols:
        if c == "mu":
            cons.append(-1)   # friction ↑ → hazard ↓
        elif c == "v0_kmh":
            cons.append(+1)   # speed ↑ → hazard ↑
        else:
            cons.append(0)
    return cons

def _infer_feature_cols(df: pd.DataFrame):
    """
    只從數值欄位挑特徵，排除 META_COLS / hazard_* / label_* / term_* 等洩漏欄位。
    但強制白名單: 'mu', 'v0_kmh' 一定被包含（若存在於 df.columns）。
    """
    feats = []
    for c in df.columns:
        if c in META_COLS and c not in ('mu','v0_kmh'):
            continue
        if c.startswith(('hazard_', 'label_', 'term_')):
            continue
        if not np.issubdtype(df[c].dtype, np.number):
            continue
        feats.append(c)

    # 強制確保 mu / v0_kmh 進特徵
    for req in ('mu','v0_kmh'):
        if req in df.columns and req not in feats:
            feats.append(req)
    return feats

def _sanitize_numeric(df: pd.DataFrame, feature_cols, split_col='split', save_to: Path=None):
    """把 ±inf → NaN，用 Train 中位數填補（僅特徵列），可選保存為 artifacts。"""
    arr = df[feature_cols].copy()
    n_inf = np.isinf(arr).sum().sum()
    if n_inf:
        bad_cols = [c for c in feature_cols if np.isinf(arr[c]).any()]
        print(f"[WARN] found inf in features (total {int(n_inf)}). Columns: {bad_cols[:10]}{' ...' if len(bad_cols)>10 else ''}")
        arr = arr.replace([np.inf, -np.inf], np.nan)

    train_mask = (df[split_col] == 'train')
    med = arr.loc[train_mask, :].median(axis=0, skipna=True)
    arr = arr.fillna(med).clip(lower=-1e6, upper=1e6)

    df[feature_cols] = arr
    if save_to is not None:
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump(med.to_dict(), f, ensure_ascii=False, indent=2)
    return df

# 指標工具
def _has_two_classes(y: np.ndarray) -> bool:
    u = np.unique(y[~np.isnan(y)])
    return u.size >= 2

def _build_eval_set_with_two_classes(X_tr, y_tr, X_va, y_va, seed=2025):
    """返回 eval_set 與 eval_metric；Val 單類時用 pseudo-val；極端時退回 logloss。"""
    if len(y_va) > 0 and _has_two_classes(y_va):
        return [(X_va, y_va)], "auc", "val"
    if len(y_tr) > 0 and _has_two_classes(y_tr):
        from sklearn.model_selection import StratifiedShuffleSplit
        ratio = min(0.1, max(0.05, 512/len(y_tr)))
        sss = StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=seed)
        _, idx = next(sss.split(X_tr, y_tr))
        return [(X_tr[idx], y_tr[idx])], "auc", "pseudo_val"
    return [(X_tr, y_tr)], "logloss", "train"

def _calc_metrics(y_true, y_score):
    """返回 {'auc','auprc','logloss'}，若單類則相應鍵為 None。"""
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
        res = {'auc': None, 'auprc': None, 'logloss': None}
        y_true = np.asarray(y_true, dtype=float)
        y_score = np.asarray(y_score, dtype=float)
        mask = ~np.isnan(y_true)
        y_true = y_true[mask]; y_score = y_score[mask]
        if _has_two_classes(y_true):
            res['auc'] = float(roc_auc_score(y_true, y_score))
            res['auprc'] = float(average_precision_score(y_true, y_score))
        # logloss 允許單類，但要避免 0/1 被 clip
        eps = 1e-7
        y_score_clip = np.clip(y_score, eps, 1-eps)
        res['logloss'] = float(log_loss(y_true, y_score_clip, labels=[0,1]))
        return res
    except Exception as e:
        print(f"[WARN] metric calc failed: {e}")
        return {'auc': None, 'auprc': None, 'logloss': None}

# ---------------- main ----------------

def train_models(root: Path, cfg: dict):
    out_root   = Path(cfg['outputs_root'])
    slices_dir = out_root / "features" / "slices"
    labels_path= out_root / "labels" / "slice_labels.parquet"
    artifacts  = out_root / "artifacts"
    models_dir = artifacts / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not labels_path.exists():
        raise FileNotFoundError(f"labels not found: {labels_path}")
    labels = pd.read_parquet(labels_path)
    if labels.shape[0] == 0 or labels.shape[1] == 0:
        raise RuntimeError(f"Loaded empty labels from {labels_path}. Expect columns: slice_file, slice_idx, split, hazard_*")

    # 1) 合併
    df = _smart_merge_slices_labels(slices_dir, labels)

    # 2) split、環境列與特徵列
    df = _ensure_split(df, labels, out_root)
    df = _ensure_env_columns(df)
    if 'split' not in df.columns:
        split_like = [c for c in df.columns if 'split' in c.lower()]
        raise KeyError(f"Merged frame is missing 'split' after _ensure_split(). found={split_like}")

    feature_cols = _infer_feature_cols(df)
    for req in ('mu','v0_kmh'):
        if req not in feature_cols:
            raise AssertionError(f"[FATAL] feature_cols 缺少必需列 {req}；請檢查 slices/ 與 merge 後的列是否存在。")

    # 3) 數值清理（±inf→NaN → 用 Train 中位數填補）
    impute_path = artifacts / "feature_medians.json"
    df = _sanitize_numeric(df, feature_cols, split_col='split', save_to=impute_path)

    # 4) 檢查 Train/Val/Test
    dtrain = df[df['split']=='train'].copy()
    dval   = df[df['split']=='val'  ].copy()
    dtest  = df[df['split']=='test' ].copy()
    if dtrain.empty or dval.empty or dtest.empty:
        vc = df['split'].value_counts(dropna=False).to_dict()
        raise RuntimeError(f"Empty split after merge. split distribution={vc}")

    horizons = [float(x) for x in cfg.get("horizons_s", [0.8])]
    metrics_all = {}

    for tau in tqdm(horizons, desc="train_slice_models"):
        # 尋找 τ 對應標籤欄
        candidates = [
            f"hazard_tau_{tau:.1f}s", f"hazard_{tau:.1f}s",
            f"hazard_tau_{tau}s",     f"hazard_{tau}"
        ]
        y_col = next((c for c in candidates if c in dtrain.columns), None)

        # === DIAG（第二次 labels + 新 split_l 后的真实覆盖）===
        # 只用“有效标签”的切片做统计
        tmp = df[['split', 'slice_file', y_col]].copy()
        tmp = tmp[~tmp[y_col].isna()]

        # 切片级：各 split 的有效正/负样本数
        slice_pos_by_split = (tmp[y_col] == 1).groupby(tmp['split']).sum().to_dict()
        slice_neg_by_split = (tmp[y_col] == 0).groupby(tmp['split']).sum().to_dict()

        # run 级：各 split 内“含正例的 run”的数量（某 run 只要有 ≥1 个有效正例切片就算 1）
        has_pos_run_by_split = (tmp.groupby(['split', 'slice_file'])[y_col].max() == 1) \
            .groupby('split').sum().to_dict()

        print(f"[CHECK τ={tau:.1f}] slice_pos_by_split={slice_pos_by_split} | slice_neg_by_split={slice_neg_by_split}")
        print(f"[CHECK τ={tau:.1f}] pos_runs_by_split={has_pos_run_by_split}")
        # === /DIAG ===

        if y_col is None:
            hits = [c for c in dtrain.columns if "hazard" in c and str(tau) in c]
            if hits: y_col = hits[0]
        if y_col is None:
            raise KeyError(f"Cannot find label column for tau={tau}. Available: {[c for c in df.columns if 'hazard' in c]}")

        # --- 只用“有效標籤”的樣本 ---
        mask_tr = (~dtrain[y_col].isna())
        mask_va = (~dval[y_col].isna())
        mask_te = (~dtest[y_col].isna())

        X_tr = dtrain.loc[mask_tr, feature_cols].to_numpy(dtype=float)
        y_tr = dtrain.loc[mask_tr, y_col].to_numpy(dtype=float)
        X_va = dval.loc[mask_va, feature_cols].to_numpy(dtype=float)
        y_va = dval.loc[mask_va, y_col].to_numpy(dtype=float)
        X_te = dtest.loc[mask_te, feature_cols].to_numpy(dtype=float)
        y_te = dtest.loc[mask_te, y_col].to_numpy(dtype=float)

        pos_tr = int(np.sum(y_tr == 1)); neg_tr = int(np.sum(y_tr == 0))
        pos_va = int(np.sum(y_va == 1)); neg_va = int(np.sum(y_va == 0))
        pos_te = int(np.sum(y_te == 1)); neg_te = int(np.sum(y_te == 0))
        print(f"[DIAG τ={tau:.1f}] train N={len(y_tr)} (pos={pos_tr}, neg={neg_tr}); "
              f"val N={len(y_va)} (pos={pos_va}, neg={neg_va}); "
              f"test N={len(y_te)} (pos={pos_te}, neg={neg_te})")

        # --- Val 單類兜底：pseudo-val / logloss ---
        eval_set, eval_metric, eval_name = _build_eval_set_with_two_classes(
            X_tr, y_tr, X_va, y_va, seed=cfg.get('random_seed', 2025)
        )
        print(f"[INFO τ={tau:.1f}] early-stop metric={eval_metric}, eval_source={eval_name}, "
              f"eval_size={len(eval_set[0][1])}, pos={int(np.sum(eval_set[0][1]==1))}, "
              f"neg={int(np.sum(eval_set[0][1]==0))}")

        # 類不平衡
        n_pos = max(1, pos_tr); n_neg = max(0, neg_tr)
        spw = max(1.0, n_neg / n_pos)

        # 單調約束長度檢查
        constr = _monotone_constraints(feature_cols)
        assert len(constr) == X_tr.shape[1], "monotone_constraints length mismatch"

        # --- 訓練 ---
        clf = xgb.XGBClassifier(
            n_estimators=4000,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.9,
            eval_metric=eval_metric,             # AUC or logloss
            reg_lambda=1.0,
            tree_method="hist",
            monotone_constraints="(" + ",".join(map(str, constr)) + ")",
            scale_pos_weight=spw,
            random_state=cfg.get('random_seed', 2025),
            n_jobs=0
        )

        fit_kwargs = dict(eval_set=eval_set, verbose=False)
        tried = False
        try:
            clf.fit(X_tr, y_tr, early_stopping_rounds=200, **fit_kwargs)
            tried = True
        except TypeError:
            pass
        if not tried:
            try:
                from xgboost.callback import EarlyStopping
                callbacks = [EarlyStopping(rounds=200, save_best=True, maximize=(eval_metric=="auc"))]
                clf.fit(X_tr, y_tr, callbacks=callbacks, **fit_kwargs)
                tried = True
            except Exception:
                pass
        if not tried:
            ne = clf.get_params().get('n_estimators', 4000)
            clf.set_params(n_estimators=min(ne, 1200))
            try:
                clf.fit(X_tr, y_tr, **fit_kwargs)
                tried = True
            except TypeError:
                clf.fit(X_tr, y_tr)

        # --- 保存模型 & 特徵列 ---
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / f"xgb_slice_tau_{tau:.1f}.json"
        clf.save_model(model_path)

        feat_file = artifacts / "slice_feature_columns.json"
        with open(feat_file, "w", encoding="utf-8") as f:
            json.dump(feature_cols, f, ensure_ascii=False, indent=2)

        # --- Val/Test 評估與打印 ---
        y_hat_va = clf.predict_proba(X_va)[:,1] if len(y_va) else np.array([])
        y_hat_te = clf.predict_proba(X_te)[:,1] if len(y_te) else np.array([])

        m_va = _calc_metrics(y_va, y_hat_va) if len(y_va) else {'auc':None,'auprc':None,'logloss':None}
        m_te = _calc_metrics(y_te, y_hat_te) if len(y_te) else {'auc':None,'auprc':None,'logloss':None}

        print(f"[VAL τ={tau:.1f}] AUC={m_va['auc']}, AUPRC={m_va['auprc']}, LogLoss={m_va['logloss']}")
        print(f"[TEST τ={tau:.1f}] AUC={m_te['auc']}, AUPRC={m_te['auprc']}, LogLoss={m_te['logloss']}")

        # 收集指標
        metrics_all[f"{tau:.1f}s"] = {
            "train": {"N": int(len(y_tr)), "pos": int(pos_tr), "neg": int(neg_tr)},
            "val":   {"N": int(len(y_va)), "pos": int(pos_va), "neg": int(neg_va),
                      "AUC": m_va['auc'], "AUPRC": m_va['auprc'], "LogLoss": m_va['logloss']},
            "test":  {"N": int(len(y_te)), "pos": int(pos_te), "neg": int(neg_te),
                      "AUC": m_te['auc'], "AUPRC": m_te['auprc'], "LogLoss": m_te['logloss']},
            "early_stop": {"metric": eval_metric, "source": eval_name,
                           "best_iteration": getattr(clf, "best_iteration", None),
                           "best_score": getattr(clf, "best_score", None)}
        }

    # 寫出訓練診斷
    diag_path = artifacts / "metrics_train_diag.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(metrics_all, f, ensure_ascii=False, indent=2)
    print(f"[OK] slice-level models saved to {models_dir}")
    print(f"[OK] training diagnostics saved to {diag_path}")
