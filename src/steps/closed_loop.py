# -*- coding: utf-8 -*-
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

import re
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

# -----------------------------
# 工具：统一/兜底关键元信息
# -----------------------------

META_COLS = {
    'split','vehicle_id','mu','v0_kmh',
    'slice_file','run_id','slice_idx','slice_t_center','t_center',
    't_ev','stable'
}

def _coalesce_col(df: pd.DataFrame, base: str) -> pd.DataFrame:
    """把 merge 后的 base_x/base_y 或 base_s/base_l 统一成 base。"""
    if base in df.columns:
        return df
    for a, b in ((f'{base}_x', f'{base}_y'), (f'{base}_s', f'{base}_l')):
        if a in df.columns or b in df.columns:
            if a in df.columns and b in df.columns:
                df[base] = df[b].where(df[b].notna(), df[a])
            else:
                df[base] = df[a] if a in df.columns else df[b]
            return df
    return df

def _parse_meta_from_slice_file(sfile: str):
    """从 slice_file 解析 vehicle_id, mu, v0_kmh（形如 vehicle_1_mu0.3_v0120.0_..._slices.parquet）"""
    stem = Path(sfile).stem
    vid = stem.split('_mu')[0] if '_mu' in stem else stem
    mu_val = None; v0_val = None
    m = re.search(r'_mu([0-9.]+)_v0([0-9.]+)_', stem)
    if m:
        try:   mu_val = float(m.group(1))
        except: mu_val = None
        try:   v0_val = float(m.group(2))
        except: v0_val = None
    return vid, mu_val, v0_val

def _ensure_vehicle_mu_v0(df: pd.DataFrame) -> pd.DataFrame:
    """确保 df 里有 vehicle_id、mu、v0_kmh；必要时从 slice_file 解析，并统一 dtype。"""
    df = _coalesce_col(df, 'vehicle_id')
    df = _coalesce_col(df, 'mu')
    df = _coalesce_col(df, 'v0_kmh')
    need_vid = 'vehicle_id' not in df.columns
    need_mu  = 'mu' not in df.columns
    need_v0  = 'v0_kmh' not in df.columns
    if (need_vid or need_mu or need_v0) and 'slice_file' in df.columns:
        parsed = df['slice_file'].map(_parse_meta_from_slice_file)
        if need_vid: df['vehicle_id'] = parsed.map(lambda t: t[0])
        if need_mu:  df['mu']        = parsed.map(lambda t: t[1])
        if need_v0:  df['v0_kmh']    = parsed.map(lambda t: t[2])
    if 'mu' in df.columns:
        df['mu'] = pd.to_numeric(df['mu'], errors='coerce')
    if 'v0_kmh' in df.columns:
        df['v0_kmh'] = pd.to_numeric(df['v0_kmh'], errors='coerce')
    return df

def _ensure_split(df: pd.DataFrame, labels: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    if 'split' in df.columns:
        return df
    if 'split_s' in df.columns or 'split_l' in df.columns:
        cand = []
        if 'split_s' in df.columns: cand.append('split_s')
        if 'split_l' in df.columns: cand.append('split_l')
        if set(cand) == {'split_s','split_l'}:
            mismatch = (df['split_s'].astype(str) != df['split_l'].astype(str)) & df['split_s'].notna() & df['split_l'].notna()
            if mismatch.any():
                print(f"[WARN] split mismatch on {mismatch.sum()} rows; prefer labels('split_l').")
            df['split'] = df['split_l'].where(df['split_l'].notna(), df['split_s'])
        else:
            df['split'] = df[cand[0]]
        return df
    for a,b in (('split_x','split_y'), ('Split','SPLIT')):
        if a in df.columns or b in df.columns:
            if a in df.columns and b in df.columns:
                mismatch = (df[a].astype(str) != df[b].astype(str)) & df[a].notna() & df[b].notna()
                if mismatch.any():
                    print(f"[WARN] split mismatch on {mismatch.sum()} rows; prefer {b}.")
                df['split'] = df[b].where(df[b].notna(), df[a])
            else:
                df['split'] = df[a] if a in df.columns else df[b]
            return df
    # 从 labels 回填
    if {'slice_file','slice_idx','split'}.issubset(labels.columns):
        meta = labels[['slice_file','slice_idx','split']].drop_duplicates()
        df = df.merge(meta, on=['slice_file','slice_idx'], how='left')
        if 'split' in df.columns:
            return df
    # 最后从 runs_splits.csv 反推
    splits = pd.read_csv(out_root/'splits'/'runs_splits.csv').copy()
    splits['rawstem'] = splits['path'].map(lambda p: Path(p).stem)
    def _parse_vid(sfile: str):
        stem = Path(sfile).stem
        pos = stem.find('_mu')
        return stem[:pos] if pos!=-1 else stem
    def _parse_rawstem(sfile: str):
        stem = Path(sfile).stem
        core = stem[:-len('_slices')] if stem.endswith('_slices') else stem
        pos  = core.rfind('_')
        return core[pos+1:] if pos!=-1 else core
    key = df[['slice_file']].drop_duplicates().copy()
    key['vehicle_id'] = key['slice_file'].map(_parse_vid)
    key['rawstem']    = key['slice_file'].map(_parse_rawstem)
    m = key.merge(splits[['vehicle_id','rawstem','split']], on=['vehicle_id','rawstem'], how='left')
    df = df.merge(m[['slice_file','split']], on='slice_file', how='left', suffixes=('','_from_splits'))
    if 'split' not in df.columns and 'split_from_splits' in df.columns:
        df['split'] = df['split_from_splits']
    return df

def _auto_make_slice_idx_in_labels(labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.copy()
    if "slice_idx" not in lab.columns and "slice_file" in lab.columns:
        tcol = "slice_t_center" if "slice_t_center" in lab.columns else ("t_center" if "t_center" in lab.columns else None)
        if tcol:
            lab = lab.sort_values(["slice_file", tcol]).reset_index(drop=True)
        else:
            lab = lab.sort_values(["slice_file"]).reset_index(drop=True)
        lab["slice_idx"] = lab.groupby("slice_file").cumcount()
    return lab

# -----------------------------
# 打分（如果 slice_scores 不存在）
# -----------------------------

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
        for f in tqdm(files, desc="closedloop::read_slice_files"):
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

def _load_feature_defs(artifacts: Path, df_for_fallback: pd.DataFrame):
    feat_file = artifacts / "slice_feature_columns.json"
    if feat_file.exists():
        with open(feat_file, "r", encoding="utf-8") as f:
            feature_cols = json.load(f)
    else:
        feature_cols = [c for c in df_for_fallback.columns
                        if c not in META_COLS
                        and (not c.startswith('hazard'))
                        and np.issubdtype(df_for_fallback[c].dtype, np.number)]
    med_file = artifacts / "feature_medians.json"
    if med_file.exists():
        with open(med_file, "r", encoding="utf-8") as f:
            med = json.load(f)
    else:
        train_mask = (df_for_fallback.get('split') == 'train')
        med = df_for_fallback.loc[train_mask, feature_cols].median(axis=0, skipna=True).to_dict()
    return feature_cols, med

def _prep_matrix(df: pd.DataFrame, feature_cols, med_dict):
    X = df.reindex(columns=feature_cols, fill_value=np.nan).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    med = pd.Series(med_dict)
    X = X.fillna(med)
    X = X.clip(lower=-1e6, upper=1e6)
    return X.values

def _load_xgb_for_tau(models_dir: Path, tau: float) -> xgb.XGBClassifier:
    """
    兼容两种命名：xgb_slice_tau_0.4.json（训练/校准使用） 与 xgb_slice_tau_0.4s.json（旧闭环脚本里的写法）
    """
    fname1 = f"xgb_slice_tau_{tau:.1f}.json"   # 推荐
    fname2 = f"xgb_slice_tau_{tau:.1f}s.json"  # 旧式
    p1 = models_dir / fname1
    p2 = models_dir / fname2
    if p1.exists():
        clf = xgb.XGBClassifier(); clf.load_model(str(p1)); return clf
    if p2.exists():
        clf = xgb.XGBClassifier(); clf.load_model(str(p2)); return clf
    raise FileNotFoundError(f"Cannot find model for tau={tau}. Tried {fname1} and {fname2} under {models_dir}")

def _attach_t_center_if_missing(scores: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    """从 features/slices/*.parquet 反查 (slice_file, slice_idx) → t_center 并合并到 scores。"""
    if ('t_center' in scores.columns) or ('slice_t_center' in scores.columns):
        if 't_center' not in scores.columns and 'slice_t_center' in scores.columns:
            scores = scores.rename(columns={'slice_t_center':'t_center'})
        return scores

    slices_dir = out_root / 'features' / 'slices'
    files = scores['slice_file'].dropna().unique().tolist()
    rows = []
    for sf in tqdm(files, desc="closedloop::attach_t_center"):
        p = slices_dir / sf
        if not p.exists():
            continue
        sdf = pd.read_parquet(p).reset_index()
        if 't_center' in sdf.columns:
            col = 't_center'
        elif 'slice_t_center' in sdf.columns:
            col = 'slice_t_center'
        else:
            continue
        tmp = pd.DataFrame({
            'slice_file': sf,
            'slice_idx' : sdf['index'].astype(int),
            't_center'  : sdf[col].astype(float)
        })
        rows.append(tmp)
    if rows:
        meta = pd.concat(rows, ignore_index=True)
        scores = scores.merge(meta, on=['slice_file','slice_idx'], how='left')
    return scores

def _score_if_needed(root: Path, cfg: dict):
    """
    若 outputs/artifacts/slice_scores.parquet 不存在，则从 slices/ 重算分数（与 calibrate 一致），
    并保存该文件；否则直接读取返回。重算时会把 t_center 一并写入 slice_scores.parquet。
    """
    out_root   = Path(cfg['outputs_root'])
    artifacts  = out_root / 'artifacts'
    scores_p   = artifacts / 'slice_scores.parquet'
    if scores_p.exists():
        scores = pd.read_parquet(scores_p)
        scores = _attach_t_center_if_missing(scores, out_root)
        return scores

    # 现场重算
    artifacts.mkdir(parents=True, exist_ok=True)
    models_dir = artifacts / 'models'
    slices_dir = out_root / 'features' / 'slices'
    slices = _read_all_slices_with_filecol(slices_dir)

    # 尝试从 labels/splits 修补 split
    labels_path = out_root / 'labels' / 'slice_labels.parquet'
    labels = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
    # 可选：从 labels 把 split 合回 slices
    if not labels.empty and {'slice_file','slice_idx','split'}.issubset(labels.columns):
        slices = slices.merge(labels[['slice_file','slice_idx','split']].drop_duplicates(), on=['slice_file','slice_idx'], how='left')

    # 准备特征
    feat_cols, med_dict = _load_feature_defs(artifacts, slices)
    X = _prep_matrix(slices, feat_cols, med_dict)

    # 把 t_center 一并写进 scores
    base_cols = ['slice_file','slice_idx']
    if 'split' in slices.columns:
        base_cols.append('split')
    if 't_center' in slices.columns:
        base_cols.append('t_center')
    scores = slices[base_cols].copy()
    # 附带环境信息（缺的从 slice_file 兜底）
    if 'mu' in slices.columns and 'v0_kmh' in slices.columns:
        scores = scores.merge(slices[['slice_file','mu','v0_kmh']].drop_duplicates('slice_file'),
                              on='slice_file', how='left')

    # 打分
    for tau in tqdm([float(x) for x in cfg['horizons_s']], desc="closedloop::predict"):
        clf = _load_xgb_for_tau(models_dir, tau)
        try:
            p = clf.predict_proba(X)[:,1]
        except Exception:
            booster = xgb.Booster(); booster.load_model(str(models_dir / f"xgb_slice_tau_{tau:.1f}.json"))
            p = booster.predict(xgb.DMatrix(X))
        scores[f"score_tau_{tau:.1f}s"] = p.astype(float)

    scores.to_parquet(scores_p, index=False)
    print(f"[closed-loop] saved slice scores to {scores_p}")
    return scores

# -----------------------------
# 阈值匹配（带回退）
# -----------------------------

def _find_ycol(df: pd.DataFrame, tau: float):
    cands = [f'hazard_tau_{tau:.1f}s', f'hazard_{tau:.1f}s', f'hazard_tau_{tau}s', f'hazard_{tau}']
    for c in cands:
        if c in df.columns: return c
    hits = [c for c in df.columns if 'hazard' in c and str(tau) in c]
    return hits[0] if hits else None

def _match_thresholds(E: pd.DataFrame, thr_raw: pd.DataFrame, thr_smt: pd.DataFrame,
                      tau: float, alpha: float, mu_bins, v0_bins):
    """返回与 E 中每一行对应的阈值向量（优先 smoothed，其次 vehicle，最后 global）。"""
    T = np.full(len(E), 1.1, dtype=float)  # 1.1 表示“永不报警”的缺省大阈值

    # 优先 smoothed: vehicle×mu_bin×v0_bin
    subs = thr_smt[(thr_smt['level']=='vehicle_mu_v0_smoothed') & (thr_smt['tau']==tau) & (thr_smt['alpha']==alpha)]
    if not subs.empty:
        e = E.copy()
        e['mu_bin'] = pd.cut(e['mu'], bins=mu_bins, right=False, labels=False, include_lowest=True)
        e['v0_bin'] = pd.cut(e['v0_kmh'], bins=v0_bins, right=False, labels=False, include_lowest=True)
        key = e['vehicle_id'].astype(str) + "|mu" + e['mu_bin'].fillna(-1).astype(int).astype(str) + "|v0" + e['v0_bin'].fillna(-1).astype(int).astype(str)
        vm = {row['group']: float(row['threshold']) for _, row in subs.iterrows()}
        tvec = key.map(vm).values
        mask = ~pd.isna(tvec)
        T[mask] = tvec[mask]

    # 回退：vehicle
    mask_unfilled = (T >= 1.0)
    subs2 = thr_raw[(thr_raw['level']=='vehicle') & (thr_raw['tau']==tau) & (thr_raw['alpha']==alpha)]
    if not subs2.empty and mask_unfilled.any():
        vm2 = {row['group']: float(row['threshold']) for _, row in subs2.iterrows()}
        tvec = E.loc[mask_unfilled, 'vehicle_id'].map(vm2).values
        m2 = ~pd.isna(tvec)
        idx = np.flatnonzero(mask_unfilled)
        T[idx[m2]] = tvec[m2]

    # 最后回退：global
    mask_unfilled = (T >= 1.0)
    subs3 = thr_raw[(thr_raw['level']=='global') & (thr_raw['tau']==tau) & (thr_raw['alpha']==alpha)]
    if not subs3.empty and mask_unfilled.any():
        gthr = float(subs3.iloc[0]['threshold'])
        T[mask_unfilled] = gthr

    return T

# -----------------------------
# 主流程：最小闭环 AEB 替代
# -----------------------------

def run_closed_loop(root: Path, cfg: dict):
    """
    使用校准阈值对 Test split 做“最小闭环”：
      - 逐 run（slice_file）找首次触发时间（score>=threshold）
      - 若 run 有事件 t_ev：计算提前量 lead_time = t_ev - t_alarm（若报警晚于事件则记 0；未报警也记 0）
      - 若 run 无事件：是否误报（存在任何报警即误报）
    输出：
      outputs/artifacts/closedloop/gating_by_run.csv
      outputs/artifacts/closedloop/gating_summary.csv
    """
    out_root = Path(cfg['outputs_root'])
    artifacts = out_root
    # artifacts.mkdir(parents=True, exist_ok=True)

    # 1) 分数（优先读现有 slice_scores；无则重算），并确保有 t_center
    scores = _score_if_needed(root, cfg)
    scores = _attach_t_center_if_missing(scores, out_root)

    # 2) 读标签并按 (slice_file, slice_idx) 合并，统一元信息与 split
    labels = pd.read_parquet(out_root/'labels'/'slice_labels.parquet')
    labels = _auto_make_slice_idx_in_labels(labels)

    if {'slice_file','slice_idx'}.issubset(scores.columns) and {'slice_file','slice_idx'}.issubset(labels.columns):
        D = scores.merge(labels, on=['slice_file','slice_idx'], how='inner')
    else:
        if {'slice_file','t_center'}.issubset(scores.columns) and {'slice_file','t_center'}.issubset(labels.columns):
            D = scores.merge(labels, on=['slice_file','t_center'], how='inner')
        else:
            raise KeyError("Cannot align scores and labels; need (slice_file+slice_idx) or (slice_file+t_center).")

    D = _ensure_vehicle_mu_v0(D)
    D = _ensure_split(D, labels, out_root)

    # 只做 Test split；并确保时间列存在
    if 'test' in set(D['split'].unique()):
        E = D[D['split']=='test'].copy()
    else:
        print("[WARN] no 'test' split found; use all data for closed-loop (NOT recommended).")
        E = D.copy()

    time_col = 't_center' if 't_center' in E.columns else ('slice_t_center' if 'slice_t_center' in E.columns else None)
    if time_col is None:
        raise KeyError("No time column found after merge (need 't_center' or 'slice_t_center').")

    # === 关键修复：重排并重置索引为 0..N-1，确保后续用位置索引切 pred 不越界 ===
    E = E.sort_values(['slice_file', time_col]).reset_index(drop=True)

    # 3) 读取阈值（raw + smoothed）及分箱
    thr_raw = pd.read_csv(artifacts/'thresholds'/'thresholds_raw.csv')
    thr_smt = pd.read_csv(artifacts/'thresholds'/'thresholds_smoothed.csv')
    mu_bins = cfg.get('mu_bins', [0.1,0.3,0.5,0.9,1.2])
    v0_bins = cfg.get('v0_bins_kmh', [0,40,60,80,120,160])

    # 4) 逐 (tau, alpha) 计算闭环结果（按 run）
    rows = []
    for tau in tqdm(cfg['horizons_s'], desc="closedloop::per-tau"):
        tau = float(tau)
        s_col = f'score_tau_{tau:.1f}s'

        for alpha in cfg['alpha_list']:
            # 阈值向量（每行）
            T = _match_thresholds(E, thr_raw, thr_smt, tau, alpha, mu_bins, v0_bins)
            pred = (E[s_col].values >= T)  # 与 E 的“位置索引”对齐

            # 逐 run 统计（组内按时间排序；用组内“行索引”直接从 pred 取布尔子向量）
            g = E.groupby('slice_file', sort=False)
            for run, sub in tqdm(g, total=g.ngroups, desc=f"gating tau={tau:.1f}, alpha={alpha}"):
                sub_sorted = sub.sort_values(time_col)
                mask = pred[sub_sorted.index.values]     # 安全：E 已 reset_index(drop=True)
                if mask.any():
                    t_alarm = float(sub_sorted.loc[mask, time_col].iloc[0])
                    alarmed = 1
                else:
                    t_alarm = np.nan
                    alarmed = 0

                # 事件时间（标签每行重复；取第一个非空）
                t_ev_vals = sub_sorted['t_ev'].dropna().values
                t_ev = float(t_ev_vals[0]) if len(t_ev_vals)>0 else np.inf
                has_event = np.isfinite(t_ev)

                # 提前量
                if has_event and alarmed and (t_alarm <= t_ev):
                    lead = float(t_ev - t_alarm)
                else:
                    lead = 0.0

                # 误报（无事件情况下有任一报警）
                false_alarm_run = (not has_event) and (alarmed==1)

                rows.append({
                    'slice_file': run,
                    'tau': tau, 'alpha': alpha,
                    'vehicle_id': sub_sorted['vehicle_id'].iloc[0] if 'vehicle_id' in sub_sorted.columns else None,
                    'mu': sub_sorted['mu'].iloc[0] if 'mu' in sub_sorted.columns else None,
                    'v0_kmh': sub_sorted['v0_kmh'].iloc[0] if 'v0_kmh' in sub_sorted.columns else None,
                    'has_event': int(has_event),
                    'alarmed': int(alarmed),
                    't_ev': None if not has_event else t_ev,
                    't_alarm': None if not alarmed else t_alarm,
                    'lead_time_s': float(lead),
                    'false_alarm_run': int(false_alarm_run),
                })

    by_run = pd.DataFrame(rows)
    out_dir = artifacts/'closedloop'; out_dir.mkdir(parents=True, exist_ok=True)
    by_run.to_csv(out_dir/'gating_by_run.csv', index=False)

    # 5) 汇总
    summary = []
    for (tau, alpha), sub in by_run.groupby(['tau','alpha']):
        N = len(sub)
        with_ev = sub['has_event'].sum()
        no_ev   = N - with_ev
        early = ((sub['has_event']==1) & (sub['alarmed']==1) & (sub['t_alarm']<=sub['t_ev'])).sum()
        fa = ((sub['has_event']==0) & (sub['false_alarm_run']==1)).sum()
        summary.append({
            'tau': float(tau), 'alpha': float(alpha),
            'runs_total': int(N),
            'runs_with_event': int(with_ev),
            'runs_no_event': int(no_ev),
            'runs_early_alarm': int(early),
            'runs_early_alarm_rate_on_event_runs': float(early/max(with_ev,1)),
            'runs_false_alarm_on_safe_runs': int(fa),
            'runs_false_alarm_rate_on_safe_runs': float(fa/max(no_ev,1)),
            'lead_time_mean_s_on_event_runs': float(sub.loc[sub['has_event']==1, 'lead_time_s'].mean() if with_ev>0 else 0.0),
            'lead_time_median_s_on_event_runs': float(sub.loc[sub['has_event']==1, 'lead_time_s'].median() if with_ev>0 else 0.0),
        })
    SUM = pd.DataFrame(summary)
    SUM.to_csv(out_dir/'gating_summary.csv', index=False)
    print(f"[OK] closed-loop done. Results saved to {out_dir}")
