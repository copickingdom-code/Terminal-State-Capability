# -*- coding: utf-8 -*-
"""
Route-B 標註（Lag event detection & labels）
改動要點：
  1) τ 從 cfg['horizons_s'] 讀取（可設 {0.2,0.4,0.8,1.2}）
  2) 2s 片段：若 c+τ>t_end，該 τ 標籤記為 NaN，並把該樣本記錄到 outputs/labels/insufficient/insufficient_labels.parquet
  3) 生成統計：每個 τ 的 valid_neg/valid_pos/pos_rate/invalid_count → outputs/labels/label_stats.json
  4) δ = deg2rad(steer) / s_r；Step1/2 都傳入 s_r
  5) ★ 新增：γ_r 复用 + 裁剪
     - cfg['labels_use_saved_gamma'] 默認 True：第二次打標時優先載入上次 γ_r
     - 融合規則：min(saved, current) 並裁剪到 [gamma_r_clip_lo, gamma_r_clip_hi]
     - 保存到 outputs/labels/gamma_r_estimates_pass.json
保持鍵：slice_file, slice_idx, split, vehicle_id, mu, v0_kmh, (t_center|slice_t_center)
"""

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

import pandas as pd
import numpy as np
import yaml, json
from pathlib import Path

G = 9.81

# ---------------- 小工具 ----------------
def _load_vehicle_params(root: Path):
    params = yaml.safe_load((root/'config'/'vehicle_params.yaml').read_text(encoding='utf-8'))
    vehicles = params.get('vehicles', {})
    L0 = None
    # 優先用 YAML 裏的手動/統計 L0
    stats = params.get('stats', {})
    if 'wheelbase_median_L0_m' in stats:
        L0 = float(stats['wheelbase_median_L0_m'])
    if L0 is None:
        L_vals = [v.get('L') for v in vehicles.values() if v.get('L') is not None]
        L0 = float(np.median(L_vals)) if L_vals else 2.7
    return vehicles, L0

def _read_timeseries(csv_path: str, s_r: float = None, steer_is_wheel_angle: bool = True):
    """
    读取原始 CSV，并返回：
      t, dt, vx[m/s], ay[m/s^2], r[rad/s], delta[rad], roll[rad], pitch[rad]
    """
    df = pd.read_csv(csv_path)
    cols = df.columns
    if 'Time' not in cols:
        raise KeyError(f"{csv_path} 缺少 'Time' 欄位")

    t = df['Time'].values.astype(float)
    dt = float(np.median(np.diff(t)))

    # 速度/加速度，缺失时用 0 兜底
    vx = df.get('Vx_SM', df.get('Speed (m/s)', pd.Series(np.zeros(len(df))))).values.astype(float)
    ay = df.get('Lat Accel (m/s^2)', pd.Series(np.zeros(len(df)))).values.astype(float)

    # 航向角速度：deg/s → rad/s
    r_deg = df.get('Yaw Rate (deg/s)', pd.Series(np.zeros(len(df)))).values.astype(float)
    r = np.deg2rad(r_deg)

    # 方向盤角（deg）→ 路輪角（rad）
    steer_deg_series = None
    for cand in ['Steer Wheel Angle (deg)', 'SW Angle (deg)', 'Steer Angle (deg)']:
        if cand in cols:
            steer_deg_series = df[cand].values.astype(float)
            break
    if steer_deg_series is None:
        steer_deg_series = np.zeros(len(df))
    steer_rad = np.deg2rad(steer_deg_series)

    if steer_is_wheel_angle and (s_r is not None) and (s_r > 1e-6):
        delta = steer_rad / float(s_r)  # 路輪角（rad）
    else:
        delta = steer_rad               # 已是路輪角（rad）

    # roll/pitch 轉 rad（若原本就是弧度可按需調整）
    roll  = np.deg2rad(df.get('Roll',  pd.Series(np.zeros(len(df)))).values.astype(float))
    pitch = np.deg2rad(df.get('Pitch', pd.Series(np.zeros(len(df)))).values.astype(float))

    return t, dt, vx, ay, r, delta, roll, pitch


def _first_run_start_index(mask: np.ndarray, K: int) -> int:
    """
    返回最早的「连续 K 个 True」的起始索引；找不到返回 -1。
    """
    if K <= 1:
        return int(np.argmax(mask)) if mask.any() else -1
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        if len(mask) >= K:
            win = sliding_window_view(mask.astype(np.uint8), K).sum(axis=-1)
            idx = np.where(win == K)[0]
            if idx.size:
                return int(idx[0])
            return -1
        return -1
    except Exception:
        run = 0
        for i, m in enumerate(mask):
            run = run + 1 if m else 0
            if run >= K:
                return i - K + 1
        return -1


# ---------------- 主流程 ----------------
def label_events_and_save(root: Path, cfg: dict):
    out_root   = Path(cfg['outputs_root'])
    slices_dir = out_root / 'features' / 'slices'
    labels_dir = out_root / 'labels'
    labels_dir.mkdir(parents=True, exist_ok=True)
    insuff_dir = labels_dir / 'insufficient'
    insuff_dir.mkdir(parents=True, exist_ok=True)

    # 讀 splits 與車輛參數
    splits = pd.read_csv(out_root/'splits'/'runs_splits.csv')
    need = {'path','vehicle_id','mu','v0_kmh','split'}
    miss = need - set(splits.columns)
    if miss:
        raise KeyError(f"runs_splits.csv 缺少必要欄位: {miss}")

    vehicles, L0 = _load_vehicle_params(root)
    vmin   = float(cfg['vmin_mps'])
    gamma_q= float(cfg['gamma_r_quantile'])
    eta_L  = float(cfg['eta_L'])
    lam_LTR= float(cfg['lambda_LTR'])
    K      = int(cfg.get('consecutive_frames_K', 1))
    horizons = sorted([float(x) for x in cfg['horizons_s']])

    # ==== γ_r 复用/裁剪配置 ====
    prefer_saved_gamma = bool(cfg.get('labels_use_saved_gamma', True))
    gamma_clip_lo = float(cfg.get('gamma_r_clip_lo', 0.5))
    gamma_clip_hi = float(cfg.get('gamma_r_clip_hi', 2.0))
    gamma_path = labels_dir / 'gamma_r_estimates_pass.json'

    # =========================
    # Step 1) 以 Train 估計 γ_r（per-vehicle）
    # =========================
    eps_rows = []
    train_df = splits[splits['split'] == 'train']
    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc='label_events::gamma_r(train)'):
        try:
            meta = vehicles.get(row['vehicle_id'], {})
            s_r = float(meta.get('s_r', 0.0)) or None
            t, dt, vx, ay, r, delta, roll, pitch = _read_timeseries(row['path'], s_r=s_r, steer_is_wheel_angle=True)
        except Exception:
            continue
        vid = row['vehicle_id']; mu = float(row['mu'])
        L = float(meta.get('L', L0))
        # 避免把失穩段帶進 γ_r（僅取“穩定片段”估分位）
        stable_mask = (np.abs(ay) <= 0.4 * mu * G) & (vx >= max(3.0, vmin)) & (np.abs(delta) >= np.deg2rad(0.02))
        if stable_mask.sum() < 10:
            continue
        r_ref = (vx / max(L, 1e-6)) * delta
        er = np.abs(r - r_ref)
        eps = er * np.maximum(vx, vmin) / (mu * G + 1e-6)
        eps = eps[stable_mask]
        if len(eps):
            eps_rows.extend({'vehicle_id': vid, 'epsilon': float(val)} for val in eps)

    eps_df = pd.DataFrame(eps_rows)
    gamma_by_vehicle = {vid: float(np.quantile(sub['epsilon'], gamma_q))
                        for vid, sub in eps_df.groupby('vehicle_id')}
    # 無樣本的車輛給個保守值
    for vid in splits['vehicle_id'].unique():
        gamma_by_vehicle.setdefault(vid, 1.0)

    # ==== 讀取上一輪 γ_r 並做“最小化融合法 + 裁剪” ====
    gamma_saved = {}
    if prefer_saved_gamma and gamma_path.exists():
        try:
            gamma_saved = json.loads(gamma_path.read_text(encoding='utf-8'))
            print(f"[labels] prefer_saved_gamma=True, loaded {len(gamma_saved)} vehicles from {gamma_path}")
        except Exception as e:
            print(f"[labels] WARN: failed to load saved gamma: {e}")

    if prefer_saved_gamma and gamma_saved:
        fused = {}
        for vid in set(list(gamma_by_vehicle.keys()) + list(gamma_saved.keys())):
            g_cur = float(gamma_by_vehicle.get(vid, 1.0))
            g_old = float(gamma_saved.get(vid, g_cur))
            # 融合：取更嚴格的一側（min），再裁剪到區間
            fused[vid] = float(np.clip(min(g_old, g_cur), gamma_clip_lo, gamma_clip_hi))
        gamma_by_vehicle = fused
        print(f"[labels] gamma_r fused with saved (min & clip to [{gamma_clip_lo},{gamma_clip_hi}]).")
    else:
        # 即便沒有 saved gamma，也做一次裁剪，避免極端值
        for vid in list(gamma_by_vehicle.keys()):
            gamma_by_vehicle[vid] = float(np.clip(gamma_by_vehicle[vid], gamma_clip_lo, gamma_clip_hi))
        print(f"[labels] gamma_r clipped to [{gamma_clip_lo},{gamma_clip_hi}] (no saved gamma or not preferred).")

    # 立即保存本輪 γ_r（供下次打標使用）
    try:
        gamma_path.write_text(json.dumps(gamma_by_vehicle, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"[labels] saved gamma_r to {gamma_path}")
    except Exception as e:
        print(f"[labels] WARN: failed to save gamma_r: {e}")

    # =========================
    # Step 2) 逐 run：算 t_ev，打標（+ 2s 有效性過濾）
    # =========================
    label_rows = []
    insufficient_rows = []   # 收集未能標註（未來不足）的樣本（含 tau）
    for _, row in tqdm(splits.iterrows(), total=len(splits), desc='label_events::per-run'):
        vid   = row['vehicle_id']
        mu    = float(row['mu'])
        v0    = float(row['v0_kmh'])
        split = row['split']
        raw_path = row['path']
        raw_stem = Path(raw_path).stem

        # 拼出切片檔名（build_slices 同名規則）
        slice_file = f"{vid}_mu{mu}_v0{v0}_{raw_stem}_slices.parquet"
        slice_path = slices_dir / slice_file
        if not slice_path.exists():
            print(f"[WARN] slice parquet missing for run: {slice_file}; skip")
            continue

        # 讀 raw 並計算事件時刻 t_ev（Route-B 三判據 + 連續 K 幀）
        try:
            meta = vehicles.get(vid, {})
            s_r = float(meta.get('s_r', 0.0)) or None
            t, dt, vx, ay, r, delta, roll, pitch = _read_timeseries(raw_path, s_r=s_r, steer_is_wheel_angle=True)
        except Exception as e:
            print(f"[WARN] failed to read raw {raw_path}: {e}; skip")
            continue

        L = float(meta.get('L', L0))
        h = float(meta.get('h', 0.55))
        track = float(meta.get('t', 1.60))
        gamma_r = float(gamma_by_vehicle.get(vid, 1.0))

        # 三判據
        P1 = np.abs(ay) > mu * G
        r_ref = (vx / max(L, 1e-6)) * delta
        tol = gamma_r * (mu * G) / np.maximum(vx, vmin) * (1.0 + eta_L * (L - L0) / max(L0, 1e-6))
        P2 = np.abs(r - r_ref) > tol
        LTR = (2 * h / max(track, 1e-6)) * np.abs(ay) / G
        P3 = LTR >= lam_LTR

        mask_any = (P1 | P2 | P3)
        ev_start = _first_run_start_index(mask_any, K)   # 起點索引；-1 表示無事件
        t_ev = float(t[ev_start]) if ev_start >= 0 else np.inf

        # 讀 slice parquet，逐行生成標籤
        S = pd.read_parquet(slice_path).reset_index(drop=True)
        # 時間欄兼容
        if 'slice_t_center' in S.columns:
            TCOL = 'slice_t_center'
        elif 't_center' in S.columns:
            TCOL = 't_center'
        else:
            raise KeyError(f"{slice_file} 缺少切片中心時間欄位 (t_center/slice_t_center)")

        t_end = float(t[-1])
        eps_t = 1e-9
        n = len(S)
        has_idx = 'slice_idx' in S.columns

        for i in range(n):
            t_center = float(S.loc[i, TCOL])
            base = {
                'slice_file': slice_file,
                'slice_idx': int(S.loc[i, 'slice_idx']) if has_idx else int(i),
                'split': split,
                'vehicle_id': vid,
                'mu': mu,
                'v0_kmh': v0,
                TCOL: t_center,
                't_ev': t_ev,
            }

            # 針對所有 τ：有效者在主表打 0/1；無效者 → insufficient 表，且主表記 NaN
            rec = dict(base)
            for tau in horizons:
                col = f'hazard_tau_{tau:.1f}s'
                if (t_center + tau) <= (t_end + eps_t):
                    rec[col] = int((t_ev > t_center) and (t_ev <= t_center + tau))
                else:
                    rec[col] = np.nan
                    insufficient_rows.append({
                        **base, 'tau_s': float(tau), 'reason': 'insufficient_future'
                    })

            # “stable” 僅作参考（相對於“當下”）
            rec['stable'] = int(not (t_ev <= t_center))
            label_rows.append(rec)

    # =========================
    # 寫檔 + 統計
    # =========================
    if not label_rows:
        raise RuntimeError("Route-B 標註結果為空：可能找不到任何對應的 slice parquet。")

    L = pd.DataFrame(label_rows)
    haz_cols = [c for c in L.columns if c.startswith('hazard_tau_')]
    if not haz_cols:
        raise KeyError("slice_labels 沒有任何 hazard_tau_* 欄位，拒絕輸出。")

    # 主標籤（含 NaN，不影響後續訓練/評估，因為那裏會過濾 ~isna）
    out_path = labels_dir / 'slice_labels.parquet'
    L.to_parquet(out_path, index=False)
    print(f"[labels] Saved labels to {out_path} (rows={len(L)})")

    # 不足未來的樣本 → 單獨文件夾
    if len(insufficient_rows):
        I = pd.DataFrame(insufficient_rows)
        insuff_path = insuff_dir / 'insufficient_labels.parquet'
        I.to_parquet(insuff_path, index=False)
        print(f"[labels] Saved {len(I)} insufficient (c+tau>t_end) samples to {insuff_path}")
    else:
        print("[labels] No insufficient samples found.")

    # --------- (1) 全局統計：每個 τ 的有效 0/1 與正例率 + 無效條數 ---------
    stats = {}
    for tau in horizons:
        col = f'hazard_tau_{tau:.1f}s'
        valid = ~L[col].isna()
        neg = (L[col] == 0) & valid
        pos = (L[col] == 1) & valid
        invalid_count = int((~valid).sum())
        pos_cnt = int(pos.sum())
        neg_cnt = int(neg.sum())
        total_valid = pos_cnt + neg_cnt
        pos_rate = float(pos_cnt / total_valid) if total_valid > 0 else 0.0
        stats[f'{tau:.1f}s'] = {
            'valid_total': total_valid,
            'valid_pos': pos_cnt,
            'valid_neg': neg_cnt,
            'pos_rate': pos_rate,
            'invalid_count': invalid_count
        }
        print(f"[stats τ={tau:.1f}s] valid_total={total_valid}, pos={pos_cnt}, neg={neg_cnt}, "
              f"pos_rate={pos_rate:.4f}, invalid={invalid_count}")

    stats_path = labels_dir / 'label_stats.json'
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[labels] Wrote stats to {stats_path}")

    # --------- (2) 按 split 的統計：每個 τ 的有效正/負切片數 ---------
    split_stats = {}
    for tau in horizons:
        col = f'hazard_tau_{tau:.1f}s'
        if col not in L.columns:
            continue
        S = L[['split', col]].copy()
        S = S[~S[col].isna()]  # 只看有效標籤
        pos_by_split = (S[col] == 1).groupby(S['split']).sum().to_dict()
        neg_by_split = (S[col] == 0).groupby(S['split']).sum().to_dict()
        split_stats[f'{tau:.1f}s'] = {
            'pos_by_split': pos_by_split,
            'neg_by_split': neg_by_split
        }
        print(f"[labels split τ={tau:.1f}s] pos_by_split={pos_by_split} | neg_by_split={neg_by_split}")

    split_stats_path = labels_dir / 'label_stats_by_split.json'
    split_stats_path.write_text(json.dumps(split_stats, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[labels] Wrote per-split stats to {split_stats_path}")
