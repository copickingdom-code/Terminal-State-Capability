# src/vehicle_capability/steps/build_slices_1.py
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

import pandas as pd, numpy as np, math, yaml, json
from pathlib import Path

# -------------------- small helpers --------------------

def _to_rad_if_deg(colname, arr):
    """列名里含 'deg' 则做 deg→rad；否则原样返回"""
    if colname and ('deg' in str(colname).lower()):
        return np.deg2rad(arr.astype(float))
    return arr.astype(float)

def pick_first_existing(candidates, available):
    if not candidates:
        return None
    for c in candidates:
        if c in available:
            return c
    return None

def window_stats(arr):
    return {
        'mean': float(np.mean(arr)),
        'std':  float(np.std(arr, ddof=0)),
        'min':  float(np.min(arr)),
        'max':  float(np.max(arr)),
        'p50':  float(np.percentile(arr, 50)),
        'p90':  float(np.percentile(arr, 90)),
        'p99':  float(np.percentile(arr, 99)),
        'rms':  float(np.sqrt(np.mean(arr*arr))),
    }

# -------------------- main entry --------------------

def build_slices(root: Path, cfg: dict):
    """
    0.1 s 窗口 + 0.1 s 步长（past-only）切片；统一单位到 SI；
    记录：实际使用的原始列（频次统计） + 打印最后一个 .parquet 的样子。
    """
    out_root = Path(cfg['outputs_root'])
    out_dir  = out_root/'features'/'slices'
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = pd.read_csv(out_root/'splits'/'runs_splits.csv')
    sig = cfg['signals']

    # --- 强制 0.1 s 窗口/步长 ---
    w = 0.1
    stride = 0.1
    print(f"[build_slices_1] Forcing slice_window_s={w:.3f}s, slice_stride_s={stride:.3f}s (past-only)")

    need = {'path','vehicle_id','mu','v0_kmh','split'}
    miss = need - set(splits.columns)
    if miss:
        raise KeyError(f"runs_splits.csv 缺少必要欄位: {miss}")
    has_run_id = 'run_id' in splits.columns

    # 车辆参数（用于 s_r）
    vp = yaml.safe_load((Path(root)/'config'/'vehicle_params.yaml').read_text(encoding='utf-8'))
    veh_pars = vp.get('vehicles', {})

    # ---- 日志：统计“实际被选中的原始列”频次 ----
    used_cols_freq = {
        'vx': {}, 'vy': {}, 'ax': {}, 'ay': {},
        'yaw_rate': {}, 'yaw_deg': {}, 'roll': {}, 'pitch': {},
        'steer_deg': {}, 'beta': {}
    }

    def _bump(dct, key):
        if key is None:
            key = '<MISSING>'
        dct[key] = dct.get(key, 0) + 1

    last_out_df = None
    last_out_path = None

    for _, row in tqdm(splits.iterrows(), total=len(splits), desc='build_slices_1'):
        path = Path(row['path'])
        df = pd.read_csv(path)

        # 时间基
        if 'Time' not in df.columns:
            raise KeyError(f"{path} 缺少 Time 欄位")
        t = df['Time'].values.astype(float)
        dt = float(np.median(np.diff(t)))
        w_frames      = max(1, int(round(w/dt)))
        stride_frames = max(1, int(round(stride/dt)))

        # 选列（根据 cfg['signals'] 的候选名）
        cols = df.columns
        vx_col     = pick_first_existing(sig.get('vx_cols',[]), cols)
        vy_col     = pick_first_existing(sig.get('vy_cols',[]), cols)
        ax_col     = pick_first_existing(sig.get('ax_cols',[]), cols)
        ay_col     = pick_first_existing(sig.get('ay_cols',[]), cols)
        r_col      = pick_first_existing(sig.get('yaw_rate_cols',[]), cols)   # 常见为 deg/s
        yawdeg_col = pick_first_existing(sig.get('yaw_deg_cols',[]), cols)    # 常见为 deg
        roll_col   = pick_first_existing(sig.get('roll_cols',[]), cols)       # 常见为 roll_deg
        pitch_col  = pick_first_existing(sig.get('pitch_cols',[]), cols)      # 常见为 pitch_deg
        steer_deg_col = pick_first_existing(sig.get('steer_deg_cols',[]), cols)
        beta_col   = pick_first_existing(sig.get('beta_cols',[]), cols)

        # 记录“实际选中的原始列”频次
        _bump(used_cols_freq['vx'], vx_col)
        _bump(used_cols_freq['vy'], vy_col)
        _bump(used_cols_freq['ax'], ax_col)
        _bump(used_cols_freq['ay'], ay_col)
        _bump(used_cols_freq['yaw_rate'], r_col)
        _bump(used_cols_freq['yaw_deg'], yawdeg_col)
        _bump(used_cols_freq['roll'], roll_col)
        _bump(used_cols_freq['pitch'], pitch_col)
        _bump(used_cols_freq['steer_deg'], steer_deg_col)
        _bump(used_cols_freq['beta'], beta_col)

        # 数组（缺就补 0）
        vx = df[vx_col].values.astype(float) if vx_col else np.zeros(len(df))
        vy = df[vy_col].values.astype(float) if vy_col else np.zeros(len(df))
        ax = df[ax_col].values.astype(float) if ax_col else np.zeros(len(df))
        ay = df[ay_col].values.astype(float) if ay_col else np.zeros(len(df))

        # yaw rate: deg/s → rad/s
        r = np.deg2rad(df[r_col].values.astype(float)) if r_col else np.zeros(len(df))

        # yaw（备选：无 yaw_deg 列时由 r 积分；单位：rad）
        if yawdeg_col:
            yaw = np.deg2rad(df[yawdeg_col].values.astype(float))
        else:
            yaw = np.unwrap(np.cumsum(r)*dt)  # rad

        # roll/pitch/beta → rad（若列名含 deg 则转换）
        roll  = _to_rad_if_deg(roll_col,  df[roll_col].values)  if roll_col  else np.zeros(len(df))
        pitch = _to_rad_if_deg(pitch_col, df[pitch_col].values) if pitch_col else np.zeros(len(df))
        # beta  = _to_rad_if_deg(beta_col,  df[beta_col].values)  if beta_col  else np.zeros(len(df))
        if beta_col:
            beta = _to_rad_if_deg(beta_col, df[beta_col].values)
            used_cols_freq['beta'][beta_col] = used_cols_freq['beta'].get(beta_col, 0) + 1
        else:
            # 用 vx/vy 估算 sideslip：beta = atan2(vy, vx)（rad）
            # 避免 vx 非法值引起数值问题
            vx_safe = np.where(np.isfinite(vx), vx, 0.0)
            vy_safe = np.where(np.isfinite(vy), vy, 0.0)
            beta = np.arctan2(vy_safe, np.sign(vx_safe) * np.maximum(np.abs(vx_safe), 1e-6))
            # 记录一下是“计算得到”的
            used_cols_freq['beta']['<COMPUTED atan2(vy,vx)>'] = used_cols_freq['beta'].get('<COMPUTED atan2(vy,vx)>',
                                                                                           0) + 1
        # 方向盘角（deg）→ 路轮角 δ（rad），需除以 s_r
        if steer_deg_col:
            steer_deg = df[steer_deg_col].values.astype(float)
            sr = veh_pars.get(row['vehicle_id'], {}).get('s_r', None)
            if sr is None or sr <= 1e-6:
                # 兜底：无 s_r 则仅做 deg→rad（不建议，但比静默更安全）
                delta = np.deg2rad(steer_deg)
            else:
                delta = np.deg2rad(steer_deg) / float(sr)
        else:
            delta = np.zeros(len(df))

        # past-only 窗口（s=ci-w+1, e=ci+1）
        rows_out = []
        center_idx = np.arange(w_frames-1, len(df), stride_frames)
        slice_file = f"{row['vehicle_id']}_mu{row['mu']}_v0{row['v0_kmh']}_{path.stem}_slices.parquet"

        for local_idx, ci in enumerate(center_idx):
            s = ci - w_frames + 1; e = ci + 1
            sl = slice(s, e)

            feats = {}
            for name, arr in [('vx',vx),('vy',vy),('ax',ax),('ay',ay),('yaw_rate',r),
                              ('beta',beta),('phi',roll),('theta',pitch)]:
                st = window_stats(arr[sl])
                for k,v in st.items(): feats[f'{name}_{k}'] = v

            # δ 统计（rad）
            dsl = delta[sl]
            feats['delta_rad_mean'] = float(np.mean(dsl))
            feats['delta_rad_max']  = float(np.max(dsl))

            # 环境与 meta
            feats['mu'] = float(row['mu'])
            feats['v0_kmh'] = float(row['v0_kmh'])
            feats['slice_t_center'] = float(t[ci])
            feats['slice_idx']      = int(local_idx)
            feats['slice_file']     = slice_file
            feats['vehicle_id']     = row['vehicle_id']
            feats['split']          = row['split']
            if has_run_id:
                feats['run_id']     = row['run_id']

            rows_out.append(feats)

        out_path = out_dir / slice_file
        out_df = pd.DataFrame(rows_out)
        out_df.to_parquet(out_path, index=False)

        # 记录“最后一个”输出，结束后打印样子
        last_out_df = out_df
        last_out_path = out_path

    # ---- 落盘：使用列频次统计 ----
    log_path = out_dir / "_build_slices_1_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "forced_window_s": w,
            "forced_stride_s": stride,
            "used_columns_frequency": used_cols_freq
        }, f, ensure_ascii=False, indent=2)
    print(f"[build_slices_1] Wrote column-usage log to {log_path}")

    print('Slices saved to', out_dir)

    # ---- 只打印“最后一个生成的 .parquet 的样子” ----
    if last_out_df is not None:
        print("\n[build_slices_1] Preview of the LAST generated parquet:")
        print("  path:", last_out_path)
        print("  shape:", last_out_df.shape)
        print(last_out_df.head(5))
        # 打印 dtype 以便检查
        dtypes_str = ", ".join([f"{c}:{str(t)}" for c,t in last_out_df.dtypes.items()])
        print("  dtypes:", dtypes_str)
    else:
        print("[build_slices_1] No slices produced.")
