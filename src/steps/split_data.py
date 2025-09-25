try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k):
        return x

import pandas as pd, numpy as np, yaml, os
from pathlib import Path

# --- 替换分箱函数 ---
def _bin_edges_to_labels(edges, x):
    # edges: 单调非降、长度>=2；返回 [0, len(edges)-2] 的箱号
    if x < edges[0]:
        return 0
    for i in range(len(edges)-1):
        if edges[i] <= x < edges[i+1]:
            return i
    return len(edges) - 2  # x >= edges[-1] → 最后一箱

def make_splits(root: Path, cfg: dict):
    data_root = Path(cfg['data_root'])
    out_root = Path(cfg['outputs_root'])
    mu_bins = cfg['mu_bins']
    v0_bins = cfg['v0_bins_kmh']
    rows = []

    # 逐层排序，确保跨平台可复现
    for vid_dir in sorted((data_root/'raw').glob('vehicle_*_raw_runs_100Hz'), key=lambda p: p.name):
        vid = vid_dir.name.split('_')[1]  # 保持你原有的解析
        for mu_dir in sorted(vid_dir.iterdir(), key=lambda p: p.name):
            try:
                mu = float(mu_dir.name)
            except:
                continue
            for v0_dir in sorted(mu_dir.iterdir(), key=lambda p: p.name):
                try:
                    v0 = float(v0_dir.name)
                except:
                    continue
                for run_csv in sorted(v0_dir.glob('run_*.csv'), key=lambda p: p.name):
                    rows.append({
                        'vehicle_id': f'vehicle_{vid}',
                        'mu': mu,
                        'v0_kmh': v0,
                        'path': str(run_csv),
                        # 可选：写出 run_id（方便后续联接/排错）
                        'run_id': run_csv.stem
                    })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError('No run CSV found under data/raw/**.')

    df['mu_bin'] = [ _bin_edges_to_labels(mu_bins, m) for m in df['mu'] ]
    df['v0_bin'] = [ _bin_edges_to_labels(v0_bins, v) for v in df['v0_kmh'] ]
    df['situation_key'] = (df['vehicle_id'] + '|mu' + df['mu_bin'].astype(str)
                           + '|v0' + df['v0_bin'].astype(str))

    # situation-level 分配；先排序 keys，再洗牌（seed 控制），跨平台稳定
    rng = np.random.default_rng(cfg.get('random_seed', 2025))
    keys = sorted(df['situation_key'].unique().tolist())
    rng.shuffle(keys)

    n = len(keys)
    n_train = int(0.60*n); n_val=int(0.10*n); n_cal=int(0.15*n)
    train_keys = set(keys[:n_train])
    val_keys   = set(keys[n_train:n_train+n_val])
    cal_keys   = set(keys[n_train+n_val:n_train+n_val+n_cal])
    test_keys  = set(keys) - train_keys - val_keys - cal_keys

    def assign(k):
        if k in train_keys: return 'train'
        if k in val_keys:   return 'val'
        if k in cal_keys:   return 'cal'
        return 'test'

    df['split'] = df['situation_key'].map(assign)

    out = out_root/'splits'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out/'runs_splits.csv', index=False)
    print('Saved', out/'runs_splits.csv')

