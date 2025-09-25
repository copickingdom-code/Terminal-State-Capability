# -*- coding: utf-8 -*-
"""
build_terminals_1.py
将“未来 τ 秒处对应的切片的数值特征”拷回当前切片，统一加前缀 term_。
键：slice_file, slice_idx, tau_s
注意：只处理 per-run 切片 parquet，跳过 slice_stats.parquet。
"""

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

import pandas as pd
import numpy as np
import json
from pathlib import Path


# ---------- 工具函数 ----------

BLACKLIST_EXACT = {
    # meta
    "split", "vehicle_id", "slice_file", "slice_idx", "run_id",
    "slice_t_center", "t_center", "tau_s", "stable",
    # 环境与事件
    "mu", "v0_kmh", "t_ev",
}

BLACKLIST_PREFIXES = ("hazard_", "label_", "term_")

def _list_slice_files(slices_dir: Path):
    """只返回 per-run 的 parquet，跳过汇总表 slice_stats.parquet。"""
    return sorted(p for p in slices_dir.glob("*.parquet") if p.name != "slice_stats.parquet")


def _pick_numeric_feature_cols(df: pd.DataFrame):
    """从切片表里挑选可拷贝的数值列，排除 meta/标签/未来/环境。"""
    feats = []
    for c in df.columns:
        if c in BLACKLIST_EXACT:
            continue
        if any(c.startswith(pfx) for pfx in BLACKLIST_PREFIXES):
            continue
        if np.issubdtype(df[c].dtype, np.number):
            feats.append(c)
    return feats


def _round_tau(x: float, ndigits: int = 3) -> float:
    return float(round(float(x), ndigits))


# ---------- 主流程 ----------

def build_terminals(root: Path, cfg: dict):
    out_root = Path(cfg["outputs_root"])
    slices_dir = out_root / "features" / "slices"
    term_dir = out_root / "features" / "terminals"
    term_dir.mkdir(parents=True, exist_ok=True)

    # 读取 horizons / window / stride
    horizons = [float(x) for x in cfg["horizons_s"]]
    win_s = float(cfg.get("slice_window_s", 0.2))
    stride_s = float(cfg.get("slice_stride_s", 0.2))

    # 若存在 build_slices_1 的日志，优先用之（确保位移 k 与实际切片一致）
    log_json = slices_dir / "_build_slices_1_log.json"
    if log_json.exists():
        try:
            js = json.loads(log_json.read_text(encoding="utf-8"))
            stride_s = float(js.get("forced_stride_s", stride_s))
            win_s = float(js.get("forced_window_s", win_s))
            print(f"[build_terminals_1] Using window/stride from log: win={win_s:.3f}s, stride={stride_s:.3f}s")
        except Exception as e:
            print(f"[build_terminals_1] WARN: failed reading {log_json}: {e}. Fallback to cfg values.")
    else:
        print(f"[build_terminals_1] Using window/stride from cfg: win={win_s:.3f}s, stride={stride_s:.3f}s")

    # 计算每个 tau 的索引位移 k
    # 目标中心位于 c + (tau - win/2)，再除以 stride_s 近似得到位移索引
    tau_shift = {}
    for tau in horizons:
        k = int(np.round((float(tau) - (win_s / 2.0)) / max(stride_s, 1e-9)))
        tau_shift[_round_tau(tau)] = max(0, k)
    print("[build_terminals_1] tau -> index shift:", tau_shift)

    # 遍历 per-run 切片 parquet
    files = _list_slice_files(slices_dir)
    if not files:
        raise RuntimeError(f"No slice parquet found in {slices_dir}")

    all_parts = []
    source_feature_cols_dumped = False
    src_feat_cols_reference = None

    for f in tqdm(files, desc="build_terminals_1: per-file"):
        S = pd.read_parquet(f)

        # 键列存在性
        if "slice_idx" not in S.columns:
            raise KeyError(f"{f.name} missing 'slice_idx'")
        if "slice_file" not in S.columns:
            raise KeyError(f"{f.name} missing 'slice_file'")

        # 选源特征列
        feat_cols = _pick_numeric_feature_cols(S)

        # 第一个文件保存源特征清单，方便对齐/排错
        if not source_feature_cols_dumped:
            src_feat_cols_reference = feat_cols.copy()
            art_dir = out_root / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            (art_dir / "source_slice_feature_columns.json").write_text(
                json.dumps(src_feat_cols_reference, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            source_feature_cols_dumped = True

        base_cols = ["slice_file", "slice_idx"]
        # 逐 tau 生成 term_* 并拼接
        for tau_raw, k in tau_shift.items():
            tau_s = _round_tau(tau_raw)

            # 源（当前）索引 + 未来索引
            src = S[base_cols].copy()
            src["__term_idx__"] = src["slice_idx"].astype(np.int64) + int(k)
            src["tau_s"] = tau_s

            # 未来参考（把 slice_idx 重命名成 __term_idx__，便于对齐）
            ref = S[["slice_idx"] + feat_cols].copy()
            ref = ref.rename(columns={"slice_idx": "__term_idx__"})

            M = src.merge(ref, on="__term_idx__", how="left")

            # 丢弃没有未来行的样本（越界）
            n_before = len(M)
            M = M.dropna(subset=feat_cols, how="any").reset_index(drop=True)
            n_dropped = n_before - len(M)
            # 重命名为 term_*
            rename_map = {c: f"term_{c}" for c in feat_cols}
            M = M.rename(columns=rename_map)

            # 整理列顺序
            keep_cols = ["slice_file", "slice_idx", "tau_s"] + [f"term_{c}" for c in feat_cols]
            M = M[keep_cols]

            if len(M):
                all_parts.append(M)

    # 合并输出
    if all_parts:
        OUT = pd.concat(all_parts, axis=0, ignore_index=True)
    else:
        # 兜底：没有任何可用终端（极端情况），也输出空表结构
        OUT = pd.DataFrame(columns=["slice_file", "slice_idx", "tau_s"])

    out_path = term_dir / "terminal_stats.parquet"
    OUT.to_parquet(out_path, index=False)
    print(f"[build_terminals_1] Saved terminals to {out_path} (rows={len(OUT)})")

    # 预览最后 5 行
    print("[build_terminals_1] preview (tail=5):")
    print(OUT.tail(5))
