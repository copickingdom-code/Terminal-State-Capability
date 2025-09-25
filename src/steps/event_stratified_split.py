# -*- coding: utf-8 -*-
"""
Event-stratified split rewriter (slice_file keyed, with fallback from VAL).

核心要点
- 与 build_slices 保持完全一致的 slice_file 命名，并以 slice_file 作为唯一 Join 键；
- 直接用 runs_splits 中的 mu / v0_kmh 分箱得到 (mu_bin, v0_bin)；
- 基于 (vehicle_id, mu_bin, v0_bin) 逐格校准 Cal 负样本覆盖：
  donor 优先从 train/test，若不足且允许回退，则从 val 借（受 reserve_val_neg 保护）。

开关参数
- allow_val_as_donor: bool      # 是否允许从 val 借样本作为 donor（train/test 不足时触发）
- reserve_val_neg: int          # 从 val 借样本时，为每个 cell 在 val 至少保留的负样本数（防止把 val 借空）
- n_min_neg: int                # 每个 cell 在 Cal 中需要至少多少负样本
- max_move_frac: float          # 每车可迁移的 slice_file 数量占比上限（以 unique slice_file 计）

说明
- 合并与统计使用去重后的 runs_map（按 slice_file 唯一）以避免笛卡尔放大；
  但写回时对 runs_df（原始行，含可能的重复）进行批量更新，不改变文件结构。
- 迁移以 slice_file 为单位：更新 runs_df 中所有该 slice_file 的行的 split。
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Any, Sequence, Dict, List, Tuple

import numpy as np
import pandas as pd


# ---------------------- helpers ----------------------

def tau_col(t: float) -> str:
    return f"hazard_tau_{t:.1f}s"

def make_slice_file_from_row(row: pd.Series) -> str:
    """
    与 build_slices_1.py 完全一致的命名：
    f"{vehicle_id}_mu{mu}_v0{v0_kmh}_{Path(path).stem}_slices.parquet"
    """
    stem = Path(str(row["path"])).stem
    return f"{row['vehicle_id']}_mu{row['mu']}_v0{row['v0_kmh']}_{stem}_slices.parquet"

def add_bins_from_runs(runs_df: pd.DataFrame, mu_edges, v0_edges) -> pd.DataFrame:
    mu_labels = list(range(len(mu_edges) - 1))
    v0_labels = list(range(len(v0_edges) - 1))
    runs_df["mu_bin"] = pd.cut(
        runs_df["mu"].astype(float), bins=mu_edges, right=True, include_lowest=True, labels=mu_labels
    ).astype("Int64")
    runs_df["v0_bin"] = pd.cut(
        runs_df["v0_kmh"].astype(float), bins=v0_edges, right=True, include_lowest=True, labels=v0_labels
    ).astype("Int64")
    return runs_df

def _log(logger, msg: str):
    if logger is not None and hasattr(logger, "info"):
        logger.info(msg)
    else:
        print(msg)

def ensure_cols(df: pd.DataFrame, required: List[str], name: str):
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise KeyError(f"{name} 缺少必要列: {miss}")


# ---------------------- 统计 & 打印 ----------------------

def print_runs_samples(runs_df: pd.DataFrame, logger=None, n=10):
    cols = [c for c in ["vehicle_id","path","mu","v0_kmh","slice_file","mu_bin","v0_bin","split","run_id"] if c in runs_df.columns]
    _log(logger, "\n[DEBUG] runs_splits 样例（含 slice_file 与分箱）：")
    _log(logger, str(runs_df[cols].head(n)))

def print_labels_samples(labels_df: pd.DataFrame, logger=None, n=10):
    keep = [c for c in ["slice_file","vehicle_id","mu","v0_kmh"] if c in labels_df.columns]
    hcols = [c for c in labels_df.columns if c.startswith("hazard_tau_")]
    cols = keep + (hcols[:2] if hcols else [])
    _log(logger, "\n[DEBUG] labels 样例（含 slice_file）：")
    _log(logger, str(labels_df[cols].head(n)))

def runs_map_from_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """
    为合并/统计构造唯一映射：每个 slice_file 只保留一行（防笛卡尔放大）
    """
    cols = [c for c in ["slice_file","vehicle_id","mu_bin","v0_bin","split","run_id"] if c in runs_df.columns]
    mp = runs_df.drop_duplicates(subset=["slice_file"])[cols].reset_index(drop=True)
    return mp

def cell_presence_by_split(runs_df: pd.DataFrame, logger=None):
    if not all(c in runs_df.columns for c in ["vehicle_id","mu_bin","v0_bin","split"]):
        _log(logger, "[DEBUG] 缺少 mu_bin/v0_bin/split，无法打印 27-cell 覆盖。")
        return
    d = runs_df[(runs_df["mu_bin"].isin([0,1,2])) & (runs_df["v0_bin"].isin([0,1,2]))]
    g = d.groupby(["vehicle_id","mu_bin","v0_bin","split"]).size().rename("rows").reset_index()
    piv = g.pivot_table(index=["vehicle_id","mu_bin","v0_bin"], columns="split", values="rows",
                        aggfunc="sum", fill_value=0)
    _log(logger, "\n[DEBUG] 27-cell 覆盖（按 split 的 run 行数）：")
    _log(logger, str(piv.sort_index()))
    vids = sorted(d["vehicle_id"].unique().tolist())
    all_cells = {(vid, mu, v0) for vid in vids for mu in [0,1,2] for v0 in [0,1,2]}
    present = set((r[0], int(r[1]), int(r[2])) for r in piv.reset_index()[["vehicle_id","mu_bin","v0_bin"]].to_records(index=False))
    missing = list(sorted(all_cells - present))
    if missing:
        _log(logger, f"[DEBUG] 缺失的 cell（无任何 run 行）：{missing}")
    else:
        _log(logger, "[DEBUG] 27 个 cell 均有 run 行。")

def posneg_and_cal_coverage(labels_df: pd.DataFrame, runs_map: pd.DataFrame,
                            taus: Sequence[float], n_min_neg: int, logger=None) -> Dict[str, Dict]:
    """
    基于 slice_file 进行 4 键信息合并（slice_file → vehicle_id, mu_bin, v0_bin, split），
    打印每个 τ 的 POS/NEG 分布与 Cal 负样本覆盖 27-cell 表。
    """
    out: Dict[str, Dict] = {}
    for t in taus:
        col = tau_col(t)
        if col not in labels_df.columns:
            _log(logger, f"  - tau={t:.1f}s :: 缺少列 {col}，跳过")
            continue

        d = labels_df[["slice_file", col]].copy()
        d = d.merge(runs_map, on="slice_file", how="left", validate="m:1")

        pos = d[d[col] == 1.0]
        neg = d[d[col] == 0.0]

        pos_by_split = pos.groupby("split").size().to_dict()
        neg_by_split = neg.groupby("split").size().to_dict()
        total = len(d)

        _log(logger, f"- tau={t:.1f}s :: col={col}")
        _log(logger, f"   totals | total_valid={total} | pos={len(pos)} | neg={len(neg)}")
        _log(logger, f"   pos_by_split={pos_by_split} | neg_by_split={neg_by_split}")

        cal = neg[neg["split"] == "cal"]
        cal_cov = cal.groupby(["vehicle_id","mu_bin","v0_bin"]).size().rename("cal_neg").reset_index()

        vids = sorted(runs_map["vehicle_id"].unique().tolist())
        rows = []
        for vid in vids:
            for mu in [0,1,2]:
                for v0 in [0,1,2]:
                    cnt = int(cal_cov[(cal_cov["vehicle_id"]==vid)&(cal_cov["mu_bin"]==mu)&(cal_cov["v0_bin"]==v0)]["cal_neg"].sum())
                    rows.append((vid, mu, v0, cnt))
        cov_table = pd.DataFrame(rows, columns=["vehicle_id","mu_bin","v0_bin","cal_neg"])
        _log(logger, f"[COVER τ={t:.1f}s] Cal 负样本覆盖（27 cell）：")
        _log(logger, str(cov_table.pivot_table(index=["vehicle_id","mu_bin","v0_bin"], values="cal_neg",
                                               aggfunc="sum").fillna(0).astype(int)))

        deficits = cov_table[cov_table["cal_neg"] < n_min_neg]
        total_missing = int((n_min_neg - deficits["cal_neg"]).clip(lower=0).sum())
        _log(logger, f"[COVER τ={t:.1f}s] 需要修复的 cell 数={len(deficits)}，总缺口={total_missing}")

        out[f"{t:.1f}"] = dict(
            total_valid=int(total),
            pos=int(len(pos)), neg=int(len(neg)),
            pos_by_split={k:int(v) for k,v in pos_by_split.items()},
            neg_by_split={k:int(v) for k,v in neg_by_split.items()},
            total_missing=total_missing,
        )
    return out


# ---------------------- 主逻辑 ----------------------

def event_stratified_rewrite(
    runs_path: str = "outputs/splits/runs_splits.csv",
    labels_path: str = "outputs/labels/slice_labels.parquet",
    mu_edges=(0.2, 0.4, 0.65, 1.0),
    v0_edges=(0.0, 45.0, 90.0, 120.0),
    taus=(0.2, 0.4, 0.8, 1.2),
    n_min_neg: int = 300,
    max_move_frac: float = 0.10,
    allow_val_as_donor: bool = True,
    reserve_val_neg: int = 0,
    seed: int = 2025,
    logger=None,
) -> str:
    """
    allow_val_as_donor: 当 train/test 在某 cell 无负样本可借时，是否允许从 val 借。
    reserve_val_neg:    从 val 借样本时，为每个 cell 在 val 至少保留的负样本数（借完仍 >= reserve）。
    """
    np.random.seed(seed)

    _log(logger, "[event_stratified_split] Loading runs & labels ...")

    # ---- 读取 runs_splits，并构造 slice_file + 分箱 ----
    runs_df = pd.read_csv(runs_path)
    ensure_cols(runs_df, ["path","vehicle_id","mu","v0_kmh","split"], "runs_splits.csv")

    # 构造 slice_file（与 build_slices 完全一致）
    runs_df["slice_file"] = runs_df.apply(make_slice_file_from_row, axis=1)

    # 直接用 runs_splits 的 mu / v0_kmh 分箱（避免 run_key 聚合带来的串味）
    runs_df = add_bins_from_runs(runs_df, list(mu_edges), list(v0_edges))

    runs_df_before = runs_df.copy()

    # ---- 读取 labels（用于统计 neg/pos 与 Cal 覆盖）----
    labels_df = pd.read_parquet(labels_path, engine="pyarrow")
    ensure_cols(labels_df, ["slice_file"], "slice_labels.parquet")

    # 样例打印
    print_runs_samples(runs_df, logger=logger)
    print_labels_samples(labels_df, logger=logger)

    # 27-cell 覆盖（按 split 的 run 行数）
    cell_presence_by_split(runs_df, logger=logger)

    # 用去重后的 runs_map 做合并（只用于统计；写回仍更新 runs_df 全量）
    runs_map = runs_map_from_runs(runs_df)

    # ---- BEFORE 覆盖打印 ----
    _log(logger, "\n[POS/NEG by (vehicle, split) BEFORE (slice_file join)]")
    _ = posneg_and_cal_coverage(labels_df, runs_map, taus, n_min_neg, logger)

    # ---- 迁移参数 ----
    # 迁移上限以“每车的 unique slice_file 数量”为准，更贴近 run 级粒度
    unique_per_vehicle = runs_map.groupby("vehicle_id").size().to_dict()
    moved_per_vehicle = defaultdict(int)
    limit_per_vehicle = {v: int(np.floor(max_move_frac * n)) for v, n in unique_per_vehicle.items()}

    moves = []  # (vehicle_id, slice_file, mu_bin, v0_bin, from, to, reason, neg_contrib)

    # split 排序优先级：train(0) < test(1) < val(2)
    split_prio = {"train": 0, "test": 1, "val": 2, "cal": 3}

    # ---- 逐 τ 修复 ----
    for t in taus:
        col = tau_col(t)
        if col not in labels_df.columns:
            _log(logger, f"[WARN] tau={t:.1f}s 缺少列 {col}，跳过")
            continue

        _log(logger, f"\n[event_stratified_split] === τ={t:.1f}s :: 覆盖修复开始 ===")

        # 新鲜的 runs_map（反映上一轮的迁移结果）
        runs_map = runs_map_from_runs(runs_df)

        # 统计每个 slice_file 在该 τ 下的 neg/pos，并带上 split / cell
        d = labels_df[["slice_file", col]].copy()
        d = d.merge(runs_map, on="slice_file", how="left", validate="m:1")

        grp_keys = ["vehicle_id","mu_bin","v0_bin","slice_file","split"]
        neg = d[d[col] == 0.0].groupby(grp_keys).size().rename("neg")
        pos = d[d[col] == 1.0].groupby(grp_keys).size().rename("pos")
        rc = neg.to_frame().join(pos, how="outer").fillna(0).reset_index()
        rc["neg"] = rc["neg"].astype(int)
        rc["pos"] = rc["pos"].astype(int)

        # Cal 覆盖（按 cell 汇总）
        cal_mask = rc["split"] == "cal"
        cal_neg_by_cell = rc.loc[cal_mask].groupby(["vehicle_id","mu_bin","v0_bin"])["neg"].sum().to_dict()

        # val 总负样本（按 cell 汇总）——用于 reserve 校验
        val_mask = rc["split"] == "val"
        val_neg_by_cell = rc.loc[val_mask].groupby(["vehicle_id","mu_bin","v0_bin"])["neg"].sum().to_dict()

        # 27 cell（以 runs_map 的车辆集合为准）
        vids = sorted(runs_map["vehicle_id"].unique().tolist())
        all_cells: List[Tuple[str,int,int]] = [(vid, mu, v0) for vid in vids for mu in [0,1,2] for v0 in [0,1,2]]

        deficits = []
        for cell in all_cells:
            cur = int(cal_neg_by_cell.get(cell, 0))
            if cur < n_min_neg:
                deficits.append((cell, n_min_neg - cur))
        deficits.sort(key=lambda x: x[1], reverse=True)

        need_cells = len(deficits)
        total_missing = int(sum(x[1] for x in deficits))
        _log(logger, f"[COVER] 需要修复的 cell 数={need_cells}，Cal 负样本总缺口={total_missing}")

        moved_runs_this_tau = 0
        rng = np.random.default_rng(seed)

        for (vehicle_id, mu_bin, v0_bin), need in deficits:
            need_neg = int(need)
            if need_neg <= 0:
                continue

            # 首选：train/test donor
            cand_tt = rc[
                (rc["vehicle_id"] == vehicle_id) &
                (rc["mu_bin"] == mu_bin) &
                (rc["v0_bin"] == v0_bin) &
                (rc["split"].isin(["train","test"])) &
                (rc["neg"] > 0)
            ].copy()

            donor_used = "train/test"
            cand = cand_tt

            # 回退：val donor（受 allow_val_as_donor 和 reserve_val_neg 约束）
            borrowed_val_neg = 0
            if (cand is None or cand.empty) and allow_val_as_donor:
                allowed_borrow = max(
                    0,
                    int(val_neg_by_cell.get((vehicle_id, mu_bin, v0_bin), 0)) - int(reserve_val_neg)
                )
                if allowed_borrow > 0:
                    cand_val = rc[
                        (rc["vehicle_id"] == vehicle_id) &
                        (rc["mu_bin"] == mu_bin) &
                        (rc["v0_bin"] == v0_bin) &
                        (rc["split"] == "val") &
                        (rc["neg"] > 0)
                    ].copy()
                    if len(cand_val) > 0:
                        _log(logger, f"[FALLBACK] τ={t:.1f}s cell={vehicle_id}|μ{mu_bin}|v{v0_bin} 使用 VAL 作为 donor（train/test 不足，允许借至 {allowed_borrow}）")
                        cand = cand_val
                        donor_used = "val"
                else:
                    _log(logger, f"[FALLBACK] τ={t:.1f}s cell={vehicle_id}|μ{mu_bin}|v{v0_bin} VAL 可借额度=0（reserve_val_neg={reserve_val_neg}），跳过")

            if cand is None or cand.empty:
                _log(logger, f"[COVER] cell={vehicle_id}|μ{mu_bin}|v{v0_bin} 无可用 donor（train/test/val），跳过")
                continue

            # 排序：split 优先（train<test<val）、neg 多优先、pos_rate 低优先、随机打散
            cand["pos_rate"] = cand["pos"] / (cand["pos"] + cand["neg"]).replace(0, np.nan)
            cand["pos_rate"] = cand["pos_rate"].fillna(0.0)
            cand["split_prio"] = cand["split"].map(lambda s: split_prio.get(str(s), 99))
            cand["rand"] = rng.random(len(cand))
            cand.sort_values(by=["split_prio","neg","pos_rate","rand"],
                             ascending=[True, False, True, True], inplace=True)

            # 迁移：以 slice_file 为单位更新 runs_df
            for _, row in cand.iterrows():
                if need_neg <= 0:
                    break
                if moved_per_vehicle[vehicle_id] >= limit_per_vehicle.get(vehicle_id, 0):
                    _log(logger, f"[LIMIT] vehicle={vehicle_id} 达迁移上限 {limit_per_vehicle.get(vehicle_id,0)}，停止该车迁移")
                    break

                sf = str(row["slice_file"])
                row_neg = int(row["neg"])

                # 对 val donor 进行 reserve 校验
                if donor_used == "val" and reserve_val_neg > 0:
                    allowed_borrow = max(
                        0,
                        int(val_neg_by_cell.get((vehicle_id, mu_bin, v0_bin), 0)) - int(reserve_val_neg) - borrowed_val_neg
                    )
                    if row_neg > allowed_borrow:
                        # 不能部分迁移 slice_file，只能跳过这条
                        continue

                mask = (runs_df["slice_file"] == sf)

                cur_splits = runs_df.loc[mask, "split"].unique().tolist()
                if len(cur_splits) == 0:
                    continue
                if all(s in ("cal",) for s in cur_splits):
                    # 已是 cal，无需迁移
                    continue

                from_split = [s for s in cur_splits if s != "cal"]
                from_split = from_split[0] if from_split else cur_splits[0]

                # 执行迁移
                runs_df.loc[mask, "split"] = "cal"
                moved_per_vehicle[vehicle_id] += 1
                moved_runs_this_tau += 1

                moves.append((vehicle_id, sf, int(mu_bin), int(v0_bin), from_split, "cal",
                              f"τ={t:.1f}s mu{mu_bin}/v{v0_bin} {donor_used}->cal", row_neg))

                need_neg -= row_neg
                if donor_used == "val":
                    borrowed_val_neg += row_neg

            if need_neg > 0:
                _log(logger, f"[COVER] cell={vehicle_id}|μ{mu_bin}|v{v0_bin} 仍缺 {need_neg}（donor 不足/受迁移上限或 reserve 约束）")

        _log(logger, f"[event_stratified_split] τ={t:.1f}s :: 本轮迁移 run 数={moved_runs_this_tau}")

    # ---- AFTER 覆盖打印 ----
    runs_map = runs_map_from_runs(runs_df)
    _log(logger, "\n[POS/NEG by (vehicle, split) AFTER (slice_file join)]")
    _ = posneg_and_cal_coverage(labels_df, runs_map, taus, n_min_neg, logger)

    # ---- 迁移清单 & 落盘 ----
    os.makedirs(os.path.dirname(runs_path), exist_ok=True)
    mv = pd.DataFrame(moves, columns=["vehicle_id","slice_file","mu_bin","v0_bin","from","to","reason","neg_contrib"])
    mv_path = os.path.join(os.path.dirname(runs_path), "event_stratified_moves.csv")
    mv.to_csv(mv_path, index=False)
    _log(logger, f"[event_stratified_split] 迁移清单写入 {mv_path} | 总迁移={len(mv)}")

    backup_path = os.path.join(os.path.dirname(runs_path), "runs_splits__pre_event_stratified.csv")
    if not os.path.exists(backup_path):
        runs_df_before.to_csv(backup_path, index=False)
        _log(logger, f"[event_stratified_split] 备份原始 splits → {backup_path}")
    runs_df.to_csv(runs_path, index=False)
    _log(logger, f"[event_stratified_split] 写回覆盖后的 splits → {runs_path}")

    # 展示 vehicle×split 行数（包含重复）
    # ctab = runs_df.pivot_table(index="vehicle_id", columns="split", values="slice_file", aggfunc="count", fill_value=0)
    # _log(logger, "\n[icheck] runs_splits（after write，含重复） vehicle×split counts:")
    # _log(logger, str(ctab))

    return runs_path


# ---------------------- pipeline 入口 ----------------------

def event_stratified_split(cfg: Any = None, logger: Any = None, **kwargs) -> str:
    runs_path         = kwargs.get("runs_path",   "outputs/splits/runs_splits.csv")
    labels_path       = kwargs.get("labels_path", "outputs/labels/slice_labels.parquet")
    mu_edges          = kwargs.get("mu_edges",    [0.2, 0.4, 0.65, 1.0])
    v0_edges          = kwargs.get("v0_edges",    [0.0, 45.0, 90.0, 120.0])
    taus              = kwargs.get("taus",        [0.2, 0.4, 0.8, 1.2])
    n_min_neg         = kwargs.get("n_min_neg",   300)
    max_move          = kwargs.get("max_move_frac", 0.10)
    allow_val_donor   = kwargs.get("allow_val_as_donor", True)
    reserve_val_neg   = kwargs.get("reserve_val_neg", 0)
    seed              = kwargs.get("seed",        2025)

    def _cfg_pick(obj, keys, default):
        try:
            cur = obj
            for k in keys:
                if cur is None: return default
                if isinstance(cur, dict):
                    cur = cur.get(k, None)
                else:
                    cur = getattr(cur, k, None)
            return default if cur is None else cur
        except Exception:
            return default

    if cfg is not None:
        runs_path       = _cfg_pick(cfg, ["paths", "runs_splits"], runs_path)
        labels_path     = _cfg_pick(cfg, ["paths", "slice_labels"], labels_path)
        mu_edges        = _cfg_pick(cfg, ["calibrate", "mu_edges"], mu_edges)
        v0_edges        = _cfg_pick(cfg, ["calibrate", "v0_edges"], v0_edges)
        taus            = _cfg_pick(cfg, ["calibrate", "taus"], taus)
        n_min_neg       = _cfg_pick(cfg, ["event_split", "n_min_neg"], n_min_neg)
        max_move        = _cfg_pick(cfg, ["event_split", "max_move_frac"], max_move)
        allow_val_donor = _cfg_pick(cfg, ["event_split", "allow_val_as_donor"], allow_val_donor)
        reserve_val_neg = _cfg_pick(cfg, ["event_split", "reserve_val_neg"], reserve_val_neg)
        seed            = _cfg_pick(cfg, ["seed"], seed)

    return event_stratified_rewrite(
        runs_path=runs_path,
        labels_path=labels_path,
        mu_edges=mu_edges,
        v0_edges=v0_edges,
        taus=taus,
        n_min_neg=int(n_min_neg),
        max_move_frac=float(max_move),
        allow_val_as_donor=bool(allow_val_donor),
        reserve_val_neg=int(reserve_val_neg),
        seed=int(seed),
        logger=logger,
    )


# ---------------------- CLI ----------------------

def _main():
    parser = argparse.ArgumentParser(description="Rewrite splits with Cal-negative coverage guarantees (slice_file keyed, with VAL fallback).")
    parser.add_argument("--runs", type=str, default="outputs/splits/runs_splits.csv")
    parser.add_argument("--labels", type=str, default="outputs/labels/slice_labels.parquet")
    parser.add_argument("--mu_edges", type=float, nargs="+", default=[0.2, 0.4, 0.65, 1.0])
    parser.add_argument("--v0_edges", type=float, nargs="+", default=[0.0, 45.0, 90.0, 120.0])
    parser.add_argument("--taus", type=float, nargs="+", default=[0.2, 0.4, 0.8, 1.2])
    parser.add_argument("--n_min_neg", type=int, default=300)
    parser.add_argument("--max_move_frac", type=float, default=0.10)
    parser.add_argument("--allow_val_as_donor", action="store_true", help="Allow using VAL as donor when TRAIN/TEST are insufficient.")
    parser.add_argument("--reserve_val_neg", type=int, default=0, help="Minimum negatives to keep in VAL per cell if borrowing from VAL.")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    event_stratified_rewrite(
        runs_path=args.runs,
        labels_path=args.labels,
        mu_edges=args.mu_edges,
        v0_edges=args.v0_edges,
        taus=args.taus,
        n_min_neg=args.n_min_neg,
        max_move_frac=args.max_move_frac,
        allow_val_as_donor=bool(args.allow_val_as_donor),
        reserve_val_neg=int(args.reserve_val_neg),
        seed=args.seed,
        logger=None,
    )

if __name__ == "__main__":
    _main()
