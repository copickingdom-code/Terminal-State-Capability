#!/usr/bin/env python3
"""
00_export_from_outputs.py  (v5 — robust split join via `slice_file`)

What this does
--------------
Exports the two CSVs expected by `10_runlevel_calib_and_gate` directly from your
existing `outputs/` folder:

  <out_dir>/scores_cal.csv
  <out_dir>/scores_test.csv

This version is hardened for your repository layout:
- Joins **scores + labels** by (slice_key, slice_idx), where slice_key is the
  normalized basename of `slice_file` (or `run_id`) with path + extension removed.
- Pulls **split/vehicle_id/mu/v0_kmh** from `outputs/splits/runs_splits.csv`
  by joining on the SAME slice_key (built from its `slice_file` column).
- Maps common split synonyms (cal/calib/dev/val → 'cal'; test/eval/heldout → 'test').
- GUARANTEES there is a `slice_t` column (creates from slice_idx*dt if needed).
- Helpful diagnostics with `--verbose` and optional `--debug_dir` dump.

Inputs (default paths inside --outputs_dir):
  artifacts/slice_scores.parquet
  labels/slice_labels.parquet
  splits/runs_splits.csv

Usage example (τ = 0.8 s):
  python -m src_add.experiments.00_export_from_outputs \
    --outputs_dir E:\vehicle_capability_v1\outputs \
    --tau 0.8 \
    --out_dir E:\vehicle_capability_v1\outputs\outputs_export \
    --verbose \
    --debug_dir E:\vehicle_capability_v1\outputs\outputs_export\_debug

Dependencies:
  pip install pandas pyarrow  (or `fastparquet` instead of pyarrow)
"""
import argparse
import os, re
from pathlib import Path
import numpy as np
import pandas as pd

CAL_SYNONYMS = {"cal","calib","calibration","val","valid","validation","dev","development"}
TEST_SYNONYMS = {"test","testing","eval","evaluation","heldout","holdout"}

def _read_parquet(path):
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception:
        try:
            return pd.read_parquet(path, engine="fastparquet")
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to read parquet: {path}. Install `pyarrow` or `fastparquet`. Original: {e}")

def _ensure_str(x):
    try:
        return str(x)
    except Exception:
        return ""

def _norm_slice_key(s):
    s = _ensure_str(s)
    if not s:
        return ""
    s = s.replace("\\","/")
    base = s.split("/")[-1]
    # strip extension
    if "." in base:
        base = base.rsplit(".", 1)[0]
    # common suffix cleanup
    base = re.sub(r"(_slices)?$", "", base)
    return base.lower()

def _add_slice_key(df):
    df = df.copy()
    if "slice_file" in df.columns:
        df["slice_key"] = df["slice_file"].apply(_norm_slice_key)
    elif "run_id" in df.columns:
        df["slice_key"] = df["run_id"].apply(_norm_slice_key)
    else:
        # create empty to avoid KeyError; join will fail fast later
        df["slice_key"] = ""
    return df

def _mk_slice_t_from_idx(df, dt=0.1):
    if "slice_idx" in df.columns and "slice_t" not in df.columns:
        df = df.copy()
        df["slice_t"] = df["slice_idx"].astype(float) * dt
    return df

def _mk_slice_idx_from_t(df, dt=0.1):
    if "slice_t" in df.columns and "slice_idx" not in df.columns:
        df = df.copy()
        df["slice_idx"] = np.round(df["slice_t"].astype(float) / dt).astype(int)
    return df

def _unify_time(df, dt=0.1):
    df = df.copy()
    # adopt common aliases
    for alias in ["slice_t_center","t_center","time_s","t"]:
        if alias in df.columns and "slice_t" not in df.columns:
            df = df.rename(columns={alias: "slice_t"})
            break
    df = _mk_slice_t_from_idx(df, dt=dt)
    df = _mk_slice_idx_from_t(df, dt=dt)
    return df

def _detect_score_for_tau(df_scores, tau):
    # long format?
    if "tau" in df_scores.columns and "score" in df_scores.columns:
        sub = df_scores.loc[np.isclose(df_scores["tau"].astype(float), float(tau))].copy()
        return sub.rename(columns={"score":"score"}), "score"
    # wide format: find a 'score' column that mentions tau
    tau_tokens = [f"{float(tau):.1f}", str(tau), str(tau).replace(".","_")]
    score_like = [c for c in df_scores.columns if "score" in c.lower()]
    for c in score_like:
        cl = c.lower()
        if any(tok in cl for tok in tau_tokens) or any((tok+"s") in cl for tok in tau_tokens):
            return df_scores.rename(columns={c:"score"}), "score"
    if len(score_like) == 1:
        c = score_like[0]
        return df_scores.rename(columns={c:"score"}), "score"
    raise KeyError(f"[ERROR] Could not detect a score column for tau={tau}. Score-like columns: {score_like}")

def _detect_hazard_for_tau(df_labels, tau):
    tau_tokens = [f"{float(tau):.1f}", str(tau), str(tau).replace(".","_")]
    hazard_like = [c for c in df_labels.columns if "hazard" in c.lower()]
    for c in hazard_like:
        cl = c.lower()
        if any(tok in cl for tok in tau_tokens) or any((tok+"s") in cl for tok in tau_tokens):
            return c
    if len(hazard_like) == 1:
        return hazard_like[0]
    raise KeyError(f"[ERROR] Could not detect a hazard/label column for tau={tau}. Hazard-like columns: {hazard_like}")

def _standardize_split_values(s):
    s = _ensure_str(s).strip().lower()
    if s in CAL_SYNONYMS:
        return "cal"
    if s in TEST_SYNONYMS:
        return "test"
    return s  # keep as-is; may be normalized later

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", required=True, help="Path to your existing outputs/ directory")
    ap.add_argument("--tau", type=float, required=True, help="Horizon, e.g., 0.8")
    ap.add_argument("--out_dir", default=None, help="Where to write the two CSVs (default: <outputs_dir>/outputs_export)")
    ap.add_argument("--dt", type=float, default=0.1, help="Slice step (sec) to reconstruct time from index when needed")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--debug_dir", default=None, help="Optional directory to dump small diagnostics when debugging")
    args = ap.parse_args()

    outputs_dir = Path(args.outputs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (outputs_dir / "outputs_export")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.debug_dir:
        Path(args.debug_dir).mkdir(parents=True, exist_ok=True)

    scores_path = outputs_dir / "artifacts" / "slice_scores.parquet"
    labels_path = outputs_dir / "labels" / "slice_labels.parquet"
    runs_splits_path = outputs_dir / "splits" / "runs_splits.csv"

    print(f"[INFO] Reading: {scores_path}")
    df_scores_raw = _read_parquet(scores_path)
    print(f"[INFO] Reading: {labels_path}")
    df_labels_raw = _read_parquet(labels_path)
    print(f"[INFO] Reading: {runs_splits_path}")
    df_runs = pd.read_csv(runs_splits_path)

    if args.verbose:
        print("[DBG] scores_raw cols:", list(df_scores_raw.columns))
        print("[DBG] labels_raw cols:", list(df_labels_raw.columns))
        print("[DBG] runs_splits cols:", list(df_runs.columns))

    # Add normalized slice_key everywhere
    for name, df in [("scores", df_scores_raw), ("labels", df_labels_raw), ("runs", df_runs)]:
        if args.verbose:
            pass
        if "slice_file" in df.columns or "run_id" in df.columns:
            if name == "runs" and "slice_file" in df.columns:
                df_runs["slice_key"] = df_runs["slice_file"].apply(_norm_slice_key)
            elif name != "runs":
                if "slice_file" in df.columns:
                    locals()[f"df_{name}_raw"] = df.copy()
                    locals()[f"df_{name}_raw"]["slice_key"] = df["slice_file"].apply(_norm_slice_key)
                elif "run_id" in df.columns:
                    locals()[f"df_{name}_raw"] = df.copy()
                    locals()[f"df_{name}_raw"]["slice_key"] = df["run_id"].apply(_norm_slice_key)

    # Unify time
    df_scores_raw = _unify_time(df_scores_raw, dt=args.dt)
    df_labels_raw = _unify_time(df_labels_raw, dt=args.dt)

    # Detect columns (score/hazard for this tau)
    df_scores_tau, score_col = _detect_score_for_tau(df_scores_raw, args.tau)
    hazard_found = _detect_hazard_for_tau(df_labels_raw, args.tau)
    hazard_canonical = f"hazard_tau_{args.tau}s"
    df_labels_tau = df_labels_raw.rename(columns={hazard_found: hazard_canonical})

    # Ensure time on selected frames
    df_scores_tau = _unify_time(df_scores_tau, dt=args.dt)
    df_labels_tau = _unify_time(df_labels_tau, dt=args.dt)

    # Ensure slice_key exists on the selected frames
    if "slice_key" not in df_scores_tau.columns:
        if "slice_file" in df_scores_tau.columns:
            df_scores_tau["slice_key"] = df_scores_tau["slice_file"].apply(_norm_slice_key)
        elif "run_id" in df_scores_tau.columns:
            df_scores_tau["slice_key"] = df_scores_tau["run_id"].apply(_norm_slice_key)
    if "slice_key" not in df_labels_tau.columns:
        if "slice_file" in df_labels_tau.columns:
            df_labels_tau["slice_key"] = df_labels_tau["slice_file"].apply(_norm_slice_key)
        elif "run_id" in df_labels_tau.columns:
            df_labels_tau["slice_key"] = df_labels_tau["run_id"].apply(_norm_slice_key)

    # Join scores+labels by (slice_key, slice_idx) if possible; else by (slice_key, round(slice_t,4))
    if "slice_idx" in df_scores_tau.columns and "slice_idx" in df_labels_tau.columns:
        join_on = ["slice_key","slice_idx"]
    else:
        df_scores_tau["slice_t_join"] = np.round(df_scores_tau["slice_t"].astype(float), 4)
        df_labels_tau["slice_t_join"] = np.round(df_labels_tau["slice_t"].astype(float), 4)
        join_on = ["slice_key","slice_t_join"]

    keep_scores = ["slice_key", score_col]
    for c in ["slice_idx","slice_t","slice_t_join","vehicle_id","mu","v0_kmh","v0","run_id","slice_file"]:
        if c in df_scores_tau.columns:
            keep_scores.append(c)
    keep_labels = ["slice_key", hazard_canonical]
    for c in ["slice_idx","slice_t","slice_t_join","run_id","slice_file","split","vehicle_id","mu","v0_kmh"]:
        if c in df_labels_tau.columns:
            keep_labels.append(c)

    df_s = df_scores_tau[keep_scores].copy()
    df_l = df_labels_tau[keep_labels].copy()
    df = pd.merge(df_s, df_l, on=join_on, how="inner", suffixes=("","_lab"))

    # Attach split/vehicle_id/mu/v0_kmh from runs_splits by slice_key
    if "slice_key" not in df_runs.columns and "slice_file" in df_runs.columns:
        df_runs["slice_key"] = df_runs["slice_file"].apply(_norm_slice_key)
    cols_runs = [c for c in ["slice_key","vehicle_id","mu","v0_kmh","split"] if c in df_runs.columns]
    if cols_runs:
        df = df.merge(df_runs[cols_runs], on="slice_key", how="left", suffixes=("","_runmap"))
        # prefer runs map for split
        if "split_runmap" in df.columns:
            df["split"] = df["split_runmap"]
        # fill missing id/env fields from runs map
        for c in ["vehicle_id","mu","v0_kmh"]:
            c_rm = c + "_runmap"
            if c in df.columns and c_rm in df.columns:
                df[c] = df[c].fillna(df[c_rm])
            elif c_rm in df.columns and c not in df.columns:
                df[c] = df[c_rm]

    # Standardize names: score, create slice_t if absent
    df = df.rename(columns={score_col:"score"})
    if "slice_t" not in df.columns:
        if "slice_idx" in df.columns:
            df["slice_t"] = df["slice_idx"].astype(float) * args.dt
        elif "slice_t_join" in df.columns:
            df["slice_t"] = df["slice_t_join"].astype(float)
        else:
            raise KeyError("[ERROR] Could not create 'slice_t' from neither slice_idx nor slice_t_join.")

    # Standardize v0_kmh
    if "v0_kmh" not in df.columns and "v0" in df.columns:
        df["v0_kmh"] = df["v0"].astype(float) * 3.6

    # Final id column `run_id`: use slice_key as run_id to avoid path mismatches
    df["run_id"] = df.get("run_id", df["slice_key"])
    if df["run_id"].isna().all():
        df["run_id"] = df["slice_key"]

    # Split mapping
    if "split" in df.columns:
        df["split"] = df["split"].apply(_standardize_split_values)
    else:
        df["split"] = np.nan

    # If no cal/test present, try to infer from runs_splits original values
    if not (df["split"].isin(["cal","test"]).any()):
        # Try raw runs_splits split values
        if "split" in df_runs.columns:
            raw_map = df_runs[["slice_key","split"]].copy()
            raw_map["split_std"] = raw_map["split"].apply(_standardize_split_values)
            # join to df
            df = df.drop(columns=["split"])
            df = df.merge(raw_map[["slice_key","split_std"]].rename(columns={"split_std":"split"}),
                          on="slice_key", how="left")
        # After attempt, still none? fallback by top categories
        if not (df["split"].isin(["cal","test"]).any()):
            vc = df["split"].astype(str).value_counts()
            if len(vc.index) >= 2:
                # pick top-2 as cal/test deterministically
                top_vals = list(vc.index[:2])
                df["split"] = df["split"].astype(str).map({top_vals[0]: "cal", top_vals[1]: "test"})
                print(f"[WARN] cal/test mapped by top-2 split values: {top_vals} -> cal/test")
            else:
                # last resort: everything to cal
                df["split"] = "cal"
                print("[WARN] Only one split value observed; assigning all rows to 'cal'.")

    # Diagnostics before saving
    if args.verbose:
        vc = df["split"].astype(str).value_counts().to_dict()
        print("[DBG] Final split value counts:", vc)

    # Minimal required columns
    min_cols = ["run_id","slice_t","score",hazard_canonical]
    for c in ["vehicle_id","mu","v0_kmh"]:
        if c in df.columns:
            min_cols.append(c)

    # Save
    cal = df.loc[df["split"]=="cal", min_cols].copy()
    test = df.loc[df["split"]=="test", min_cols].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    cal_out = out_dir / "scores_cal.csv"
    test_out = out_dir / "scores_test.csv"
    cal.to_csv(cal_out, index=False)
    test.to_csv(test_out, index=False)

    print(f"[OK] Exported:\n   {cal_out} (rows={len(cal)})\n   {test_out} (rows={len(test)})")
    print(f"[INFO] Joined on: {join_on}")
    print(f"[INFO] Hazard column standardized to: {hazard_canonical}")
    print(f"[INFO] CSV columns: {min_cols}")

    # Optional debug dump
    if args.debug_dir:
        Path(args.debug_dir).mkdir(parents=True, exist_ok=True)
        try:
            df_scores_raw.head(50).to_csv(Path(args.debug_dir)/"scores_raw_head.csv", index=False)
            df_labels_raw.head(50).to_csv(Path(args.debug_dir)/"labels_raw_head.csv", index=False)
            df_runs.head(50).to_csv(Path(args.debug_dir)/"runs_splits_head.csv", index=False)
            df.head(200).to_csv(Path(args.debug_dir)/"joined_head.csv", index=False)
            with open(Path(args.debug_dir)/"diagnostics.txt","w",encoding="utf-8") as f:
                f.write("join_on: %s\n" % str(join_on))
                f.write("min_cols: %s\n" % str(min_cols))
                f.write("split_counts: %s\n" % str(df['split'].astype(str).value_counts().to_dict()))
        except Exception as e:
            print("[WARN] Could not write debug dump:", e)

if __name__ == "__main__":
    main()
