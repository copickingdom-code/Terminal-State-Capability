
import os, sys, argparse, json
import pandas as pd
from pathlib import Path

THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
SRC_ADD_END_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in [REPO_ROOT, SRC_ADD_END_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

def _select_and_alias_columns(df, hazard_col, debug=True):
    cand = ["slice_t", "slice_t_center", "t_center_s", "t_center"]
    use = None
    for c in cand:
        if c in df.columns:
            use = c; break
    if use is None:
        raise KeyError(f"Cannot find slice time column among {cand}. Available: {list(df.columns)[:50]}")
    if use != "slice_t":
        df = df.rename(columns={use: "slice_t"})
    need = ["run_id","slice_t","vehicle_id","mu","v0_kmh", hazard_col]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns {missing} in dataframe; got {list(df.columns)[:50]}")
    if debug:
        print("[DEBUG] Using columns:", need, file=sys.stderr)
        print("[DEBUG] Head (first 3 rows):", df[need].head(3).to_dict(orient="records"), file=sys.stderr)
    return df[need]

from src_add.utils.grouping import GroupSpec
from src_add.calibration.run_block_conformal import fit_runlevel_thresholds
from src_add.planner_gate.gate_runlevel import gate_runs
from src_add.eval.metrics import summarize_runlevel_kpis
from utils_end.adaptive_groupspec import build_adaptive_groupspec

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hazard_col", required=True)
    ap.add_argument("--alpha_run", type=float, default=0.05)
    ap.add_argument("--group", choices=["vehicle_mu_v0","vehicle","global"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    df_cal = pd.read_csv(args.cal)
    df_test = pd.read_csv(args.test)

    vehicles = sorted(df_test["vehicle_id"].unique().tolist())
    rows = []
    for vid in vehicles:
        cal_sub = df_cal[df_cal["vehicle_id"] != vid].copy()
        spec = build_adaptive_groupspec(GroupSpec, group=args.group, mu_bins=args.mu_bins, v0_bins=args.v0_bins, nmin=args.nmin, debug=args.debug)
        rlt = fit_runlevel_thresholds(cal_sub, spec=spec, alpha_run=args.alpha_run, hazard_col=args.hazard_col, smooth_across_mu=True)
        test_sub = df_test[df_test["vehicle_id"] == vid].copy()
        per_run = gate_runs(test_sub, thresholds=rlt.thresholds, spec=spec, hazard_col=args.hazard_col)
        summary = summarize_runlevel_kpis(per_run)
        rows.append({"left_out_vehicle": vid, **summary})
    out = pd.DataFrame(rows)
    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print("[LOVO] Saved:", args.out_csv)

if __name__ == "__main__":
    main()
