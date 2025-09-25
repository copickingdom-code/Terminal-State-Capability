
#!/usr/bin/env python3
"""
Compute run-level (block conformal) thresholds on calibration data and evaluate
closed-loop KPIs on a Test set using the run-level gate.

Inputs: CSV files with slice-level scores (Cal/Test). Required columns:
    run_id, vehicle_id, mu, v0_kmh, slice_t, score, hazard_col (e.g., hazard_tau_0.8s)

Example:
    python 10_runlevel_calib_and_gate.py \
        --cal scores_cal.csv --test scores_test.csv \
        --hazard_col hazard_tau_0.8s --alpha_run 0.05 \
        --group vehicle_mu_v0 --mu_bins 0.2 0.4 0.65 1.0 --v0_bins 0 45 90 120 \
        --nmin 300 --out_dir ./artifacts

Outputs:
    - thresholds_run.json (run-level thresholds per-group)
    - per_run_metrics.csv
    - summary.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
from pathlib import Path

from ..utils.grouping import GroupSpec
from ..eval.kpi_closedloop import runlevel_pipeline

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True, help="Calibration CSV path")
    ap.add_argument("--test", required=True, help="Test CSV path")
    ap.add_argument("--hazard_col", required=True, help="Hazard column name for the chosen horizon")
    ap.add_argument("--alpha_run", type=float, default=0.05)
    ap.add_argument("--group", choices=["global","vehicle","vehicle_mu_v0"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300)
    ap.add_argument("--out_dir", default="./artifacts")
    return ap.parse_args()

def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    df_cal = pd.read_csv(args.cal)
    df_test = pd.read_csv(args.test)

    spec = GroupSpec(mode=args.group, mu_bins=args.mu_bins, v0_bins_kmh=args.v0_bins, nmin=args.nmin)

    rlt, per_run, summary = runlevel_pipeline(df_cal, df_test, spec, alpha_run=args.alpha_run, hazard_col=args.hazard_col)

    # Save thresholds
    thr_path = os.path.join(args.out_dir, "thresholds_run.json")
    rlt.save(thr_path)
    per_run_path = os.path.join(args.out_dir, "per_run_metrics.csv")
    per_run.to_csv(per_run_path, index=False)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", thr_path, per_run_path)

if __name__ == "__main__":
    main()
