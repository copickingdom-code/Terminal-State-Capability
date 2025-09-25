
#!/usr/bin/env python3
"""
Closed-loop details:
  - Sweep alpha_run (1% -> 10%) and plot/record FPR, early-warning, lead-time
  - Multi-horizon fusion via OR/AND with Bonferroni allocation
This script writes a CSV; you can plot with your own tooling.

Inputs: multiple CSVs per horizon with slice-level scores for Cal/Test.
We expect file names like scores_cal_tau0.8.csv, scores_test_tau0.8.csv etc.
"""
import argparse, os, json
import numpy as np
import pandas as pd
from pathlib import Path

from ..utils.grouping import GroupSpec
from ..eval.kpi_closedloop import runlevel_pipeline

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard_col_tpl", required=True, help="Template like 'hazard_tau_{tau}s'")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.2, 0.4, 0.8, 1.2])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--cal_tpl", required=True, help="Cal path template with {tau}, e.g., ./scores_cal_tau{tau}.csv")
    ap.add_argument("--test_tpl", required=True, help="Test path template with {tau}")
    ap.add_argument("--group", choices=["global","vehicle","vehicle_mu_v0"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300)
    ap.add_argument("--out_csv", default="./artifacts/alpha_sweep.csv")
    return ap.parse_args()

def main():
    args = parse_args()
    spec = GroupSpec(mode=args.group, mu_bins=args.mu_bins, v0_bins_kmh=args.v0_bins, nmin=args.nmin)
    rows = []
    for tau in args.taus:
        hazard_col = args.hazard_col_tpl.format(tau=tau)
        cal_path = args.cal_tpl.format(tau=tau)
        test_path = args.test_tpl.format(tau=tau)
        if not (os.path.exists(cal_path) and os.path.exists(test_path)):
            print(f"[WARN] Missing files for tau={tau}: {cal_path}, {test_path}")
            continue
        df_cal = pd.read_csv(cal_path)
        df_test = pd.read_csv(test_path)
        for a in args.alphas:
            _, per_run, summary = runlevel_pipeline(df_cal, df_test, spec, alpha_run=a, hazard_col=hazard_col)
            row = dict(tau=tau, alpha_run=a)
            row.update(summary)
            rows.append(row)
    out = pd.DataFrame(rows)
    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print("Saved:", args.out_csv)

if __name__ == "__main__":
    main()
