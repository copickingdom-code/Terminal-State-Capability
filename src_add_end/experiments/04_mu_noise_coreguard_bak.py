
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

import inspect, sys
from src_add.utils.grouping import GroupSpec
from utils_end.adaptive_groupspec import build_adaptive_groupspec

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--hazard_col", required=True)
    ap.add_argument("--alpha_run", type=float, default=0.05)
    ap.add_argument("--group", choices=["global","vehicle","vehicle_mu_v0"], default="vehicle_mu_v0")
    ap.add_argument("--mu_bins", nargs="+", type=float, default=[0.2, 0.4, 0.65, 1.0])
    ap.add_argument("--v0_bins", nargs="+", type=float, default=[0, 45, 90, 120])
    ap.add_argument("--nmin", type=int, default=300)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--cal_mode", choices=["clean","noisy"], default="clean")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()

def _call_mu_robustness_sweep(df_cal, df_test, spec, hazard_col, alpha_run, calib_on_clean, debug=True):
    """
    Call src_add.eval.friction_robustness.mu_robustness_sweep with a signature-adaptive wrapper.
    """
    from src_add.eval import friction_robustness as fr
    fn = getattr(fr, "mu_robustness_sweep")
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    if debug:
        print("[DEBUG] mu_robustness_sweep params:", params, file=sys.stderr)

    # Build kwargs only with accepted names
    kwargs = {}
    # spec / grouping
    for cand in ["spec","group_spec","groupspec"]:
        if cand in params: kwargs[cand] = spec; break
    # hazard label column
    for cand in ["hazard_col","label_col","hazard","label","target_col"]:
        if cand in params: kwargs[cand] = hazard_col; break
    # alpha / run-level knob
    for cand in ["alpha_run","alpha","run_alpha","alpha_slice"]:
        if cand in params: kwargs[cand] = alpha_run; break
    # calibration cleanliness flag
    for cand in ["calib_on_clean","calibrate_on_clean","cal_on_clean"]:
        if cand in params: kwargs[cand] = calib_on_clean; break

    if debug:
        print("[DEBUG] mu_robustness_sweep kwargs:", kwargs, file=sys.stderr)

    # Prefer positional for the first two dataframes; pass the rest as kwargs
    try:
        out = fn(df_cal, df_test, **kwargs)
    except TypeError as e:
        # As a fallback, try passing spec positionally if needed
        try:
            out = fn(df_cal, df_test, spec, **{k:v for k,v in kwargs.items() if k not in ["spec","group_spec","groupspec"]})
        except Exception as e2:
            print("[DEBUG] Fallback call also failed:", repr(e2), file=sys.stderr)
            raise
    return out

def main():
    args = parse_args()
    df_cal = pd.read_csv(args.cal)
    df_test = pd.read_csv(args.test)
    spec = build_adaptive_groupspec(GroupSpec, group=args.group, mu_bins=args.mu_bins, v0_bins=args.v0_bins, nmin=args.nmin, debug=args.debug)

    out = _call_mu_robustness_sweep(df_cal=df_cal,
                                    df_test=df_test,
                                    spec=spec,
                                    hazard_col=args.hazard_col,
                                    alpha_run=args.alpha_run,
                                    calib_on_clean=(args.cal_mode=="clean"),
                                    debug=args.debug)

    # Expect a DataFrame; if not, try to coerce
    if hasattr(out, "to_csv"):
        out_df = out
    else:
        try:
            import pandas as _pd
            out_df = _pd.DataFrame(out)
        except Exception:
            raise TypeError("mu_robustness_sweep returned a non-DataFrame result that cannot be coerced. Got type: %s" % type(out))

    Path(os.path.dirname(args.out_csv)).mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print("[mu-robustness] Saved:", args.out_csv)

if __name__ == "__main__":
    main()
