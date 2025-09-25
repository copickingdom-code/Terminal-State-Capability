
# src_add — Add-on modules for run-level conformal gating & robustness

This folder contains **drop-in modules** to extend your current pipeline with:
- **Run-level (block) conformal** thresholds and **closed-loop gating**;
- **μ robustness** experiments (noise / bias / lag / missing + degradation);
- **Baselines**: physics envelope / non-monotone GBDT / short sequence head;
- **Ablations**: across-μ smoothing on/off;
- **Experiment scripts** to generate artifacts (thresholds, per-run KPIs, summaries).

It is self-contained and model-agnostic: it consumes **slice-level scores** you already compute.

---

## 1) Minimal input schema (CSV)

All scripts expect two CSVs for each horizon τ — one for **Cal** and one for **Test** —
with at least the following columns:

| column       | type   | description |
|--------------|--------|-------------|
| `run_id`     | str    | unique run identifier |
| `vehicle_id` | str    | vehicle/platform id |
| `mu`         | float  | road friction estimate (unitless) |
| `v0_kmh`     | float  | initial speed in km/h (or stable proxy per run) |
| `slice_t`    | float  | time stamp for the slice center in seconds |
| `score`      | float  | **hazard score** for the chosen horizon τ (from your model or a baseline) |
| `hazard_tau_*` | int (0/1) | label column for the horizon τ (used for early-warning/lead-time) |

You can name the hazard column arbitrarily and pass its name via `--hazard_col`.

> The **run-level threshold** *does not* depend on the slice-level α; it is obtained by
> taking the **(1 − α_run)** **upper empirical quantile** of the **max slice score per safe run**
> (Algorithm 2; Sec. IV‑G).

## 2) Quick start

**Run-level calibration + gating (per τ):**
```bash
python -m src_add.experiments.10_runlevel_calib_and_gate \
  --cal path/to/scores_cal.csv \
  --test path/to/scores_test.csv \
  --hazard_col hazard_tau_0.8s \
  --alpha_run 0.05 \
  --group vehicle_mu_v0 --mu_bins 0.2 0.4 0.65 1.0 --v0_bins 0 45 90 120 \
  --nmin 300 --out_dir ./artifacts
```

Outputs:
- `thresholds_run.json` (per-group run-level thresholds)
- `per_run_metrics.csv` (alarmed / early warning / lead time per run)
- `summary.json` (false-alarm rate, early warning rate, mean lead time + 95% CI)

**μ robustness sweep:**
```bash
python -m src_add.experiments.20_mu_robustness_sweep \
  --cal path/to/scores_cal.csv \
  --test path/to/scores_test.csv \
  --hazard_col hazard_tau_0.8s \
  --out_csv ./artifacts/mu_robustness.csv
```

**Baselines & ablations (expects precomputed `<model>_{cal,test}.csv`):**
```bash
python -m src_add.experiments.30_baselines_and_ablation \
  --in_dir ./scores_by_model \
  --hazard_col hazard_tau_0.8s \
  --out_csv ./artifacts/baselines_summary.csv
```

**Alpha_run sweep & multi-horizon planning curves:**
```bash
python -m src_add.experiments.40_closedloop_details \
  --hazard_col_tpl hazard_tau_{tau}s \
  --cal_tpl ./scores_cal_tau{tau}.csv \
  --test_tpl ./scores_test_tau{tau}.csv \
  --out_csv ./artifacts/alpha_sweep.csv
```

## 3) What’s inside

- `calibration/run_block_conformal.py` — computes **run-level thresholds** (global / vehicle / vehicle×μ×v0);
  supports **across‑μ cumulative‑max smoothing** and **hierarchical back-off**.
- `planner_gate/gate_runlevel.py` — streaming-friendly **run-level gating**;
  computes per-run **false alarms**, **early warnings**, and **lead times**.
- `eval/metrics.py` — KPI aggregations with Wilson 95% CI.
- `eval/friction_robustness.py` — μ noise/bias/lag/missing; "calib clean/test noisy" vs "calib noisy/test noisy".
- `baselines/` — envelope physics baseline; non-monotone XGBoost; short sequence head via sklearn MLP.
- `eval/ablation.py` — toggle across‑μ smoothing at the run level.
- `experiments/` — ready-to-run scripts (see above).
- `utils/` — grouping spec (Mondrian cells), upper empirical quantiles (Quantile^↑).

## 4) Drop-in integration

1. Put this `src_add/` folder at the repo root next to your existing code.
2. Ensure your pipeline can export **slice-level scores** into the CSV schema above (Cal/Test).
3. Call the scripts or import the modules:
   ```python
   from src_add.utils.grouping import GroupSpec
   from src_add.eval.kpi_closedloop import runlevel_pipeline
   rlt, per_run, summary = runlevel_pipeline(df_cal, df_test,
                                             GroupSpec(mode="vehicle_mu_v0",
                                                       mu_bins=[0.2,0.4,0.65,1.0],
                                                       v0_bins_kmh=[0,45,90,120],
                                                       nmin=300),
                                             alpha_run=0.05,
                                             hazard_col="hazard_tau_0.8s")
   ```

## 5) Notes & assumptions

- The **run-level calibration** follows the paper's **Algorithm 2** (block conformal on safe runs), and
  the **across‑μ smoothing** is conservative (cannot increase FPR). Grouping back-off is applied when
  a cell has insufficient support (e.g., `nmin=300`).
- This add-on is **model-agnostic** and focuses on the missing pieces flagged in the review:
  run-level gating, μ robustness, baselines/ablations, and transparent per-group stats.
- Dependencies (install as needed): `numpy`, `pandas`, `scikit-learn` (seq head only), `xgboost` (XGB baselines), `pyyaml` (if you read configs).

## 6) License
MIT (for this folder). Adapt freely within your project.
