import yaml, os, sys, json, time, traceback
from pathlib import Path
from .steps.prepare_pars import prepare_pars
from .steps.split_data import make_splits
from .steps.build_slices import build_slices
from .steps.label_events import label_events_and_save
from .steps.event_stratified_split import event_stratified_split  
from .steps.build_terminals import build_terminals
from .steps.train_models import train_models
from .steps.calibrate import calibrate_models
from .steps.evaluate import evaluate_all
from .steps.run_baselines import run_baselines
from .steps.run_ablations import run_ablations
from .steps.closed_loop import run_closed_loop


def run_pipeline(prepare=False, split=False, slices=False, labels=False, terminals=False, event_split=False,
                 train=False, calibrate=False, evaluate=False, closedloop=False, baselines=False, ablations=False,
                 all_steps=False):
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(open(root / 'config' / 'config.yaml', 'r', encoding='utf-8'))
    data_root = Path(cfg['data_root'])
    out_root = Path(cfg['outputs_root'])
    out_root.mkdir(parents=True, exist_ok=True)
    logs = out_root / 'logs'
    logs.mkdir(exist_ok=True)

    def log(msg):
        print(msg);
        sys.stdout.flush()
        with open(logs / 'pipeline.log', 'a', encoding='utf-8') as f: f.write(msg + '\n')

    try:
        if all_steps or prepare:
            log('[1/11] Prepare: parse par files → vehicle_params.yaml')
            prepare_pars(root, cfg)

        if all_steps or split:
            log('[2/11] Split: creating Train/Val/Cal/Test splits (temporary)')
            make_splits(root, cfg)
        if all_steps or slices:
            log('[3/11] Slices: building past-only slice features')
            build_slices(root, cfg)
        if all_steps or labels:
            log('[4/11] Labels: Route-B-Lag event detection & labels')
            label_events_and_save(root, cfg)

        if all_steps or event_split:
            log('[5/11] Event-stratified split: rewrite splits using first labels')
            event_stratified_split(root, cfg)

            log('[6/11] Labels (pass#2, FINAL): re-label with new Train for γ_r')
            label_events_and_save(root, cfg)

        if all_steps or terminals:
            log('[7/11] Terminals: building terminal vectors z_T')
            build_terminals(root, cfg)
        if all_steps or train:
            log('[8/11] Train: XGBoost monotone GBDT (slice & terminal)')
            train_models(root, cfg)
        if all_steps or calibrate:
            log('[9/11] Calibrate: split-conformal (global & Mondrian)')
            calibrate_models(root, cfg)
        if all_steps or evaluate:
            log('[10/11] Evaluate: metrics, plots, Core/Guard, robustness')
            evaluate_all(root, cfg)
        if all_steps or closedloop:
            log('[11/11] Closed-loop: minimal gating with AEB replacement')
            run_closed_loop(root, cfg)
        log('Pipeline finished.')
    except Exception as e:
        log('Pipeline failed: ' + repr(e))
        traceback.print_exc()
        raise
