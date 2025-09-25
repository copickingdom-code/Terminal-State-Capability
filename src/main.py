import argparse
from .pipeline import run_pipeline

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--split', action='store_true')
    p.add_argument('--slices', action='store_true')
    p.add_argument('--labels', action='store_true')
    p.add_argument('--event_split', action='store_true')
    p.add_argument('--terminals', action='store_true')
    p.add_argument('--train', action='store_true')
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--closedloop', action='store_true')
    p.add_argument('--baselines', action='store_true')
    p.add_argument('--ablations', action='store_true')
    p.add_argument('--all', action='store_true')
    return p.parse_args()

def main():
    args = parse_args()
    if args.all:
        run_pipeline(all_steps=True)
    else:
        run_pipeline(prepare=args.prepare, split=args.split, slices=args.slices, labels=args.labels,
                     event_split=args.event_split, terminals=args.terminals, train=args.train, calibrate=args.calibrate,
                     evaluate=args.evaluate, closedloop=args.closedloop, baselines=args.baselines, ablations=args.ablations)

if __name__ == '__main__':
    main()
