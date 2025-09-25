
"""
Grouping and smoothing utilities for global/Mondrian calibration.
Implements:
- group key construction (global / vehicle / vehicle x mu-bin x v0-bin)
- cumulative-maximum smoothing across mu bins
- hierarchical back-off (vehicle_mu_v0 -> vehicle -> global)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class GroupSpec:
    mode: str  # "global", "vehicle", "vehicle_mu_v0"
    mu_bins: List[float]
    v0_bins_kmh: List[float]
    nmin: int = 300  # min negatives/safe support for per-group threshold
    hierarchy: Tuple[str, ...] = ("vehicle_mu_v0", "vehicle", "global")

def bin_index(val: float, bins: List[float]) -> int:
    """
    Return the index of the right-closed bin for val given bin edges.
    bins must be increasing. We use np.digitize with right=False -> left-open, right-closed.
    """
    edges = np.asarray(bins, dtype=float)
    if np.any(np.diff(edges) < 0):
        raise ValueError("bins must be nondecreasing")
    # clip to within [min, max]
    if val <= edges[0]:
        return 0
    if val >= edges[-1]:
        return len(edges) - 1
    # find bin index so that edges[i] <= val < edges[i+1]
    return int(np.digitize(val, edges, right=False) - 1)

def group_key(row: pd.Series, spec: GroupSpec) -> Tuple:
    mode = spec.mode
    if mode == "global":
        return ("global",)
    elif mode == "vehicle":
        return ("vehicle", row["vehicle_id"])
    elif mode == "vehicle_mu_v0":
        mu_bin = bin_index(float(row["mu"]), spec.mu_bins)
        v0_bin = bin_index(float(row["v0_kmh"]), spec.v0_bins_kmh)
        return ("vehicle_mu_v0", row["vehicle_id"], mu_bin, v0_bin)
    else:
        raise ValueError(f"Unknown GroupSpec.mode={mode}")

def group_key_to_parent(gk: Tuple, spec: GroupSpec) -> Optional[Tuple]:
    """
    One-step parent for hierarchical back-off.
    """
    if gk == ("global",):
        return None
    if gk[0] == "vehicle_mu_v0":
        return ("vehicle", gk[1])
    if gk[0] == "vehicle":
        return ("global",)
    return None

def cumulative_max_over_mu(thresholds: Dict[Tuple, float], spec: GroupSpec) -> Dict[Tuple, float]:
    """
    For "vehicle_mu_v0" groups, enforce monotonic nondecreasing thresholds as mu increases via
    cumulative maximum along the mu-bin axis within each (vehicle, v0_bin).
    """
    if not thresholds:
        return thresholds
    if spec.mode != "vehicle_mu_v0":
        return thresholds

    # Collect keys grouped by (vehicle_id, v0_bin)
    keys = [k for k in thresholds.keys() if k[0] == "vehicle_mu_v0"]
    by_pair = {}
    for k in keys:
        _, veh, mu_bin, v0_bin = k
        by_pair.setdefault((veh, v0_bin), []).append(k)

    smoothed = dict(thresholds)  # copy
    for (veh, v0b), gkeys in by_pair.items():
        # sort by mu_bin increasing
        gkeys_sorted = sorted(gkeys, key=lambda k: k[2])
        running = -np.inf
        for k in gkeys_sorted:
            t = thresholds[k]
            if t is None:
                continue
            running = max(running, t)
            smoothed[k] = running
    return smoothed

def hierarchical_backoff_fill(thresholds: Dict[Tuple, Optional[float]], spec: GroupSpec, default_global: Optional[float]=None) -> Dict[Tuple, float]:
    """
    Fill None thresholds by walking up the hierarchy to a parent that has a value.
    If even the global is None, use default_global or raise.
    """
    out = dict(thresholds)
    # ensure global exists
    if ("global",) not in out or out[("global",)] is None:
        if default_global is None:
            # fallback: median of all available thresholds
            avail = [v for v in out.values() if v is not None]
            if len(avail) == 0:
                raise ValueError("No available threshold to back off to.")
            default_global = sorted(avail)[len(avail)//2]
        out[("global",)] = default_global

    # perform BFS backoff until all filled
    changed = True
    while changed:
        changed = False
        for k, v in list(out.items()):
            if v is not None:
                continue
            parent = group_key_to_parent(k, spec)
            if parent is None:
                out[k] = out[("global",)]
                changed = True
            elif parent in out and out[parent] is not None:
                out[k] = out[parent]
                changed = True
    # if any remain None, set to global
    for k, v in list(out.items()):
        if v is None:
            out[k] = out[("global",)]
    return out
