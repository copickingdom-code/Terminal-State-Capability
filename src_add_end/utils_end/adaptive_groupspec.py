
import inspect, sys
def build_adaptive_groupspec(GroupSpec, *, group, mu_bins, v0_bins, nmin, debug=True):
    sig = inspect.signature(GroupSpec)
    params = list(sig.parameters.keys())
    if debug:
        print("[DEBUG] GroupSpec.__init__ params:", params, file=sys.stderr)
    kw = {}
    mode_key = None
    for cand in ["mode","group_mode","grouping","group","group_name"]:
        if cand in params: kw[cand]=group; mode_key=cand; break
    mu_key = None
    for cand in ["mu_bins","mu_edges","bins_mu","mu_bin_edges","bins_mu_edges","mu_edges_u"]:
        if cand in params: kw[cand]=mu_bins; mu_key=cand; break
    v0_key = None
    for cand in ["v0_bins","v0_bins_kmh","speed_bins","v0_edges","v0_kmh_bins","v0_bin_edges_kmh","bins_v0_kmh","bins_v0"]:
        if cand in params: kw[cand]=v0_bins; v0_key=cand; break
    nmin_key = None
    for cand in ["nmin","min_count","min_negatives","min_cal_neg","nmin_cal_neg"]:
        if cand in params: kw[cand]=nmin; nmin_key=cand; break
    if debug:
        print(f"[DEBUG] build_adaptive_groupspec -> mode:{mode_key}, mu_bins:{mu_key}, v0_bins:{v0_key}, nmin:{nmin_key}", file=sys.stderr)
        print(f"[DEBUG] kwargs -> {kw}", file=sys.stderr)
    return GroupSpec(**kw)
