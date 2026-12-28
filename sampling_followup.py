"""Seven-chart follow-up to the separate 46527 sampling control.

Inputs are 128-square origin-aligned cores with full raw context. The
positive class and the predictions must use the same published grid.
Charts, groups, cores and neighboring pixels can be dependent.
"""
from collections import Counter
import math

import numpy as np

from sampling_metrics import measures
from windows import require

MODES = ("native","smooth","antialias")
PAIRS = (("smooth","native"),("antialias","native"),("antialias","smooth"))
PRIMARY = "smooth-native"


def difference(before, after):
    """Report signed changes. A single-class AP or AUC is undefined."""
    return {k:(None if before[k] is None or after[k] is None else after[k]-before[k])
            for k in ("ap","auc","tp","fp")}


def summary(labels, modes, indices):
    """Pool scores within one chart region only."""
    indices = np.asarray(indices,dtype=np.intp)
    if not len(indices):
        return None
    y = labels[indices]
    rows = {k:measures(y,modes[k][indices]) for k in MODES}
    return dict(cores=len(indices),scores=rows,
                change={a+"-"+b:difference(rows[b],rows[a]) for a,b in PAIRS})


def effect(item, metric="ap", pair=PRIMARY):
    return item["change"][pair][metric] if item is not None else None


def direction(d):
    return ("undefined" if d is None else "higher" if d>0 else "lower" if d<0 else "tied")


def tally(values):
    counts = Counter(direction(n) for n in values)
    return {k:counts[k] for k in ("higher","lower","tied","undefined")}


def mean(values):
    usable = [v for v in values if v is not None]
    return math.fsum(usable)/len(usable) if usable else None


def verify(inputs):
    required = {"origin","group","labels","include","strict",*MODES}
    require(set(inputs)==required, "Missing or extra fields")
    xy,g,y = (inputs[k] for k in ("origin","group","labels"))
    n = len(xy)
    require(n and xy.shape==g.shape==(n,2) and xy.dtype.kind in "iu" and g.dtype.kind in "iu"
            and np.all(xy>=0) and np.all(xy%128==0) and len(set(map(tuple,xy)))==n
            and np.array_equal(g,xy//512*512), "Unexpected core or group origin")
    require(y.shape==(n,128,128) and y.dtype==bool, "Expected binary target cores")
    for mode in MODES:
        f = inputs[mode]
        require(f.shape==y.shape and f.dtype==np.float32 and np.isfinite(f).all()
                and 0<=f.min()<=f.max()<=1, "Expected full finite support")
    for name in ("include","strict"):
        require(inputs[name].shape==(n,) and inputs[name].dtype==bool,
                "Core selection must be a Boolean vector")
    # Verified CT coverage is complete even in the outer 640-square check.
    # Refuse to silently change populations on another set of inputs.
    require(inputs["include"].all(), "Unexpected incomplete raw support")


def chart(inputs):
    verify(inputs)
    xy,g,y = (inputs[k] for k in ("origin","group","labels"))
    modes = {k:inputs[k] for k in MODES}
    all_ids = np.arange(len(y))
    def calc(ids):
        return summary(y,modes,ids)
    def region(ids):
        pooled = calc(ids)
        if pooled is None:
            return dict(pooled=None,groups=0,cores=0,pixel_count=0)
        return dict(pooled=pooled,groups=len(set(map(tuple,g[ids]))),cores=len(ids),
                    pixel_count=int(y[ids].size),
                    per_core={a+"-"+b:tally(effect(cores[i]["pooled"],pair=a+"-"+b) for i in ids)
                              for a,b in PAIRS})
    cores = [dict(origin=xy[i].tolist(),group=g[i].tolist(),validation640=bool(inputs["strict"][i]),
                  pooled=calc([i])) for i in all_ids]
    groups = []
    for group in np.unique(g,axis=0):
        use = (g==group).all(axis=1)
        groups.append(dict(start=group.tolist(),within=calc(all_ids[use]),omit=calc(all_ids[~use])))
    return dict(primary=region(all_ids),validation640=region(all_ids[inputs["strict"]]),
                cores=cores,groups=groups,
                within_groups=tally(effect(a["within"]) for a in groups),
                omit_groups=tally(effect(a["omit"]) for a in groups))


def contrasts(changes):
    """Equal chart weighting, leaving each one out in turn."""
    scrolls = sorted(set(k.split("-")[0] for k in changes))
    by_scroll = {s:mean(v for k,v in changes.items() if k.split("-")[0]==s) for s in scrolls}
    omit = {k:mean(v for j,v in changes.items() if j!=k) for k in changes}
    return dict(mean=mean(changes.values()),defined=sum(v is not None for v in changes.values()),
                chart=changes,by_scroll=by_scroll,omit_chart=omit,
                directions={z:[k for k,v in changes.items() if direction(v)==z]
                            for z in ("higher","lower","tied","undefined")})


def aggregate(charts):
    def compare(scope,pair,metric):
        changes = {k:effect(c[scope]["pooled"],metric,pair) for k,c in charts.items()}
        return contrasts(changes)
    stats = {scope:{a+"-"+b:{m:compare(scope,a+"-"+b,m) for m in ("ap","auc")}
                    for a,b in PAIRS} for scope in ("primary","validation640")}
    ap = stats["primary"][PRIMARY]["ap"]
    def positive(d):
        return d is not None and d>0
    both = set(ap["by_scroll"])=={"0139","1667"} and all(map(positive,ap["by_scroll"].values()))
    every = bool(ap["omit_chart"]) and all(map(positive,ap["omit_chart"].values()))
    sensitivity = []
    for name,rows in charts.items():
        others = [v for k,v in ap["chart"].items() if k!=name]
        for group in rows["groups"]:
            value = effect(group["omit"])
            sensitivity.append(dict(chart=name,removed=group["start"],remaining_delta=value,
                                    overall_mean=mean([*others,value])))
    return dict(comparisons=stats,leave_one_group_out=sensitivity,
                counts_omit_group=tally(a["overall_mean"] for a in sensitivity),
                sign_check=dict(both_scroll_means_positive=both,every_omit_chart_positive=every,
                                meets_rule=both and every))


def evaluate(order, load):
    names = list(order)
    require(len(names)==len(set(names))==7, "Expected all seven charts")
    results = {name:chart(load(name)) for name in names}
    return dict(charts=results,summary=aggregate(results))
