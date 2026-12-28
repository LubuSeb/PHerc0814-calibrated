"""Recalculate the separate fixed-grid control on PHerc0814 surface 46527.

The annotated control is a different chart and may have been used for training.
Use the results to assess model sensitivity to sampling on this chart only.
"""
import numpy as np


def measures(target, prediction):
    """Average precision at distinct thresholds and pair-count AUROC."""
    truth, p = np.asarray(target), np.asarray(prediction)
    if (truth.dtype != bool or p.dtype.kind != "f" or truth.shape != p.shape or not truth.size
            or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
        raise ValueError("Expected matched binary targets and finite probabilities")
    p, truth = p.ravel(), truth.ravel()
    n = len(p)
    pos = int(truth.sum())
    neg = n - pos
    above = p >= 0.5
    tp = int((truth & above).sum())
    fp = int(above.sum()) - tp
    out = dict(n=n, positives=pos, prevalence=pos/n, tp=tp, fp=fp, fn=pos-tp, tn=neg-fp,
               ap=None, auc=None)
    if not (pos and neg):
        return out
    idx = np.argsort(p, kind="stable")[::-1]
    # Group ties, so a group receives the precision after all its points enter.
    sorted_p = p[idx]
    end = np.r_[np.flatnonzero(sorted_p[:-1] != sorted_p[1:]),n-1]
    count = end + 1
    total_true = np.cumsum(truth[idx], dtype=np.int64)[end]
    group_hits = np.diff(total_true, prepend=0)
    total_false = count - total_true
    tied_false = np.diff(total_false, prepend=0)
    out["ap"] = float(np.dot(group_hits, total_true/count)/pos)
    # Twice the number of positive-negative pairs ordered correctly, plus tied pairs.
    pairs = int(np.dot(group_hits, 2*(neg-total_false) + tied_false))
    out["auc"] = pairs/(2*pos*neg)
    return out


def compare(rows):
    a, b = rows["fresh"], rows["cubic"]
    return {m:(a[m] - b[m] if a[m] is not None and b[m] is not None else None)
            for m in ("ap","auc")}


def check_inputs(origins, groups, labels, modes):
    xy = np.asarray(origins)
    if (xy.ndim != 2 or xy.shape[1] != 2 or xy.dtype.kind not in "iu" or not len(xy)
            or np.any(xy < 0) or np.any(xy % 128)):
        raise ValueError("Invalid origin coordinates")
    index = {tuple(map(int,p)):i for i,p in enumerate(xy)}
    if len(index) != len(xy):
        raise ValueError("Duplicate core")
    expected = {"primary","spaced","broad","strict"}
    if set(groups) != expected or not {"fresh","cubic"} <= set(modes):
        raise ValueError("Missing or unexpected comparisons")
    rows = {}
    for key,points in groups.items():
        pxy = np.asarray(points)
        if pxy.ndim != 2 or pxy.shape[1] != 2 or pxy.dtype.kind not in "iu" or not len(pxy):
            raise ValueError("Expected nonempty integer coordinates")
        ids = [index.get(tuple(p)) for p in pxy]
        if None in ids or len(ids) != len(set(ids)):
            raise ValueError("Unknown or duplicate location")
        rows[key] = np.asarray(ids)
    if (len(rows["broad"]) != len(xy) or
            not set(rows["primary"]) <= set(rows["strict"]) or
            not set(rows["spaced"]) <= set(rows["strict"])):
        raise ValueError("Inconsistent memberships")
    expected_shape = (len(xy),128,128)
    if labels.shape != expected_shape or labels.dtype != bool:
        raise ValueError("Expected one 128-square binary target per core")
    for mode,d in modes.items():
        p,s = d["score"],d["support"]
        if (p.shape != expected_shape or s.shape != expected_shape or p.dtype != np.float32
                or s.dtype != bool or not np.array_equal(d["origin"],xy)
                or np.any(p[~s] != 0) or not np.isfinite(p).all() or p.min()<0 or p.max()>1):
            raise ValueError(f"{mode} has invalid support, values or coordinates")
        missing = d["missing_input"]
        if (missing.shape != (len(xy),) or missing.dtype.kind not in "iu" or (missing<0).any()
                or (missing>384*384).any() or np.any(missing < (~s).sum(axis=(1,2)))):
            raise ValueError(f"{mode} has invalid missing-CT counts")
    return xy,rows


def calculate(origins, groups, labels, modes):
    xy,indices = check_inputs(origins,groups,labels,modes)
    main = ["fresh","cubic"]
    p = {k:d["score"] for k,d in modes.items()}
    supports = {k:d["support"] for k,d in modes.items()}
    blocks = xy//512
    both = supports["fresh"] & supports["cubic"]
    shared = np.logical_and.reduce(list(supports.values()))

    complete = {k:d["missing_input"] == 0 for k,d in modes.items()}
    joined = np.logical_and.reduce(list(complete.values()))

    def read(ids, names, mask):
        target = labels[ids][mask[ids]]
        if not target.size:
            return dict(n=0)
        rows = {k:measures(target,p[k][ids][mask[ids]]) for k in names}
        out = dict(n=int(target.size),results=rows)
        if set(main) <= set(names):
            out["delta"] = compare(rows)
        return out

    def leave(ids):
        out = {}
        for by,bx in np.unique(blocks[ids],axis=0):
            keep = np.any(blocks[ids] != [by,bx],axis=1)
            key = f"{by},{bx}"
            out[key] = read(ids[keep],main,both)
        return out

    def tally(ids,cores):
        changes = [cores[j].get("delta",{}).get("ap") for j in ids]
        defined = [c for c in changes if c is not None]
        return dict(positive=sum(v>0 for v in defined),negative=sum(v<0 for v in defined),
                    ties=sum(v==0 for v in defined),undefined=len(changes)-len(defined),
                    mean=float(np.mean(defined)) if defined else None)

    def coverage(ids):
        return {k:dict(excluded=int((~s[ids]).sum()),
                       cores_with_partial_input=int((~complete[k][ids]).sum()))
                for k,s in supports.items()}

    # Keep both members of each pair on the same supported positions.
    cores = [dict(origin=[int(y),int(x)],**read(j,main,both)) for j,(y,x) in enumerate(xy)]
    result = {}
    for key,ids in indices.items():
        item = read(ids,main,both)
        item.update(cores=len(ids),coverage=coverage(ids),ap_by_core=tally(ids,cores),
                    omit=leave(ids),alternatives={},matched_all=read(ids,list(p),shared))
        common, clean = item["matched_all"], ids[joined[ids]]
        item["complete_all"] = common if len(clean)==len(ids) else read(clean,list(p),shared)
        pairs = [("fresh",k) for k in p if k != "fresh"]
        for ending in ("-reverse","-same-reverse"):
            if all(k+ending in p for k in main):
                pairs.extend([("fresh"+ending,"cubic"+ending),("cubic","cubic"+ending)])
        for a,b in pairs:
            names = (a,b)
            mask = supports[a] & supports[b]
            complete_ids = ids[(complete[a] & complete[b])[ids]]
            if common["n"] and np.array_equal(mask[ids],shared[ids]):
                full = dict(n=common["n"],results={k:common["results"][k] for k in names})
            else:
                full = read(ids,names,mask)
            if len(complete_ids)==len(ids):
                clean_result = full
            else:
                clean_result = read(complete_ids,names,mask)
            item["alternatives"][a+" vs "+b] = dict(matched=full,complete=clean_result,
                                                       complete_cores=len(complete_ids))
        result[key] = item
    ids = indices["primary"]
    shifts = {}
    ok = both[ids,1:-1,1:-1]
    for dy,dx in [(0,0),(0,1),(0,-1),(1,0),(-1,0)]:
        target = labels[ids,1+dy:127+dy,1+dx:127+dx][ok]
        rows = {k:measures(target,p[k][ids,1:-1,1:-1][ok]) for k in main} if target.size else {}
        shifts[f"{dy},{dx}"] = dict(results=rows,delta=compare(rows)) if rows else dict(n=0)
    return dict(groups=result,per_core=cores,primary_on_common_interior=shifts)
