"""Reproduce the proxy comparisons from the optional matched score tables.

The reference is a model prediction on a different surface. All reported
statistics describe agreement. They cannot establish accuracy against ink.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REFERENCE = "18950dd32ebc399151c62ba87fe152e893a5292a26f9338b30776a7131d3435d"


def checked(path, expected):
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError(f"Different table at {path}")
    return buf


def agreement(ref, pred, fine=False):
    if (ref.ndim != 1 or ref.shape != pred.shape or not len(ref)
            or not np.isfinite(ref).all() or not np.isfinite(pred).all()):
        raise ValueError("Expected paired finite score vectors")
    n = len(ref)
    positive = ref >= .5
    k = int(positive.sum())
    # Some SciPy releases retain float32. Accumulate large rank sums in float64.
    r = rankdata(ref.astype(np.float64),method="average")
    t = rankdata(pred.astype(np.float64),method="average")
    rho = None if not np.ptp(r) else (float(np.corrcoef(r,t)[0,1]) if np.ptp(t) else 0.)
    # Mann-Whitney rank sum, including half credit for ties.
    auc = float((t[positive].sum()-k*(k+1)/2)/(k*(n-k))) if 0 < k < n else None
    # Inclusive precision at each distinct score, weighted by its positive count.
    order = np.argsort(pred)[::-1]
    ends = np.r_[np.flatnonzero(np.diff(pred[order])),n-1]
    true = positive[order].cumsum()[ends]
    ap = float(np.sum(np.diff(true,prepend=0) * (true/(ends+1)))/k) if k else None
    out = dict(n=n,positives=k,prevalence=k/n,constant=len(ends)==1,
               values=len(ends),rho=rho,auc=auc,ap=ap)
    if fine:
        above = pred >= .5
        both, either = int((positive & above).sum()), int((positive | above).sum())
        out.update(mae=float(np.mean(abs(pred-ref))),above=int(above.sum()),
                   both=both,either=either,jaccard=both/either if either else None)
    return out


def reader(data):
    methods = ["native","pooled","box","pooled-rev","native-rev","iso","phase28","mixed"]
    # Preserve the exact ties of the 16-bit surfaces before any averaging.
    predictions = {k:data[k].astype(np.float64)/65535 for k in methods}
    predictions.update(own=data["own"],small=data["small"])
    for k in methods:
        if k != "pooled":
            name = "paired" if k == "native" else "plus_"+k
            predictions[name] = (data["pooled"].astype(np.uint32)+data[k])/131070
    predictions["plus_small"] = (predictions["pooled"]+data["small"])*.5
    for k in ("native","pooled","paired"):
        predictions["trunc8_"+k] = np.floor(predictions[k]*255)
    return {k:agreement(data["canonical"],v) for k,v in predictions.items()}


def check(got, expected, label):
    if got.keys() != expected.keys():
        raise ValueError(f"{label} missing or extra entries")
    for k,v in expected.items():
        actual = got[k]
        if isinstance(v,dict):
            check(actual,v,label+"/"+k)
        elif isinstance(v,float):
            # MAE uses the archive dtype, including float32 for own and replayed.
            tol = 1e-7 if k == "mae" else 2e-12
            if actual is None or not np.isclose(v,actual,atol=tol,rtol=0):
                raise ValueError(f"{label}/{k} differs from the original calculation")
        elif actual != v:
            raise ValueError(f"{label}/{k} wrong count, missing value or flag")


def summarize(rows, a, b):
    # Omit undefined pairs, never replace them with zeros.
    out = {}
    for stat in ("rho","auc","ap","mae","jaccard"):
        pairs = {s:(t[a][stat],t[b][stat]) for s,t in rows.items()
                 if t[a].get(stat) is not None and t[b].get(stat) is not None}
        if not pairs:
            continue
        changes = {s:(x-y if stat != "mae" else y-x) for s,(x,y) in pairs.items()}
        best = max(changes,key=changes.get)
        leave = [v for k,v in changes.items() if k != best]
        out[stat] = dict(segments=len(pairs),first=float(np.mean([x for x,y in pairs.values()])),
                         second=float(np.mean([y for x,y in pairs.values()])),
                         gain=float(np.mean(list(changes.values()))),
                         wins=int(sum(c>0 for c in changes.values())),omit=best,
                         gain_without_best=float(np.mean(leave)) if leave else None)
    return out


def run(root):
    ref = json.loads(checked(HERE/"evidence/controls.json",REFERENCE))
    rows = {}
    fine = {name:{} for name in ref["fine"]}
    for s in sorted(ref["reader"]):
        def read(kind):
            name = f"{s}-{kind}.npz"
            with np.load(io.BytesIO(checked(root/name,ref["files"][name])),allow_pickle=False) as z:
                return dict(z)
        rows[s] = reader(read("reader"))
        check(rows[s],ref["reader"][s],s+"/reader")
        data = read("fine")
        for subset,group in fine.items():
            f = data[subset]
            if f.any():
                group[s] = {k:agreement(data["ref"][f],data[k][f],True)
                            for k in ref["fine"]["all"][s]}
        print(s,len(data["ref"]),"fine comparisons,",rows[s]["native"]["n"],"held Reader positions")
    check(fine,ref["fine"],"fine")
    comparisons = {"reader/"+k+" vs pooled":summarize(rows,k,"pooled")
                   for k in sorted(next(iter(rows.values()))) if k != "pooled"}
    for key,group in fine.items():
        for other in ("up-cubic","up-linear","own","replayed","pooled","down-up"):
            comparisons["fine/"+key+" vs "+other] = summarize(group,"corrected",other)
    return dict(note=ref["notes"],reader=rows,fine=fine,comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path,help="Extracted PHerc0814-Scores directory")
    parser.add_argument("--output",type=Path,help="New JSON report")
    args = parser.parse_args()
    output = run(args.tables)
    print("All checks passed. Equal-segment mean rank correlation with model predictions")
    for key in ["reader/native vs pooled","reader/paired vs pooled","reader/box vs pooled",
                "fine/all vs up-cubic","fine/complete vs up-cubic"]:
        r = output["comparisons"][key]["rho"]
        print(f"{key:30} {r['first']:.5f} vs {r['second']:.5f}  ({r['segments']} segments)")
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(output,f,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
