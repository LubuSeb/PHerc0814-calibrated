"""Replay the separate PHerc0814 46527 study from the Sampling companion.

Use the released label arrays as supplied. No shift, threshold selection,
training or inference. These checks cover one *other* surface only.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np

from pinned_labels import PARTS, read_targets
from sampling_metrics import calculate, measures
from windows import publish, require, sha


PINS = {
    "all-predictions.json": "9d8a8352db5270a7d2a1b2f3afa3fa852ee12cc99bbaae87c1186e86c763ae54",
    "evaluation-data.json": "922785f9a4dab9eef6ab7975d2dabfa9a1ac3b17a919df7aec5d12bd8e5f416a",
    "evaluation.json": "446e60b6a99a5b61aa86afea8cf12e94e54ee4c8392e178998130d74ca2ccc66",
    "smooth/completed.json": "6f2cbdee284d58061f713182b0deeedcf2222fffc7e049928cc3669a36b53832",
    "smooth/evaluation.json": "fb0c578d93966c32989cc64e54cf713de13a2a0dd6eb25fbc97b99225349a270"
}
LABELS = ("PHerc0814/segments/20260226000000-46527_2um_try2/"
          "ink-labels/2.399um-volume-20260309142202/20260918/")


def pinned(path, code):
    body = path.read_bytes()
    require(sha(body)==code, f"Unexpected bytes in {path.name}")
    return body


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return isinstance(b,float) and abs(a-b)<1e-12
    return type(a) is type(b) and a==b


def stored(path,code):
    with np.load(io.BytesIO(pinned(path,code)),allow_pickle=False) as t:
        return dict(t)


def load(root):
    root = Path(root)
    info = {k:json.loads(pinned(root/k,v)) for k,v in PINS.items()}
    plan = info["all-predictions.json"]
    posts = info["smooth/completed.json"]
    require(len(plan["data"])==11 and len(plan["window_starts"])==100 and
            len(posts["windows"])==100, "Unexpected conditions or window count")
    for filename,digest in [("plan.json",plan["pins"]["plan.json"]),
                            ("geometry.json",plan["geometry"]),
                            ("smooth/plan.json",posts["plan"])]:
        pinned(root/filename,digest)
    records = {key:stored(root/"scores"/(key+".npz"),rec["archive"])
               for key,rec in plan["data"].items()}
    extra = stored(root/"smooth/cores.npz",posts["cores"])
    require(np.array_equal(extra["origin"],plan["groups"]["broad"]) and
            extra["score"].shape==records["fresh"]["score"].shape and
            extra["score"].dtype==np.float32, "Unexpected smoothed control")
    return info,records,extra["score"]


def follow_up(groups, labels, modes, smooth, halo):
    results = {}
    for name,points in groups.items():
        ids = np.asarray([groups["broad"].index(p) for p in points])
        scores = {k:modes[k]["score"] for k in ("fresh","antialias","cubic","linear","published")}
        require(all(modes[k]["support"][ids].all() for k in scores), "Missing model output")
        scores["native-smooth"] = smooth
        rows = {k:measures(labels[ids],v[ids]) for k,v in scores.items()}
        inner = ids[np.asarray(halo)[ids]==0]
        changes = []
        for j in ids:
            before = measures(labels[j],scores["fresh"][j])["ap"]
            if before is not None:
                changes.append(measures(labels[j],smooth[j])["ap"]-before)
        strict = {k:measures(labels[inner],scores[m][inner])
                  for k,m in (("fresh","fresh"),("smooth","native-smooth"),("antialias","antialias"))}
        results[name] = dict(scores=rows,
            ap_local=dict(wins=sum(x>0 for x in changes),mixed=len(changes),mean=float(np.mean(changes))),
            intact=len(inner),halo_sensitivity=strict)
    return results


def run(root, cache, fetch=False):
    info,records,smooth = load(root)
    plan = info["all-predictions.json"]
    ref = info["evaluation-data.json"]
    masks = {k:dict(zip(PARTS,v,strict=True)) for k,v in ref["masks"].items()}
    metas = dict(source=LABELS,shape=[8520,13820],pins=dict(**masks,inklabels=ref["annotation"]),
                 target=ref["target"])
    selection = plan["groups"]
    origins = selection["broad"]
    sides = [512 if p in selection["primary"] else 384 for p in origins]
    truth = read_targets(metas,origins,sides,cache,fetch)
    observed = calculate(origins,selection,truth,records)
    observed["evidence"] = PINS["evaluation-data.json"]
    require(same(observed,info["evaluation.json"]), "Primary result disagrees with reference")
    post = follow_up(selection,truth,records,smooth,info["smooth/completed.json"]["halo"])
    require(same(post,info["smooth/evaluation.json"]["results"]),
            "Separate smoothing follow-up disagrees with reference")
    return dict(predeclared=observed,exploratory=post)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="Extracted PHerc0814-Sampling directory")
    parser.add_argument("--cache",type=Path,required=True,help="Public files above PHerc0814")
    parser.add_argument("--fetch",action="store_true",help="Get missing pinned annotation files")
    parser.add_argument("--save",type=Path,help="New JSON file of all recalculated values")
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.suffix.lower()!=".json"):
        parser.error("--save requires a new .json file")
    result = run(args.directory,args.cache,args.fetch)
    data = result["predeclared"]["groups"]["primary"]
    print("Different chart, PHerc0814 46527. Possible training overlap.")
    print("Primary, positives",data["results"]["fresh"]["positives"],"of",data["n"])
    for k,item in sorted(data["matched_all"]["results"].items()):
        print(f"{k:24s} AP {item['ap']:.6f}  AUROC {item['auc']:.6f}")
    row = result["exploratory"]["primary"]["scores"]["native-smooth"]
    print(f"Post hoc smoothing       AP {row['ap']:.6f}  AUROC {row['auc']:.6f}")
    if args.save:
        body = (json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        publish(args.save,lambda f:f.write(body))


if __name__=="__main__":
    main()
