"""Replay all 46 spatial omissions and four restrictions of the held Reader comparison."""
import argparse
import io
import json
from pathlib import Path

import numpy as np

from recalculate import HERE, REFERENCE, agreement, check, checked, summarize

SENSITIVITY = "77ecf763909b3db0b02d390598fdb2a1675c34395da3bfdeb7839225fcb97a6e"


def scores(d, take):
    y = d["canonical"][take]
    a = d["native"][take].astype(np.uint32)
    b = d["pooled"][take].astype(np.uint32)
    return dict(native=agreement(y,a/65535), pooled=agreement(y,b/65535),
                paired=agreement(y,(a+b)/131070))


def differences(group):
    # Every segment with defined statistics has equal weight.
    group = {sid:t for sid,t in group.items() if t}
    return {arm:{m:r["gain"] for m,r in summarize(group,arm,"pooled").items()}
            for arm in ("paired","native")}


def evaluate(samples):
    groups, blocks, combined = {}, {}, {}
    for sid,d in samples:
        n = len(d["native"])
        masks = dict(held=np.ones(n,dtype=bool),owner=d["owner"],dedup=d["dedup"],
                     ultra=d["ultra"],excluding_sibling=~d["sibling"])
        for name,keep in masks.items():
            if keep.dtype != bool or keep.shape != (n,):
                raise ValueError(f"{sid} invalid subset {name}")
            if keep.any():
                groups.setdefault(name,{})[sid] = scores(d,keep)
        for k in ("native","pooled","canonical"):
            combined.setdefault(k,[]).append(d[k])
        # A single physical tile can be represented on more than one surface.
        tiles = d["tile"]
        if tiles.shape != (n,3) or tiles.dtype.kind != "i":
            raise ValueError("Expected integer XYZ tile assignments")
        keys, group = np.unique(tiles,axis=0,return_inverse=True)
        for j,key in enumerate(keys):
            take = group.reshape(-1) != j
            name = ",".join(str(int(v)) for v in key)
            block = blocks.setdefault(name,dict(size=0,ids=[],edits={}))
            block["ids"].append(sid)
            block["size"] += int(np.sum(~take))
            block["edits"][sid] = scores(d,take) if take.any() else {}
    for block in blocks.values():
        group = {**groups["held"],**block.pop("edits")}
        block["after"] = differences(group)
    combined = {k:np.concatenate(v) for k,v in combined.items()}
    return dict(groups=groups,spatial=blocks,pooled=scores(combined,slice(None)))


def run(folder):
    ref = json.loads(checked(HERE/"evidence/controls.json",REFERENCE))
    expected = json.loads(checked(HERE/"evidence/reader-subsets.json",SENSITIVITY))

    def samples():
        for sid in sorted(ref["reader"]):
            key = sid+"-reader.npz"
            with np.load(io.BytesIO(checked(folder/key,ref["files"][key])),allow_pickle=False) as z:
                yield sid,dict(z)

    result = evaluate(samples())
    check(result,expected,"Reader subsets")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables",type=Path,help="Extracted PHerc0814-Scores directory")
    parser.add_argument("--output",type=Path,help="New JSON report")
    args = parser.parse_args()
    result = run(args.tables)
    print("Paired minus pooled, equal-segment Spearman correlation with another prediction")
    for name,g in result["groups"].items():
        print(f'{name:20} {differences(g)["paired"]["rho"]:+.6f}  ({len(g)} segments)')
    spatial = [v["after"]["paired"]["rho"] for v in result["spatial"].values()]
    print(f"Omitting one physical tile at a time, {sum(x>0 for x in spatial)} "
          f"of {len(spatial)} positive, span {min(spatial):+.6f} to {max(spatial):+.6f}")
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
