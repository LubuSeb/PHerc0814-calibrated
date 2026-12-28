"""Verify every coarse map in a local PHerc0814 object store via native rectangles.

Requires the vc_object_store bindings. The original model and CT are unnecessary.
The checks tie the extracted support and scores back to the source pixel digests.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from read_coarse import read_crop, require


def verify(folder):
    index = json.loads((folder/"index.json").read_bytes())
    checked = []
    for row in index["surfaces"]:
        if row["kind"]!="coarse":
            continue
        segment = row["segment"]
        for phase in (28,29):
            prob, mask = [f"reader{phase}_{role}" for role in ("prob","support")]
            ref = row["channels"]
            if prob not in ref and mask not in ref:
                continue
            h,w = [20*i for i in row["grid_yx"]]
            scores,support = hashlib.sha256(),hashlib.sha256()
            count = 0
            pieces = 0
            # Deliberately use non-tile-aligned stripes, including the final partial row.
            for y in range(0,h,193):
                box = (y,0,min(193,h-y),w)
                data = read_crop(folder,segment,phase,box,check_store=not checked and y==0)
                valid = data["valid"]
                p = data["probability"]
                require(np.array_equal(~valid,np.isnan(p)), "Invalid placement of unknowns")
                require(np.isfinite(p[valid]).all() and (p[valid]>=0).all() and (p[valid]<=1).all(),
                        "Probability outside range")
                code = np.zeros(p.shape,dtype="<u2")
                code[valid] = np.rint(p[valid]*65535)
                scores.update(code.tobytes())
                support.update((valid.astype("u1")*255).tobytes())
                count += int(valid.sum())
                pieces += 1
            require(count>0 and scores.hexdigest()==ref[prob]["pixels"],"Score digest mismatch")
            require(support.hexdigest()==ref[mask]["pixels"],"Support digest mismatch")
            print(segment,phase,f"{count:,} supported",pieces,"stripes",flush=True)
            checked.append(dict(segment=segment,phase=phase,support=count,shape=[h,w],
                                stripes=pieces,probability_sha256=scores.hexdigest(),
                                support_sha256=support.hexdigest()))
    require(checked,"No coarse channels found")
    return dict(store=index["sha256"],maps=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path,help="New JSON report")
    args = parser.parse_args()
    report = verify(args.folder)
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2)
    print("Verified",len(report["maps"]),"maps through vc_object_store")


if __name__=="__main__":
    main()
