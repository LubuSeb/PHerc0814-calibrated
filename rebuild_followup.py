"""Follow one or all selected cores from public CT to model input and optional CPU output.

The reference is the frozen seven-chart comparison, outside PHerc0814. This
program does not access label pixels. A single core needs 25 raw CT blocks.
The scores and selection are fixed before any new work is performed.
"""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import urllib.request

import numpy as np
import assemble
import canonical
from followup_data import predictions
from replay_followup import PLAN
from sampling_control import pinned
import sampling_transform as sampler
from windows import publish, require, sha

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
BLOCK = 109 * 128**2
MODES = sampler.MODES


def records(root, chart, checksum):
    """Use only the input digests, frozen positions, and model outputs."""
    plan = json.loads(pinned(root / "plan.json", PLAN))
    require(chart in plan["order"], "Choose a chart from the follow-up plan")
    pins = json.loads(pinned(root / "replay.json", checksum))
    lock = json.loads(pinned(root / "frozen.json", pins["frozen.json"]))
    require(lock["plan"] == PLAN and lock["weights"] == canonical.CONVERTED,
            "Unexpected study or weights")
    for mod, key in [(assemble,"assemble.py"),(canonical,"canonical.py"),(sampler,"resample.py")]:
        pinned(Path(mod.__file__),lock["reference"][key])
    seal = lock["charts"][chart]
    cfg = plan["charts"][chart]
    source = json.loads(pinned(root / "acquired" / (chart+".json"),seal["input"]))
    test = json.loads(pinned(root / "independent" / (chart+".json"),seal["raw_check"]))
    require(chart == seal["id"] == test["id"] and source["plan"] == test["plan"] == PLAN
            and source["sha256"] == test["archive"] == seal["archive"]
            and test["source"] == seal["input"], "Unexpected CT inputs")
    maps = predictions(root / "model" / chart, cfg["cores"], seal)
    return cfg, source["files"], test["windows"], maps


def selection(cfg, cores):
    require(cores and all(0 <= i < len(cfg["cores"]) for i in cores), "Invalid core number")
    addresses = {}
    blocks = set()
    for i in cores:
        r,c = cfg["cores"][i]
        require(r%128 == c%128 == 0, "Core does not lie on the source stride")
        addresses[i] = [(r-y,c-x) for y,x in product((128,0),repeat=2)]
        blocks.update((r//128+y,c//128+x) for y,x in product(range(-2,3),repeat=2))
    order = sorted(set(p for group in addresses.values() for p in group))
    require(set(order) <= set(map(tuple,cfg["windows"])) and blocks <= set(map(tuple,cfg["blocks"])),
            "Incomplete source selection")
    return addresses, order, sorted(blocks)


def key(cfg, location):
    y,x = location
    return cfg["source"] + f"0/0/{y}/{x}"


def acquire(folder, cfg, files, blocks, fetch, budget):
    names = [key(cfg,p) for p in blocks]
    need = [n for n in names if not (folder/n).exists()]
    require(len(need)*BLOCK <= budget, f"Missing CT input needs {len(need)*BLOCK:,} bytes")
    require(fetch or not need, "Missing CT blocks. Supply the cache or use --fetch.")
    for name in set(names).difference(need):
        pinned(folder/name,files[name]["sha256"])
    for name in need:
        path = folder / name
        code = files[name]["sha256"]
        if not path.exists():
            with urllib.request.urlopen(BASE+name,timeout=60) as response:
                data = response.read(BLOCK+1)
                require(response.status == 200 and len(data)==BLOCK and sha(data)==code, "Different CT block")
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                publish(path, lambda f:f.write(data))
            except FileExistsError:
                pinned(path,code)
        else:
            pinned(path,code)

    @lru_cache(maxsize=64)
    def read(y,x):
        name = key(cfg,(y,x))
        data = pinned(folder/name,files[name]["sha256"])
        require(len(data)==BLOCK, "Invalid CT block depth")
        return np.frombuffer(data,"u1").reshape(109,128,128)[23:85]
    return read


def materialize(read, shape, mode):
    """Reuse the transformed central 128-square on the global 128-pixel stride."""
    @lru_cache(maxsize=64)
    def tile(y,x):
        if mode=="native":
            return read(y,x)
        patch = np.block([[read(y+j,x+i) for i in (-1,0,1)] for j in (-1,0,1)])
        return sampler.transform(patch,shape,(128*y,128*x),mode)

    def image(r,c):
        require(r%128 == c%128 == 0, "Unexpected input position")
        return np.ascontiguousarray(np.block([[tile(r//128+j,c//128+i) for i in (0,1)]
                                              for j in (0,1)]))
    return image


def differences(actual, scores):
    """Report floating point and 0.5 decision changes separately."""
    require(actual.shape == scores.shape and actual.dtype == scores.dtype == np.float32
            and actual.size and np.isfinite(actual).all() and np.isfinite(scores).all(),
            "Expected paired, finite float32 predictions")
    diff = np.abs(actual.astype(float) - scores)
    prior = actual >= .5
    after = scores >= .5
    return dict(positions=int(diff.size), different=int((diff > 0).sum()),
                max_difference=float(diff.max()), mean_difference=float(diff.mean()),
                changed_calls=int((prior != after).sum()), to_positive=int((~prior & after).sum()),
                to_negative=int((prior & ~after).sum()), score_sha256=sha(scores.tobytes()),
                reference_sha256=sha(actual.tobytes()))


def replay(cfg, proof, reference, chosen, read, model):
    groups, places, blocks = chosen
    ix = {tuple(p):i for i,p in enumerate(cfg["windows"])}
    result = {}
    for mode in MODES:
        inputs = materialize(read,cfg["shape"],mode)
        tiles = {}
        for r,c in places:
            data = inputs(r,c)
            valid = data.any(0)
            i = ix[r,c]
            expected = proof[mode][i]
            require(expected["yx"] == [r,c] and data.shape==(62,256,256) and data.dtype==np.uint8
                    and sha(data.tobytes())==expected["volume"] and sha(valid.tobytes())==expected["support"],
                    f"Wrong {mode} input at {r}, {c}")
            if model is not None:
                score, support = canonical.predict(data,model)
                require(score.shape==valid.shape and score.dtype==np.float32 and np.isfinite(score).all()
                        and np.array_equal(valid,support), "Unexpected model output")
                tiles[i] = (score, support)
        row = dict(verified_inputs=len(places))
        if model is not None:
            fused = []
            for group in groups.values():
                a,b = assemble.blend(tiles.__getitem__,[ix[p] for p in group])
                require(b.all(), "Selected core has missing predictions")
                fused.append(a)
            scores = np.stack(fused)
            actual = reference[mode][list(groups)]
            row.update(differences(actual, scores))
        result[mode]=row
        print(mode, row, flush=True)
    return dict(blocks=len(blocks),cores=list(groups),modes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="Extracted follow-up folder")
    parser.add_argument("--chart",required=True)
    parser.add_argument("--sha256",required=True,help="Published hash of replay.json")
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true",help="Allow downloads of CT blocks")
    parser.add_argument("--max-mib",type=int,default=48)
    parser.add_argument("--villa",type=Path,help="Villa source directory for CPU inference")
    parser.add_argument("--weights",type=Path,help="Pinned Canonical checkpoint")
    parser.add_argument("--save",type=Path,help="New JSON report")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--core",type=int,default=0,help="Zero-based index in this chart's frozen order")
    group.add_argument("--all-cores",action="store_true",help="Check every selected core on this chart")
    args = parser.parse_args()
    if bool(args.weights)!=bool(args.villa):
        parser.error("Provide --villa and --weights together for CPU predictions")
    if args.max_mib < 0:
        parser.error("--max-mib cannot be negative")
    if args.save and (args.save.suffix != ".json" or args.save.exists()):
        parser.error("Choose a new JSON file")
    cfg, files, proof, maps = records(args.directory,args.chart,args.sha256)
    numbers = list(range(len(cfg["cores"]))) if args.all_cores else [args.core]
    subset = selection(cfg,numbers)
    print("Selected",len(numbers),"cores and",len(subset[2]),"CT blocks",flush=True)
    read = acquire(args.cache,cfg,files,subset[2],args.fetch,args.max_mib*2**20)
    model = canonical.network(args.villa,args.weights,threads=2) if args.weights else None
    outcome = replay(cfg,proof,maps,subset,read,model)
    strict = not args.weights or all(v["score_sha256"] == v["reference_sha256"]
                                     for v in outcome["modes"].values())
    if args.save:
        row = dict(chart=args.chart,index=args.sha256,model=bool(args.weights),**outcome)
        args.save.parent.mkdir(exist_ok=True,parents=True)
        publish(args.save,lambda f:f.write((json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()))
    if not strict:
        raise SystemExit("CPU scores differ from the frozen files. Check the maximum difference and environment.")
    print("CT inputs and CPU scores match." if args.weights else "CT inputs match. Inference was not requested.")


if __name__=="__main__":
    main()
