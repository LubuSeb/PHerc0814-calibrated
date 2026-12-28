"""Recompute the agreement of March and August model scores.

Only the zero-displacement, centered August Reader column is primary.
The comparison cells are correlated and do not provide ink labels.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REFERENCE = "0ad6e7263341514133e1e22cb550f93655e5e1ca741b751f920d196f105673f6"
QUERIES = ("new", "cubic", "archive")
TARGETS = ("native", "native-rev", "pooled", "pooled-rev", "phase28", "small")
SHIFTS = ("up", "down", "left", "right")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, signature):
    body = path.read_bytes()
    require(hashlib.sha256(body).hexdigest() == signature, f"Unexpected content at {path}")
    return body


def rho(x, y):
    """Spearman with average ranks over tied data. A constant is undefined."""
    if len(x) < 2 or not (np.ptp(x) and np.ptp(y)):
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def top(x, k):
    order = np.argsort(-x, kind="stable")
    chosen = np.zeros(len(x), bool)
    chosen[order[:k]] = True
    cut = x[order[k - 1]]
    split = k < len(x) and x[order[k]] == cut
    return chosen, bool(split)


def pair(x, y):
    n = len(x)
    if n == 0:
        return None
    k = (n + 9) // 10
    first, a = top(x, k)
    second, b = top(y, k)
    r = rho(x, y)
    linear = float(np.corrcoef(x, y)[0, 1]) if r is not None else None
    return dict(n=n, rho=r, pearson=linear, k=k, overlap=int((first & second).sum()),
                split_tie=a or b)


def surrounded(rc, selected):
    """All eight immediate neighbors on the 16-pixel lattice must be present."""
    ij = rc // 16
    h, w = ij.max(axis=0) + 3
    grid = np.zeros((h, w), bool)
    y, x = ij.T + 1
    grid[y, x] = selected
    inner = selected.copy()
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            inner &= grid[y + i, x + j]
    return inner


def change(a, b):
    return float(a - b) if a is not None and b is not None else None


def summary(values, rc, take):
    result = {}
    for q in QUERIES:
        for target in TARGETS:
            result[q + ":" + target] = pair(values[q][take], values[target][take])
        x = values[q + "_byte"] if q != "archive" else values[q]
        result[q + "8:native8"] = pair(x[take], values["native_byte"][take])
        for shift in SHIFTS:
            name = "native_" + shift
            result[q + ":" + name] = pair(values[q][take], values[name][take])
    return dict(boxes=int(take.sum()), comparisons=result)


def locality(values, rc, pick):
    rc = rc[pick]
    x, alt, ref = [values[t][pick] for t in ("new", "cubic", "native")]

    def compare(index):
        a = rho(x[index], ref[index])
        b = rho(alt[index], ref[index])
        return dict(n=int(index.sum()), fresh=a, enlarged=b, difference=change(a, b))

    out = {}
    for width in (256, 512):
        group = rc // width
        omitted, local = [], []
        for g in np.unique(group, axis=0):
            here = np.all(group == g, axis=1)
            key = (g * width).tolist()
            omitted.append(dict(yx=key, **compare(~here)))
            if int(here.sum()) >= 8:
                local.append(dict(yx=key, **compare(here)))
        delta = [v["difference"] for v in omitted if v["difference"] is not None]
        out[str(width)] = dict(omitting=omitted, local=local,
                               minimum=min(delta, default=None), maximum=max(delta, default=None))
    out["parity"] = [compare(np.all((rc // 16) % 2 == (y, x_), axis=1))
                     for y in range(2) for x_ in range(2)]
    return out


def evaluate(values):
    rc = values["origins"]
    n = len(rc)
    require(n >= 1 and rc.shape == (n, 2) and rc.dtype.kind in "iu" and np.all(rc >= 0)
            and np.all(rc % 16 == 0) and np.all(rc < 10000), "Bad lattice")
    require(np.array_equal(rc, np.unique(rc, axis=0)), "Duplicate or unordered locations")
    for k in ("slab_keep", "supported", "context"):
        require(values[k].shape == (n,) and values[k].dtype == bool, f"Bad mask {k}")
    require(np.all(~values["context"] | values["supported"]), "Inconsistent support")
    names = QUERIES + TARGETS + ("new_byte", "cubic_byte", "native_byte", "support_fraction")
    for k in names + tuple("native_" + x for x in SHIFTS):
        v = values[k]
        require(v.shape == (n,) and v.dtype.kind == "f" and np.isfinite(v).all()
                and v.min() >= -1e-10 and v.max() <= 1 + 1e-10, f"Bad scores {k}")
    all_boxes = np.ones(n, bool)
    slab = values["slab_keep"]
    masks = {
        "all": all_boxes, "conservative": slab,
        "shared": slab & values["supported"], "complete": slab & values["context"],
        "surrounded": surrounded(rc, all_boxes), "surrounded_shared": surrounded(rc, slab & values["supported"]),
    }
    out = {k:summary(values, rc, pick) for k, pick in masks.items()}
    for k in ("all", "conservative", "shared", "complete"):
        if masks[k].any():
            out[k]["regions"] = locality(values, rc, masks[k])
    # Unlike a new decile within a subset, this keeps the chart-wide cutoff fixed.
    k = (n + 9) // 10
    first, _ = top(values["native"], k)
    inner = masks["surrounded"]
    fixed = {}
    for q in QUERIES:
        hit = first & top(values[q], k)[0]
        fixed[q] = dict(all=int(hit.sum()), surrounded=int((hit & inner).sum()),
                        remainder=int((hit & ~inner).sum()))
    out["fixed_cutoff"] = dict(k=k, counts=fixed)
    return out


def run(folder):
    ref = json.loads(verify(HERE / "evidence" / "area-scores.json", REFERENCE))
    results = {}
    for sid, spec in ref["files"].items():
        body = verify(folder / (sid + "-scores.npz"), spec["sha256"])
        with np.load(io.BytesIO(body), allow_pickle=False) as data:
            out = evaluate(dict(data))
        for group, vals in spec["expected"].items():
            check = out[group]
            require(check["boxes"] == vals["n"], f"Wrong population on {sid}/{group}")
            if not check["boxes"]:
                continue
            for name in QUERIES:
                row = check["comparisons"][name + ":native"]
                expected = vals[name]
                require(row["overlap"] == expected["overlap"] and
                        (row["rho"] == expected["rho"] or
                         (row["rho"] is not None and expected["rho"] is not None
                          and abs(row["rho"] - expected["rho"]) < 1e-11)),
                        f"Unexpected {name} result on {sid}/{group}")
        results[sid] = out
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Extracted PHerc0814-Areas folder")
    parser.add_argument("--output", type=Path, help="New JSON report")
    args = parser.parse_args()
    results = run(args.folder)
    print("Spearman agreement with the centered August Reader output")
    print("Segment        subset            boxes    fresh    enlarged    historical")
    for sid, out in results.items():
        for group in ("all", "conservative", "shared", "complete", "surrounded", "surrounded_shared"):
            row = out[group]
            values = [row["comparisons"][q + ":native"] for q in QUERIES]
            labels = [f"{v['rho']:.5f}" if v and v["rho"] is not None else "NA" for v in values]
            print(f"{sid} {group:18} {row['boxes']:5}    " + "   ".join(labels))
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
