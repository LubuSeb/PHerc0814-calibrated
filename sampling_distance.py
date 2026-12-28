"""Locate interpolation loss within the six embedded March examples.

The thresholds and this analysis were chosen after looking at the fields.
A group is a neighborhood of one old sample, not a papyrus or mesh cell.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import six_views as six
from sensitivity import filter_axis
from windows import publish, require

HERE = Path(__file__).resolve().parent
SOURCES = ("linear", "keys", "cubic", "lanczos4")
NEIGHBORHOODS = ((.125, .25), (.10, .30), (.20, .30), (.125, .375))


def neighborhood(coords, shape, near, far):
    """Match the two subsets at each nearest old sample before reducing."""
    a = np.asarray(coords, dtype=float)
    require(a.ndim == 2 and a.shape[1] == len(shape) == 2 and np.isfinite(a).all(),
            "Expected finite row-column pairs")
    require(0 < near < far < .5, "Invalid distance thresholds")
    center = np.rint(a).astype(np.int64)
    require((center >= 0).all() and (center < shape).all(), "Outside archive")
    ids = np.ravel_multi_index(center.T, shape)
    dist = np.abs(a - center)
    # Both axes must satisfy the condition. Leave mixed and middle positions out.
    subsets = ((dist < near).all(axis=1), (dist >= far).all(axis=1))
    totals = [np.bincount(ids[mask], minlength=int(np.prod(shape))) for mask in subsets]
    keep = (totals[0] > 0) & (totals[1] > 0)
    require(keep.any(), "No matched neighborhoods")

    def means(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        require(values.shape == ids.shape and np.isfinite(values).all(), "Invalid data in field")
        result = []
        for mask, counts in zip(subsets, totals, strict=True):
            sums = np.bincount(ids[mask], weights=values[mask], minlength=len(counts))
            result.append(sums[keep] / counts[keep])
        return np.column_stack(result)
    return means


def measurements(data, record):
    rc = 20 * data["uv"] - .5 - record["old_start"]
    image = data["local"]
    values = image.astype(float) + .5 * (image > 0)
    y, x = rc.reshape(384, 384, 2).transpose(2, 0, 1)
    require((y == y[:, :1]).all() and (x == x[:1]).all(), "Expected an axis-aligned field")
    guesses = dict(cubic=data["continuous"], cubic_bytes=data["archive"].ravel(),
                   fresh=data["native"].ravel(), linear=ndimage.map_coordinates(values, rc.T, order=1))
    for label, radius in (("keys", 2), ("lanczos4", 4)):
        rows, wr = filter_axis(y[:, 0], values.shape[0], radius)
        cols, wc = filter_axis(x[0], values.shape[1], radius)
        tmp = (values[rows] * wr[:, :, None]).sum(1)
        guesses[label] = (tmp[:, cols] * wc[None, :, :]).sum(2).ravel().clip(0, 255)
    errors = {name: np.abs(v - data["scanner"]) for name, v in guesses.items()}
    # A deliberately favorable bound for this finite list. It uses the target
    # at every pixel and is not a deployable interpolation method.
    errors["best_of_four"] = np.minimum.reduce([errors[k] for k in SOURCES])
    return rc, errors


def summarize(methods):
    pairs = {}
    for name, values in methods.items():
        a = np.vstack(values)
        pairs[name] = dict(groups=len(a), near=float(a[:, 0].mean()), far=float(a[:, 1].mean()),
                           worse_far=int((a[:, 1] > a[:, 0]).sum()))
    return pairs


def compare():
    root = HERE / "evidence"
    fields = root / "six-views.npz"
    residuals = root / "residuals.npz"
    require(six.file_hash(fields) == six.SAMPLES and six.file_hash(residuals) == six.RESIDUALS,
            "Wrong comparison inputs")
    results = []
    pool = [{} for _ in NEIGHBORHOODS]
    per_field = {}
    with np.load(fields, allow_pickle=False) as samples, np.load(residuals, allow_pickle=False) as signs:
        for sid, record in sorted(six.read_reference().items()):
            data = six.inputs(sid, record, samples)
            six.error_images(data, record, signs[sid])
            rc, errors = measurements(data, record)
            for i, limits in enumerate(NEIGHBORHOODS):
                means = neighborhood(rc, data["local"].shape, *limits)
                one = {}
                for name, values in errors.items():
                    pair = means(values)
                    pool[i].setdefault(name, []).append(pair)
                    one[name] = [pair]
                if i == 0:
                    per_field[sid] = summarize(one)
    for (near, far), values in zip(NEIGHBORHOODS, pool, strict=True):
        results.append(dict(near_lt=near, far_ge=far, summary=summarize(values)))
    return dict(source=six.REFERENCE, estimates=results, primary_by_segment=per_field,
                units="mean absolute gray-level error per matched neighborhood",
                scope="Exploratory. Same March CT. Six fields. No accuracy or independence claim.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON report")
    args = parser.parse_args()
    report = compare()
    for trial in report["estimates"]:
        print("Distances", trial["near_lt"], trial["far_ge"])
        for name, row in trial["summary"].items():
            print(name, row["groups"], f'{row["near"]:.5f}', f'{row["far"]:.5f}', row["worse_far"])
    if args.output:
        raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish(args.output, lambda f: f.write(raw))


if __name__ == "__main__":
    main()
