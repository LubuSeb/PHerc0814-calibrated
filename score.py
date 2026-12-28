"""Score only the Canonical windows needed by the supplied surface masks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from canonical import CONVERTED, SHA256, VILLA, file_hash, network, predict
from windows import HERE, MASKS, Plan, Source, Tiles, publish, require


def inputs(parser):
    parser.add_argument("segment", choices=MASKS)
    parser.add_argument("--example", action="store_true", help="Use the 384-pixel demonstration render")
    parser.add_argument("--stack", type=Path, required=True, help="Path to the rendered stack.zarr")
    parser.add_argument("--proof", type=Path, required=True, help="Verified render record")
    parser.add_argument("--tiles", type=Path, required=True, help="Directory reserved for these predictions")


def identity(source):
    return dict(segment=source.plan.segment, mask=MASKS[source.plan.segment], proof=source.proof_hash,
                example=source.plan.example, villa=VILLA, checkpoint=SHA256, input_planes=[23, 85],
                dtype="float32", device="cpu", code={f: file_hash(HERE/f) for f in
                                                  ("windows.py", "canonical.py", "score.py")})


# The distributed example jobs predate the additional pyramid header checks.
# Only their exact reader code revision is accepted for offline comparison.
# prepare() additionally requires the *current* recipe before continuing a job.
REFERENCE_CODE = {
    "canonical.py": "cd4f657722bd0cd9b03c29aed28e031c9e7576ab102f5837fb9b18e63b31beb4",
    "score.py": "41bc07de0229063cdd711dcfd6dcfc362c12f1f9e6cc25d3acf3f8a229544ac1",
    "windows.py": "0c06a97661b734427e9db954934106cf8a3ee419ae8ecbf4891674f763327063",
}


def verify_recipe(recipe, source):
    for key, value in identity(source).items():
        if key=="code" and recipe.get(key)==REFERENCE_CODE:
            continue
        require(recipe.get(key)==value and type(recipe[key]) is type(value), f"Job mismatch: {key}")
    require(recipe.get("weights") in (SHA256, CONVERTED), "Unrecognized weights")


def read_job(directory, source):
    recipe = json.loads((directory / "job.json").read_bytes())
    verify_recipe(recipe, source)
    return Tiles(directory, source, recipe)


def prepare(directory, source, weights, threads):
    import torch

    recipe = dict(**identity(source), numpy=np.__version__, torch=str(torch.__version__),
                  threads=threads, weights=file_hash(weights))
    require(recipe["weights"] in (SHA256, CONVERTED), "Wrong model checkpoint")
    directory.mkdir(exist_ok=True, parents=True)
    job = directory / "job.json"
    if not job.exists():
        body = (json.dumps(recipe, indent=2, sort_keys=True) + "\n").encode()
        try:
            publish(job, lambda f: f.write(body))
        except FileExistsError:  # Another worker created the same job. Check below.
            pass
    tiles = read_job(directory, source)
    require(tiles.recipe == recipe, "Runtime changed. Use the original setup or a fresh directory.")
    return tiles


def run(args):
    require(0 <= args.part < args.parts and args.threads > 0, "Invalid part or thread count")
    plan = Plan(args.segment, args.example)
    source = Source(plan, args.stack, args.proof)
    source.check_reference()
    ids = plan.windows[args.part::args.parts]
    require(ids, "This partition has no windows")
    tiles = prepare(args.tiles, source, args.weights, args.threads)
    print("job", tiles.fingerprint, "part", args.part, "/", args.parts, "windows", len(ids), flush=True)
    start = time.monotonic()
    model = None
    added = 0
    for done, index in enumerate(ids, 1):
        raw = source.window(index)
        if not tiles.name(index).exists():
            if model is None:
                model = network(args.villa, args.weights, args.threads)
            prob, used = predict(raw, model)
            tiles.save(index, raw, prob, used)
            added += 1
        tiles.load(index, raw)
        if done == 1 or done % 10 == 0 or done == len(ids):
            print(datetime.now(timezone.utc).isoformat(), index, done, "/", len(ids), "new", added,
                  "elapsed", round(time.monotonic()-start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--villa", type=Path, required=True, help=f"Villa checkout at {VILLA}")
    parser.add_argument("--weights", type=Path, required=True, help="Verified Canonical ResNet-152 weights")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--part", type=int, default=0, help="Zero-based worker index")
    parser.add_argument("--parts", type=int, default=1, help="Total number of disjoint workers")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
