"""Exercise the optional store registration checks on one real Reader result.

Requires an existing output from reader.py. Mutates only temporary copies.
This checks alignment and provenance, independently of native store export.
"""
import argparse
import copy
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile

import to_store as store
from reader import write_raster


def exercise(restored, source):
    reg = json.loads((source/"registration.json").read_bytes())
    segment = reg["segment"]
    meshes = store.entries(restored, [segment])
    files = store.channels(copy.deepcopy(meshes), [source])
    store.check(len(files)==2, "Need one complete result")
    original = {key:tifffile.imread(source/key, maxworkers=1)
                for key in ("mask.tif", "probability_u16.tif")}

    def reject(f, message):
        try:
            f()
        except ValueError as exc:
            if message not in str(exc):
                raise
            print("Rejected", message)
        else:
            raise AssertionError(message)

    reject(lambda: store.channels(copy.deepcopy(meshes),[source,source]), "Repeated channel")
    reject(lambda: store.require_insert("0 ingested, 1 already in the store, 0 problems\n"),
           "Did not create exactly one new surface")

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        def run(record):
            (path/"registration.json").write_text(json.dumps(record), encoding="utf-8")
            return store.channels(copy.deepcopy(meshes), [path])

        for edit in (dict(layers="0"*64), dict(zero_based_mesh="pixel_yx / 20"), dict(stride=384)):
            reject(lambda: run({**reg,**edit}), "Misregistered Reader input")
        for edit in (dict(input_center_offset_um=9.362), dict(volume="20260309142202"),
                     dict(planes=[5,22]), dict(direction="backward")):
            reject(lambda: run({**reg,**edit}), "Check phase and model")
        trial = copy.deepcopy(reg)
        for key, data in original.items():
            trial["files"][key] = write_raster(path/key, data)
        store.check(len(run(trial))==2, "Re-encoded equivalent failed")
        moved = copy.deepcopy(trial)
        for key, data in original.items():
            moved["files"][key] = write_raster(path/key, np.roll(data, 1, axis=1))
        mask = original["mask.tif"] != 0
        shifted = np.roll(mask, 1, axis=1)
        lost = int(np.count_nonzero(mask & ~shifted))
        store.check(lost > 0 and shifted.sum()==mask.sum(), "No displacement")
        print("Displaced valid pixels", lost)
        reject(lambda: run(moved), "Wrong registered support")
        reject(lambda: run(trial), "Changed raster")
    store.check(len(store.channels(meshes,[source]))==2, "Original failed after copy tests")
    print("PASS", segment, reg["mode"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    args = parser.parse_args()
    exercise(args.restored, args.reader)
