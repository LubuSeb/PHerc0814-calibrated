"""Common geometry, validation and checkpoint logic for PHerc0814.

Coordinates are zero-based, always (y, x). No missing chunks are filled here.
The supplied plans only use 128-aligned, fully interior model windows.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np

from canonical import file_hash
from stackcheck import check_registration, check_v2_root

HERE = Path(__file__).resolve().parent
MASKS = {
    "20260225160055": "5d4edbcc738983b7b40dfdde9d611cd69c96d33d9768ff76248bf7cdb335ba37",
    "20260226123353": "31accdb846fb6d2c0303a0e22b4ea2647d1413253c43b6bc3f1784f821859db3",
}
OFFSETS = np.array([[0, 0], [0, 128], [128, 0], [128, 128]], dtype=np.int32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def stamp(data):
    return sha(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def publish(path, writer):
    """Make a complete file visible under a new name. Use a hard-link capable disk."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Plan:
    def __init__(self, segment, example=False):
        self.segment, self.example = segment, example
        path = HERE / f"{segment}.npz"
        require(file_hash(path) == MASKS[segment], f"Wrong mask for {segment}")
        with np.load(path, allow_pickle=False) as data:
            self.starts = data["starts"]
            self.cores = data["cores"]
            self.flags = data["flags"]
            self.ids = data["publication_windows"]
            self.offset = data["offset"]
            self.knots = data["knots"]
            self.canvas = data["canvas"]
            self.point = data["example"]
        # Contributors must be in the same row-major order used during inference.
        expected = self.cores[:, None, :] + OFFSETS - 128
        require(np.array_equal(self.starts[self.ids], expected), "Incorrect contributors")
        require(np.all(self.starts % 128 == 0) and self.starts.min() >= 0
                and np.all(self.starts + 256 <= self.canvas), "Invalid window origin")
        require(np.array_equal(np.unique(self.ids), np.arange(len(self.starts))), "Unused windows")
        self.base = self.point - 128 if example else np.zeros(2, np.int32)
        self.shape = np.array([384, 384]) if example else self.canvas
        if example:
            chosen = (self.cores == self.point).all(axis=1)
            require(chosen.sum() == 1, "Example core missing")
            self.cores = self.cores[chosen]
            self.flags = self.flags[chosen]
            self.ids = self.ids[chosen]
        self.windows = np.unique(self.ids).tolist()


class Source:
    """Bind the physical chunks to the checked render record before using them."""
    def __init__(self, plan, stack, proof):
        self.plan, self.stack = plan, Path(stack)
        blob = Path(proof).read_bytes()
        record = json.loads(blob)
        self.proof_hash = sha(blob)
        require(record["id"] == plan.segment, "Incorrect segment")
        require(bool(record.get("example", False)) == plan.example, "Unexpected crop")
        origin = record["origin_yx"] if plan.example else record.get("origin_yx", [0, 0])
        require(origin == plan.base.tolist(), "Wrong raster origin")
        self.files = record["files"]
        check_v2_root(self.stack)
        self.get(".zgroup")
        self.tiles = {tuple(t["start"]): t for t in record["tiles"]}
        require(len(self.tiles) == len(record["tiles"]), "Duplicate chunk coordinates")
        header = json.loads(self.get("0/.zarray"))
        require(header["chunks"] == [109, 128, 128]
                and header["shape"] == [109, *plan.shape.tolist()]
                and header["dtype"] == "|u1" and header["fill_value"] == 0
                and header["order"] == "C" and header["dimension_separator"] == "/"
                and header["compressor"]["id"] == "blosc"
                and not header["filters"] and header["zarr_format"] == 2, "Unexpected Zarr")
        attrs = json.loads(self.get(".zattrs"))
        require(attrs["canvas_size"] == plan.shape[::-1].tolist() and attrs["source_group"] == 0
                and attrs["num_slices"] == 109 and attrs["slice_step"] == 1, "Unexpected geometry")
        check_registration(attrs, 2.399)
        axis = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
        require(axis[0]["scale"] == [2.399]*3 and axis[1]["translation"] == [0]*3,
                "Incorrect physical pitch or translation")
        self.block = functools.lru_cache(maxsize=24)(self._block)

    def input_key(self):
        """Hash the uncompressed model input by global block address, independent of codec."""
        starts = self.plan.starts[self.plan.windows]
        blocks = np.unique((starts[:,None,:] + OFFSETS).reshape(-1,2), axis=0)
        return stamp([[int(y), int(x), self.tiles[y,x]["sha256"]] for y,x in blocks])

    def check_reference(self):
        # The proof hashes are also checked against every chunk while it is being read.
        ref = json.loads((HERE / f"{self.plan.segment}-inputs.json").read_bytes())
        key = "example" if self.plan.example else "full"
        require(ref["segment"] == self.plan.segment and ref[key] == self.input_key(),
                "The 62 input planes do not match the reference run. Check the renderer, build, "
                "origin, normals and source versions before interpreting results.")

    def get(self, key):
        blob = (self.stack / key).read_bytes()
        require(sha(blob) == self.files[key], f"Changed input {key}")
        return blob

    def _block(self, y, x):
        dy, dx = (y, x) - self.plan.base
        require(dy >= 0 and dx >= 0 and dy % 128 == dx % 128 == 0, "Invalid block")
        key = f"0/0/{dy//128}/{dx//128}"
        info = self.tiles[y, x]
        require(key == info["key"] and self.files[key] == info["physical"], f"Wrong key {key}")
        raw = imagecodecs.blosc_decode(self.get(key))
        a = np.frombuffer(raw, dtype=np.uint8).reshape((109, 128, 128))[23:85]
        require(sha(a.tobytes()) == info["sha256"], f"Wrong input planes {key}")
        return a

    def window(self, index):
        y, x = self.plan.starts[index]
        raw = np.empty((62, 256, 256), np.uint8)
        for dy, dx in OFFSETS:
            raw[:, dy:dy+128, dx:dx+128] = self.block(y+dy, x+dx)
        return raw


class Tiles:
    """Tolerate reordering, interruptions and changes in the number of workers."""
    def __init__(self, directory, source, recipe):
        self.path, self.source = Path(directory), source
        self.recipe = recipe
        self.fingerprint = stamp(recipe)

    def name(self, index):
        return self.path / f"window-{index:04}.npz"

    def save(self, index, raw, prob, used):
        meta = dict(job=self.fingerprint, index=index,
                    yx=self.source.plan.starts[index].tolist(), source=sha(raw.tobytes()),
                    output=sha(prob.tobytes()), support=sha(used.tobytes()))
        packed = np.packbits(used)
        publish(self.name(index),
                lambda f: np.savez(f, meta=json.dumps(meta), prob=prob, support=packed))

    def load(self, index, raw=None):
        with np.load(self.name(index), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            prob = data["prob"]
            used = np.unpackbits(data["support"]).reshape((256,256)).view(bool)
        if raw is None:
            raw = self.source.window(index)
        require(prob.shape == (256,256) and prob.dtype == np.float32
                and 0 <= prob.min() <= prob.max() <= 1, f"Bad predictions in window {index}")
        require(np.array_equal(used, np.any(raw, axis=0)), f"Invalid support in window {index}")
        expected = dict(job=self.fingerprint, index=index,
                        yx=self.source.plan.starts[index].tolist(), source=sha(raw.tobytes()),
                        output=sha(prob.tobytes()), support=sha(used.tobytes()))
        require(meta == expected, f"Changed model, inputs, settings or outputs in window {index}")
        return prob, used
