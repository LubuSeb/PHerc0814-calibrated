"""Reproduce the PHerc0814 Scan-bridge comparison with a pinned upstream checkout.

Only this optional integration test imports external source files. It copies
a verified subset into temporary storage. The normal entry point for the
small independent replay is check_bridge.py. See docs/BRIDGE.md.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
import zlib

import numpy as np

from canonical import file_hash
from restore import ROOT, restore_pair, sha, verified_manifest
from windows import publish, require

EXPECTED = "baf652c2b1bfa9ebba454ee5a9d88264beead2dde17dd71cbd89400d5ecf9d01"
SAMPLE = "PHerc0814"
NAMES = ("older", "same", "carried")
SIDE = 384


def manifest():
    b = Path(__file__).with_name("bridge-replay.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(b) == EXPECTED, "Unexpected comparison inputs")
    return json.loads(b)


def verified_subset(upstream, dest, files):
    for name, digest in files.items():
        raw = (upstream / name).read_bytes()
        if sha(raw) != digest:
            raw = raw.replace(b"\r\n", b"\n")
        require(sha(raw) == digest, f"Wrong upstream file {name}")
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(raw)


def request(url, size, bounds=None):
    """Fetch only one fixed object or one byte range, requiring exact length."""
    headers = {} if bounds is None else {"Range": f"bytes={bounds[0]}-{bounds[1]}"}
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as stream:
                require(stream.status == (200 if bounds is None else 206), "Unexpected HTTP status")
                if bounds is not None:
                    left, right, total = bounds
                    require(stream.headers.get("Content-Range") == f"bytes {left}-{right}/{total}",
                            "Server returned a different CT range")
                data = stream.read(size + 1)
                require(len(data) == size, "Incomplete download")
                return data
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


class Inputs:
    def __init__(self, base, fetch):
        self.base = base
        self.fetch = fetch
        self.lock = threading.Lock()
        self.downloaded = 0

    def get(self, url, name, size, digest, bounds=None):
        target = self.base / name
        hit = os.path.lexists(target)
        if hit:
            require(target.is_file() and target.stat().st_size == size, f"Wrong input size {target}")
            data = target.read_bytes()
        else:
            if not self.fetch:
                raise FileNotFoundError(f"Missing input {target}. Add --fetch for missing files.")
            data = request(url, size, bounds)
        if digest:
            require(sha(data) == digest, f"Changed input {target}")
        if not hit:
            with self.lock:
                target.parent.mkdir(parents=True, exist_ok=True)
                publish(target, lambda f: f.write(data))
                self.downloaded += len(data)
        return data

    def weights(self, spec, work):
        name = spec["name"]
        data = self.get(f"https://huggingface.co/{spec['repo']}/resolve/{spec['ref']}/{name}",
                        name, spec["bytes"], spec["sha256"])
        target = work / "evidence" / name
        with target.open("xb") as out:
            out.write(data)
        require(file_hash(target) == spec["sha256"], "Reader weight copy changed")

    def mesh(self, row, sid):
        for name, (size, digest) in row["files"].items():
            key = row["path"] + "/" + name
            self.get(ROOT + quote(key), key, size, digest)
        if row["restored"]:
            # The normal repair prepares both meshes. Fetch the paired March files too.
            entry = verified_manifest()[sid]["meshes"]["fine"]
            for name, digest in entry["sha256"].items():
                key = entry["key"] + "/" + name
                target = self.base / key
                if not target.is_file():
                    from check_bridge import source
                    raw = source(self.base, key, digest, self.fetch)
                    self.downloaded += len(raw)
                require(file_hash(target) == digest, "Changed March mesh")
        return self.base / row["path"]

    def key(self, row, sid):
        key, size, digest = row["key"]
        return self.get(ROOT + quote(key), "key-" + sid + ".tif", size, digest)


class Raster:
    """Supply the pinned sharded CT arrays. Verify each decoded 64-cube before inference."""
    def __init__(self, cache, scans):
        self.cache = cache
        self.bases = {ROOT + SAMPLE + "/volumes/" + item["file"] + "/0": item for item in scans.values()}
        self.open = True

    def fetch(self, base, name, span=None, **_):
        require(base in self.bases and self.open, "Unplanned CT request")
        item = self.bases[base]
        if name == ".zarray":
            return None  # The snapshot is v3.
        url = base + "/" + name
        if name == "zarr.json":
            return self.cache.get(url, "ct/" + item["sha256"], item["bytes"], item["sha256"])
        require(name.startswith("c/") and name[2:] in item["index"], "Unexpected CT shard")
        digest, total = item["index"][name[2:]]
        if tuple(span) == (-65540,):
            left, right = total - 65540, total - 1
        else:
            left, right = map(int, span)
            require(0 <= left <= right < total - 65540 and right - left < 10 << 20, "Invalid CT span")
            digest = None  # The decoder output is pinned by pixel hash below.
        ident = sha(f"{url}|{left}|{right}".encode())
        return self.cache.get(url, "ct/" + ident, right - left + 1, digest, (left, right, total))

    @contextlib.contextmanager
    def load(self, module, blocks):
        previous = module.fetch
        module.fetch = self.fetch
        volumes = {}
        try:
            for base, item in self.bases.items():
                scan = item["file"][:14]
                chunks = {tuple(map(int, key.split("/"))): item["pixels"][key] for key in blocks[scan]}
                volume = module.Volume(base, threads=3, keep=len(chunks)+1)
                volumes[scan] = volume
                require(volume.version == 3 and volume.chunk == (64,)*3 and volume.dtype == np.uint8
                        and volume.per == (16,)*3, "Unexpected CT layout")
                volume.load(list(chunks))
                require(set(volume.mem) == set(chunks), "Incomplete CT coverage")
                for c, digest in chunks.items():
                    data = volume.mem[c]
                    require(data is not None and sha(data.tobytes()) == digest, f"Wrong CT pixels {scan} {c}")
            self.open = False
            yield volumes
        finally:
            # Volume.load may raise while another index request is still queued.
            # Keep our local-only fetcher installed until no worker can use it.
            self.open = False
            try:
                for volume in volumes.values():
                    volume.pool.shutdown()
            finally:
                module.fetch = previous


def keyed(ink, row, data, shape):
    # Replay discovery at the pinned key. No dependence on future directory contents.
    item = row["key"][0]
    old_open, old_fetch = ink.urlopen, ink.fetch
    def listing(url, **kwargs):
        prefix = item.rsplit("/", 1)[0] + "/"
        require(url == ROOT + "?list-type=2&prefix=" + quote(prefix), "Unexpected reference lookup")
        return io.BytesIO(("<Key>" + item + "</Key>").encode())
    def tiff(base, key):
        require(base == ROOT and key == item, "Unexpected reference")
        return data
    try:
        ink.urlopen, ink.fetch = listing, tiff
        key = ink.Key(ROOT + row["path"], shape)
        require(key.a is not None, "No reference found")
        return key
    finally:
        ink.urlopen, ink.fetch = old_open, old_fetch


def geometry_first(grid, step, name):
    from check_bridge import complete
    require(step == 20, "Geometry sensitivity requires step 20")
    choices = complete(np.isfinite(grid[..., 0]), 21)
    rng = np.random.default_rng([2026, zlib.crc32(name.encode())])
    return (rng.permutation(choices)[0] * 20).tolist()


def choose(ink, cache, scratch, row, sid, geometry):
    source = cache.mesh(row, sid)
    ref = cache.key(row, sid)
    original, meta = ink.read_surface(str(source))
    def select(grid, m):
        step = 1 / m["scale"][0]
        key = keyed(ink, row, ref, [n * step for n in grid.shape[:2]])
        rng = np.random.default_rng([2026, zlib.crc32(row["name"].encode())])
        pos = ink.spot(grid, step, key, rng)
        return step, key, list(pos) if pos else None
    step, key, before = select(original, meta)
    require(before == row["before"], f"Published placement changed for {sid}")
    grid, after = original, before
    if row["restored"]:
        result = restore_pair(sid, scratch, cache.base) / source.name
        require(file_hash(result / "meta.json") == row["restored"], "Unexpected repaired scale")
        grid, updated = ink.read_surface(str(result))
        require(np.array_equal(grid, original, equal_nan=True)
                and updated == dict(meta, scale=updated["scale"]), "More than scale changed")
        step, key, after = select(grid, updated)
    require(step == row["step"] and after == row["after"], f"Position changed for {sid}")
    if geometry:
        if after:
            original_answer = key.at(*after, SIDE, SIDE)
            require(sha(original_answer.tobytes()) == row["answer"], f"Original reference crop changed for {sid}")
        after = geometry_first(grid, step, row["name"])
        require(after == row["geometry"], "Geometry-only position changed")
    answer = key.at(*after, SIDE, SIDE) if after else None
    if after:
        expected = row["geometry_answer" if geometry else "answer"]
        require(sha(answer.tobytes()) == expected, f"Reference crop changed for {sid}")
    return grid, step, after, answer


def describe(ink, score, key):
    for a in (score, key):
        require(a.shape == (SIDE, SIDE) and np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1,
                "Invalid full-size probability field")
    area, ref = [a[32:-32, 32:-32].astype(float) for a in (score, key)]
    require(area.shape == ref.shape == (320, 320) and np.isfinite(area).all()
            and np.isfinite(ref).all(), "Bad inference field")
    return dict(correlation=ink.alike(score, key), constant=bool(min(area.std(), ref.std()) <= 1e-6),
                pixels=sha(score.tobytes()))


def reopened_check(ink, reader, array, transform, grid, step, pos, folder, direct_score):
    """Compare the CLI's float32 T2 mesh to the in-memory CT sampling route."""
    saved, meta = ink.read_surface(str(folder))
    original = transform.points(grid)
    tag = meta["carried"]
    require(tag["from_volume"] == transform.source and tag["to_volume"] == transform.target
            and len(meta["scale"]) == 2 and all(1 / k == step for k in meta["scale"])
            and np.array_equal(saved, original.astype(np.float32), equal_nan=True),
            "Wrong December T2 mesh or scale. Verify the carry_surfaces.py output first.")
    def layers(mesh):
        return ink.layers(array, mesh, step, *pos, SIDE, SIDE)
    a, b = layers(original), layers(saved)
    require(a.dtype == b.dtype == np.uint8 and a.shape == b.shape == (17, SIDE, SIDE),
            "Unexpected CT inputs")
    replay = reader(b)
    score = describe(ink, replay, direct_score)
    pixels = np.abs(a.astype(np.int16) - b)
    delta = np.abs(direct_score.astype(float) - replay.astype(float))
    return dict(ct_sha256=[sha(x.tobytes()) for x in (a, b)], samples=a.size,
                changed=int((pixels != 0).sum()), max_gray_change=int(pixels.max()),
                score=score, mean_abs=float(delta.mean()), max_abs=float(delta.max()),
                changes_at_half=int(((replay >= .5) != (direct_score >= .5)).sum()))


def direct(ink, volume, reader, cache, meta, root, row, grid, step, pos, geometry, reopened=None):
    field = "geometry_blocks" if geometry and row["geometry"] != row["after"] else "after_blocks"
    require(field in row, "No CT plan for this selection")
    transform = ink.Transform(str(root / meta["transform"]), backward=True)
    _, new, old = next(p for p in ink.pairs() if p[0] == SAMPLE)
    require(transform.source == meta["scans"][old]["file"]
            and transform.target == meta["scans"][new]["file"], "Transform mismatch")
    with Raster(cache, meta["scans"]).load(volume, row[field]) as arrays:
        scores = ink.three(reader, [arrays[new], arrays[old]], transform, grid, step, *pos, SIDE, SIDE)
        comparison = None
        if reopened:
            name = Path(row["path"]).name.replace(old, new)
            comparison = reopened_check(ink, reader, arrays[new], transform, grid, step, pos,
                                        reopened / name, scores[2])
        return scores, comparison


def from_depth(reader, folder, sid, pos):
    from read_stack import crop
    field = crop(folder / f"PHerc0814-{sid}-depth28.zip", pos, [SIDE, SIDE])
    require(field["segment"] == sid and field["mode"] == "coarse28", "Unexpected depth package")
    # Offsets -8.5 to +7.5. The regular Reader export instead uses 6:23.
    return reader(field["depth_zyx"][5:22])

def inner_xyz(grid, step, pos):
    """The 320-square scored region on its August surface, before offsetting in depth."""
    from scipy.ndimage import map_coordinates
    centers = [(np.arange(32, SIDE - 32) + start + .5) / step for start in pos]
    ij = np.meshgrid(*centers, indexing="ij")
    result = np.stack([map_coordinates(grid[..., i], ij, order=1, mode="nearest")
                       for i in range(3)], axis=-1).reshape(-1, 3)
    require(np.isfinite(result).all(), "Invalid coordinates inside the overlap comparison")
    return result


def shared_area(points):
    from scipy.spatial import cKDTree
    earlier, later = "20250925182632", "20250928235954"
    distances, _ = cKDTree(points[earlier]).query(points[later], workers=1)
    return dict(control=earlier, restored=later, points=len(distances),
                within_two=int((distances < 2).sum()), median_voxels=float(np.median(distances)))


def run(args, work):
    meta = manifest()
    rows = meta["rows"]
    targets = [k for k, r in rows.items() if r["restored"]]
    if args.segment:
        require(args.segment in rows, "Unknown segment")
        targets = [args.segment]
    if args.all_19:
        targets = list(rows)
    require(not args.geometry or all(rows[k]["restored"] for k in targets),
            "Use geometry only for the six restored surfaces")
    require(not args.depth or all(rows[k]["restored"] for k in targets),
            "Only the six restored surfaces have a depth package")
    require(not args.reopened or (args.direct and all(rows[k]["restored"] for k in targets)),
            "Use --reopened with --direct on the six restored surfaces only")
    if args.direct:
        require(all(rows[k]["restored"] or k == meta["reference"] for k in targets),
                "The direct plan covers the six repairs plus one unchanged control")
    require(not args.output or not os.path.lexists(args.output), "Choose a new report file")
    if args.chart_key:
        require(args.segment and not args.geometry and rows[args.segment]["restored"],
                "--chart-key requires one restored segment with the normal activity gate")
    if args.compare_chart:
        require(args.segment and args.direct and rows[args.segment]["restored"],
                "--compare-chart requires --direct and one restored segment")
    cache = Inputs(args.cache, args.fetch)
    verified_subset(args.upstream, work, meta["files"])
    sys.path[:0] = [str(work), str(work / "evidence")]
    import ink
    from scan_bridge import volume, carry, find
    import segments
    for module, name in [(ink, "evidence/ink.py"), (volume, "scan_bridge/volume.py"),
                         (carry, "scan_bridge/carry.py"), (find, "scan_bridge/find.py"),
                         (segments, "evidence/segments.py")]:
        require(Path(module.__file__).resolve() == (work / name).resolve(), "Unexpected module path")
    table = json.loads((work / "evidence/data/ink.json").read_bytes())
    original = {v["segment"]: v for v in table if v["sample"] == SAMPLE}
    require({k: v["place"] for k, v in original.items()} == {r["name"]: r["before"] for r in rows.values()},
            "Original published positions differ")
    require(ink.SIDE == SIDE and ink.BUCKET == ROOT, "Upstream constants changed")
    result, corners = {}, {}
    reader = None
    for sid in targets:
        row = rows[sid]
        grid, step, pos, answer = choose(ink, cache, work / "restored", row, sid, args.geometry)
        record = dict(reference=row["before"], selection=row["after"], tested=pos)
        result[sid] = record
        if args.all_19 and sid in ("20250925182632", "20250928235954"):
            corners[sid] = inner_xyz(grid, step, pos)
        print(sid, "original", row["before"], "restored or control", row["after"],
              "geometry first" if args.geometry else "tested", pos, flush=True)
        if args.chart_key:
            from chart_key import change_reference, INDEX
            cache_key = keyed(ink, row, cache.key(row, sid), [n * step for n in grid.shape[:2]])
            row, pos, answer, comparison = change_reference(
                ink, cache_key, grid, row, sid, args.chart_key, meta)
            record.update(tested=pos, key_comparison=comparison,
                          key_inventory=INDEX, scoring_reference="fresh March display TIFF")
            summary = comparison["outcomes"]["fresh"]
            print("  fresh key", pos, "rank", summary["rank"], "active", summary["active"], flush=True)
        if args.compare_chart and pos is None:
            print("  No field passed the historical gate. No chart compared or model run.",
                  "Use --geometry for the separate geometry-only check.", flush=True)
        if pos is None or not (args.direct or args.depth):
            continue
        if reader is None:
            cache.weights(meta["weights"], work)
            # Never allow Reader to fall back to a floating upstream model URL.
            old_fetch = ink.fetch
            def unavailable(*args, **kwargs):
                raise FileNotFoundError("Verified model missing from working copy")
            try:
                ink.fetch = unavailable
                reader = ink.Reader(threads=1)
            finally:
                ink.fetch = old_fetch
        if args.direct:
            outs, check = direct(ink, volume, reader, cache, meta, work, row, grid, step, pos,
                                 args.geometry, args.reopened)
            if args.compare_chart:
                from chart_key import registered
                record["fixed_position"] = registered(
                    args.compare_chart, sid, pos, answer, dict(zip(NAMES, outs, strict=True)))
            if check:
                record["reopened"] = check
                print("  changed CT samples after saving", check["changed"], "of", check["samples"],
                      "maximum change", check["max_gray_change"], flush=True)
            record["direct"] = {n: describe(ink, a, answer) for n, a in zip(NAMES, outs, strict=True)}
            record["older_vs_december"] = {n: describe(ink, a, outs[0]) for n, a in zip(NAMES[1:], outs[1:])}
            if sid == meta["reference"]:
                record["control_delta"] = {n: round(record["direct"][n]["correlation"], 4)
                                           - original[row["name"]][n] for n in NAMES}
            print("  against reference", *(round(record["direct"][n]["correlation"], 4) for n in NAMES),
                  flush=True)
        if args.depth:
            score = from_depth(reader, args.depth, sid, pos)
            record["depth"] = describe(ink, score, answer)
            print("  staged August", round(record["depth"]["correlation"], 4), flush=True)
            if args.direct:
                diff = np.abs(score.astype(float) - outs[0].astype(float))
                record["substitution"] = dict(central=describe(ink, score, outs[0]), mean_abs=float(diff.mean()),
                                              max_abs=float(diff.max()), changes_at_half=int(((score >= .5) !=
                                                                                             (outs[0] >= .5)).sum()))
                print("  mean absolute change", record["substitution"]["mean_abs"])
    overlap = shared_area(corners) if args.all_19 else None
    if overlap:
        require(overlap["within_two"] == 94256 and overlap["points"] == 102400, "Unexpected shared area")
        print("Restored points within two voxels of the old control", overlap["within_two"], "of", overlap["points"])
    print("Selected", sum(r["selection"] is not None for r in result.values()), "of", len(result),
          "under the original rule. Downloaded", cache.downloaded, "bytes.")
    if args.chart_key:
        print("With a different key, tested", result[args.segment]["tested"],
              "against the fresh March prediction.")
    if args.output:
        report = dict(snapshot=EXPECTED, geometry=args.geometry, results=result)
        if overlap:
            report["overlap"] = overlap
        body = (json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
        publish(args.output, lambda f: f.write(body))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True, help="Local checkout of Scan-bridge at the pinned revision")
    p.add_argument("--cache", type=Path, required=True, help="Use a short input cache path")
    p.add_argument("--fetch", action="store_true", help="Download missing public inputs")
    p.add_argument("--output", type=Path, help="New report file")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--segment", help="One 14-digit ID. Default is the six repairs")
    group.add_argument("--all-19", action="store_true", help="Selection only. Includes large reference files")
    p.add_argument("--geometry", action="store_true", help="Also select the first shuffled whole field ignoring activity")
    p.add_argument("--direct", action="store_true", help="Run the three original CT conditions on CPU")
    p.add_argument("--reopened", type=Path, help="Also test the December T2 meshes written by carry_surfaces.py")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare-chart", type=Path,
                      help="With --direct --segment, compare registered March maps at the same location. Use --geometry for 055")
    mode.add_argument("--chart-key", type=Path,
                   help="With --segment, also try a fresh March chart. Subsequent runs use its key and position")
    p.add_argument("--depth", type=Path, help="Folder of depth28 ZIPs. Run the same Reader on these instead or as well")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="sbr-") as work:
        run(args, Path(work))


if __name__ == "__main__":
    main()
