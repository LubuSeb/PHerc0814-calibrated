"""Read a small full-depth crop from the published ZIPs or their pieces.

Use --plan first. Nothing is downloaded unless --base and --fetch are
both given. Only exact HTTP byte ranges are accepted. A local --source
folder can contain just the listed pieces. The optional block cache works
offline. Only the required compressed and decoded tiles are verified.
For full-volume verification use read_stack.py on the original ZIP.
"""
import argparse
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np

from check_order import pins
from depth_parts import DEPTH, HERE, inventory, read
from read_stack import MODES, PITCH, read_tile, require, sha, slab
from windows import publish

INDEX = "8c53f72a0c12b7bc7026171aa7d6b18f078620a437e03546db794b4a0948083d"


@dataclass(frozen=True)
class Span:
    name: str
    total: int
    offset: int
    length: int

    @property
    def limits(self):
        return f"{self.offset}-{self.offset+self.length-1}"


@dataclass(frozen=True)
class Block:
    row: int
    col: int
    decoded: str
    digest: str | None
    reads: tuple[Span, ...]


def ranges(address, length, parts):
    """Split one stored byte interval at physical file boundaries."""
    position = address
    stop = address + length
    spans = []
    for p in parts:
        start, size = p["offset"], p["bytes"]
        if start <= position < start + size:
            n = min(stop, start + size) - position
            spans.append(Span(p["name"], size, position-start, n))
            position += n
            if position == stop:
                break
    require(address >= 0 and length > 0 and position == stop, "Missing bytes in part list")
    return tuple(spans)


def positions(shape, start, size):
    require(len(start) == len(size) == 2 and
            all(type(n) is int for n in (*start, *size)), "Use integer row and column")
    y, x = start
    h, w = size
    require(0 <= y < y+h <= shape[1] and 0 <= x < x+w <= shape[2],
            "Crop outside the registered chart")
    for r in range(y//128, (y+h+127)//128):
        for c in range(x//128, (x+w+127)//128):
            yield r, c


def plan(sid, mode, start, size, joined=False):
    """Return one verified address per intersecting tile, including zero fill."""
    raw = gzip.decompress((HERE / "tile-addresses.json.gz").read_bytes())
    require(sha(raw) == INDEX, "Wrong tile address index")
    index = json.loads(raw)
    require(index["depth"] == DEPTH and index["format"] == 1, "Wrong release")
    records = read(HERE / "evidence" / "depth-bundles.json", DEPTH)["entries"]
    matches = [r for r in records if r["segment"] == sid and r["mode"] == mode]
    require(len(matches) == 1, "Unknown segment or render")
    record = matches[0]
    shape, codes = pins(sid, mode)
    require(shape == record["shape_zyx"] and shape[0] == MODES[mode], "Inconsistent dimensions")
    table = index["tiles"][record["file"]]
    require(len(table) == len(codes), "Incomplete tile list")
    parts = [dict(name=record["file"], bytes=record["bytes"], offset=0)]
    if mode == "fine" and not joined:
        parts = inventory()[sid]["parts"]
    picks = []
    for r, c in positions(shape, start, size):
        i = r*((shape[2]+127)//128) + c
        digest, spans = None, ()
        if table[i] is not None:
            address, length, digest = table[i]
            spans = ranges(address, length, parts)
        picks.append(Block(r, c, codes[i], digest, spans))
    return shape, picks


def local_reader(folder):
    def get(span):
        path = folder / span.name
        require(path.is_file() and path.stat().st_size == span.total, f"Missing or incomplete {span.name}")
        with path.open("rb") as f:
            f.seek(span.offset)
            body = f.read(span.length)
        require(len(body) == span.length, "Short local read")
        return body
    return get


def check_url(url):
    p = urllib.parse.urlsplit(url)
    require(p.scheme == "https" and p.hostname and p.username is None and p.password is None,
            "Expected a public HTTPS address")
    return p


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def remote_reader(base, opener=None):
    """Use a public HTTPS directory. Stop before reading a full-file response."""
    address = check_url(base)
    require(not address.query and not address.fragment, "Supply the asset directory without query or fragment")
    if opener is None:
        opener = urllib.request.build_opener(SecureRedirect())
    def get(span):
        url = base.rstrip("/") + "/" + span.name
        req = urllib.request.Request(url, headers={"Range":"bytes="+span.limits,
                                                  "Accept-Encoding":"identity"})
        with opener.open(req, timeout=60) as response:
            require(response.status == 206 and
                    response.headers.get("Content-Range") == f"bytes {span.limits}/{span.total}" and
                    response.headers.get("Content-Encoding","identity").lower() == "identity",
                    "Expected the exact byte range. Use local files if the host lacks range support.")
            length = response.headers.get("Content-Length")
            require(length in (None, str(span.length)), "Wrong response length")
            body = response.read(span.length+1)
        require(len(body) == span.length, "Incomplete or excessive range response")
        return body
    return get


def blob_path(cache, key):
    return cache / (key+".blosc") if cache is not None else None


def inspect_cache(blocks, cache):
    """Classify already verified addresses before calculating the transfer budget."""
    hits = set()
    for block in blocks:
        if block.digest is None:
            continue
        path = blob_path(cache, block.digest)
        if path is not None and path.exists():
            require(path.is_file() and path.stat().st_size == sum(s.length for s in block.reads)
                    and sha(path.read_bytes()) == block.digest, f"Bad cached block {path.name}")
            hits.add(block.digest)
    return hits


def cache_verified(path, body):
    """Publish a verified block or check that a concurrent writer stored the same data."""
    path.parent.mkdir(exist_ok=True, parents=True)
    try:
        publish(path, lambda f:f.write(body))
    except FileExistsError:
        require(path.is_file() and path.stat().st_size == len(body) and path.read_bytes() == body,
                f"Conflicting cached block {path.name}")


def extract(sid, mode, start, size, shape, blocks, get, cache, hits):
    """Verify compressed bytes before decoding and clipped pixels before use."""
    y, x = start
    h, w = size
    depth, height, width = shape
    sequence = list(positions(shape, start, size))
    require(sequence == [(b.row, b.col) for b in blocks], "Missing or unordered tile")
    trusted_shape, trusted = pins(sid, mode)
    require(shape == trusted_shape and depth == MODES[mode], "Crop plan and renderer disagree")
    columns = (width+127)//128
    require(all(b.decoded == trusted[b.row*columns+b.col] for b in blocks),
            "Tile references from another surface or depth")
    result = np.empty((depth, h, w), np.uint8)
    for block in blocks:
        r, c = block.row*128, block.col*128
        path = None
        if block.digest is None:
            tile = np.zeros((depth,128,128), np.uint8)
        else:
            path = blob_path(cache, block.digest)
            if block.digest in hits:
                body = path.read_bytes()
            else:
                require(get is not None, "Block unavailable offline. Supply local files or use --base and --fetch.")
                body = b"".join(get(s) for s in block.reads)
            require(sha(body) == block.digest, f"Wrong compressed block at {r}, {c}")
            tile = read_tile(body, [depth,128,128])
        tile = tile[:, :height-r, :width-c]
        require(sha(tile.tobytes()) == block.decoded, f"Wrong decoded block at {r}, {c}")
        if block.digest is not None and path is not None and block.digest not in hits:
            cache_verified(path, body)
            hits.add(block.digest)
        top, left = max(y,r), max(x,c)
        bottom, right = min(y+h,r+128), min(x+w,c+128)
        result[:, top-y:bottom-y, left-x:right-x] = tile[:, top-r:bottom-r, left-c:right-c]
    spacing = PITCH["fine" if mode == "fine" else "coarse"]
    lo, hi = slab(mode)
    return dict(segment=sid, mode=mode, start_yx=np.array(start), full_zyx=np.array(shape),
                nominal_um=spacing, offsets_um=(np.arange(depth)-(depth-1)/2)*spacing,
                input_slice=np.array([lo,hi]), touched=len(blocks), depth_zyx=result,
                support=result[lo:hi].any(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", help="14-digit surface ID")
    parser.add_argument("mode", choices=sorted(MODES), help="fine = March, coarse28 = August, coarse = centered August")
    parser.add_argument("--start", required=True, nargs=2, type=int, metavar=("ROW","COL"))
    parser.add_argument("--size", nargs=2, type=int, default=(128,128), metavar=("HEIGHT","WIDTH"))
    parser.add_argument("--joined", action="store_true", help="Use original March ZIPs instead of .partNNN")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="Local folder holding the required pieces or ZIPs")
    source.add_argument("--base", help="Public HTTPS directory containing the files named in the plan")
    parser.add_argument("--fetch", action="store_true", help="Permit range requests to --base")
    parser.add_argument("--cache", type=Path, help="Optional directory of compressed blocks, named by SHA-256")
    parser.add_argument("--max-mib", type=int, default=64, help="Limit on both new payload and output voxel bytes")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="List file and byte requirements. Never request data.")
    action.add_argument("--save", type=Path, help="Write a new .npz crop with the read_stack.py fields")
    args = parser.parse_args()
    if args.fetch != (args.base is not None):
        parser.error("Use --base together with --fetch")
    if args.save:
        require(args.save.suffix == ".npz" and not os.path.lexists(args.save), "Choose a new .npz")
    shape, blocks = plan(args.segment, args.mode, args.start, args.size, args.joined)
    hits = inspect_cache(blocks, args.cache)
    pending = {}
    for block in blocks:
        if block.digest is not None and block.digest not in hits:
            if args.cache is None or block.digest not in pending:
                pending[block.digest if args.cache is not None else (block.row, block.col)] = block.reads
    spans = [s for row in pending.values() for s in row]
    needed = sum(s.length for s in spans)
    voxels = shape[0] * args.size[0] * args.size[1]
    print(f"Tiles {len(blocks)}, reads {len(spans)}, {needed} new payload bytes, {voxels} output voxel bytes")
    for name in sorted({s.name for s in spans}):
        print(name, sum(s.length for s in spans if s.name == name), "bytes")
    if args.plan:
        return
    require(max(needed, voxels) <= args.max_mib * 2**20, "Exceeds --max-mib. Reduce crop or raise the limit.")
    get = None
    if args.source is not None:
        get = local_reader(args.source)
    elif args.fetch:
        get = remote_reader(args.base)
    fields = extract(args.segment, args.mode, args.start, args.size, shape, blocks, get, args.cache, hits)
    args.save.parent.mkdir(exist_ok=True, parents=True)
    publish(args.save, lambda f:np.savez_compressed(f, **fields))
    print("Saved", args.save, "supported", int(fields["support"].sum()),
          "crop SHA-256", sha(fields["depth_zyx"].tobytes()))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as err:
        raise SystemExit(f"Tile read stopped. {err}") from err
