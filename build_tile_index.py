"""Rebuild the optional tile addresses from the 18 original depth ZIPs.

Use the intact archives (join the six large ones first). This reads all
archive bytes, validates the package metadata and embedded level-zero
manifest, then locates the stored, already Blosc-compressed tile bodies.
The printed digest covers the uncompressed canonical JSON.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import zipfile

from depth_parts import DEPTH, HERE, read
from read_stack import describe, identities, source
from stackcheck import require, sha
from windows import publish


def body_start(stream, entry, end):
    """Check the local header independently of the central directory."""
    stream.seek(entry.header_offset)
    head = stream.read(30)
    require(len(head) == 30, "Truncated ZIP header")
    sig, _, flags, mode, _, _, _, _, _, name, extra = struct.unpack("<4s5H3I2H", head)
    require(sig == b"PK\x03\x04" and flags == entry.flag_bits == 8
            and mode == entry.compress_type == zipfile.ZIP_STORED
            and 0 < entry.compress_size == entry.file_size <= 2_000_000
            and stream.read(name) == entry.filename.encode("ascii"), "Unexpected tile layout")
    start = stream.tell() + extra
    require(start + entry.file_size + 16 == end, "Unexpected tile boundary")
    return start


def index_zip(path, record):
    require(path.name == record["file"] and path.stat().st_size == record["bytes"],
            "Unexpected archive size or name")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"],
                "Use the original ZIP without repacking")
    with source(path) as (names, loader):
        files, get = identities(names, loader)
        segment, mode, _, _, shape, _ = describe(files, get)
    require((segment, mode, shape) == (record["segment"], record["mode"], record["shape_zyx"]),
            "Wrong surface geometry")
    prefix = "stack.zarr/0/0/"
    cols = (shape[2]+127)//128
    tiles = [None] * (((shape[1]+127)//128) * cols)
    with path.open("rb") as stream, zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        start = items[0].filename.split("/")[0] + "/"
        for i, item in enumerate(items):
            key = item.filename[len(start):]
            if not key.startswith(prefix):
                continue
            row, col = map(int, key[len(prefix):].split("/"))
            slot = row * cols + col
            require(0 <= row*128 < shape[1] and 0 <= col < cols and tiles[slot] is None
                    and key == f"{prefix}{row}/{col}" and i+1 < len(items), "Unexpected tile")
            address = body_start(stream, item, items[i+1].header_offset)
            tiles[slot] = [address, item.file_size, files[key]]
    require(sum(v is not None for v in tiles) == sum(k.startswith(prefix) for k in files),
            "Incomplete tile inventory")
    return tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing 18 original depth ZIPs")
    parser.add_argument("--save", type=Path, required=True, help="New .json.gz index")
    args = parser.parse_args()
    require(not args.save.exists() and args.save.name.endswith(".json.gz"), "Choose a new .json.gz")
    records = read(HERE / "evidence" / "depth-bundles.json", DEPTH)["entries"]
    tables = {}
    for r in sorted(records, key=lambda x:x["file"]):
        name = r["file"]
        tables[name] = index_zip(args.folder / name, r)
        print(name, sum(v is not None for v in tables[name]), "of", len(tables[name]), flush=True)
    require(len(tables) == 18, "Incomplete archive list")
    data = {"depth":DEPTH, "tiles":tables, "format":1}
    raw = json.dumps(data, sort_keys=True, separators=(",",":")).encode()
    out = gzip.compress(raw, compresslevel=6, mtime=0)
    args.save.parent.mkdir(exist_ok=True, parents=True)
    publish(args.save, lambda f:f.write(out))
    require(gzip.decompress(args.save.read_bytes()) == raw, "Written index changed")
    print("JSON SHA-256", sha(raw), "compressed bytes", len(out))


if __name__ == "__main__":
    main()
