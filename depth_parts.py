"""Verify, join or split the six large PHerc0814 depth109 ZIPs.

Use a 64-bit Python 3.12+ installation. No packages or network needed.
These are consecutive byte ranges of the verified ZIP. Each piece is under
2 GiB. Keep their exact filenames. Already verified pieces can be reused
when splitting. Joining always requires a new output file.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
DEPTH = "e6b024690c7e0a4d2a39e7f6c4d742f2d0c7310e57284570f7b98a45f1a4009b"
PARTS = "e1b28082a3044d2102ab502c0ae8ee0463ae678d7a8807fbcf9caa249448b39b"
LIMIT = 1_900_000_000
BLOCK = 4 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == digest, f"Inventory changed: {path.name}")
    return json.loads(raw)


def validate(sid, row, original):
    name = f"PHerc0814-{sid}-depth109.zip"
    require(len(sid) == 14 and sid.isdigit() and row["name"] == name == original["file"]
            and row["bytes"] == original["bytes"] and row["sha256"] == original["sha256"],
            "Unknown depth archive")
    position = 0
    for i, p in enumerate(row["parts"], 1):
        digest = p["sha256"]
        require(p["name"] == f"{name}.part{i:03}" and p["offset"] == position
                and 0 < p["bytes"] == min(LIMIT, row["bytes"]-position)
                and len(digest) == 64 and all(t in "0123456789abcdef" for t in digest),
                f"Inconsistent part {i}")
        position += p["bytes"]
    require(position == row["bytes"], "Incomplete inventory")


def inventory():
    master = read(HERE / "evidence" / "depth-bundles.json", DEPTH)
    lookup = {r["segment"]: r for r in master["entries"] if r["mode"] == "fine"}
    manifest = read(HERE / "depth-parts.json", PARTS)
    rows = manifest["archives"]
    require(manifest["depth_manifest"] == DEPTH and manifest["part_bytes"] == LIMIT and
            len(rows) == 6 and set(rows) == set(lookup), "Wrong release")
    for sid, v in rows.items():
        validate(sid, v, lookup[sid])
    return rows


def existing(base, entry):
    path = base / entry["name"]
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == entry["bytes"],
            f"Missing or incomplete file: {path}")
    return path


def reserve(folder, size):
    folder.mkdir(exist_ok=True, parents=True)
    require(shutil.disk_usage(folder).free >= size, f"Need space for {size:,} bytes in {folder}")


def verify_file(path, entry):
    with path.open("rb") as source:
        require(hashlib.file_digest(source, "sha256").hexdigest() == entry["sha256"],
                f"Different file: {entry['name']}")


@contextmanager
def publish(path, entry):
    """Expose a file only after checking its bytes on disk. A race cannot replace an existing target."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(prefix="vc-parts-", dir=path.parent) as tmp:
        pending = Path(tmp) / "complete"
        with pending.open("xb") as target:
            yield target
            target.flush()
            os.fsync(target.fileno())
        require(pending.stat().st_size == entry["bytes"], "Truncated output")
        verify_file(pending, entry)
        os.link(pending, path)


def copy_part(src, dest, entry, full):
    local = hashlib.sha256()
    remaining = entry["bytes"]
    while remaining:
        buf = src.read(min(BLOCK, remaining))
        require(buf, f"Truncated input for {entry['name']}")
        local.update(buf)
        full.update(buf)
        if dest is not None:
            dest.write(buf)
        remaining -= len(buf)
    require(local.hexdigest() == entry["sha256"], f"Different bytes: {entry['name']}")


def read_parts(row, folder, dest=None):
    combined = hashlib.sha256()
    for part in row["parts"]:
        with existing(folder, part).open("rb") as src:
            copy_part(src, dest, part, combined)
            require(not src.read(1), "Unexpected trailing bytes")
        print("Checked", part["name"], flush=True)
    require(combined.hexdigest() == row["sha256"], "Unexpected combined ZIP digest")


def join(row, folder, dest):
    for entry in row["parts"]:
        existing(folder, entry)
    reserve(dest, row["bytes"])
    with publish(dest / row["name"], row) as out:
        read_parts(row, folder, out)


def split(row, folder, dest):
    source = existing(folder, row)
    present = set()
    for p in row["parts"]:
        if os.path.lexists(dest / p["name"]):
            verify_file(existing(dest, p), p)
            present.add(p["name"])
    reserve(dest, sum(p["bytes"] for p in row["parts"] if p["name"] not in present))
    combined = hashlib.sha256()
    with source.open("rb") as src:
        for p in row["parts"]:
            if p["name"] in present:
                copy_part(src, None, p, combined)
                print("Verified existing", p["name"], flush=True)
            else:
                with publish(dest / p["name"], p) as out:
                    copy_part(src, out, p, combined)
                print("Saved", p["name"], flush=True)
            require(src.tell() == p["offset"] + p["bytes"], "Different part boundary")
        require(not src.read(1) and combined.hexdigest() == row["sha256"], "Unexpected input ZIP digest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", help="14-digit segment ID")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--join", action="store_true", help="Assemble an exact ZIP from the listed files")
    task.add_argument("--check", action="store_true", help="Read and hash all pieces without writing")
    task.add_argument("--split", action="store_true", help="Create pieces from the exact original ZIP")
    parser.add_argument("--source", type=Path, help="Directory holding the files to read")
    parser.add_argument("--output", type=Path, help="Directory for new files on a hard-link capable disk")
    args = parser.parse_args()
    try:
        index = inventory()
        require(args.segment in index, "Unknown segment")
        row = index[args.segment]
        if args.join or args.split:
            require(args.source and args.output, "Supply --source and --output directories")
            (join if args.join else split)(row, args.source, args.output)
        elif args.check:
            require(args.source and not args.output, "Use --source alone with --check")
            read_parts(row, args.source)
        else:
            require(not args.source and not args.output, "Choose --join, --check or --split")
            for part in row["parts"]:
                print(part["sha256"], part["name"], part["bytes"])
        print(row["sha256"], row["name"], row["bytes"])
    except (OSError, KeyError, ValueError) as err:
        parser.exit(1, f"Archive operation stopped: {err}\n")


if __name__ == "__main__":
    main()
