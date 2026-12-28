"""Check a recorded Atlas CT position test against three public raw blocks.

With --fetch this reads 6 MiB in total. With --cache DIR it reads the same
objects from DIR/PHerc0814/volumes/... instead. No files are modified. This
checks the recorded viewer values numerically without starting a browser.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import struct

PROOF = "9a77c697b1c728a7449091352c9151c978ff104770257126b50fbf971fd0c6b3"
HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SIZE = 128 ** 3


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(body):
    return hashlib.sha256(body).hexdigest()


def proof():
    body = Path(__file__).with_name("atlas-proof.json").read_bytes().replace(b"\r\n", b"\n")
    require(checksum(body) == PROOF, "Changed Atlas reference")
    return json.loads(body)


def block(row, cache):
    name = row["path"]
    if cache is not None:
        with (cache / name).open("rb") as f:
            data = f.read(SIZE + 1)
    else:
        conn = http.client.HTTPSConnection(HOST, timeout=30)
        try:
            conn.request("GET", "/" + name, headers={"Accept-Encoding": "identity"})
            reply = conn.getresponse()
            require(reply.status == 200 and reply.getheader("Content-Length") == str(SIZE),
                    "Unexpected raw block response")
            data = reply.read(SIZE)
        finally:
            conn.close()
    require(len(data) == SIZE and checksum(data) == row["sha256"], "Wrong raw block")
    return data


def f32(xyz):
    return list(struct.unpack("<3f", struct.pack("<3f", *xyz)))


def nearest(xyz):
    return [math.floor(x + 0.5) for x in f32(xyz)]


def positions(xyz):
    center = nearest(xyz)
    yield xyz
    yield center
    for distance in (1, 0.49, 0.51):
        for axis in range(3):
            for sign in (1, -1):
                p = center.copy()
                p[axis] += sign * distance
                yield p
    yield [v + 0.5 for v in xyz]


def check(row, data):
    xyz = row["xyz"]
    require(row["axes"] == ["x", "y", "z"] and row["integer_centers"] == [True] * 3,
            "Unexpected viewer coordinates")
    require(row["viewer_xyz"] == f32(xyz) and nearest(xyz) == row["voxel_xyz"],
            "Unexpected viewer position")
    observed = []
    for location in positions(xyz):
        x, y, z = nearest(location)
        require(all(0 <= v < n for v, n in zip((z, y, x), row["shape_zyx"])),
                "Probe outside scan")
        require(row["path"].endswith(f"/0/{z//128}/{y//128}/{x//128}"),
                "Probe in another chunk")
        observed.append(data[(z % 128) * 16384 + (y % 128) * 128 + (x % 128)])
    require(observed == row["values"], "Raw values differ from the recorded viewer samples")
    require(observed[0] == observed[1] and observed[8:14] == [observed[0]] * 6 and
            observed[14:20] == observed[2:8] and observed[-1] != observed[0],
            "Unexpected half-voxel control")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path, help="Local mirror containing PHerc0814/volumes")
    source.add_argument("--fetch", action="store_true", help="Read three public blocks")
    args = parser.parse_args()
    table = proof()
    print("Segment", table["segment"], "March row and column", table["march_yx"])
    print("Each line gives the nearest XYZ, then center, +X, -X, +Y, -Y, +Z, -Z")
    for scan, row in table["records"].items():
        values = check(row, block(row, args.cache))
        print(scan, row["voxel_xyz"], values[1:8], "after adding 0.5", values[-1])


if __name__ == "__main__":
    main()

