"""Check PHerc0814 catalog identities offline against a local copy of metadata.json.

Compares paths, target volumes, revisions and supersession. This does not
download any image files, apply metadata edits or test their pixel content.
"""
import argparse
import gzip
import json
from pathlib import Path
from urllib.parse import urlsplit

from restore import sha, verified_manifest

HERE = Path(__file__).resolve().parent
REFERENCE = "c53f44824618c85c2b015f97176334e142904950081625c93ebf4e0ca5aac301"
KINDS = {"tifxyz-transformed","layers-zarr","ink-detection","ink-detection-downsampled"}


def manifest():
    raw = (HERE / "catalog-links.json").read_bytes().replace(b"\r\n",b"\n")
    if sha(raw)!=REFERENCE:
        raise ValueError("Unexpected catalog reference")
    ref = json.loads(raw)
    meshes = verified_manifest()
    if set(ref["segments"])!=set(meshes):
        raise ValueError("Segment manifest mismatch")
    for seg, record in ref["segments"].items():
        for label, mode in (("march","fine"),("august-t2","coarse")):
            pair = meshes[seg]["meshes"][mode]
            mesh = record["assets"][label+"_mesh"]
            if (not mesh["url"].endswith("/"+pair["key"]+"/")
                    or mesh["meta_sha256"]!=pair["sha256"]["meta.json"]):
                raise ValueError(f"{seg} {mode} reference does not match the mesh")
    return ref


def compare(segments, ref, same_snapshot=False):
    """Report differences in the four relevant asset kinds, including additions."""
    changes = []
    for seg, item in ref["segments"].items():
        expected = {urlsplit(a["url"]).path.lstrip("/"):a for a in item["assets"].values()}
        seen = set()
        for index, value in enumerate(segments.get(seg,{}).get("data",())):
            kind = value["type"]
            if kind not in KINDS:
                continue
            origins = value["origins"]
            if len(origins)!=1:
                changes.append(f"{seg} data/{index} has {len(origins)} origins")
                continue
            path = origins[0]["path"]
            if path in seen:
                changes.append("duplicate "+path)
            seen.add(path)
            if path not in expected:
                changes.append("added "+path)
                continue
            old = expected[path]
            replaced = ((value.get("properties") or {}).get("superseded_by") or {}).get("path")
            if (kind!=old["kind"] or value["parameters"]!=old["parameters"]
                    or replaced!=old.get("superseded_by")):
                changes.append("changed "+path)
            if same_snapshot and not old["id"].endswith(f"/data/{index}"):
                changes.append("snapshot ID mismatch "+path)
        for key in sorted(expected.keys()-seen):
            changes.append("missing "+key)
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata",type=Path,help="Local metadata.json, plain or gzip")
    args = parser.parse_args()
    ref = manifest()
    source = args.metadata.read_bytes()
    same = sha(source)==ref["snapshot"]["sha256"]
    if source.startswith(b"\x1f\x8b"):
        source = gzip.decompress(source)
    segments = json.loads(source)["samples"]["PHerc0814"]["segments"]
    changes = compare(segments,ref,same)
    if changes:
        for msg in changes:
            print(msg)
        raise SystemExit("Catalog assignments differ. Reconcile these entries before use.")
    print("Matched",sum(ref["counts"].values()),"PHerc0814 catalog paths and assignments.")
    if same:
        print("Exact historical snapshot. All listed data indices match.")
    else:
        print("Different snapshot. Resolve IDs from paths again. Do not reuse the saved IDs.")
    print("This check cannot detect new bytes at an unchanged URL.")


if __name__=="__main__":
    main()
