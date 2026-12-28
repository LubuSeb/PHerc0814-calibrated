"""Preview transfer size or prepare a verified input cache for a separate offline render.

Run without --fetch or --verify for a dry run. The two coarse modes share a
cache. Fine volumes can use tens of GiB. "example" needs roughly 210 MiB.
"""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

from compare import EXAMPLES
from fields import FIELDS
from preview import bring, pinned, EXTRA
from render import CHUNK, HEADERS, specification, prepare_ct
from restore import restore_pair, verified_manifest
from windows import require, MASKS


def details(segment,mode):
    kind,recipe,scan,pins,signature = specification(segment,mode)
    entry = verified_manifest()[segment]
    # Include the published comparison for the small examples and the two
    # matched-depth coarse views. The 29-plane case has no 29-plane archive.
    old,previous,d = "",{},0
    if mode=="example" or (mode=="fine" and segment in MASKS):
        ref = pinned("examples.json",EXAMPLES)[segment]
        old,previous,d = ref["relative"],ref["sha256"],109
    elif mode=="coarse28":
        # Include the perpendicular scanner view for offline atlas replay.
        extra = pinned("extra-xy.json",EXTRA)[segment]
        require(all(k not in pins or pins[k] == v for k,v in extra.items()), "Conflicting CT receipts")
        pins = {**pins,**extra}
        ref = pinned("fields.json",FIELDS)[segment]
        old,previous,d = ref["old_key"],{**ref["sha256"],"0/.zarray":ref["old_header"]},28
    sizes = {scan+k:CHUNK for k in pins if k not in HEADERS}
    sizes.update({old+k:d*128*128 for k in previous if k.startswith("0/0/")})
    depth = dict(example=109, fine=109,coarse28=28,coarse=29)[mode]
    side = [384,384] if mode=="example" else recipe["canvas"]
    print(segment,mode,"   ",depth,"x",*side,"   level-zero canvas")
    print("CT and archive blocks",len(sizes),"  %.1f MiB plus headers and two small meshes."%
          (sum(sizes.values())/2**20))
    print("Source",scan)
    print("Recipe SHA-256",signature,flush=True)
    return entry,scan,pins,old,previous,sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("mode",choices=("example","coarse28","coarse","fine"))
    parser.add_argument("--cache",type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--fetch",action="store_true",help="Fetch and verify only missing inputs")
    action.add_argument("--verify",action="store_true",help="Verify all required files offline")
    args = parser.parse_args()
    if args.mode=="example" and args.segment not in MASKS:
        parser.error("Use example with " + " or ".join(MASKS))
    if (args.fetch or args.verify) and not args.cache:
        parser.error("Supply --cache DIR")
    entry,scan,pins,old,previous,sizes = details(args.segment,args.mode)
    if not (args.fetch or args.verify):
        print("Dry run. No network request or local writes.")
        return
    root = args.cache.resolve()
    if args.fetch:
        root.mkdir(exist_ok=True,parents=True)
        needed = sum(n for k,n in sizes.items() if not (root/k).exists())
        require(shutil.disk_usage(root).free > needed + 32*2**20, "Insufficient space for the input cache")
    for item in entry["meshes"].values():
        bring(root,item["key"]+"/",item["sha256"],args.fetch)
    with tempfile.TemporaryDirectory() as work:
        restore_pair(args.segment,Path(work),root)
    if previous:
        bring(root,old,previous,args.fetch)
    args.ct = root/scan
    prepare_ct(args,scan,pins)
    print("Inputs verified. Retain the directory",root)
    print("Offline --ct directory",args.ct)
    print("Offline --mesh directory",root)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError) as exc:
        sys.exit(f"Input preparation stopped. {exc}")
