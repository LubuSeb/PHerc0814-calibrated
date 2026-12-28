"""Reproduce the PHerc0814 before-and-after view using a few public CT blocks.

With no options except the output path the input cache is used offline.
--fetch allows public reads. The interactive page runs entirely offline.
--renderer adds a real 109-slice Villa run on one small field.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

from restore import verified_manifest, write_json

HERE = Path(__file__).resolve().parent
FINE = ["20260225160055", "20260226123353"]
RAW = "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr"


def code(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def call(file, *args):
    subprocess.run([sys.executable, "-B", "-u", str(HERE / file), *map(str,args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for all results")
    parser.add_argument("--cache", type=Path, help="Default is a sibling directory named ph0814-cache")
    parser.add_argument("--fetch", action="store_true", help="Allow verified downloads from the public data bucket")
    parser.add_argument("--renderer", type=Path, help="Optional vc_render_tifxyz executable for a 109-plane crop")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--segment", choices=FINE, help="Choose one of the two small examples")
    select.add_argument("--all", action="store_true", help="All eight CT comparisons, no model or renderer needed")
    args = parser.parse_args()
    if args.all and args.renderer:
        parser.error("Choose one fine field for the optional 109-plane run")
    if args.renderer and not args.renderer.is_file():
        parser.error("The renderer path must name the actual executable")
    out = args.output.resolve()
    cache = (args.cache or out.parent / "ph0814-cache").resolve()
    if out.exists() or out.is_relative_to(cache) or cache.is_relative_to(out):
        parser.error("Use a new output directory separate from the input cache")
    if not args.fetch and not (cache/"PHerc0814").is_dir():
        parser.error("Use --fetch once to populate the cache, or point --cache at an existing input mirror")
    if sys.version_info < (3,12):
        parser.error("The pinned preview environment needs Python 3.12 or newer.")
    missing = [k for k in ("numpy","tifffile","scipy","imagecodecs") if not importlib.util.find_spec(k)]
    if missing:
        parser.error("Install requirements-preview.txt first. Missing "+", ".join(missing))
    began = time.monotonic()
    fields = [(args.segment or FINE[0],True)]
    if args.all:
        fields = [(s,True) for s in FINE] + [(s,False) for s in verified_manifest()]
    out.mkdir(parents=True)
    fetch = ["--fetch"] if args.fetch else []
    previews, extra, records = [], [], {}
    for segment,fine in fields:
        name = segment + ("-fine" if fine else "-coarse")
        p = out/name
        print("Checking", name, flush=True)
        call("preview.py", segment, *(["--fine"] if fine else []), "--cache",cache,*fetch,"--output",p)
        info = json.loads((p/"metrics.json").read_bytes())
        records[name] = code(p/"metrics.json")
        previews.append(p)
        print("Nominal pitch",info["archive_pitch_um"],"to",info["pitch_um"],"micrometers.",flush=True)
        if args.renderer:
            source = ["--fetch","--cache",cache] if args.fetch else ["--ct",cache/RAW,"--mesh",cache]
            run = out/"run"
            result = out/"comparison"
            call("render.py",segment,"example","--renderer",args.renderer,*source,"--output",run)
            call("compare.py",run,"--cache",cache,"--output",result)
            extra = ["--rendered",result]
            records["stack"] = code(run/"verified.json")
            records["render_comparison"] = code(result/"metrics.json")
    html = out/"Surface-atlas.html"
    call("gallery.py",*previews,*extra,"--output",html)
    write_json(out/"complete.json",dict(fields=records,atlas=code(html),script=code(Path(__file__)),
               seconds=round(time.monotonic()-began,3)))
    print("Open",html)
    print("The XY view intersects the selected surface at the marked coordinates.")
    print("This checks CT sampling. The traces do not establish sheet identity or text.")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        sys.exit(f"Stopped before completion. {exc}\nKeep the cache and retry with a new output directory.")
