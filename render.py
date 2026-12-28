"""Re-render a pinned PHerc0814 segment with Villa, with no change to the original.

Each mode verifies the exact source objects it needs. Keep the output separate
from both the inputs and the download cache. Always use a new output directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

from canonical import VILLA, file_hash
from restore import ROOT, PITCH, restore_pair, sha, verified_manifest, write_json
from stackcheck import check_stack, check_stored, require
from support import verify_presence
from windows import HERE, MASKS, OFFSETS, Plan, publish

HEADERS = [".zattrs", ".zgroup", *(f"{i}/.zarray" for i in range(6))]
CHUNK = 128**3


def specification(segment, mode):
    fine = mode in ("example","fine")
    expected_blocks(segment, mode)
    if fine and segment in MASKS:
        ref = json.loads((HERE / f"{segment}-inputs.json").read_bytes())
        key = "example" if mode == "example" else "full"
        require(ref["segment"] == segment and len(bytes.fromhex(ref[key])) == 32
                and ref["planes"] == [23,85], "Expected the published input reference")
        Plan(segment, mode == "example")
    tag = f"fine-{segment}" if fine else "coarse"
    table = HERE / f"{tag}.json.gz"
    expected = json.loads((HERE / "sources.json").read_bytes())[tag]
    body = table.read_bytes()
    require(sha(body) == expected, f"Changed source list {tag}")
    records = json.loads(gzip.decompress(body))
    spec = records["segments"][segment]
    example = mode == "example"
    keys = HEADERS + spec["example" if example else "chunks"]
    files = {k: records["sha256"][k] for k in keys}
    scan = records["scan"]
    if fine and segment in MASKS:
        require(ref["normal"] == "flipped" and ref["interpolation"] == "linear"
                and ref["volume"] == scan, "Wrong orientation, interpolation or volume")
    kind = "fine" if fine else "coarse"
    require(records["mode"] == kind and scan.startswith("PHerc0814/volumes/"), "Wrong scan")
    require(len(keys) == len(files), "Duplicate keys")
    return kind, spec, scan, files, expected


def cache_file(root, key, expected, scan):
    path = root/key
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(ROOT + scan + key, timeout=90) as stream:
                    data = stream.read(CHUNK+1)
                require(sha(data) == expected, f"Upstream data changed at {scan}{key}")
                publish(path, lambda f: f.write(data))
                break
            except FileExistsError:
                break  # Verify the completed file below.
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    require(file_hash(path) == expected, f"Local copy changed at {path}")


def cache_meshes(root, segment):
    """Reuse the same eight source files as prepare.py, including on an offline rerun."""
    for mesh in verified_manifest()[segment]["meshes"].values():
        for name,expected in mesh["sha256"].items():
            cache_file(root,mesh["key"]+"/"+name,expected,"")
    return root


def stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_blocks(root, scan, files, fetch, workers, seen):
    """Reuse a digest only inside this one run, on the same immutable CT mirror.

    Never save a bypass token. All bytes are rehashed on a later invocation.
    Another writer must not change the mirror, including between segments.
    """
    def one(item):
        key, expected = item
        path = root/key
        before = stamp(path) if path.exists() else None
        previous = seen.get(path)
        if previous is not None:
            require(previous==(scan,expected,before), f"Shared input changed at {path}")
            return path,previous,True
        if fetch:
            cache_file(root,key,expected,scan)
        else:
            require(file_hash(path)==expected, f"Wrong data at {path}")
        after = stamp(path)
        require(before is None or before==after, f"File changed during verification at {path}")
        return path,(scan,expected,after),False

    items = list(files.items())
    shared = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(items),64):
            # One batch has distinct keys. Update the table after all readers finish.
            verified = list(pool.map(one,items[start:start+64]))
            for path,entry,reused in verified:
                seen[path] = entry
                shared += int(reused)
            if start % 512 == 0:
                print("Verified",start+len(verified),"/",len(items),flush=True)
    print("Newly hashed",len(items)-shared,"shared in this run",shared,flush=True)


def check_stamps(root, files, seen):
    for key in files:
        p = root/key
        require(stamp(p)==seen[p][2],f"CT input changed during rendering at {p}")


def prepare_ct(args, scan, files, seen=None):
    if args.fetch:
        root = args.cache / scan
    else:
        root = args.ct.resolve(strict=True)
    for name in (".zmetadata","zarr.json","0/zarr.json"):
        require(not (root/name).exists(), f"Unexpected {name} in the CT mirror. Use a clean input root.")
    total = len(files) - len(HEADERS)
    print(f"{scan}   {total} raw chunks ({total * 2} MiB) plus headers", flush=True)
    root = root.resolve()
    workers = 4 if args.fetch else getattr(args, "readers", 1)
    verify_blocks(root,scan,files,args.fetch,workers,{} if seen is None else seen)
    return root.resolve(strict=True)


def expected_blocks(segment, mode):
    data = (HERE / "support.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(data) == "23e5857f414cb1ea27ba130c268d7ea0e1f52ee4b96877a4c7ba054760ebc192",
            "The geometry support table has changed")
    if mode == "example" and segment not in MASKS:
        raise ValueError("The two 384-pixel examples are " + " and ".join(MASKS))
    return json.loads(data)[segment]["coarse" if mode == "coarse28" else mode]


def check_render(path, segment, mode, origin, shape, spacing, *, stored=None, observe=None):
    blocks = set()
    entries = []
    occupied = []
    decoded = hashlib.sha256()
    if mode in ("fine","example") and segment in MASKS:
        plan = Plan(segment,mode == "example")
        require(plan.base.tolist() == origin and plan.shape.tolist() == shape[1:], "Misplaced raster")
        for index in plan.windows:
            for row in plan.starts[index] + OFFSETS:
                blocks.add(tuple(row))

    def visit(r,c,tile,key,digest):
        # Include clipped edges and fill-value tiles in row-major block order.
        decoded.update(tile.tobytes())
        if observe is not None:
            observe(r,c,tile)
        if digest and tile.any():
            occupied.append((r,c))
        y,x = r+origin[0],c+origin[1]
        if (y,x) in blocks:
            require(digest and tile.shape == (109,128,128), f"Missing required content at {key}")
            window = tile[23:85]
            entries.append(dict(start=[y,x],key=key,physical=digest,sha256=sha(window.tobytes()),
                                empty=int((~window.any(axis=0)).sum())))
            blocks.remove((y,x))

    if stored is None:
        metadata = check_stack(path,shape,spacing,visit,verbose=True)
    else:
        files, read = stored
        metadata = check_stored(files,read,shape,spacing,visit,verbose=True)
    require(not blocks, "Some required chunks are missing")
    support = expected_blocks(segment,mode)
    verify_presence(support,occupied)
    return dict(id=segment, mode=mode, example=mode=="example", origin_yx=origin,
                tiles=entries, support=support, level0_sha256=decoded.hexdigest(), **metadata)


LAYER_TABLE = "dd05070f9376a1f92b0d0938316b0ef6e3aa787f363406044a27fe4a5d72b6be"


def layer_reference(segment, mode):
    data = (HERE / "layers.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(data) == LAYER_TABLE, "Unexpected reference table for decoded layers")
    return json.loads(data)[segment][mode]


def check_pixels(report):
    """Match the entire decoded level, including fill values and clipped edges.

    In raster order of 128-square tiles, the bytes inside each tile are Z, Y, X.
    A reversed stack can have correct dimensions, occupancy and a valid pyramid.
    """
    ref = layer_reference(report["id"], report["mode"])
    require(report["levels"][0]["shape"] == ref["shape"] and report["origin_yx"] == ref["origin"],
            "Unexpected reference shape or origin")
    require(report["level0_sha256"] == ref["sha256"],
            "Decoded level zero differs from the reference. Check layer order, input and build.")


def publish_proof(out, report):
    """Do not leave a success marker if the last reproducibility check fails."""
    segment, mode = report["id"], report["mode"]
    with tempfile.TemporaryDirectory(dir=out) as folder:
        temporary = Path(folder)/"proof.json"
        write_json(temporary, report)
        if mode in ("fine","example") and segment in MASKS:
            from windows import Source
            source = Source(Plan(segment,mode=="example"),out/"stack.zarr",temporary)
            source.check_reference()
        check_pixels(report)
        publish(out/"verified.json", lambda f: f.write(temporary.read_bytes()))


def check_storage(parent):
    """Test atomic publication on this disk before doing costly rendering."""
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            check = Path(tmp)/"check"
            publish(check, lambda f: f.write(b"ok"))
            require(check.read_bytes() == b"ok", "Failed to verify the output disk")
    except OSError as exc:
        raise ValueError(f"Use writable storage with hard links at {parent}. {exc}") from exc


def render(args, seen=None):
    seen = {} if seen is None else seen
    out = args.output.resolve()
    require(not out.exists(), "Use a fresh output directory")
    exe = args.renderer.resolve(strict=True)
    kind, spec, scan, files, pin = specification(args.segment, args.mode)
    layer_reference(args.segment, args.mode)
    ct = (args.cache/scan if args.fetch else args.ct).resolve()
    require(not out.is_relative_to(ct) and not ct.is_relative_to(out), "Keep output separate from CT")
    mirror = (args.cache if args.fetch else args.mesh).resolve()
    require(not out.is_relative_to(mirror) and not mirror.is_relative_to(out),
            "Keep output separate from the input cache")
    # Check every small mesh file before initiating a large scan download.
    check_storage(out.parent)
    if args.fetch:
        check_storage(mirror)
        cache_meshes(mirror,args.segment)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        restored = Path(temp)/"restored"
        candidate = restore_pair(args.segment,restored,mirror) / spec["mesh"]
        for key,code in spec["mesh_sha256"].items():
            require(file_hash(candidate/key) == code, f"Unexpected corrected mesh file {key}")
        initial = len(seen)
        ct = prepare_ct(args,scan,files,seen)
        out.mkdir(exist_ok=False)
        restored.rename(out/"restored")
    mesh = out/"restored"/args.segment/spec["mesh"]
    d = {"example":109,"fine":109,"coarse":29,"coarse28":28}[args.mode]
    spacing = PITCH[kind]
    stack = out/"stack.zarr"
    command = [exe,"-v",ct,"-s",mesh,"-g",0,"--scale",1,"--cache-gb",4 if d==109 else 1,
               "-n",d,"--slice-step",1,"--voxel-size",spacing,"--voxel-unit","micrometer",
               "--pyramid",1,"--strict-scale","--surface-interpolation","linear","--flip-normals"]
    origin = [0,0]
    size = spec["canvas"]
    if args.mode == "example":
        size = [384,384]
        origin = spec["origin"]
        command.extend(["--crop-x",origin[1],"--crop-y",origin[0],"--crop-width",384,"--crop-height",384])
    command.extend(["--zarr-output",stack])
    command = list(map(str,command))
    recipe = dict(segment=args.segment,mode=args.mode,scan=scan,manifest=pin,arguments=command,
                  target_commit=VILLA,renderer=file_hash(exe),script=file_hash(__file__),
                  mesh=spec["mesh_sha256"],n_files=len(files),
                  newly_hashed=len(seen)-initial, shared_inputs=len(files)-len(seen)+initial)
    write_json(out/"launch.json",recipe)
    print("Rendering",args.segment, [d,*size],"at",spacing,"um",flush=True)
    start = time.monotonic()
    with (out/"render.log").open("xb") as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed = time.monotonic()-start
    check_stamps(ct,files,seen)
    report = check_render(stack,args.segment,args.mode,origin,[d,*size],spacing)
    report.update(launch=file_hash(out/"launch.json"),log=file_hash(out/"render.log"),seconds=elapsed)
    publish_proof(out, report)
    print("Verified",out/"verified.json")


def run_set(jobs):
    """Preflight every recipe, then render sequentially from an immutable scan."""
    require(jobs and len({j.segment for j in jobs})==len(jobs), "Select distinct segments")
    outputs = [j.output.resolve() for j in jobs]
    require(len(set(outputs))==len(outputs), "Use distinct output directories")
    for args in jobs:
        require(not args.output.resolve().exists(), "Use a new output directory")
        specification(args.segment,args.mode)
        layer_reference(args.segment,args.mode)
    seen = {}
    for args in jobs:
        render(args,seen)
    print("Verified",len(seen),"distinct inputs across",len(jobs),"segments",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("mode",choices=("coarse28","coarse","example","fine"),
                        help="coarse28 matches the archive depth. coarse uses a centered 29-plane control.")
    parser.add_argument("--also",nargs="+",choices=verified_manifest(),default=[],
                        help="Additional segments in the same mode. Places each in OUTPUT/<segment>.")
    parser.add_argument("--readers",type=int,choices=(1,2,3,4),default=1,
                        help="Offline CT checksum workers. Use an immutable copy of the input scan.")
    parser.add_argument("--renderer",type=Path,required=True,help="Local vc_render_tifxyz executable")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true",help="Download the pinned inputs")
    parser.add_argument("--cache",type=Path,help="Reusable mesh and raw CT cache for --fetch")
    parser.add_argument("--ct",type=Path,help="Offline path to the specified raw scan Zarr root")
    parser.add_argument("--mesh",type=Path,help="Offline mirror root containing PHerc0814/segments")
    args = parser.parse_args()
    if args.fetch:
        if not args.cache or args.ct or args.mesh:
            parser.error("Use --fetch --cache DIR, or --ct and --mesh for offline replay")
    elif not args.ct or not args.mesh or args.cache:
        parser.error("Offline mode requires both --ct and --mesh")
    if args.output.exists():
        parser.error("Choose a new output directory")
    jobs = []
    for segment in [args.segment,*args.also]:
        job = copy(args)
        job.segment = segment
        if args.also:
            job.output = args.output / segment
        jobs.append(job)
    run_set(jobs)


if __name__ == "__main__":
    main()
