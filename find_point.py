"""Follow a March pin between the full published and calibrated grids.

Give an exact segment, zero-based row and column, and --grid archive or
--grid fresh. Never use a preview address. Coordinates need no downloads.
With --output and --cache, read 109 planes, compare and save a review point.
With --restored and --bookmark, write just the review point from a local mesh.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import tifffile

import archive_center
import render_patch
import review_pin
from chart_export import registration, reference
from check_catalog import manifest
from depth_guard import axis
from restore import GRID_MICRONS, verified_manifest
from windows import require, publish, sha

HERE = Path(__file__).resolve().parent
MASKS = "9c9778f78e773fac8e0b7fe43ed21b3b44b4f8c54b9171cee63766b3ba468829"


def domain(segment):
    """Return full published support and the paired complete-cell domain."""
    meta = (HERE/"evidence/pin-domains.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(meta)==MASKS, "Unexpected March mask metadata")
    table = json.loads(meta)
    info = table["records"][segment]
    src = (HERE/"evidence/pin-domains.npz").read_bytes()
    require(sha(src)==table["archive"], "Unexpected March mask data")
    h,w = verified_manifest()[segment]["grid_rc"]
    with np.load(io.BytesIO(src),allow_pickle=False) as t:
        cells = t[segment+"_cells"]
        bits = t[segment+"_present"]
    require(cells.shape==(h,w) and cells.dtype==bool and
            bits.shape==(50*h*w,) and bits.dtype==np.uint8, "Unexpected March mask shape")
    archive = np.unpackbits(bits).reshape(20*h,20*w)
    earlier = archive_center.reference(segment)
    require(sha(archive*3)==earlier["bits"]==info["bits"] and
            list(archive.shape)==earlier["shape"][1:], "Archived support mismatch")
    return archive.astype(bool),cells


def check_map(path, segment):
    """Accept only the six named, original, unrotated full March TIFFs."""
    asset = manifest()["segments"][segment]["assets"]["march_prediction"]
    require(path.is_file() and path.stat().st_size==asset["bytes"],
            "Expected the original full-size March TIFF for this segment")
    data = path.read_bytes()
    require(sha(data)==asset["sha256"], "Unexpected prediction file or segment")
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        page = tif.pages[0]
        orientation = page.tags.get("Orientation")
        require(len(tif.pages)==1 and page.dtype==np.uint8 and page.photometric==1 and
                (orientation is None or int(orientation.value)==1), "Unexpected TIFF format")
        image = page.asarray(maxworkers=1)
    occupied,_ = domain(segment)
    # This identity was checked on the fixed inputs only. Never infer
    # coverage of a new prediction file from whether its codes are zero.
    require(image.shape==occupied.shape and np.array_equal(image!=0,occupied),
            "This file differs from the original support")
    return image


def axes(segment):
    shape = reference(segment)["shape"]
    reg = registration(segment,shape)
    result = []
    for n,m,offset in zip(reg["knots_yx"],shape,reg["offset_yx"],strict=True):
        # The archive has 20 displayed centers per knot on each axis.
        # Use the nominal archive center. The forward position remains
        # fractional until the last step. Break half ties upwards.
        target = (np.arange(20*n,dtype=float)+.5)/(20*reg["step"]) - offset
        closest = np.floor(target+.5).astype(np.int32)
        # Reverse lookup must agree with the viewer's float32 raster.
        coordinate = axis(n,m,0,m,"fine")
        old = np.floor(coordinate*20).astype(np.int32)
        edge = np.searchsorted(old,np.arange(20*n+1))
        require(0<=closest.min() and closest.max()<m and old.min()==0 and old.max()==20*n-1
                and np.array_equal(old[closest],np.arange(20*n))
                and np.array_equal(old//20,coordinate.astype(int)), "Point transfer mismatch")
        result.append(dict(fractional=target,nearest=closest,original=old,limits=edge,
                           knot=coordinate))
    return result


def locate(segment, grid, yx, *, estimate=True):
    require(segment in verified_manifest() and grid in ("archive","fresh"), "Unknown grid")
    require(len(yx)==2 and all(type(i) is int for i in yx), "Use integer row and column")
    occupied,cells = domain(segment)
    a = axes(segment)
    names = "nearest" if grid=="archive" else "original"
    require(all(0<=p<len(v[names]) for v,p in zip(a,yx)), "Point outside selected grid")
    other = [int(v[names][p]) for v,p in zip(a,yx)]
    old,fresh = (list(yx),other) if grid=="archive" else (other,list(yx))
    nearest = [int(v["nearest"][p]) for v,p in zip(a,old)]
    original = [float(v["knot"][p]*20-.5) for v,p in zip(a,fresh)]
    fraction = [float(v["fractional"][p]) for v,p in zip(a,old)]
    bounds = [[int(v["limits"][p+i]) for v,p in zip(a,old)] for i in (0,1)]
    active = bool(occupied[tuple(old)])
    projected = bool(cells[old[0]//20,old[1]//20])
    require(projected or not active, "Signal outside the projected domain")
    spacing = GRID_MICRONS/20
    dist = float(np.linalg.norm(np.asarray(original)-old)*spacing)
    data = manifest()["segments"][segment]["assets"]
    result = dict(segment=segment,input_grid=grid,input_yx=list(yx),
        archive_yx=old,fresh_yx=fresh,archive_center_on_fresh=fraction,
        fresh_center_on_archive=original,archive_to_fresh_yx=nearest,
        fresh_footprint_half_open=bounds,nominal_separation_um=dist,
        calibrated_august_t2_nearest_yx=old if projected else None,archived_signal=active,projected=projected,
        input_supported=active if grid=="archive" else projected,
        source_tiff=data["march_prediction"]["url"],
        source_sha256=data["march_prediction"]["sha256"],
        source_stack=data["march_layers"]["url"])
    if not projected:
        result["note"] = "Outside the complete mesh cells. These are nominal addresses only."
    elif not active:
        result["note"] = (f"No archive signal here. For a fresh crop use "
                          f"{segment} {fresh[0]} {fresh[1]} --grid fresh")
    if projected:
        start = [p-64 for p in fresh]
        if estimate:
            plan,_,_ = render_patch.plan(segment,"fine",start,[128,128])
            result["scan_blocks_mib"] = plan["raw_MiB"]
        result.update(start_yx=start,
                      chart=f"Chart-{segment}.html#{fresh[0]},{fresh[1]}")
    return result


def replay(row, args):
    import depth_view
    require(row["input_supported"], "Point unsupported in the chosen grid. "+row.get("note",""))
    root = args.output
    request = argparse.Namespace(segment=row["segment"],mode="fine",start=row["start_yx"],
        size=[128,128],plan=False,limit_mib=args.limit_mib,output=root,
        cache=args.cache,fetch=args.fetch,ct=None,mesh=None,renderer=None)
    render_patch.replay(request)
    fields = depth_view.from_patch(root/"patch.npz",root/"restored",args.cache,args.fetch)
    view = depth_view.scene(row["segment"],row["start_yx"],"Selected crop",54,fields)
    require([view["y"][64],view["x"][64]]==row["archive_yx"] and
            fields["projected"][64,64] and fields["fresh"][23:85,64,64].any(),
            "Returned crop disagrees with the address")
    iy,ix = np.array(row["archive_yx"])-fields["corner"]
    old = fields["original"][:,iy,ix]
    require(bool(old.any())==row["archived_signal"], "Unexpected historical support")
    depth_view.build(root/"compare.html",[view])
    row["bookmark"] = review_pin.save(row,root/"restored",root/"bookmark.json")
    row["fresh_54"] = int(fields["fresh"][54,64,64])
    row["archive_54"] = int(old[54]) if old.any() else None
    row["depth_interval"] = [int(fields[k][64,64]) for k in ("first","last")]
    record = (json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    publish(root/"point.json",lambda f:f.write(record))
    print("Open",root/"compare.html")


def crop_options(parser):
    parser.add_argument("--tiff",type=Path,help="Verify the original full-size prediction")
    parser.add_argument("--cache",type=Path,help="Directory above PHerc0814")
    parser.add_argument("--fetch",action="store_true",help="Get missing original CT and archive inputs")
    parser.add_argument("--limit-mib",type=int,help="Upper bound on selected raw CT blocks only")
    parser.add_argument("--output",type=Path,help="New directory for CT and offline HTML")


def check_options(parser, args):
    if args.output and not args.cache:
        parser.error("--output requires --cache")
    if not args.output and (args.cache or args.fetch or args.limit_mib is not None):
        parser.error("Use --output for crop options")


def display(row, args):
    if args.tiff:
        image = check_map(args.tiff,row["segment"])
        row["archive_display"] = int(image[tuple(row["archive_yx"])]) if row["archived_signal"] else None
    if args.bookmark:
        row["bookmark"] = review_pin.save(row,args.restored,args.bookmark)
    print(json.dumps(row,indent=2,sort_keys=True,allow_nan=False),flush=True)
    if args.output:
        replay(row,args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=sorted(verified_manifest()))
    parser.add_argument("row",type=int)
    parser.add_argument("column",type=int)
    parser.add_argument("--grid",choices=("archive","fresh"),required=True,
                        help="Original March full grid or corrected March grid")
    crop_options(parser)
    parser.add_argument("--restored",type=Path,help="Parent of corrected mesh pairs")
    parser.add_argument("--bookmark",type=Path,help="New Villa collection JSON, requires --restored")
    args = parser.parse_args()
    if args.bookmark or args.restored:
        if not (args.bookmark and args.restored) or args.output:
            parser.error("Use --bookmark with --restored. --output already includes bookmark.json")
    check_options(parser,args)
    row = locate(args.segment,args.grid,[args.row,args.column])
    display(row,args)


if __name__=="__main__":
    main()
