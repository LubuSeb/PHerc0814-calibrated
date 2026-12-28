"""Read the CT at plane 54 and companion predictions in the same registered crop.

The default 128 x 128 area is the example core, also available in a full run.
A missing score is NaN, even where an encoded score of zero would be valid.
Use --native to check float predictions and the exact stack with vc_reader, and
--ct with --mesh for an additional check of Villa's integer-UV surface sampler.
In the NPZ use crop_pixel_to_uv with (column, row, 1) local to the saved crop.
raster_pixel_to_uv applies to the complete companion TIFF.
Use --portable for a folder made by export_map.py. This checks derived files only.
Add --coordinates RESTORED for scanner XYZ and the paired August chart address.
Add --section CT_ROOT for an extra raw March XY section at the selected point.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from types import SimpleNamespace

from canonical import file_hash
from score import verify_recipe
from restore import PITCH, GRID_MICRONS, verified_manifest
from stackcheck import read_tile, require
from windows import MASKS, Plan, Source, sha, stamp

P = PITCH["fine"]


def _slice_tiff(folder, record, name, start, size):
    """Read only intersecting compressed tiles after verifying the file."""
    path = folder / name
    pin = record["files"][name]
    require(file_hash(path)==pin["sha256"], f"Map changed: {name}")
    sy, sx = start
    h, w = size
    result = np.empty((h,w),np.dtype(pin["dtype"]))
    with tifffile.TiffFile(path) as tif:
        page, = tif.pages
        require(page.is_tiled and page.samplesperpixel==1 and page.dtype==result.dtype
                and list(page.shape)==record["shape_yx"], "Unexpected TIFF layout")
        th,tw = page.tilelength,page.tilewidth
        per_row = (page.imagewidth+tw-1)//tw
        for y in range(sy//th*th,sy+h,th):
            for x in range(sx//tw*tw,sx+w,tw):
                k = y//th*per_row+x//tw
                fh = tif.filehandle
                fh.seek(page.dataoffsets[k])
                data, pos, _ = page.decode(fh.read(page.databytecounts[k]),k)
                require(data is not None and tuple(pos[2:4])==(y,x), "Unexpected TIFF tile")
                a,b = max(x,sx),min(x+tw,sx+w)
                c,d = max(y,sy),min(y+th,sy+h)
                result[c-sy:d-sy,a-sx:b-sx] = data[0,c-y:d-y,a-x:b-x,0]
    return result


def _center(store, start, size):
    sy, sx = start
    h, w = size
    result = np.zeros(size,np.uint8)
    support = np.zeros(size,bool)
    for y in range(sy//128*128,sy+h,128):
        for x in range(sx//128*128,sx+w,128):
            key = f"0/0/{y//128}/{x//128}"
            if key not in store.files:
                require(tuple(store.plan.base+(y,x)) not in store.tiles, f"Missing required chunk {key}")
                require(not (store.stack/key).exists(), f"Unexpected chunk {key}")
                continue
            block = read_tile(store.get(key),(109,128,128))
            world = tuple(store.plan.base+(y,x))
            if world in store.tiles:
                tile = store.tiles[world]
                require(tile["key"]==key and sha(block[23:85].tobytes())==tile["sha256"],
                        f"Unexpected 62-plane input at {world}")
            r,s = max(y,sy),min(y+128,sy+h)
            a,b = max(x,sx),min(x+128,sx+w)
            result[r-sy:s-sy,a-sx:b-sx] = block[54,r-y:s-y,a-x:b-x]
            support[r-sy:s-sy,a-sx:b-sx] = np.any(block[23:85,r-y:s-y,a-x:b-x],axis=0)
    return result, support


def planned_crop(plan, start, support, failed=()):
    """Reconstruct only the intersecting 128-square publication cores."""
    expected = np.zeros(support.shape,np.uint8)
    for (r,c), flags, indices in zip(plan.cores-plan.base-start,plan.flags,plan.ids):
        y0,x0 = max(0,r),max(0,c)
        y1,x1 = min(support.shape[0],r+128),min(support.shape[1],c+128)
        if y0>=y1 or x0>=x1 or any(int(i) in failed for i in indices):
            continue
        expected[y0:y1,x0:x1] = flags[y0-r:y1-r,x0-c:x1-c]
    return expected * support


def crop_transform(affine, start_yx):
    local = affine.copy()
    local[:,2] += affine[:,:2] @ np.asarray(start_yx[::-1])
    return local


def _portable(folder, plan, doc):
    """Check a derived bundle against its local manifest, without rereading the scan."""
    raw = (folder/"bundle.json").read_bytes()
    require(sha(raw)==(folder/"bundle.sha256").read_text(encoding="ascii").strip(),
            "Bundle checksum changed")
    info = json.loads(raw)
    require(info["format"]=="PHerc0814-registered-v1" and info["plane"]==54
            and info["scroll"]=="PHerc0814" and info["volume"]=="20260309142202"
            and info["nominal_um"]==P and info["notice"]==file_hash(folder/"NOTICE.md")
            and info["segment"]==plan.segment and info["example"]==plan.example
            and info["origin_yx"]==plan.base.tolist() and info["shape_yx"]==plan.shape.tolist()
            and info["input_planes"]==[23,85] and info["proof"]==doc["source"]["proof"]
            and info["registration"]==file_hash(folder/"maps/registration.json")
            and info["sensitivity"]==file_hash(folder/"sensitivity/sensitivity.json"),
            "Bundle and map records differ")
    pins = json.loads(Path(__file__).with_name(plan.segment+"-inputs.json").read_bytes())
    require(info["inputs"]==pins["example" if plan.example else "full"],
            "Unexpected input reference")
    return info


def read_bundle(folder, start=None, size=(128,128)):
    """Read the exported center and maps. No Villa installation or full stack is needed."""
    folder = Path(folder)
    return read_crop(folder/"maps", None, None, start, size, folder/"sensitivity", planes=folder)


def read_crop(maps, stack, proof, start=None, size=(128,128), sensitivity=None, *, planes=None):
    """Zero-based local (row, column). Validate the plan, transform and companion files."""
    maps = Path(maps)
    doc = json.loads((maps/"registration.json").read_bytes())
    seg = doc["segment"]
    plan = Plan(seg,doc["example"])
    if planes is None:
        src = Source(plan,stack,proof)
        src.check_reference()
        proof_hash = src.proof_hash
    else:
        require(stack is None and proof is None and maps==planes/"maps"
                and sensitivity==planes/"sensitivity", "Use a single bundled source")
        bundle = _portable(planes, plan, doc)
        proof_hash = bundle["proof"]
    recipe = doc["source"]
    try:
        verify_recipe(recipe, SimpleNamespace(plan=plan, proof_hash=proof_hash))
    except ValueError as exc:
        raise ValueError(f"Prediction provenance mismatch ({exc})") from exc
    require(type(plan.example) is bool and stamp(recipe)==doc["job"]
            and doc["assembly"]==file_hash(Path(__file__).with_name("assemble.py")),
            "Prediction provenance mismatch")
    step = float(np.float32(P / GRID_MICRONS))
    scale = step / (P / GRID_MICRONS)
    dy,dx = plan.base + plan.offset
    affine = np.array([[scale,0.,dx*scale],[0.,scale,dy*scale]])
    require(doc["center_plane"]==54 and doc["normal"]=="flipped" and doc["step"]==step
            and doc["nominal_um_per_pixel"]==P and doc["origin_yx"]==plan.base.tolist()
            and doc["offset_yx"]==plan.offset.tolist() and doc["shape_yx"]==plan.shape.tolist()
            and doc["full_yx"]==plan.canvas.tolist() and doc["knots_yx"]==plan.knots.tolist()
            and doc["pixel_to_uv_order"]=="XY local pixel centers to UV of corrected mesh"
            and doc["transform"]=="knot_yx = (native_local_yx + origin_yx + offset_yx) * step"
            and doc["raster"]=="zero-based, unrotated"
            and np.array_equal(doc["pixel_to_uv"],affine), "Wrong map registration")
    if start is None:
        start = plan.point-plan.base
    start, size = tuple(map(int,start)),tuple(map(int,size))
    require(len(start)==len(size)==2 and min(start)>=0 and min(size)>0
            and np.all(np.add(start,size)<=plan.shape), "Outside raster")
    fields = {k:_slice_tiff(maps,doc,k+".tif",start,size)
              for k in ("probability","score","coverage","mask","strict")}
    cov = fields["coverage"]
    known = cov>0
    score = fields["score"]
    p = fields["probability"]
    require(np.isin(cov,[0,1,3,5,7]).all() and np.array_equal(fields["mask"],known*255)
            and np.array_equal(fields["strict"],(cov==7)*255)
            and p.dtype==np.float32 and 0<=p.min()<=p.max()<=1
            and np.array_equal((p*255).astype("u1"),score) and not p[~known].any(),
            "Mask, probability or display code mismatch")
    if planes is None:
        center, support = _center(src,start,size)
    else:
        center = _slice_tiff(planes,bundle,"center.tif",start,size)
        mask = _slice_tiff(planes,bundle,"input-support.tif",start,size)
        require(center.dtype==mask.dtype==np.uint8 and np.isin(mask,[0,255]).all()
                and not center[mask==0].any(), "Invalid CT center or input support")
        support = mask==255
    require(np.array_equal(cov,planned_crop(plan,start,support)), "Coverage disagrees with geometry or CT")
    extra = {}
    if sensitivity is not None:
        folder = Path(sensitivity)
        context = json.loads((folder/"sensitivity.json").read_bytes())
        require(context["registration_sha256"]==file_hash(maps/"registration.json")
                and context["mask_sha256"]==MASKS[seg] and context["segment"]==seg
                and context["shape_yx"]==doc["shape_yx"] and context["origin_yx"]==doc["origin_yx"]
                and context["example"]==doc["example"] and context["slab"]==[-31,30],
                "Incorrect context registration")
        failed = {t["index"] for t in context["windows"]}
        require(len(failed)==len(context["windows"]) and failed.issubset(plan.windows)
                and all(plan.starts[t["index"]].tolist()==t["yx"] for t in context["windows"]),
                "Context window mismatch")
        rec = dict(shape_yx=doc["shape_yx"],files={"conservative.tif":context["mask"]})
        conservative = _slice_tiff(folder,rec,"conservative.tif",start,size)
        expected = planned_crop(plan,start,support,failed)==7
        require(np.array_equal(conservative,expected*255), "Inconsistent context mask")
        extra["conservative"] = expected
    # This applies to the probability, not to the underlying calibrated CT.
    p[~known] = np.nan
    return dict(segment=seg,example=plan.example,start_yx=np.array(start),origin_yx=plan.base,global_start_yx=plan.base+start,
                raster_pixel_to_uv=affine,crop_pixel_to_uv=crop_transform(affine,start),
                center=center,input_support=support,probability=p,score=score,
                coverage=cov,valid=known,strict=cov==7,**extra)


def check_native(crop, maps, stack):
    """Use Villa's direct source API without resampling the floating-point data."""
    from vc_reader import Source as Target, Storage, Companion
    sy,sx = map(int,crop["start_yx"])
    h,w = crop["valid"].shape
    region = np.s_[sy:sy+h,sx:sx+w]
    link = []
    for name in ("coverage","strict"):
        target = Target(name,Storage(str(Path(maps)/(name+".tif")),"tiff"),role="label",axes=("y","x"))
        link.append(Companion("map_"+name,target,same_grid=True))
    prob = Target("probability", Storage(str(Path(maps)/"probability.tif"),"tiff"),
                  role="scalar",axes=("y","x"),companions=tuple(link))
    layers = Target("layers",Storage(str(Path(stack)/"0"),"zarr"),role="scalar",axes=("z","y","x"))
    with prob.open(threads=1, max_decode_bytes=512<<20) as reader:
        raw = np.asarray(reader[region])
        coverage = np.asarray(reader.companions["map_coverage"][region])
        strict = np.asarray(reader.companions["map_strict"][region])
        require(raw.dtype==np.float32 and np.array_equal(raw,np.nan_to_num(crop["probability"]))
                and np.array_equal(coverage,crop["coverage"])
                and np.array_equal(strict,crop["strict"]*255), "Native companion crop differs")
    with layers.open(threads=1,memory_cache=32<<20) as reader:
        require(np.array_equal(reader[(54,*region)],crop["center"]), "Native center crop differs")


def check_samples(crop, mesh, ct, image):
    """Independently verify all supported integer-UV samples from pinned CT blocks."""
    from oracle import chart_coordinates, linear_ct
    from render import specification

    seg = crop["segment"]
    valid = crop["valid"]
    require(valid.any(), "Crop has no predictions to check against raw CT. Use --native for a stack read.")
    grid = np.stack([tifffile.imread(mesh/(k+".tif"),maxworkers=1) for k in "xyz"],axis=-1)
    _,_,_,pins,_ = specification(seg,"example" if crop["example"] else "fine")
    # The reader returns valid geometry even if a CT chunk is missing and it used fill.
    # Check the actual interpolation neighborhood as well. Limit temporary array sizes.
    at = np.column_stack(np.nonzero(valid))
    worst = 0.
    for i in range(0,len(at),131072):
        pos = at[i:i+131072]
        rc = (pos+crop["reader_start_yx"])*(P/GRID_MICRONS)
        xyz,_ = chart_coordinates(rc,grid)
        values,_ = linear_ct(xyz,ct,pins,progress=0)
        error = np.abs(image[tuple(pos.T)]-values)
        require(np.all(error<=1),"Native CT differs from direct trilinear samples")
        worst = max(worst,float(error.max()))
    return worst


def check_villa(crop, maps, mesh, ct):
    """Cross-check nearest display codes, mask and integer-UV extraction with Villa.

    UV is integer in render_surface. Its CT is sampled near the native centers,
    not necessarily at exactly the subpixel origin of vc_render_tifxyz.
    """
    from vc_reader import (Affine, Catalog, Companion, Source as Target, Storage, Surface,
                           SurfaceRegistration, VolumeRegistration)
    from vc_reader.sampling import open_sample
    mesh,ct,maps = Path(mesh),Path(ct),Path(maps)
    seg = crop["segment"]
    entry = verified_manifest()[seg]["meshes"]["fine"]
    for k in ("x.tif","y.tif","z.tif"):
        require(file_hash(mesh/k)==entry["sha256"][k],"Incorrect mesh coordinates")
    scales = json.loads((mesh/"meta.json").read_bytes())["scale"]
    require(scales==[P/GRID_MICRONS]*2,"Expected the corrected fine mesh")
    r = crop["raster_pixel_to_uv"]
    start = tuple(int(np.floor(i*a[axis]+a[2]+.5)) for axis,i,a in
                  zip((1,0),crop["start_yx"],r[::-1]))
    size = crop["valid"].shape
    for axis,n,i,j in zip((1,0),size,start,crop["start_yx"]):
        back = (np.arange(n)+i-r[axis,2])/r[axis,axis]
        require(np.array_equal(np.floor(back+.5),np.arange(n)+j),"The crop crosses a UV rounding boundary")
    uid = "local:pherc0814-fine-"+seg
    surface = Surface(uid,Storage(str(mesh),"tifxyz"),"PHerc0814","20260309142202",
                      axes=("y","x"),component_order=("x","y","z"),
                      xyz_to_volume=Affine.identity(),spacing_um=(P,)*3,tifxyz_mask=False,
                      pixel_to_uv=((1/scales[1],0.,0.),(0.,1/scales[0],0.)))
    reference = Target("image",Storage(str(ct/"0"),"zarr"),role="image",axes=("z","y","x"),
                       registration=VolumeRegistration("PHerc0814","20260309142202",affine=Affine.identity(),
                                                       volume_spacing_um=(P,)*3))
    # Label is the reader's nearest-neighbour mode for discrete codes. These are predictions.
    code = Target(uid+"-codes",Storage(str(maps/"score.tif"),"tiff"),role="label",axes=("y","x"))
    mask = Target(uid+"-mask",Storage(str(maps/"mask.tif"),"tiff"),role="label",axes=("y","x"),
                  registration=SurfaceRegistration(surface,pixel_to_uv=tuple(map(tuple,r.tolist()))),
                  companions=(Companion("prediction",code,same_grid=True),))
    def host(a):
        return a.numpy() if hasattr(a,"numpy") else np.asarray(a)
    with open_sample(reference,{"support":mask},backend="cpu",catalog=Catalog({"samples":{}})) as reader:
        result = reader.render_surface(surface,start=start,size=size,offsets_um=(0,),interpolation="linear")
        s = result["support"]
        known = host(s.valid)[0] & (host(s.data)[0]==255)
        encoded = host(s.masks["prediction"])[0]
        require(np.array_equal(known,crop["valid"]) and np.array_equal(encoded[known],crop["score"][known]),
                "Native reader disagrees with exported mask or score")
        image = host(result.image.data)[0,0].copy()
        valid = host(result.image.valid)[0,0].copy()
        require(np.all(valid[known]), "Missing surface coordinates for supported scores")
    at = np.asarray(start)
    worst = check_samples(dict(crop,reader_start_yx=at),mesh,ct,image)
    return dict(reader_ct=image,reader_valid=valid,reader_start_yx=at,
                supported_reader_max_error=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps",type=Path)
    parser.add_argument("--portable",action="store_true",help="Read a complete export_map.py folder")
    parser.add_argument("--stack",type=Path)
    parser.add_argument("--proof",type=Path)
    parser.add_argument("--start",type=int,nargs=2,metavar=("ROW","COL"))
    parser.add_argument("--size",type=int,nargs=2,default=(128,128),metavar=("HEIGHT","WIDTH"))
    parser.add_argument("--save",type=Path,help="New NPZ including CT, support, registration and scores")
    parser.add_argument("--native",action="store_true",help="Check native float, masks and exact L0 with vc_reader")
    parser.add_argument("--sensitivity",type=Path,help="Directory produced by context.py for these maps")
    parser.add_argument("--ct",type=Path,help="Same verified native 2.399 um CT root, requires --mesh and vc_reader")
    parser.add_argument("--mesh",type=Path,help="Corrected 2.399 um TIFXYZ directory")
    parser.add_argument("--coordinates",type=Path,metavar="RESTORED",
                        help="Directory containing the restored segment pair")
    parser.add_argument("--section",type=Path,metavar="CT_ROOT",
                        help="Check the middle pixel and include a raw 65-square March XY section")
    readers = parser.add_mutually_exclusive_group()
    readers.add_argument("--reader-maps",type=Path,nargs=2,metavar=("MAP_A","MAP_B"),
                         help="Two reader.py folders, 28 and 29 planes, either order")
    readers.add_argument("--reader-store",type=Path,metavar="FOLDER",
                        help="Include nearest August Reader scores for both phases using vc_object_store")
    args = parser.parse_args()
    if (args.section or args.reader_store or args.reader_maps) and not args.coordinates:
        parser.error("--section, --reader-store and --reader-maps require --coordinates")
    if args.save and args.save.exists():
        parser.error("Choose a new --save path")
    if (args.ct is None)!=(args.mesh is None):
        parser.error("--mesh and --ct go together")
    if args.portable:
        if any((args.stack, args.proof, args.ct, args.native, args.sensitivity)):
            parser.error("--portable cannot use --stack, --proof, --ct, --native or --sensitivity")
        crop = read_bundle(args.maps,args.start,args.size)
        print("Read the exported planes without revalidating the stack.")
    else:
        if not (args.stack and args.proof):
            parser.error("Supply --stack and --proof, or use --portable with a registered bundle")
        crop = read_crop(args.maps,args.stack,args.proof,args.start,args.size,args.sensitivity)
    print(crop["segment"],"local start",crop["start_yx"],"size",crop["center"].shape,
          "supported",crop["valid"].sum(),"strict",crop["strict"].sum(),flush=True)
    if "conservative" in crop:
        print("Conservative support",int(crop["conservative"].sum()))
    if args.native:
        check_native(crop,args.maps,args.stack)
        print("Villa agrees on float probabilities, masks and L0")
    if args.ct is not None:
        crop.update(check_villa(crop,args.maps,args.mesh,args.ct))
        print("Villa agrees on score bytes and support at integer UV",crop["reader_start_yx"])
        print("Max raw sample error at supported positions",crop["supported_reader_max_error"])
    if args.coordinates:
        import coordinates
        crop.update(coordinates.locate(crop, args.coordinates))
        at = tuple(map(int, np.array(crop["center"].shape)//2))
        print("Middle pixel in crop", at, "valid mesh", bool(crop["xyz_valid"][at]))
        if crop["xyz_valid"][at]:
            print("March XYZ", crop["march_xyz"][at], "August XYZ", crop["august_xyz"][at])
            if crop["august_in_grid"][at]:
                print("Nearest August row and column", crop["august_nearest_yx"][at])
        if args.section:
            crop.update(coordinates.section(crop, args.section))
            print("March section origin XYZ", crop["section_origin_xyz"], "sample", crop["section_sample"])
        if args.reader_store or args.reader_maps:
            crop.update(coordinates.reader(crop, args.reader_store, maps=args.reader_maps,
                                           restored=args.coordinates))
            print("Added nearest supported August scores for the 29- and 28-plane runs")
    if args.save:
        from windows import publish
        publish(args.save, lambda file: np.savez_compressed(file,**crop))


if __name__=="__main__":
    main()
