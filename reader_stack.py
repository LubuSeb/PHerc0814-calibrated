"""Mount extracted PHerc0814 stacks in a private vc_reader view.

Supply the top-level folders extracted from the depth ZIPs. The default probe
crosses chunk boundaries at each example mark. The first index selects a layer
along a surface normal, not a CT z coordinate.
"""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from read_stack import crop, describe, identities, source, sha, require, PACKAGES

HERE = Path(__file__).parent
SAMPLE = "PHerc0814"
MARCH = "20260309142202"
AUGUST = "20250804134230"
INDEX = "e6b024690c7e0a4d2a39e7f6c4d742f2d0c7310e57284570f7b98a45f1a4009b"


def releases():
    """The ID uses the canonical inventory, independent of path and text newlines."""
    raw = (HERE/"evidence/depth-bundles.json").read_bytes().replace(b"\r\n",b"\n")
    stamps = (HERE/"depth-archives.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(raw)==INDEX and sha(stamps)==PACKAGES, "Unexpected depth bundle index")
    lookup = json.loads(stamps)
    result = {}
    for e in json.loads(raw)["entries"]:
        sid,mode,depth = e["segment"],e["mode"],e["shape_zyx"][0]
        item = lookup[f"PHerc0814-{sid}-depth{depth}"]
        require((item["sid"],item["mode"])==(sid,mode), "Different release inventories")
        volume = MARCH if mode=="fine" else AUGUST
        tag = f"user:pherc0814-{sid}-{volume}-depth{depth}-{item['stamp'][:16]}"
        require(tag not in result, "Repeated release ID")
        result[tag] = (e,volume)
    return result


def identity(folder):
    """Check release identity, grid, phase and source before adding a stack.

    This checks metadata and the release inventory. Use read_stack.py for a
    full verification before relying on arbitrary parts of a moved folder.
    """
    folder = Path(folder).resolve(strict=True)
    require(folder.is_dir(), "Extract the depth ZIP and pass its top-level folder")
    with source(folder) as (names, read):
        files, get = identities(names,read)
        sid,mode,proof,spacing,shape,_ = describe(files,get)
    choices = [(e,v,t) for t,(e,v) in releases().items()
               if (e["segment"],e["mode"])==(sid,mode)]
    require(len(choices)==1, "Unknown stack")
    e,volume,tag = choices[0]
    require(e["shape_zyx"]==shape and e["pitch_um"]==spacing
            and e["level0_sha256"]==proof["level0_sha256"] and volume in e["source"],
            "Unexpected volume or shape")
    return e,volume,tag


def collection(scroll, volume, segment):
    """Limit both the acquisition and the segment. Several phases may remain."""
    return scroll.on_volume(volume).segments[segment].surface_volumes


def attach(scroll, folder):
    """Add one local ZYX stack. Return the new view and its exact image ID."""
    from vc_reader import Selection, Source, Storage

    require(scroll.id==SAMPLE, "Choose a PHerc0814 scroll")
    root = Path(folder).resolve(strict=True)
    e,volume,tag = identity(root)
    segment = e["segment"]
    require(tag not in {a.id for a in scroll.images}, "This stack is already present")
    require(scroll.volumes[volume].segments[segment].id==segment,
            "Missing segment or scan in this catalog")
    path = root/"stack.zarr"
    store = Storage(str(path),"zarr",pyramid=True,selection=Selection(level=0))
    image = Source(tag,store,role="image",axes=("z","y","x"),artifact_kind="layers-zarr")
    view = scroll.with_source(image,kind="image",volume=volume,segment=segment)
    selected = collection(view,volume,segment).zarr(id=tag)
    require(selected.id==tag and Path(selected.source.storage.location)==path,
            "Unexpected image selection")
    return view,tag


def read(view, tag, start, size):
    """Read all planes of a region using an exact ID returned by attach()."""
    registry = releases()
    require(isinstance(tag,str) and tag in registry
            and isinstance(start,(tuple,list)) and isinstance(size,(tuple,list))
            and len(start)==len(size)==2 and all(type(v) is int for v in (*start,*size)),
            "Use the returned ID and integer row, column, height and width")
    y,x = start
    h,w = size
    src = view.surface_volumes.zarr(id=tag).source
    require(tuple(src.axes)==("z","y","x"), "Expected ZYX layers")
    with src.open(threads=1,max_decode_bytes=512<<20) as reader:
        require(list(reader.shape)==registry[tag][0]["shape_zyx"], "Unexpected stack size or phase")
        d,height,width = reader.shape
        require(d in (28,29,109) and 0<=y<y+h<=height and 0<=x<x+w<=width,
                "Invalid stack crop")
        result = np.asarray(reader[:,y:y+h,x:x+w]).copy()
    require(result.shape==(d,h,w) and result.dtype==np.uint8, "Unexpected crop")
    return result


def verify(view, tag, folder, *, start=None, size=(128,128)):
    """Compare a reader crop with each touched tile in the kit inventory."""
    from vc_reader import AmbiguousMatchError

    e,volume,expected = identity(folder)
    require(tag==expected, "Wrong segment, volume, depth or release")
    group = collection(view,volume,e["segment"])
    local = group.zarr(id=tag)
    require(Path(local.source.storage.location)==Path(folder).resolve()/"stack.zarr",
            "Wrong extraction directory")
    choices = sorted(x.id for x in group if x.source.artifact_kind=="layers-zarr")
    require(tag in choices, "Mounted stack is missing")
    ambiguous = False
    if len(choices)>1:
        try:
            group.zarr()
        except AmbiguousMatchError:
            ambiguous = True
        require(ambiguous, "An ambiguous stack was chosen without its ID")
    default = start is None
    if default:
        start = [v-64 for v in e["sample_yx"]]
    data = read(view,tag,start,size)
    ref = crop(folder,start,size)
    require(np.array_equal(ref["depth_zyx"],data), "Reader did not return the checked crop")
    digest = sha(data.tobytes())
    if default and tuple(size)==(128,128):
        require(digest==e["crop_uint8_zyx_sha256"] and ref["touched"]>1,
                "Check the example crop and chunk boundaries")
    return dict(segment=e["segment"],volume=volume,id=tag,choices=choices,
                ambiguous=ambiguous,mode=ref["mode"],yx=list(start),shape=list(data.shape),
                support=int(ref["support"].sum()),checked=int(data.size),chunks=ref["touched"],
                digest=digest)


def inventory(scroll):
    return {f:sorted(a.id for a in getattr(scroll,f))
            for f in ("surface_volumes","images","labels")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    try:
        run(parser)
    except ImportError as exc:
        parser.exit(1,f"Optional native reader unavailable ({exc}). See docs/STORE.md or use read_stack.py.\n")
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Could not verify reader view: {exc}\n")


def run(parser):
    parser.add_argument("folders",nargs="+",type=Path)
    parser.add_argument("--catalog",type=Path,required=True,help="Local metadata.json or metadata.json.gz")
    parser.add_argument("--round-trip",action="store_true",help="Repeat through a serialized scroll view")
    parser.add_argument("--start",type=int,nargs=2,metavar=("ROW","COLUMN"))
    parser.add_argument("--size",type=int,nargs=2,metavar=("HEIGHT","WIDTH"))
    args = parser.parse_args()
    if args.size and not args.start:
        parser.error("--size requires --start")
    if len(args.folders)>1 and args.start:
        parser.error("Choose one stack for a custom start on its own chart grid")
    from vc_reader import load, ScrollSource
    catalog = load(str(args.catalog.resolve(strict=True)),use_cache=False)
    initial = catalog.samples[SAMPLE]
    before = inventory(initial)
    current = initial
    mounts = {}
    for folder in args.folders:
        current,name = attach(current,folder)
        mounts[name] = folder
    def check(view):
        after = inventory(view)
        require(after["labels"]==before["labels"] and all(
            sorted(before[f]+list(mounts))==after[f] for f in ("surface_volumes","images")),
            "Unexpected catalog membership")
        return [verify(view,tag,folder,start=args.start,size=args.size or (128,128))
                for tag,folder in mounts.items()]
    checks = check(current)
    if args.round_trip:
        other = ScrollSource.from_dict(json.loads(json.dumps(current.to_dict())))
        require(checks==check(other), "Stack selection changed during serialization")
    require(before==inventory(initial)==inventory(catalog.samples[SAMPLE]), "Original view changed")
    print(json.dumps(dict(reads=checks,round_trip=args.round_trip),sort_keys=True))


if __name__=="__main__":
    main()
