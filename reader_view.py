"""Attach local, explicitly registered predictions and support to a vc_reader view.

Requires the optional Villa vc_reader bindings. Does not edit the catalog,
publish a surface, update a label, or require access to any remote CT data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from canonical import file_hash
from coordinates import grid_at
from read_map import read_bundle
from restore import GRID_MICRONS, PITCH, verified_manifest
from stackcheck import require

SAMPLE = "PHerc0814"
MARCH = "20260309142202"
P = PITCH["fine"]
BUNDLE_LAYERS = (
    ("ct_center","center.tif","scalar"),
    ("model_input","input-support.tif","label"),
    ("eligibility","maps/coverage.tif","label"),
    ("conservative","sensitivity/conservative.tif","label"),
)
CHART_LAYERS = (
    ("ct_center","center.tif","scalar"),
    ("valid","mask.tif","label"),
    ("context","context.tif","label"),
    ("bend","bend.tif","label"),
)


def attach(scroll, bundle, restored, start=None, size=(128,128)):
    """Return a new ScrollSource, local image ID and checked crop. Offsets are local YX."""
    root = Path(bundle).resolve(strict=True)
    view = read_bundle(root, start, size)
    return _attach(scroll,root,restored,view,BUNDLE_LAYERS,"bundle.json","maps/probability.tif")


def attach_chart(scroll, chart, restored, start, size=(128,128), *, basic=False):
    """Return the registered view, source ID and a context-masked crop by default."""
    from read_chart import read_chart

    root = Path(chart).resolve(strict=True)
    view = read_chart(root,start,size,basic=basic)
    return _attach(scroll,root,restored,view,CHART_LAYERS,"registration.json","probability.tif")


def _attach(scroll,root,restored,view,layer_list,receipt,prob_path):
    from vc_reader import Affine, Companion, Source, Storage, Surface, SurfaceRegistration

    seg = view["segment"]
    require(scroll.id==SAMPLE, "Choose the PHerc0814 scroll")
    # Require explicit catalog membership, including the volume–segment relationship.
    require(scroll.volumes[MARCH].segments[seg].id==seg, "Segment missing from the March scan")
    # Verify both the corrected spacing and the original XYZ bytes before mounting.
    grid_at(restored,seg,"fine")
    key = verified_manifest()[seg]["meshes"]["fine"]["key"]
    folder = (Path(restored)/seg/Path(key).name).resolve(strict=True)
    tag = f"user:pherc0814-{seg}-"+file_hash(root/receipt)[:16]
    surface = Surface(tag+"-chart",Storage(str(folder),"tifxyz"),SAMPLE,MARCH,
                      axes=("y","x"),component_order=("x","y","z"),
                      xyz_to_volume=Affine.identity(),spacing_um=(P,)*3,tifxyz_mask=False,
                      pixel_to_uv=((GRID_MICRONS/P,0.,0.),(0.,GRID_MICRONS/P,0.)))
    affine = tuple(map(tuple,view["raster_pixel_to_uv"].tolist()))
    reg = SurfaceRegistration(surface,pixel_to_uv=affine)
    layers = []
    for name,file,role in layer_list:
        src = Source(tag+"-"+name,Storage(str(root/file),"tiff"),role=role,
                     axes=("y","x"))
        layers.append(Companion(name,src,same_grid=True))
    # Keep generated scores in the image collection. The discrete support
    # companions do not add any annotation to the scroll's label collection.
    prob = Source(tag+"-probability", Storage(str(root/prob_path),"tiff"),
                  role="scalar",axes=("y","x"),registration=reg,companions=tuple(layers))
    result = scroll.with_source(prob,kind="image",volume=MARCH,segment=seg)
    return result,prob.id,view


def _region(view,name,start,size,layers):
    require(all(np.asarray(pair).shape==(2,) and np.issubdtype(np.asarray(pair).dtype,np.integer)
                for pair in (start,size)), "Integer start and size required")
    y,x = map(int,start)
    h,w = map(int,size)
    require(min(y,x)>=0 and min(h,w)>0, "Invalid crop")
    box = np.s_[y:y+h,x:x+w]
    with view.images[name].source.open(threads=1,max_decode_bytes=512<<20) as reader:
        height,width = reader.shape
        require(y+h<=height and x+w<=width, "Crop outside the registered chart")
        score = np.asarray(reader[box]).copy()
        data = {n:np.asarray(reader.companions[n][box]).copy()
                for n,_,_ in layers}
    require(score.shape==(h,w) and score.dtype==np.float32
            and all(a.shape==score.shape for a in data.values()), "Crop or type mismatch")
    return score,data


def read(view, name, start, size, conservative=True):
    """Read a subsequent crop of a two-segment bundle."""
    score,data = _region(view,name,start,size,BUNDLE_LAYERS)
    valid = data["eligibility"]!=0
    strict = data["conservative"]!=0
    require(np.isin(data["eligibility"],[0,1,3,5,7]).all()
            and np.isin(data["conservative"],[0,255]).all()
            and np.isin(data["model_input"],[0,255]).all()
            and not (strict & (data["eligibility"]!=7)).any()
            and not (valid & (data["model_input"]==0)).any()
            and 0<=score.min()<=score.max()<=1 and not score[~valid].any(),
            "Invalid support or predictions")
    keep = (strict if conservative else valid).copy()
    score[~keep] = np.nan
    return dict(probability=score,selected=keep,**data)


def verify(view, name, expected):
    yx = expected["start_yx"]
    shape = expected["center"].shape
    result = read(view,name,yx,shape,conservative=False)
    require(np.array_equal(result["probability"],expected["probability"],equal_nan=True)
            and np.array_equal(result["ct_center"],expected["center"])
            and np.array_equal(result["eligibility"],expected["coverage"])
            and np.array_equal(result["model_input"]!=0,expected["input_support"])
            and np.array_equal(result["conservative"]!=0,expected["conservative"]),
            "Native overlay differs from registered crop")


def read_chart_crop(view, name, start, size, *, basic=False):
    """Read a whole-chart crop. Local context has no inter-surface distance rule."""
    score, data = _region(view,name,start,size,CHART_LAYERS)
    valid, context = data["valid"]==255, data["context"]==255
    bend = data["bend"]
    require(all(a.dtype==np.uint8 for a in data.values()) and bend.max()<=4
            and all(np.isin(data[k],[0,255]).all() for k in ("valid","context"))
            and not (context & (~valid | (bend!=0))).any()
            and 0<=score.min()<=score.max()<=1 and not score[~valid].any(),
            "Invalid chart mask or score")
    selected = (valid if basic else context).copy()
    score[~selected] = np.nan
    return dict(probability=score,selected=selected,valid=valid,context=context,
                center=data["ct_center"],bend=bend)


def verify_chart(view,name,expected):
    basic = np.array_equal(expected["selected"],expected["valid"])
    result = read_chart_crop(view,name,expected["start_yx"],expected["center"].shape,basic=basic)
    for k in ("center","valid","context","bend","selected","probability"):
        require(np.array_equal(result[k],expected[k],equal_nan=True),
                f"Native chart disagrees for {k}")
    strict = read_chart_crop(view,name,expected["start_yx"],expected["center"].shape)
    masked = np.where(expected["context"],expected["probability"],np.nan)
    require(np.array_equal(strict["probability"],masked,equal_nan=True),
            "Native chart context differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registered",type=Path)
    parser.add_argument("--restored",type=Path,required=True)
    parser.add_argument("--catalog",type=Path,required=True,help="Local metadata.json or metadata.json.gz")
    parser.add_argument("--start",type=int,nargs=2,metavar=("ROW","COL"))
    parser.add_argument("--size",type=int,nargs=2,default=(128,128),metavar=("HEIGHT","WIDTH"))
    parser.add_argument("--chart",action="store_true",help="Read a complete chart exported by chart_export.py")
    parser.add_argument("--round-trip",action="store_true",help="Verify serialization entirely in memory")
    a = parser.parse_args()
    if a.chart and a.start is None:
        parser.error("--chart needs an explicit --start ROW COL")
    from vc_reader import load, ScrollSource
    catalog = load(str(a.catalog.resolve(strict=True)),use_cache=False)
    original = catalog.samples[SAMPLE]
    mount,check = (attach_chart,verify_chart) if a.chart else (attach,verify)
    # The CLI verifies both masks. The public attach_chart() helper defaults
    # to the same context mask as read_chart() and read_chart_crop().
    opts = {"basic":True} if a.chart else {}
    view,name,crop = mount(original,a.registered,a.restored,a.start,a.size,**opts)
    check(view,name,crop)
    require(name not in {x.id for x in original.images}
            and name in {x.id for x in view.segments[crop["segment"]].images}
            and {x.id for x in view.labels}=={x.id for x in original.labels},
            "Unexpected change in catalog membership")
    if a.round_trip:
        other = ScrollSource.from_dict(json.loads(json.dumps(view.to_dict())))
        check(other,name,crop)
        require(view.images[name].source.registration==other.images[name].source.registration,
                "Surface registration changed during serialization")
        print("Verified serialized view")
    label = "context" if a.chart else "conservative"
    print(name,"global",*crop["global_start_yx"],"size",*crop["center"].shape,
          "supported",int(crop["valid"].sum()),label,int(crop[label].sum()))


if __name__=="__main__":
    main()
