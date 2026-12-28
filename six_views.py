"""Build the six location-matched views of PHerc0814. No model or remote viewer.

The included native images come from actual 109-plane March pilot stacks.
Use --cache and --fetch to compare with the original published inputs. An
optional --chart PATH checks plane 54 against a complete March score bundle.
"""
import argparse
import base64
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np
from scipy import ndimage

import archive_center
import line_depth
from canonical import file_hash
from chart_export import registration
from coordinates import grid_at, STEP
from oracle import linear_ct, chart_coordinates
from preview import bring
from restore import restore_pair, verified_manifest
from section import section
from windows import publish, require, sha

HERE = Path(__file__).resolve().parent
RESIDUALS = "1b837f7f5489cc0594f2a923eed08c9f5f602ac2a98ea7465f2f60f1b1cdf5c7"
REFERENCE = "ca1709c05141cb92215b1313c49a3371b22eb9ed50a8bdaad69f60a92e68cf46"
SAMPLES = "6ccbae0583ae7be00552b64e9f85f44ded3f4e6e78b7e3d292aeb6ef8924cd2a"


def read_reference():
    data = (HERE / "evidence" / "six-views.json").read_bytes()
    require(sha(data)==REFERENCE, "Wrong six-view reference")
    records = json.loads(data)
    require(set(records)==set(verified_manifest()), "Six distinct segments required")
    return records


def inputs(s, r, a):
    """Use actual March spacing at fixed continuous surface locations."""
    native,old,xy,line = (a[s+"-"+name] for name in ("native","local","xy","markers"))
    for name,p in (("native",native),("local",old),("xy",xy)):
        require(p.dtype==np.uint8 and sha(p.tobytes())==r["fields"][name],
                f"Wrong data for {s} {name}")
    require(native.shape==(384,384) and xy.shape==(224,224)
            and np.array_equal(old.shape,np.subtract(r["old_stop"],r["old_start"]))
            and line.shape==(2,r["marks"],2)
            and sha(np.rint(line*1e4).astype("<i4").tobytes())==r["fields"]["markers"],
            "Unexpected comparison geometry")
    phase = np.add(r["start"], registration(s,r["canvas"])["offset_yx"])
    uv = (np.indices((384,384)).reshape(2,-1).T+phase)*STEP
    rc = 20*uv-.5-r["old_start"]
    require((rc>=18).all() and (rc<=np.asarray(old.shape)-19).all(),
            "Insufficient archived interpolation margin")
    values = old.astype(float)+.5*(old>0)
    cubic = ndimage.map_coordinates(values,rc.T,order=3).clip(0,255)
    rounded = np.rint(cubic).astype("u1").reshape(384,384)
    require(sha(rounded.tobytes())==r["fields"]["archive"], "Incorrect enlargement")
    return dict(native=native,archive=rounded,xy=xy,local=old,markers=line,
                phase=phase,uv=uv,continuous=cubic)


def verify(s, r, data, cache, fetch):
    """Independently replay against public inputs, without running a renderer."""
    for mesh in verified_manifest()[s]["meshes"].values():
        bring(cache,mesh["key"]+"/",mesh["sha256"],fetch)
    bring(cache,r["scan"],r["keys"],fetch)
    old = archive_center.reference(s)
    keys = {k:old["keys"][k] for k in r["old_files"]}
    require(keys==r["old_files"],"Historical archive version mismatch")
    bring(cache,old["prefix"],{**keys,"0/.zarray":old["header"]},fetch)
    origin = np.asarray(r["old_start"])
    traces = np.zeros((109,*data["local"].shape),np.uint8)
    for k in keys:
        src = np.frombuffer((cache/old["prefix"]/k).read_bytes(),np.uint8).reshape(109,128,128)
        at = np.array([int(n)*128 for n in k.split("/")[-2:]])
        lo = np.maximum(origin,at)
        hi = np.minimum(r["old_stop"],at+128)
        def where(base):
            return (slice(None),*(slice(i,j) for i,j in zip(lo-base,hi-base)))
        traces[where(origin)] = src[where(at)]
    require(traces.any(0).all() and np.array_equal(traces[54],data["local"]),
            "Wrong archived inputs")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_pair(s,root,cache)
        grid = grid_at(root,s,"fine")
        xyz = chart_coordinates(data["uv"],grid)[0]
        direct,_ = linear_ct(xyz,cache/r["scan"],r["keys"],progress=0)
        section(root,grid,data["phase"],STEP,cache/r["scan"],r["keys"])
        trace = json.loads((root/"xy.json").read_bytes())
        xy = imagecodecs.png_decode((root/"xy.png").read_bytes())
    both = np.array([trace["xy"],trace["surface_xy"]])
    require(trace["z"]==r["scan_z"] and trace["origin_xy"]==r["xy_start"]
            and np.array_equal(data["xy"],xy) and data["markers"].shape==both.shape
            and np.max(np.abs(data["markers"]-both))<1e-5, "Incorrect XY comparison")
    require(np.max(np.abs(direct-data["scanner"]))<=0.500001/32767,"Wrong reference pixels")
    gap = np.abs(direct-data["native"].ravel())
    other = np.abs(direct-data["continuous"])
    i = data["uv"]*20-.5
    middle = (np.abs(i-np.rint(i))>=.25).all(1)
    require(int(middle.sum())==r["between"] and gap.max()<1
            and abs(float(other.mean())-r["old"])<1e-7
            and abs(float(gap.mean())-r["native"])<1e-7
            and abs(float(other[middle].mean())-r["between_old"])<1e-7
            and abs(float(gap[middle].mean())-r["between_native"])<1e-7,
            "Original sample comparisons changed")
    print(s,len(gap),"raw samples checked",len(both[0]),"trace points")


def matched_chart(folder, records, samples):
    from read_chart import read_chart
    s = json.loads((folder/"registration.json").read_bytes())["segment"]
    start = records[s]["start"]
    view = read_chart(folder, start, (384,384))
    require(view["segment"]==s and np.array_equal(view["center"],samples[s+"-native"]),
            "Chart center differs from the original pilot")
    print(s,*start,"matches full plane 54",int(view["context"].sum()),"with context")


def display_points(line):
    """Restrict the visible cursor to centers within both pixel domains."""
    keep = ((line[0]>=0)&(line[0]<=223)&(line[1]>=0)&(line[1]<=383)).all(axis=1)
    use = np.nonzero(keep)[0]
    require(len(use)>100 and np.all(np.diff(use)==1),"No continuous in-frame trace")
    return line[:,use]


def png(a):
    code = imagecodecs.png_encode(a)
    require(np.array_equal(a,imagecodecs.png_decode(code)),"Display round-trip failed")
    return "data:image/png;base64,"+base64.b64encode(code).decode("ascii")


def error_images(data, r, residual):
    """Use a common 0 to 16 scale. Keep the unquantized means from the source run."""
    require(residual.shape==(384,384) and residual.dtype==np.dtype("<i2"), "Wrong residual data")
    raw = data["native"].ravel()+residual.ravel()/32767
    errors = []
    data["scanner"] = raw
    for name,p in (("old",data["continuous"]),("native",data["native"].ravel())):
        e = np.abs(raw-p)
        require(abs(float(e.mean())-r[name])<2e-6, "Unexpected residual mean")
        errors.append(e.reshape((384,384)))
    data["errors"] = errors


def scene(s,r,data):
    marks = display_points(data["markers"])
    package = {k:r[k] for k in ("native","old","between_native","between_old",
                                "n","between","scan_z","xy_start","start","canvas")}
    images = {k:png(data[k]) for k in ("archive","native","xy")}
    samples = []
    for im,line in ((data["archive"],marks[1]),(data["native"],marks[1]),(data["xy"],marks[0])):
        x,y = np.floor(line+.5).astype(int).T
        samples.append(im[y,x].tolist())
    residuals,errors = [],[]
    x,y = np.floor(marks[1]+.5).astype(int).T
    for e in data["errors"]:
        residuals.append(png(np.rint(e.clip(0,16)*(255/16)).astype("u1")))
        errors.append(e[y,x].round(5).tolist())
    return dict(segment=s,frames=images,marks=marks.tolist(),samples=samples,
                residuals=residuals,errors=errors,**package)


def write(items, dest):
    require(not dest.exists() and dest.suffix.lower()==".html", "Use a fresh HTML file")
    html = (HERE / "six.html.in").read_text(encoding="utf-8")
    contents = dict(STYLE=(HERE/"six.css").read_text(encoding="utf-8"),
                    PROGRAM=(HERE/"six.js").read_text(encoding="utf-8"),
                    FIELDS=json.dumps(items,allow_nan=False,separators=(",",":")).replace("<",r"\u003c"))
    for name,value in contents.items():
        key = "__"+name+"__"
        require(html.count(key)==1, "Invalid HTML shell")
        html = html.replace(key,value)
    blob = html.encode("utf-8")
    dest.parent.mkdir(parents=True,exist_ok=True)
    publish(dest, lambda f: f.write(blob))
    require(file_hash(dest)==sha(blob),"View write failed")
    print("Six fields",len(blob),"bytes",sha(blob))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,help="Verify using the original CT, archived stacks and meshes")
    p.add_argument("--fetch",action="store_true",help="Fetch missing source inputs")
    p.add_argument("--chart",action="append",default=[],type=Path,help="Also check this chart directory")
    p.add_argument("--output",type=Path,help="Write the offline HTML comparison")
    a = p.parse_args()
    if a.fetch and not a.cache:
        p.error("--fetch needs --cache")
    records = read_reference()
    file = HERE/"evidence"/"six-views.npz"
    require(file_hash(file)==SAMPLES,"Wrong center samples")
    items = []
    depths = line_depth.read()
    residuals = HERE/"evidence"/"residuals.npz"
    require(file_hash(residuals)==RESIDUALS,"Wrong reference residuals")
    with np.load(file,allow_pickle=False) as samples, np.load(residuals,allow_pickle=False) as aux:
        for folder in a.chart:
            matched_chart(folder,records,samples)
        for s,r in records.items():
            data = inputs(s,r,samples)
            error_images(data,r,aux[s])
            if a.cache:
                verify(s,r,data,a.cache,a.fetch)
            item = scene(s,r,data)
            line_depth.attach(depths,item)
            print(s,len(item["samples"][0]),"in-frame linked points")
            items.append(item)
    if a.output:
        write(items,a.output)


if __name__=="__main__":
    main()
