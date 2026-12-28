"""Package verified runs in a single offline comparison page. No web server required."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np

HERE = Path(__file__).resolve().parent


def read(folder):
    return json.loads((folder/"metrics.json").read_bytes())


def check(test):
    if not test:
        raise ValueError("Check the selected segment, phase, published comparison and file hashes")


def data(folder, info, key):
    body = (folder/key).read_bytes()
    check(hashlib.sha256(body).hexdigest()==info["files"][key])
    return body


REFERENCE = "67a9db6a732b2275b7f5cdb82e6f74503f357b489180753507eb4a6879860790"


def sha(body):
    return hashlib.sha256(body).hexdigest()


def verify_field(q, trace):
    """Tie supplied metadata to the eight supported fields, independently of local reports."""
    raw = (HERE / "atlas-reference.json").read_bytes().replace(b"\r\n",b"\n")
    check(sha(raw)==REFERENCE)
    ref = json.loads(raw).get(q["segment"]+"-"+q["resolution"])
    check(ref and all(q[key]==value for key,value in ref["registration"].items()))
    inputs = json.dumps(q["raw_sha256"],sort_keys=True,separators=(",",":")).encode()
    check(sha(inputs)==ref["input"])
    check(all(trace[key]==value for key,value in ref["section"].items()))
    check(len(trace["xy"])==ref["points"] and len(trace["center_xyz"])==3)
    check(np.allclose(trace["center_xyz"],ref["xyz"],atol=1.e-5,rtol=0.))
    for key, metrics in ref["metrics"].items():
        check(q[key]["n"]==metrics["n"])
        check(abs(q[key]["mae"]-metrics["mae"])<1.e-6)
    lines = np.array([trace["surface_xy"], trace["xy"]], dtype=float)
    check(lines.shape==(2,ref["points"],2) and np.isfinite(lines).all())
    check((lines>=0).all() and (lines<=max(q["side"],trace["size"])).all())
    check(sha(np.rint(lines*1e4).astype("<i4").tobytes())==ref["trace"])
    return ref


def plate(folder, comparison):
    q = read(folder)
    fine = q["mode"]=="example"
    check(q["mode"] in ("example","coarse28"))
    side = q["side"]
    check(isinstance(q["segment"],str) and q["segment"].isdigit() and len(q["segment"])==14)
    check((q["plane"],q["depth"],q["center_offset_voxels"],q["pitch_um"])==
          ((54,109,0,2.399) if fine else (14,28,.5,9.362)))
    check(side==(384 if fine else 1024))
    trace = json.loads(data(folder,q,"xy.json"))
    fixed = verify_field(q,trace)
    pins = fixed["support"]
    check(trace["unit_um"]==q["pitch_um"] and trace["ct_sha256"]==q["files"]["xy.png"])
    check(fine or (trace["plane"]==q["plane"] and trace["min_crossing_z_step"]>0))
    check(len(trace["xy"])==len(trace["surface_xy"]) and len(trace["xy"])>100)
    for name,bound in (("xy",trace["size"]),("surface_xy",side)):
        values = np.asarray(trace[name])
        check(values.shape==(len(trace[name]),2) and (values>=0).all() and (values<bound).all())
    encoded = {}
    pixels = {}
    def add(key, body, size):
        image = imagecodecs.png_decode(body)
        check(image.shape==(size,size) and image.dtype==np.uint8)
        encoded[key] = "data:image/png;base64,"+base64.b64encode(body).decode("ascii")
        pixels[key] = image
    for name in ("archive","direct","xy"):
        add(name,data(folder,q,name+".png"),trace["size"] if name=="xy" else side)
    # Compare decoded bytes so PNG compression and metadata are free to vary.
    # These are fixed-location illustrations. Avoid displaying a changed slice
    # or mask with a previously valid label or error statistic.
    for name in ("common","between"):
        mask = imagecodecs.png_decode(data(folder,q,name+".png"))
        check(mask.shape==(side,side) and mask.dtype==np.uint8)
        check(np.all((mask==0)|(mask==255)))
        pixels[name] = mask
    check(np.all(pixels["common"]==255) and np.all(pixels["between"]<=pixels["common"]))
    check(np.count_nonzero(pixels["between"])==q["archive_cubic_between_centers"]["n"])
    for name,expected in pins.items():
        check(sha(pixels[name].tobytes())==expected)
    cubic = q["archive_cubic_vs_ct"]
    check(cubic["n"]==side**2)
    render = None
    if comparison:
        full = read(comparison)
        check((full["segment"] if fine else full["id"])==q["segment"])
        check(full["origin_yx"]==q["origin_yx"] and full["ct"]==q["ct"])
        check((full["archived"] if fine else full["archive"])==q["archive"])
        metrics = (full if fine else full["planes"]["14"])["common"]
        check(abs(metrics["cubic"]["mae"]-cubic["mae"])<1e-8)
        check(metrics["render"]["n"]==side**2)
        render = metrics["render"]["mae"]
        check(0<=render<=1 and metrics["render"]["max_error"]<1.6)
        for name,other in (("archive","cubic"),("direct","direct" if fine else "raw"),("render","render")):
            key = ("" if fine else "14_")+other+".png"
            png = data(comparison,full,key)
            if name=="render":
                add(name,png,side)
                check(sha(pixels[name].tobytes())==fixed["render"])
                check(abs(render-fixed["render_error"])<1e-6)
                check(np.max(np.abs(pixels[name].astype("i2")-pixels["direct"]))<=1)
            else:
                check(np.array_equal(pixels[name],imagecodecs.png_decode(png)))
    return dict(segment=q["segment"], origin=q["origin_yx"], side=side, resolution=q["resolution"],
                pitch=q["pitch_um"], oldPitch=q["archive_pitch_um"], plane=q["plane"],depth=q["depth"],
                offset=q["center_offset_um"], metric=cubic["mae"], nativeError=render,
                middle=q["archive_cubic_between_centers"]["mae"], between=q["archive_cubic_between_centers"]["n"],
                volume="20260309142202" if fine else "20250804134230", xyStart=trace["origin_xy"],
                z=trace["z"], width=trace["size"], xy=trace["xy"], surface=trace["surface_xy"],
                turns=trace.get("turning_steps",0), sources=encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previews",type=Path,nargs="+",help="Results from preview.py")
    parser.add_argument("--rendered",type=Path,nargs="+",help="Matching fields.py or compare.py results, same order")
    parser.add_argument("--output",type=Path,required=True,help="A new .html file")
    a = parser.parse_args()
    if a.output.exists() or a.output.suffix.lower()!=".html":
        parser.error("Choose a new .html file")
    if a.rendered and len(a.rendered)!=len(a.previews):
        parser.error("Give one rendered comparison per preview, in the same order")
    charts = [plate(p,a.rendered[i] if a.rendered else None) for i,p in enumerate(a.previews)]
    check(len(set((x["segment"],x["resolution"]) for x in charts))==len(charts))
    script = json.dumps(charts,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html = (HERE/"atlas.html.in").read_text(encoding="utf-8")
    check(html.count("@@DATA@@")==html.count("@@STYLE@@")==html.count("@@CODE@@")==1)
    html = html.replace("@@STYLE@@",(HERE/"atlas.css").read_text(encoding="utf-8"))
    html = html.replace("@@CODE@@",(HERE/"atlas.js").read_text(encoding="utf-8"))
    html = html.replace("@@DATA@@",script)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        path = Path(temp)/"atlas.html"
        path.write_text(html,encoding="utf-8",newline="\n")
        check(path.read_bytes()==html.encode("utf-8"))
        check(not a.output.exists())
        path.rename(a.output)
    print("Validated",len(charts),"fields. Open",a.output)


if __name__=="__main__":
    main()
