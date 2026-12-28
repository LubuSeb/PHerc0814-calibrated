"""Build the offline comparison from a complete 'detail.py all --renderer ... --save' run."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import imagecodecs
import numpy as np
from scipy import fft

from detail import CENTER, HIGH, PIN, TAPER, fit, score
from restore import sha
from stackcheck import require

HERE = Path(__file__).parent
REFERENCE = "e0c4b6a78608352981f4536af4b8774386519b3f0053f44467f9dcab7cee0903"


def display(values):
    require(values.shape==(640,640) and np.isfinite(values).all()
            and values.min()>=0 and values.max()<=255+1.e-10,"Invalid CT plane")
    return np.rint(values.round(6)).clip(0,255).astype("u1")


def png(pixels):
    require(pixels.shape==(384,384) and pixels.dtype==np.uint8,"Invalid display")
    blob = imagecodecs.png_encode(pixels,level=5)
    require(np.array_equal(imagecodecs.png_decode(blob),pixels),"PNG mismatch")
    return base64.b64encode(blob).decode("ascii")


def views(values,offset):
    """The band visualization inverts exactly the scored bins in each tapered tile."""
    r,c = offset
    view = values[128+r:512+r,128+c:512+c]
    tiles = np.stack([values[y+r:y+r+64,x+c:x+c+64] for y,x in CENTER]).astype(float)
    require(np.array_equal(view,stitch(tiles)),"Tile offset mismatch")
    wave = fft.fft2((tiles-tiles.mean((1,2),keepdims=True))*TAPER,norm="ortho",workers=1)
    wave[:,~HIGH] = 0
    back = fft.ifft2(wave,norm="ortho",workers=1)
    require(np.max(np.abs(back.imag))<1e-10,"Unexpected quadrature residual")
    signal = stitch(back.real)
    rms = float(np.sqrt(np.mean(signal**2)))
    require(rms>0 and np.isfinite(rms),"Empty analysis band")
    band = np.rint(128+signal*(24/rms)).clip(0,255).astype("u1")
    return dict(raw=png(display(values)[128+r:512+r,128+c:512+c]),band=png(band)),signal


def stitch(a):
    return a.reshape(6,6,64,64).transpose(0,2,1,3).reshape(384,384)


def check(record,pin):
    require(record.keys()=={"zero","fitted","id","origin","shift"},"Malformed score record")
    for key in ("id","origin","shift"):
        require(record[key]==pin[key],"Wrong geometry or shift")
    for mode in ("zero","fitted"):
        bound = pin["controls"][mode]
        require(record[mode].keys()==bound.keys(),"Include the native one-plane render")
        for key in bound:
            require(abs(record[mode][key]-bound[key])<1e-8,"Agreement differs from frozen values")


def verify(arrays,pin,hashes):
    require(arrays.keys()=={"direct","fresh","target","cubic","shift"},"Incomplete data")
    require(np.array_equal(arrays["shift"],pin["shift"]),"Shift changed")
    for key,code in hashes.items():
        require(sha(display(arrays[key]).tobytes())==code,f"Reference mismatch for {key}")
    require(arrays["fresh"].dtype==np.uint8 and sha(arrays["fresh"].tobytes())==pin["center"],
            "Expected native pixels")
    target = arrays["target"]
    require(list(fit(arrays["cubic"],target))==pin["shift"],"Inconsistent perimeter")
    data = {k:arrays[k] for k in ("direct","fresh","cubic")}
    for mode,offset in (("zero",(0,0)),("fitted",pin["shift"])):
        for k,value in score(data,target,offset).items():
            require(abs(value-pin["controls"][mode][k])<1e-8,"Scored data changed")


def load(root,provider=None):
    raw = (HERE/"detail-reference.json").read_bytes().replace(b"\r\n",b"\n")
    spec = (HERE/"detail-pins.json.gz").read_bytes()
    require(sha(raw)==REFERENCE and sha(spec)==PIN,"Reference changed")
    hashes = json.loads(raw)
    doc = json.loads(gzip.decompress(spec))
    report = json.loads((root/"agreement.json").read_bytes())
    require(report["plan"]==doc["plan"] and report["shift_lock"]==doc["fit"]
            and report["renderer"] and report["fields"].keys()==doc["cases"].keys()==hashes.keys(),
            "Use the complete 15-field replay with --renderer and --save")
    rows = []
    for name,pin in sorted(doc["cases"].items()):
        check(report["fields"][name],pin)
        if provider is None:
            with np.load(root/name/"fields.npz",allow_pickle=False) as p:
                arrays = dict(p)
        else:
            arrays = provider(name)
        verify(arrays,pin,hashes[name])
        gallery,signal = {},{}
        for key,v in (("cubic","cubic"),("fresh","fresh"),("zero","target"),("fitted","target")):
            gallery[key],signal[key] = views(arrays[v],pin["shift"] if key=="fitted" else (0,0))
        for mode in ("zero","fitted"):
            for key in ("fresh","cubic"):
                a,b = signal[key],signal[mode]
                similarity = (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
                require(abs(similarity-pin["controls"][mode][key])<1e-8,"Band preview mismatch")
        rows.append(dict(name=name,shift=pin["shift"],start=pin["origin"],
                         scores=pin["controls"],images=gallery))
        print("Checked",name,flush=True)
    for mode in ("zero","fitted"):
        for key in ("fresh","cubic","direct"):
            value = np.mean([r["scores"][mode][key] for r in rows])
            require(abs(report["means"][mode][key]-value)<1e-8,"Group mean mismatch")
    return rows


def build(rows,output):
    html = (HERE/"detail.html.in").read_text(encoding="utf-8")
    fields = dict(CSS=(HERE/"detail.css").read_text(encoding="utf-8"),
                  JS=(HERE/"detail.js").read_text(encoding="utf-8"),
                  JSON=json.dumps(rows,separators=(",",":"),allow_nan=False).replace("<",r"\u003c"))
    for name,value in fields.items():
        marker = "@@"+name+"@@"
        require(html.count(marker)==1,"Template mismatch")
        html = html.replace(marker,value)
    with output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(html)
    print(output.name,len(rows),sha(output.read_bytes()),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    require(not args.output.exists(),"Use a new HTML filename")
    build(load(args.run),args.output)
