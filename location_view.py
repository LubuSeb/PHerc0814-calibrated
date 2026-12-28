"""Self-contained reader for the two real CT patches returned by locate_patch."""
import base64
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from stackcheck import require

ROOT = Path(__file__).parent
PLANES = ("march","may_zero","may_shifted")


def pack(a, dtype="<f8"):
    require(np.isfinite(a).all(),"Cannot display non-finite data")
    return base64.b64encode(np.ascontiguousarray(a,dtype=dtype).tobytes()).decode("ascii")


def layers(samples):
    words = {}
    detail = {}
    for key in PLANES:
        frame = np.asarray(samples[key],float)
        # A convex sum of 255-valued voxels can exceed 255 by a few binary ulps.
        require(frame.shape==(384,384) and -1e-10<=frame.min()<=frame.max()<=255+1e-10,
                "Invalid CT intensity")
        frame = np.clip(frame,0,255)
        words[key] = pack(frame)
        detail[key] = frame-gaussian_filter(frame,sigma=1.5,mode="reflect")
    for key in (*PLANES,"august"):
        xyz = samples[key+"_xyz"]
        require(xyz.shape==(384,384,3) and np.all(xyz>=0),"Invalid scanner positions")
        words[key+"_xyz"] = pack(xyz)
    # One common display gain shared by all three planes, irrespective of placement.
    contrast = float(np.percentile(np.abs(list(detail.values())),99.5))
    require(contrast>0,"No displayable texture")
    for key,high in detail.items():
        words[key+"_residual"] = pack(high,dtype="<f4")
    return dict(words=words,contrast=contrast)


def write(dest,samples,info):
    payload = json.dumps(dict(info=info,**layers(samples)),ensure_ascii=True,allow_nan=False,
                         separators=(",",":")).replace("<","\\u003c")
    body = (ROOT/"location.html.in").read_text(encoding="utf-8")
    for token,name in (("%STYLE%","location.css"),("%SCRIPT%","location.js")):
        require(body.count(token)==1,"Changed display template")
        body = body.replace(token,(ROOT/name).read_text(encoding="utf-8"))
    require(body.count("/* SCANNER */")==1,"Missing scanner link code")
    body = body.replace("/* SCANNER */",(ROOT/"scanner.js").read_text(encoding="utf-8"))
    require(body.count("%DATA%")==1,"Missing display data")
    with dest.open("x",encoding="utf-8",newline="\n") as f:
        f.write(body.replace("%DATA%",payload))
