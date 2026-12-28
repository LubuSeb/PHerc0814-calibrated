"""Numerical reconstruction of the public 8x grayscale preview.

For independent verification. The stored workflow parameters specify 8 and
JPEG quality 90. Kernel and integer rounding are inferred
from published pairs and checked against libvips 8.17.3.
This writes a neutral JFIF header. It does not duplicate EXIF metadata.
Use JPEG only for display. Keep the parent score.tif, masks and registration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile

from windows import require, publish


def _reduce8(a):
    """Reduce axis 0, with rounded output extent and a centered footprint."""
    n,m = a.shape
    out = (n+4)//8
    block = n//(2*out)
    if block not in (3,4):
        raise ValueError("This reconstruction is for chart-sized inputs")
    count = (n+block-1)//block
    total = np.zeros((count,m), np.uint16)
    for k in range(block):
        part = a[k::block]
        total[:len(part)] += part
        if len(part)<count:
            total[-1] += a[-1]
    # The unsigned-8 fixed-point reciprocal in libvips v8.17.3 rounds
    # a group of four up on a tie, but truncates the group of three.
    if block==4:
        total += 2
    total //= block
    box = total.astype('u1')
    del total
    # Half-pixel center alignment, 64 fractional phases, Lanczos-3.
    d = 2*block
    phase = np.arange(out)*16+8-(8*out-n)
    base = phase//d
    sub = ((phase%d)*64+d//2)//d
    i = np.arange(-(24//block),24//block+1)
    x = (i[None,:]+0.5-sub[:,None]/64.0)*(block/8.0)
    w = np.where(np.abs(x)<3, np.sinc(x)*np.sinc(x/3),0.0)
    w = (w/w.sum(axis=1,keepdims=True)*4096).astype('i4')
    z = np.empty((out,m),np.uint8)
    for j in range(0,out,64):
        sl = slice(j,j+64)
        accum = np.full((len(base[sl]),m),2048,dtype='i4')
        for k,off in enumerate(i):
            accum += box[(base[sl]+off).clip(0,count-1)] * w[sl,k,None]
        z[sl] = (accum>>12).clip(0,255)
    return z


def resize8(score):
    if score.dtype!=np.uint8 or score.ndim!=2 or min(score.shape)<32:
        raise ValueError("Expected one grayscale uint8 chart")
    return np.ascontiguousarray(_reduce8(_reduce8(score).T).T)


def render(maps):
    """Check the parent score before making the display derivative."""
    doc = json.loads((maps/"registration.json").read_bytes())
    rec = doc["files"]["score.tif"]
    path = maps/"score.tif"
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==rec["sha256"],
                "Changed score TIFF")
        f.seek(0)
        with tifffile.TiffFile(f) as tif:
            page, = tif.pages
            require(page.dtype==np.uint8 and list(page.shape)==doc["shape_yx"]
                    and rec["dtype"]=="uint8", "Incorrect display plane")
            score = page.asarray(maxworkers=1)
    require(hashlib.sha256(score.tobytes()).hexdigest()==rec["pixels"],"Changed score pixels")
    scaled = resize8(score)
    # Neutral JFIF header. No equipment, position or resolution assertions.
    return imagecodecs.jpeg8_encode(scaled,level=90,optimize=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps",type=Path,help="Directory containing registration.json and score.tif")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output",type=Path,help="Write the preview to a new JPEG")
    group.add_argument("--check",type=Path,help="Compare with an existing JPEG")
    args = parser.parse_args()
    jpeg = render(args.maps)
    if args.check:
        require(args.check.read_bytes()==jpeg,"Different preview bytes")
    else:
        require(args.output.suffix.lower() in (".jpg",".jpeg"),"Choose a .jpg file")
        publish(args.output,lambda f:f.write(jpeg))
    print("JPEG bytes",len(jpeg),"SHA-256",hashlib.sha256(jpeg).hexdigest())


if __name__=="__main__":
    main()
