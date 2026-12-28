"""Diagnose depth order of a completed Villa surface volume, one full-depth tile at a time.

Tests decoded level zero only. No repair, inference or storage writes. A trusted
reference defines layer order. It cannot say which side of a sheet contains ink.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from render import HERE, layer_reference
from stackcheck import check_v2_root, read_tile, require, sha

TILES = "278b7e52b59c6c1744f7ed51915d2cb87d93a437858cff6ea9e351c7955756f5"
CLASSES = ("forward","reverse","symmetric","blank","unmatched","missing","unreadable")


def positions(shape):
    _,h,w = shape
    for y in range(0,h,128):
        for x in range(0,w,128):
            yield y,x


def pins(segment,mode):
    ref = layer_reference(segment,mode)
    body = (HERE/"tile-order.bin.gz").read_bytes()
    require(sha(body)==TILES,"Wrong tile reference")
    data = gzip.decompress(body)
    table = json.loads((HERE/"layers.json").read_bytes())
    cursor = 0
    for sid,records in sorted(table.items()):
        for key,row in sorted(records.items()):
            length = 32 * sum(1 for _ in positions(row["shape"]))
            if (sid,key)==(segment,mode):
                subset = data[cursor:cursor+length]
            cursor += length
    require(cursor==len(data),"Incomplete reference")
    return ref["shape"],[subset[i:i+32].hex() for i in range(0,len(subset),32)]


def layout(root):
    check_v2_root(root)
    header = json.loads((root/"0/.zarray").read_bytes())
    shape = header["shape"]
    require(len(shape)==3 and all(type(n) is int and n>0 for n in shape),"Bad array shape")
    z,h,w = shape
    require(header["chunks"]==[z,min(128,h),min(128,w)] and header["order"]=="C"
            and header["dimension_separator"]=="/" and header["zarr_format"]==2
            and header["dtype"]=="|u1" and header["fill_value"]==0 and not header["filters"]
            and header["compressor"]["id"]=="blosc","Expected Villa uint8 full-depth blocks")
    return shape


def block(root,shape,y,x):
    z,h,w = shape
    path = root/f"0/0/{y//128}/{x//128}"
    try:
        body = path.read_bytes()
    except FileNotFoundError:
        return np.zeros((z,min(h-y,128),min(w-x,128)),np.uint8),True
    a = read_tile(body,[z,min(h,128),min(w,128)])
    return a[:,:h-y,:w-x],False


def from_stack(root):
    """Use a separate, trusted array in the same orientation and sampling frame."""
    shape = layout(root)
    return shape,[sha(block(root,shape,y,x)[0].tobytes()) for y,x in positions(shape)]


def classify(a,missing,expected):
    forward = sha(a.tobytes())==expected
    if missing and not forward:
        return "missing"
    reverse = sha(a[::-1].tobytes())==expected
    if forward and reverse:
        return "symmetric" if a.any() else "blank"
    return "forward" if forward else "reverse" if reverse else "unmatched"


def compare(root,reference):
    shape,codes = reference
    require(layout(root)==shape,"Reference shape differs")
    rows = []
    counts = Counter({k:0 for k in CLASSES})
    for (y,x),digest in zip(positions(shape),codes,strict=True):
        try:
            a,missing = block(root,shape,y,x)
        except (ValueError,RuntimeError,OSError) as exc:
            kind = "unreadable"
            rows.append(dict(yx=[y,x],result=kind,error=type(exc).__name__))
        else:
            kind = classify(a,missing,digest)
            rows.append(dict(yx=[y,x],result=kind))
        counts[kind] += 1
    order = ("mixed" if counts["forward"] and counts["reverse"] else
             "reverse-only matches" if counts["reverse"] else
             "forward-only matches" if counts["forward"] else "undetermined")
    exact = not any(counts[k] for k in ("reverse","unmatched","missing","unreadable"))
    return dict(shape_zyx=shape,counts=dict(counts),observed_order=order,level0_equal=exact,
                note="Local YX in pixels. Level zero only. No physical side, registration or pyramid check.",
                tiles=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack",type=Path)
    forms = parser.add_mutually_exclusive_group(required=True)
    forms.add_argument("--known",nargs=2,metavar=("SEGMENT","MODE"))
    forms.add_argument("--against",type=Path,help="A different trusted stack.zarr, same grid")
    parser.add_argument("--output",type=Path,help="New JSON report including every block origin")
    args = parser.parse_args()
    if args.output and (args.output.exists() or any(
            args.output.resolve().is_relative_to(p.resolve()) for p in (args.stack,args.against) if p)):
        parser.error("Choose a new report path outside both arrays")
    try:
        if args.against and args.against.samefile(args.stack):
            parser.error("Choose a distinct reference")
        ref = pins(*args.known) if args.known else from_stack(args.against)
        result = compare(args.stack,ref)
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as err:
        parser.error(str(err))
    result["reference"] = args.known or "user supplied"
    result["reference_table_sha256"] = sha(bytes.fromhex("".join(ref[1])))
    if args.output:
        with args.output.open("x",encoding="utf-8") as out:
            json.dump(result,out,indent=2)
    print(result["observed_order"],result["counts"])
    print(result["note"])
    if not result["level0_equal"] or not result["counts"]["forward"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
