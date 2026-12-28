"""Relocate printed centers from a published PHerc0814 scan study.

Uses only the normalized coordinates in one pinned file. Keeps source order,
reports missing signal and writes a separate review point per supported site.
See docs/POINTS.md for the source, dependencies and frame convention.
"""
import argparse
from decimal import Decimal
from itertools import product
import json
from pathlib import Path

import numpy as np

from find_point import check_map, locate, reference, registration
import review_pin
from windows import publish, require, sha

SEGMENT = "20260225160055"
URL = ("https://raw.githubusercontent.com/ChaseHendrick/Scrolls/"
       "c1361e4224bd7749d63ba94d5155e055f5003763/docs/data/mesh-hypothesis/shift.json")
SHA256 = "b7c8133e1c2649aa8da2acbc2a0ebb3339649ccfdcd0e95f83d206e95cb9af95"


def positions(raw):
    require(sha(raw)==SHA256,"Expected the pinned shift.json from "+URL)
    data = json.loads(raw,parse_float=Decimal)
    result, = [v for v in data["results"] if v["sample"]=="PHerc0814" and
               v["segment_id"]==SEGMENT and v["reference_volume"]=="20260309142202" and
               v["cross_volume"]=="20260521123630"]
    require(result["kind"]=="control" and len(result["tiles"])==24,"Wrong study")
    for number,tile in enumerate(result["tiles"],1):
        yield number,tile["u"],tile["v"]


def addresses(u,v,shape):
    """Snap a printed edge fraction to the nearest pixel center. Ties go up."""
    require(0<=u<1 and 0<=v<1, "Fraction outside canvas")
    edge = (v*shape[0],u*shape[1])
    yx = tuple(map(int,edge))
    # Range of possible nearest centers before rounding to five decimal places.
    pair = []
    for q,n in zip((v,u),shape,strict=True):
        radius = Decimal("0.000005")
        pair.append(range(max(0,int((q-radius)*n)),min(n-1,int((q+radius)*n))+1))
    other = sorted(t for t in product(*pair) if t!=yx)
    return yx,other


def table(raw,shape):
    reg = registration(SEGMENT,reference(SEGMENT)["shape"])
    dims = np.array(reg["knots_yx"],float)
    require(np.array_equal(dims*20,shape),"Unexpected archive dimensions")
    for n,u,v in positions(raw):
        yx,alternatives = addresses(u,v,shape)
        # Compare with directly taking the printed fractional chart center,
        # without an intermediate snap to the published March image.
        site = dims*[float(v),float(u)]/reg["step"]-reg["offset_yx"]
        for i,p in enumerate([yx,*alternatives]):
            row = locate(SEGMENT,"archive",p)
            row.update(number=n,alternative=i,u=str(u),v=str(v),
                       direct_fresh_yx=np.floor(site+.5).astype(int).tolist(),
                       direct_fractional_yx=site.tolist())
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path,help="Original shift.json from "+URL)
    parser.add_argument("tiff",type=Path,help="Published March TIFF")
    parser.add_argument("restored",type=Path,help="Directory containing corrected meshes")
    parser.add_argument("output",type=Path,help="New output directory")
    parser.add_argument("--maps",type=Path,help="Optional complete March chart maps directory")
    args = parser.parse_args()
    image = check_map(args.tiff,SEGMENT)
    rows = list(table(args.study.read_bytes(),image.shape))
    if args.maps:
        from read_chart import read_chart
        maps = read_chart(args.maps,(0,0),reference(SEGMENT)["shape"],basic=True)
        require(maps["segment"]==SEGMENT and (args.maps/"complete.json").is_file(),
                "Expected the complete chart for the same segment")
    directory = args.output/"marks"
    args.output.mkdir(parents=True,exist_ok=False)
    directory.mkdir()
    for row in rows:
        number = row["number"]
        label = f"{number:02d}"
        if row["alternative"]:
            label += "-alt"+str(row["alternative"])
        y,x = row["input_yx"]
        row["locator"] = f"Find-a-point.html#{SEGMENT}/{y},{x}"
        fresh = tuple(row["fresh_yx"])
        if args.maps:
            require(bool(maps["valid"][fresh])==row["projected"],"Support mismatch")
            if row["projected"]:
                row["fresh_54"] = int(maps["center"][fresh])
                row["complete_context"] = bool(maps["context"][fresh])
                row["bend"] = bool(maps["bend"][fresh])
        if row["input_supported"]:
            row["archive_display"] = int(image[y,x])
            path = directory/(label+".json")
            row["bookmark"] = review_pin.save(row,args.restored,path)
            back = review_pin.recover(review_pin.read(path),args.restored,estimate=False)
            require(back["input_yx"]==[y,x] and back["fresh_yx"]==list(fresh),"Transfer failed")
            row["mark"] = path.name
        if not row["alternative"]:
            # When the input is a normalized location, save the nearest
            # fine center as a distinct point. Keep both anchor types.
            direct = locate(SEGMENT,"fresh",row["direct_fresh_yx"])
            dest = tuple(direct["input_yx"])
            if args.maps and direct["input_supported"]:
                require(maps["valid"][dest],"Missing direct location")
                direct["fresh_54"] = int(maps["center"][dest])
                direct["complete_context"] = bool(maps["context"][dest])
                direct["bend"] = bool(maps["bend"][dest])
            if direct["input_supported"]:
                file = directory/(label+"-direct.json")
                direct["bookmark"] = review_pin.save(direct,args.restored,file)
                back = review_pin.recover(review_pin.read(file),args.restored,estimate=False)
                require(back["input_yx"]==list(dest) and back["fresh_yx"]==list(dest),
                        "Direct address failed")
                direct["mark"] = file.name
            row["direct"] = direct
        print(label,[y,x],row["fresh_yx"],row.get("mark","unsupported"))
    out = dict(source=URL,sha256=SHA256,rows=rows)
    raw = (json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    publish(args.output/"sites.json",lambda f:f.write(raw))


if __name__=="__main__":
    main()
