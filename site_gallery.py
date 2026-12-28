"""Views and cross-checks for published_fields.py --view. All images are local."""
import json
from pathlib import Path

import numpy as np

from archive_center import reference
from detail import cosine
from detail_gallery import views
from find_point import locate
from published_fields import load
from published_sites import SEGMENT, table
from windows import require, publish

HERE = Path(__file__).parent


class Gallery:
    def __init__(self, path):
        plan,_,_ = load()
        self.spaced = plan["controls"]["spaced"]
        self.locations = {}
        for record in table(path.read_bytes(),reference(SEGMENT)["shape"][1:]):
            key = f'{record["number"]:02d}'
            if record["alternative"]:
                key += "-alt"+str(record["alternative"])
            self.locations[key] = record
        self.entries,self.direct = {},{}

    def __call__(self,name,images,other,results,*,from_fraction=False):
        row = self.locations[name]
        raw = images["fresh"]
        for k in ("cubic","fresh"):
            require(images[k].shape==other.shape==(640,640),"Unexpected input shape")
        original,archive = views(images["cubic"],(0,0))
        fresh,scan = views(raw,(0,0))
        direct = locate(SEGMENT,"fresh",row["direct_fresh_yx"])
        alt = np.array(direct["input_yx"])-results["start"]
        base = np.array(row["fresh_yx"])-results["start"]
        require(row["input_supported"] and direct["input_supported"] and
                np.array_equal(alt if from_fraction else base,[320,320])
                and np.max(abs(alt-base))<=(2 if "-alt" not in name else 4),"Unexpected center")
        q = dict(archive=original,scan=fresh,shift=results["shift"],yx=row["fresh_yx"],
                 source=row["archive_yx"],direct=direct["input_yx"],u=row["u"],v=row["v"],
                 intensity=int(raw[tuple(base)]),directCode=int(raw[tuple(alt)]),
                 cost=row["scan_blocks_mib"],directCost=direct["scan_blocks_mib"],
                 separate=name in self.spaced)
        for tag,move in (("zero",(0,0)),("fitted",results["shift"])):
            picture,target = views(other,move)
            scores = results[tag]
            require(abs(cosine(archive,target)-scores["cubic"])<1e-10 and
                    abs(cosine(scan,target)-scores["fresh"])<1e-10,
                    "Displayed band differs from measurement")
            q[tag] = dict(may=picture,archive=scores["cubic"],fresh=scores["fresh"])
        target = self.direct if from_fraction else self.entries
        require(name not in target,"Repeated site")
        target[name] = q

    def bundle(self, report, direct):
        require(set(self.entries)==set(self.locations)==set(report["fields"])
                and len(self.spaced)==13 and len(self.entries)==25,"Missing field")
        require(set(self.direct)==set(direct["fields"]) and len(self.direct)==24,"Missing direct sites")
        return dict(segment=SEGMENT,entries=self.entries,summary=report["summary"],
                    direct=self.direct,sensitivity=direct["summary"])

    def write(self,report,direct,path):
        html = html_page(self.bundle(report,direct))
        publish(path,lambda f:f.write(html))


def html_page(record):
    raw = json.dumps(record,ensure_ascii=True,separators=(",",":"),allow_nan=False)
    require("<" not in raw,"Invalid page data")
    def read(name):
        return (HERE/name).read_text(encoding="utf-8")
    page = read("sites.html.in")
    for marker,body in [("__STYLE__",read("sites.css")),("__PROGRAM__",read("sites.js")),
                        ("__DATA__",raw)]:
        require(page.count(marker)==1,"Missing HTML marker")
        page = page.replace(marker,body)
    return page.encode("utf-8")
