"""Regenerate the 36 difficult and ordinary bookmarks or the 49 published-site marks."""
import argparse
import json
from pathlib import Path

from find_point import locate
import review_pin
from windows import require, sha

EXAMPLES = {"mixed":"452ccb697f9f29bd8cfd73c57154888bc4861a7b09ed1488fb252a1b2a0bd604",
            "published":"dcc8db26ea6c25700e95aea8e1877210b56af7c1ef1af6f951348f0643b30058"}


def export(name, restored, directory):
    path = Path(__file__).parent/"evidence"/("bookmarks-"+name+".json")
    raw = path.read_bytes().replace(b"\r\n",b"\n")
    require(sha(raw)==EXAMPLES[name],"Unexpected reference bookmarks")
    data = json.loads(raw)
    directory.mkdir(exist_ok=False,parents=True)
    for i,record in enumerate(data["bookmarks"],1):
        row = locate(record["segment"],record["grid"],record["yx"],estimate=False)
        dest = directory/(f"{i:02d}.json")
        actual = review_pin.save(row,restored,dest)
        require(record["source_sha256"]==actual["sha256"] and record["xyz"]==actual["xyz"]
                and record["point_collection"]==actual["uuid"],"Bookmark differs from the reference")
    return len(data["bookmarks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set",choices=EXAMPLES)
    parser.add_argument("restored",type=Path)
    parser.add_argument("directory",type=Path)
    args = parser.parse_args()
    print("Exact bookmarks",export(args.set,args.restored,args.directory))


if __name__=="__main__":
    main()
