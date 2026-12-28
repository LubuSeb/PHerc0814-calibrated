"""Recreate the sampling frame and selection using only the two support masks.

This check never reads the ink raster, predictions or CT. It verifies all
eligible cores under the given masks, the deterministic group draw, the
input windows and block addresses. CT coverage is checked separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pinned_labels import SENTINEL, role_grid
from replay_followup import PLAN, annotation_path
from sampling_control import pinned
from windows import publish, require, sha


PIN = "04d54f24a6adc78d1e751f2bb5c6bb28da707a1417e4eecdef54f793de949ea8"
INFO = Path(__file__).resolve().parent / "evidence" / "followup-mask-pins.json"


def reduced(mask):
    """Test 64-square cells. All 128-core footprints align with this grid."""
    grid = np.zeros((mask.height // 64, mask.width // 64), bool)
    count = 0
    present = np.argwhere(mask.grid[..., 0] != SENTINEL)
    for i, j in present.tolist():
        block = mask.block(i, j)
        h = max(0, min(512, mask.height - i * 512))
        w = max(0, min(512, mask.width - j * 512))
        require(block.shape == (512, 512) and not block[h:, :].any()
                and not block[:, w:].any(), "Nonzero outside chart")
        count += int(np.count_nonzero(block))
        a, b = h // 64, w // 64
        if a and b:
            cell = block[:a * 64, :b * 64].reshape(a, 64, b, 64)
            grid[i * 8:i * 8 + a, j * 8:j * 8 + b] = cell.all(axis=(1, 3))
    return grid, {"positions": count, "stored": len(present)}


def cores(valid, width):
    """Use a summed area table to find all complete footprints in row order."""
    require(width in (384, 512, 640), "Unexpected footprint")
    k = width // 64
    gap = (k - 2) // 2
    table = np.pad(valid.astype("i8"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    count = table[k:, k:] - table[k:, :-k] - table[:-k, k:] + table[:-k, :-k]
    return [[(y + gap) * 64, (x + gap) * 64] for y, x in np.argwhere(count == k*k).tolist()
            if (y + gap) % 2 == (x + gap) % 2 == 0]


def selection(name, eligible):
    pool = {(y // 512, x // 512) for y, x in eligible}
    def rank(rc):
        return sha(f"sampling-20261227/{name}/{rc[0]}/{rc[1]}".encode("ascii"))

    groups = sorted(pool, key=rank)[:12]
    take = [[y, x] for y, x in eligible if (y // 512, x // 512) in groups]
    windows = {(y + dy, x + dx) for y, x in take for dy in (-128, 0) for dx in (-128, 0)}
    blocks = {(y // 128 + dy, x // 128 + dx)
              for y, x in take for dy in range(-2, 3) for dx in range(-2, 3)}
    return dict(available_groups=len(pool), available_cores=len(eligible), cores=take,
                selected_groups=list(map(list, groups)), windows=list(map(list, sorted(windows))),
                blocks=list(map(list, sorted(blocks))))


def compare(name, cfg, pins, cache, fetch):
    require(set(pins) == {"supervision", "validation"}, "Expected only two support masks")
    spec = dict(shape=cfg["shape"], pins=pins, source=annotation_path(cfg))
    full = None
    grid = {"key": name, "snapshot": cfg["info"]}
    for role in ("validation", "supervision"):
        cells, grid[role] = reduced(role_grid(spec, role, cache, fetch))
        full = cells if full is None else full & cells
    sets = {str(n): cores(full, n) for n in (384, 512, 640)}
    grid["sets"] = sets
    serialized = (json.dumps(grid, sort_keys=True, indent=2) + "\n").encode()
    require(sha(serialized) == cfg["grid"], f"Different selection grid for {name}")
    picked = selection(name, sets["512"])
    for k, v in picked.items():
        require(v == cfg[k], f"Different {k} for {name}")
    strict = set(map(tuple, sets["640"]))
    return dict(available=picked["available_cores"], selected=len(picked["cores"]),
                interior=sum(tuple(p) in strict for p in picked["cores"]),
                groups=picked["available_groups"], drawn=len(picked["selected_groups"]),
                blocks=len(picked["blocks"]), windows=len(picked["windows"]))


def verify(directory, cache, fetch=False):
    plan = json.loads(pinned(Path(directory) / "plan.json", PLAN))
    pins = json.loads(pinned(INFO, PIN))
    order = plan["order"]
    require(len(order) == len(set(order)) == 7 and set(order) == set(pins), "Expected seven surfaces")
    rows = {k: compare(k, plan["charts"][k], pins[k], cache, fetch) for k in order}
    total = {key: sum(row[key] for row in rows.values()) for key in rows[order[0]]}
    require(total == dict(available=2416, selected=815, interior=682, groups=222,
                          drawn=73, blocks=2427, windows=1155), "Population changed")
    return dict(charts=rows, totals=total, plan=PLAN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Extracted folder containing plan.json")
    parser.add_argument("--cache", type=Path, required=True, help="Folder above the two scroll directories")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing support files (2,647,020 bytes)")
    parser.add_argument("--save", type=Path, help="Write a new JSON result")
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.suffix != ".json"):
        parser.error("--save needs a new JSON filename")
    data = verify(args.directory, args.cache, args.fetch)
    for k, row in data["charts"].items():
        print(k, f"{row['selected']}/{row['available']} cores, {row['drawn']}/{row['groups']} groups")
    print("All grids and draws matched.", data["totals"])
    if args.save:
        body = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
        publish(args.save, lambda f: f.write(body))


if __name__ == "__main__":
    main()
