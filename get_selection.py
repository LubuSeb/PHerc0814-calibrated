"""List or fetch a PHerc0814 selection. Standard Python 3.12+, no external packages.

The default is an offline plan. Downloads require --base and --fetch. The
budget covers the file payload still needed, excluding transport overhead.
Already stored files must match the pinned release before anything is added.
"""
import argparse
import hashlib
import os
from http.client import HTTPException
from pathlib import Path
import urllib.parse
import urllib.request

import depth_parts as parts
import handoff
from handoff import require


def plan(index, segment, renderer, maps_only, folder=None):
    """Reuse an existing March ZIP, otherwise request its release pieces."""
    rows = handoff.pick(index["pairs"], segment, renderer)
    march = {a["depth_zip"]: a["segment"] for a in rows if a["renderer"] == "fine"}
    chosen = []
    splits = parts.inventory()
    for path in handoff.archives(rows, maps_only):
        item = index["packages"][path]
        name = handoff.relative(path).name
        entry = dict(name=name, bytes=item["bytes"], sha256=item["sha256"],
                     subdir=Path(path).parent)
        if path in march:
            group = splits[march[path]]
            require(group["name"] == name and all(item[k] == group[k] for k in ("bytes", "sha256")),
                    "Mismatched March inventories")
            if location(folder, entry) is not None:
                chosen.append(dict(entry, local_zip=march[path]))
            else:
                chosen.extend(group["parts"])
        else:
            chosen.append(entry)
    names = {p["name"] for p in chosen}
    require(chosen and len(names) == len(chosen), "Ambiguous release names")
    return sorted(chosen, key=lambda a: (a["bytes"], a["name"]))


def location(folder, entry):
    """Look in the same locations as handoff.py, refusing ambiguous duplicates."""
    if folder is None:
        return None
    locations = [folder]
    if entry.get("subdir") and entry["subdir"] != Path("."):
        locations.append(folder / entry["subdir"])
    present = [p for p in locations if os.path.lexists(p / entry["name"])]
    require(len(present) <= 1, f"Keep only one copy of {entry['name']}")
    return present[0] if present else None


def available(folder, entry):
    where = location(folder, entry)
    if where is None:
        require("local_zip" not in entry, f"Joined ZIP disappeared. Repeat the plan for {entry['name']}.")
        return False
    parts.verify_file(parts.existing(where, entry), entry)
    return True


def missing(folder, entries):
    """New downloads go to the top level, and the same folder can serve several selections."""
    needed = []
    for entry in entries:
        name = entry["name"]
        if available(folder, entry):
            print("Verified", name, flush=True)
        else:
            needed.append(entry)
            print(f"{entry['bytes']:>13,}  {name}", flush=True)
    return needed


def check_locations(folder, entries):
    """Check all names and lengths again in case a second writer added a conflicting copy."""
    for entry in entries:
        base = location(folder, entry)
        require(base is not None, f"Missing file: {entry['name']}")
        parts.existing(base, entry)


def public(url):
    address = urllib.parse.urlsplit(url)
    require(address.scheme == "https" and address.hostname and address.username is None
            and address.password is None, "Use a public HTTPS release address")
    return address


class ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def receive(response, folder, entry):
    """Do not publish partial downloads or substitute an unverified duplicate."""
    length = response.headers.get("Content-Length")
    require(response.status == 200 and not response.headers.get("Content-Range")
            and response.headers.get("Content-Encoding","identity").lower() == "identity"
            and (length is None or length == str(entry["bytes"])),
            f"Expected the exact file for {entry['name']}")
    dest = folder / entry["name"]
    try:
        with parts.publish(dest, entry) as target:
            parts.copy_part(response, target, entry, hashlib.sha256())
            require(not response.read(1), "Unexpected bytes after the file")
    except FileExistsError:
        parts.verify_file(parts.existing(folder, entry), entry)


def get(entries, folder, base, limit, opener=None):
    """Download only missing files, verifying the complete budget before the first request."""
    address = public(base)
    require(not address.query and not address.fragment, "Supply the asset directory without query or fragment")
    size = sum(e["bytes"] for e in entries)
    require(0 <= size <= limit, f"New files need {size:,} bytes. Check the selection and --max-mib.")
    if not entries:
        return
    parts.reserve(folder, size)
    if opener is None:
        opener = urllib.request.build_opener(ReleaseRedirect())
    for entry in entries:
        name = entry["name"]
        if available(folder, entry):
            continue
        url = base.rstrip("/") + "/" + name
        request = urllib.request.Request(url, headers={"Accept-Encoding":"identity"})
        print("Downloading", name, flush=True)
        with opener.open(request,timeout=90) as response:
            receive(response, folder, entry)
        print("Verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--segment", help="14-digit segment ID")
    choose.add_argument("--all", action="store_true", help="Include all six surfaces")
    parser.add_argument("--renderer", choices=handoff.RENDERERS, help="Defaults to both proposed products")
    parser.add_argument("--maps-only", action="store_true", help="Omit CT and its receipts")
    parser.add_argument("--folder", type=Path, help="Check or add files in a flat local download directory")
    parser.add_argument("--base", help="HTTPS directory of the exact release assets")
    parser.add_argument("--fetch", action="store_true", help="Fetch the missing files listed by the plan")
    parser.add_argument("--max-mib", type=int, default=512, help="Limit new payload, in MiB (default 512)")
    args = parser.parse_args()
    if args.fetch != (args.base is not None) or (args.fetch and args.folder is None):
        parser.error("Use --folder, --base and --fetch together to download")
    if args.max_mib < 0:
        parser.error("--max-mib cannot be negative")
    try:
        if args.folder and os.path.lexists(args.folder):
            require(args.folder.is_dir(), "Use a directory for --folder")
        selected = plan(handoff.read_index(), args.segment, args.renderer, args.maps_only, args.folder)
        needed = missing(args.folder, selected)
        size = sum(e["bytes"] for e in needed)
        print(f"{len(needed)} of {len(selected)} assets needed. {size:,} new bytes "
              f"({(size+2**20-1)//2**20} MiB rounded up).", flush=True)
        if args.fetch:
            get(needed, args.folder, args.base, args.max_mib * 2**20)
        elif needed:
            print("Plan only. No requests made.")
            return
        check_locations(args.folder, selected)
        print("Selected files checked. Use handoff.py with --source pointing to this folder.")
        joined = sorted(e["local_zip"] for e in selected if "local_zip" in e)
        if joined:
            print("Reused joined ZIPs. Omit --pieces for:", ", ".join(joined))
        if any("offset" in e for e in selected):
            if joined:
                print("Install separately by --segment. Use --pieces for the other March stacks.")
            else:
                print("Also use --pieces pointing to the same folder for March.")
    except (OSError, HTTPException, ValueError, KeyError) as err:
        parser.exit(1, f"Selection stopped: {err}\n")


if __name__ == "__main__":
    main()
