"""Recalculate the seven-chart sampling follow-up from frozen scores.

Use the published replay.json SHA-256 from the release notes. The public
annotation cache is read-only unless --fetch is given. No model or CT needed.
The companion includes plan.json, analysis27.json, replay.json, frozen.json,
evaluation/{targets,report}.json and model/<chart>/{coverage.json,*.npz}.
The replay uses recorded CT coverage. It does not reconstruct the sampling
frame or rerun model inference.
"""
import argparse
import json
from pathlib import Path
import sys
import re

from followup_data import load_chart, predictions
from pinned_labels import PARTS
from sampling_control import pinned, same
from sampling_followup import MODES, PRIMARY, evaluate
from windows import publish, require, sha


PLAN = "74a23c5ff395da30d25c2c1f82d15686ea1cf4c1e020e1e5b195538f9a66da6a"
ANALYSIS = "dcfe4ec400179a884502bb72c8f8d0baffef8ac991a79c55900e8585f1c89116"
RECORDS = ("frozen.json", "evaluation/targets.json", "evaluation/report.json")
MODULES = ("windows", "sampling_metrics", "sampling_followup", "pinned_labels", "followup_data")
# This packaging helper is pinned here, later than the preregistered metric code.
CONTROL = "b2622e1eb7c1e32240216d75e8f53dc03858b8397fa80368ec205bd214f86c14"
TOTALS = (815, 682, 73, 2427, 3465)  # cores, interior, groups, raw blocks, model windows


def annotation_path(cfg):
    """Bind the public annotation to the segment, CT volume and dated release."""
    root, marker, volume = cfg["source"].partition("/surface-volumes/")
    hit = re.fullmatch(r"2\.399um-0\.22m-78keV-volume-(\d{14})\.zarr/", volume)
    require(marker and hit is not None, "Unexpected sampling source")
    return f"{root}/ink-labels/2.399um-volume-{hit.group(1)}/20260918/"


def preflight(root, digest):
    """Check all records, score arrays and coverage before opening public rasters."""
    root = Path(root)
    def read(name, code):
        return json.loads(pinned(root / name, code))

    pins = read("replay.json", digest)
    require(set(pins) == set(RECORDS), "Wrong follow-up index")
    plan = read("plan.json", PLAN)
    study = read("analysis27.json", ANALYSIS)
    frozen, targets, expected = (read(key, pins[key]) for key in RECORDS)
    require(study["plan"] == frozen["plan"] == targets["plan"] == PLAN
            and frozen["analysis"] == ANALYSIS and targets["freeze"] == pins["frozen.json"]
            and frozen["program"] == study["code"]["run/freeze27.py"]
            and frozen["no_target_arrays_before_lock"] and frozen["full_archive_reverified"],
            "Inconsistent study records")
    helper = Path(sys.modules["sampling_control"].__file__).read_bytes()
    require(CONTROL == sha(helper.replace(b"\r\n", b"\n")), "Expected sampling_control.py from this kit")
    for name in MODULES:
        body = Path(sys.modules[name].__file__).read_bytes()
        require(study["code"][f"kit/{name}.py"] in (sha(body), sha(body.replace(b"\r\n", b"\n"))),
                f"Use the recorded edition of {name}.py")
    order = plan["order"]
    require(len(order) == len(set(order)) == 7 and all(set(obj["charts"]) == set(order)
            for obj in (plan, frozen, targets, expected)), "Expected seven matching charts")

    inputs = {}
    counts = [0] * len(TOTALS)
    for name in order:
        cfg = plan["charts"][name]
        seal = frozen["charts"][name]
        spec = targets["charts"][name]["info"]
        folder = root / "model" / name
        cov = read(f"model/{name}/coverage.json", seal["coverage"])
        cores = cfg["cores"]
        groups = {(y // 512, x // 512) for y, x in cores}
        missing = dict.fromkeys(("128", "384", "400", "512", "640"), 0)
        require(seal["id"] == name and seal["plan"] == cov["plan"] == PLAN
                and cov["source"] == seal["input"]
                and cov["cases"] == {f"{y},{x}": missing for y, x in cores}
                and seal["groups"] == len(groups) and groups == set(map(tuple, cfg["selected_groups"]))
                and seal["blocks"] == len(cfg["blocks"])
                and all(seal["modes"][m]["windows"] == len(cfg["windows"]) for m in MODES),
                f"Inconsistent support or population for {name}")
        require(spec["shape"] == cfg["shape"] and spec["source"] == annotation_path(cfg)
                and spec["source"].startswith("PHerc" + name[:4] + "/segments/")
                and all(set(spec["pins"][r]) == set(PARTS)
                        for r in ("validation", "supervision", "inklabels")),
                f"Wrong annotation records for {name}")
        predictions(folder, cores, seal)
        inputs[name] = (folder, spec, cfg, seal, cov)
        row = (len(cores), seal["strict"], len(groups), len(cfg["blocks"]), len(MODES)*len(cfg["windows"]))
        counts = [a + b for a, b in zip(counts, row, strict=True)]
    require(tuple(counts) == TOTALS, "Incomplete population")
    return order, inputs, expected


def run(root, digest, cache, fetch=False):
    order, inputs, expected = preflight(root, digest)
    result = evaluate(order, lambda name: load_chart(*inputs[name], cache, fetch))
    require(same(result, expected), "Recalculation disagrees with the published report")
    return result


def display(value):
    return "undefined" if value is None else f"{value:+.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Extracted follow-up directory")
    parser.add_argument("--sha256", required=True, help="Published SHA-256 of replay.json")
    parser.add_argument("--cache", type=Path, required=True, help="Directory above PHerc0139 and PHerc1667")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned public annotation files")
    parser.add_argument("--save", type=Path, help="New .json file for the recalculated report")
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.suffix.lower() != ".json"):
        parser.error("--save requires a new .json file")
    result = run(args.directory, args.sha256.lower(), args.cache, args.fetch)
    summary = result["summary"]
    ap = summary["comparisons"]["primary"][PRIMARY]["ap"]
    plans = json.loads(pinned(args.directory / "plan.json", PLAN))["charts"]
    print("Matched the complete reference report. Primary AP change, smooth minus native")
    print("Counts show selected / available under both 512 masks, then the 640 mask interior.")
    for name, delta in ap["chart"].items():
        chart = result["charts"][name]
        cfg = plans[name]
        print(name, display(delta), f"cores {chart['primary']['cores']}/{cfg['available_cores']}",
              f"groups {chart['primary']['groups']}/{cfg['available_groups']}",
              "640 mask interior", chart["validation640"]["cores"])
    for sign in ("lower", "tied", "undefined"):
        print(sign, ", ".join(sorted(ap["directions"][sign])) or "none")
    print("Equal chart mean", display(ap["mean"]), "defined charts", ap["defined"], "of 7")
    print("Scroll means", *(k + " " + display(v) for k, v in ap["by_scroll"].items()))
    print("Primary sign rule", summary["sign_check"])
    print("Transferred labels, possible training overlap. No evaluation of the six repairs.")
    if args.save:
        body = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        publish(args.save, lambda f: f.write(body))


if __name__ == "__main__":
    main()
