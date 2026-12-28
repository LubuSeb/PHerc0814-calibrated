"""Bundle the center CT plane and registered Canonical scores for offline reading.

Supply a completed score map, context mask, verified stack and matching proof.
The bundle carries neither the source path nor model weights. Whole-raster
verification can need several GiB of RAM. Use a fresh output directory.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from assemble import save_image
from canonical import file_hash
from read_map import _center, read_bundle
from restore import write_json
from windows import Plan, Source, require

TIFFS = ("mask.tif", "strict.tif", "coverage.tif", "score.tif", "probability.tif")


def export(maps, sensitivity, stack, proof, output):
    require(not Path(output).is_symlink(), "Use a fresh output directory")
    output = Path(output).resolve()
    maps, sensitivity, stack, proof = [Path(p).resolve(strict=True)
                                       for p in (maps, sensitivity, stack, proof)]
    require(not output.exists() and not output.is_symlink(), "Use a fresh output directory")
    for p in (maps, sensitivity, stack):
        require(not output.is_relative_to(p), "Keep output outside source data")
    reg = json.loads((maps / "registration.json").read_bytes())
    policy = json.loads((sensitivity / "sensitivity.json").read_bytes())
    plan = Plan(reg["segment"], reg["example"])
    src = Source(plan, stack, proof)
    src.check_reference()
    require(reg["source"]["proof"] == src.proof_hash, "Scores were made with another render")
    require(policy["registration_sha256"] == file_hash(maps / "registration.json"),
            "Masks were made with another score map")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "registered"
        for name, root, files in [("maps", maps, (*TIFFS, "registration.json")),
                                  ("sensitivity", sensitivity, ("conservative.tif", "sensitivity.json"))]:
            (folder / name).mkdir(parents=True)
            for f in files:
                shutil.copyfile(root / f, folder / name / f)
        # Re-read native L0 chunks, including the unscored portions of the canvas.
        # Missing sparse chunks are allowed only outside the input plan.
        print("Reading", plan.segment, "level zero", plan.shape.tolist(), flush=True)
        center, support = _center(src, (0, 0), tuple(plan.shape))
        keep = {"center.tif": save_image(folder / "center.tif", center),
                "input-support.tif": save_image(folder / "input-support.tif", support.astype("u1") * 255)}
        del center, support
        notice = Path(__file__).with_name("DATA.md")
        shutil.copyfile(notice, folder / "NOTICE.md")
        record = dict(format="PHerc0814-registered-v1", scroll="PHerc0814", volume="20260309142202",
                      segment=plan.segment, example=plan.example, plane=54, input_planes=[23, 85],
                      nominal_um=2.399, origin_yx=plan.base.tolist(), shape_yx=plan.shape.tolist(),
                      proof=src.proof_hash, inputs=src.input_key(),
                      registration=file_hash(folder / "maps/registration.json"),
                      sensitivity=file_hash(folder / "sensitivity/sensitivity.json"),
                      notice=file_hash(folder / "NOTICE.md"), files=keep,
                      meaning="Center is plane 54. Input support means any nonzero value in [23,85). "
                              "Use conservative.tif for the more restrictive prediction support. "
                              "Predictions are unvalidated for ink. See NOTICE.md before sharing.")
        write_json(folder / "bundle.json", record)
        code = file_hash(folder / "bundle.json")
        (folder / "bundle.sha256").write_text(code + "\n", encoding="ascii", newline="\n")
        print("Checking the exported raster", flush=True)
        view = read_bundle(folder, start=(0, 0), size=tuple(plan.shape))
        counts = {k: int(view[k].sum()) for k in ("valid", "strict", "conservative")}
        require(counts["valid"] == reg["scored"] and counts["strict"] == reg["strict"]
                and 0 < counts["conservative"] <= counts["strict"]
                and counts["conservative"] == policy["counts"]["retained"], "Wrong score counts")
        require(file_hash(maps / "registration.json") == record["registration"]
                and file_hash(sensitivity / "sensitivity.json") == record["sensitivity"]
                and file_hash(proof) == src.proof_hash, "Source record changed during export")
        require(not output.exists(), "Output directory appeared")
        folder.rename(output)
    print("Registered export", plan.segment, code, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path)
    p.add_argument("--sensitivity", type=Path, required=True)
    p.add_argument("--stack", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    export(args.maps, args.sensitivity, args.stack, args.proof, args.output)
