"""Confirm that Ink SDK sees the same four model inputs as one 384-square example.

Usage with ink-sdk@74a821703246a1433b191b881da77c33d8343b38:
    python check_ink_sdk.py EXAMPLE_DIR
No weights, display, training or inference. The verifier compares decoded CT, input hashes and packed support bitmasks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from numcodecs import blosc
from ink_sdk.api import InkSDK
from ink_sdk.adapters.canonical2um import Canonical2umAdapter, grid

blosc.set_nthreads(1)

def sha(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(example):
    # Reject large inputs before adapter.prepare materializes the full array.
    root = example/'run' if (example/'run').is_dir() else example
    require(root == example or not (example/'stack.zarr').exists(),
            'Choose either a packaged example or a local run')
    stack = root/'stack.zarr'
    header = json.loads((stack/'0/.zarray').read_bytes())
    require(header['shape']==[109,384,384] and header['dtype']=='|u1',
            'Use a 384 by 384 example')
    for name in ('.zmetadata', 'zarr.json', '0/zarr.json', '.zarray', '0/.zgroup'):
        require(not (stack/name).exists(), f'Unexpected alternate header {name}')
    proof_bytes = (root/'verified.json').read_bytes()
    proof = json.loads(proof_bytes)
    job = json.loads((example/'tiles'/'job.json').read_bytes())
    require(job.get('example') is True and hashlib.sha256(proof_bytes).hexdigest() == job['proof'],
            'The render and scoring job must belong to the same example')
    for key in ('.zgroup', '.zattrs', '0/.zarray'):
        require(hashlib.sha256((stack/key).read_bytes()).hexdigest() == proof['files'][key],
                f'Changed Villa header {key}')
    sdk = InkSDK(device='cpu')
    profile = sdk.profile('canonical_2um@r152-3ddec-v2-l5-epoch13')
    seg = sdk.segment(profile=profile, surface_volume=stack)
    adapter = Canonical2umAdapter()
    prepared = adapter.prepare(seg, profile, sdk.context())
    v = np.asarray(prepared.array)
    require(job['checkpoint'] == profile.checkpoint.sha256, "Checkpoint mismatch")
    require(v.shape == (109,384,384) and v.dtype == np.uint8, "Prepared stack mismatch")
    require(list(prepared.pixel_um) == [2.399]*3, "Pitch mismatch")
    require(prepared.scale_plan.mode == 'native', "Native plan mismatch")
    require(list(prepared.scale_plan.factors_zyx) == [1,1,1], "Scale factors mismatch")
    require(list(prepared.origin_px) == [0,0], "Stack origin mismatch")
    z = int(profile.input.depth)
    start = v.shape[0]//2 - z//2
    require([start,start+z] == job['input_planes'] == [23,85], "Depth mismatch")
    raw = v[start:start+z]
    tile = int(profile.input.tile)
    stride = int(profile.input.stride)
    require((tile,stride) == (256,128), "Window shape mismatch")
    require(proof.get('example') is True and proof['id']==job['segment'],"Mismatched example")
    row0,col0 = proof['origin_yx']
    ids = {tuple(b['start']): b for b in proof['tiles']}
    require(len(ids)==len(proof['tiles'])==9,'Check the 3 by 3 tile plan')
    digest = hashlib.sha256()
    for y in range(0,384,128):
        for x in range(0,384,128):
            a = ids[(row0+y,col0+x)]
            require(a['key'] == f'0/0/{y//128}/{x//128}', "Block placement mismatch")
            require(hashlib.sha256((stack / a['key']).read_bytes()).hexdigest() == a['physical'], "Encoded block mismatch")
            digest.update(v[:, y:y+128, x:x+128].tobytes())
            require(sha(raw[:, y:y+128, x:x+128]) == a['sha256'], "Decoded block mismatch")
    require(digest.hexdigest() == proof['level0_sha256'], "Whole stack mismatch")
    points = {(y,x) for y in grid(raw.shape[1],tile,stride) for x in grid(raw.shape[2],tile,stride)}
    records = []
    for path in sorted((example / 'tiles').glob('window-*.npz')):
        with np.load(path,allow_pickle=False) as data:
            row = json.loads(str(data['meta']))
            support = np.unpackbits(data['support']).reshape(tile,tile)
        y,x = row['yx'][0]-row0, row['yx'][1]-col0
        points.remove((y,x))
        win = raw[:, y:y+tile, x:x+tile]
        valid = win.any(axis=0)
        require(np.array_equal(valid,support), "Support mask mismatch")
        require(sha(win) == row['source'] and sha(valid) == row['support'], "Window digest mismatch")
        require(valid.mean() >= profile.input.min_valid_ratio, "Occupancy mismatch")
        records.append(dict(window=path.name,yx=row['yx'],source=row['source'],valid_pixels=int(valid.sum())))
    require(len(records) == 4 and not points, "Window count mismatch")
    y0,x0=73,43
    crop = adapter.prepare(seg, profile, sdk.context(roi=(y0,y0+256,x0,x0+256)))
    require(np.array_equal(crop.array, v[:,y0:y0+256,x0:x0+256]), "Asymmetric crop mismatch")
    require(tuple(crop.origin_px) == (x0, y0), "Crop origin mismatch")
    ua = raw.astype(np.float32)/float(profile.input.divisor)
    ub = np.minimum(raw,200).astype(np.float32)/200
    return dict(segment=proof['id'],shape_zyx=list(v.shape),scale_um=list(prepared.pixel_um),
        stack_origin_chart_yx=[row0,col0],level0_sha256_C_order=sha(v),level0_sha256_bundle=digest.hexdigest(),nvoxels=int(v.size),
        hash_matching_chunks=len(ids),bounds_z=[start,start+z],source_62_sha256=sha(raw),
        windows=records,roi_xy_relative_to_stack=list(crop.origin_px),roi_shape=list(crop.array.shape),
        relative_roi_matches=True,source_voxels_compared=int(raw.size),n_normalized_values_different=int((ua!=ub).sum()),
        mean_abs_normalization_difference=float(np.mean(abs(ua-ub),dtype=np.float64)),
        max_abs_normalization_difference=float(np.max(abs(ua-ub))),
        sdk_profile=profile.id,sdk_floor=float(profile.input.min_valid_ratio),
        SDK_uses_divisor=profile.input.divisor,bundle_uses_divisor_and_clip=200,
        nonclaim='No checkpoint loaded. Values match before clipping and normalization. Sidecars supply full-chart coordinates.')
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example",type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.example),indent=2))
