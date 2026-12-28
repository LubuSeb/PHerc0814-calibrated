# Read a few blocks at full depth

[Install the kit](../README.md#start-offline) · [Read a complete stack](DEPTH.md) · [Render from the public scan](PATCH.md) · [Check the local depth interval](DEPTH.md#read-the-local-depth-interval)

Use [read_tiles.py](../read_tiles.py) to retrieve the part of the surface you want. It reads a few compressed blocks and returns the same crop fields as [read_stack.py](../read_stack.py). Use the four [preview dependencies](../requirements-preview.txt). The reader works with the released depth files. A repacked ZIP has different byte offsets even when its pixels match.

## Try a March mark

In the [six-surface viewer](../Open-PHerc0814.html), choose the second segment and **Reset point**. The calibrated mark is at row 3278, column 8195. This example returns a 128 × 128 crop with that point at local row 64, column 64. Use row then column. Coordinates and depth planes start at zero.

```bash
python read_tiles.py 20260225160055 fine --start 3214 8131 --plan
```

This plan lists four compressed tiles, **7,083,463 payload bytes** in `PHerc0814-20260225160055-depth109.zip.part001`. The complete ZIP is 7,619,873,564 bytes. The transfer figure excludes the kit, connection overhead and headers. A 128-square request for the [original CT calculation](PATCH.md#one-point-two-scans) at this location needs 42 MiB of raw CT blocks plus headers and meshes. Those two routes answer different questions. One checks the delivered surface against its stored hashes. The other reconstructs it from the original scan.

### From local files

Put the first part in a folder named `parts`. Keep the filename intact. Only the listed file is needed here.

```bash
python read_tiles.py 20260225160055 fine --start 3214 8131 --source parts --cache blocks --save patch.npz
python read_tiles.py 20260225160055 fine --start 3214 8131 --cache blocks --save repeat.npz
```

The second command uses only the cache. To read a joined March ZIP from a folder named `Depth`, use `--joined --source Depth`. For August, select `coarse28` or `coarse` (centered 29 planes) and use the exact ZIP in `--source`. August uses **different coordinates**. See [the paired example](DEPTH.md#find-the-same-point-in-two-scans).

### From a release server

If the files are hosted together, use the public HTTPS directory containing their exact filenames. For a GitHub release, copy the link to any depth asset and remove the final slash and filename. Assign the remaining address to the shell variable `ASSETS`. Do not copy a temporary signed redirect. In PowerShell, use `python` with the same quoted variable.

```bash
python read_tiles.py 20260225160055 fine --start 3214 8131 --base "$ASSETS" --fetch --cache blocks --save remote.npz
```

The server must return the requested interval with status 206 and the correct file length in `Content-Range`. The script follows HTTPS redirects and stops without reading a full download if a server ignores the range. If a host cannot serve intervals, download the named pieces and use the local command. The reader sends no sign-in credentials. A fresh request never needs unlisted pieces.

Change the origin or add `--size HEIGHT WIDTH` for another rectangle. `--plan` lists the bytes needed after any verified cache hits. The default 64 MiB limit applies separately to new payload and output voxel bytes. Pass `--max-mib N` to change it. For large reads, prefer the [full ZIP](HANDOFF.md#large-march-archives). Save each result under a new name. An interrupted read can be repeated with the same cache and any unused output name. Readers can share a cache on a disk with hard-link support. Two readers may fetch the same missing block. If one saves it first, the other checks every byte against its verified copy. Conflicting entries stop the read and stay untouched.

### Check the result

```python
from hashlib import sha256
import numpy as np

with np.load("patch.npz", allow_pickle=False) as patch:
    stack = patch["depth_zyx"]
    assert stack.shape == (109, 128, 128)
    assert sha256(stack.tobytes()).hexdigest() == "9c974aa26e289d3e71a71132d24802cf1277aebc339dae577cbb0bb4f3fc9867"
    print(stack[54, 64, 64], patch["support"][64, 64])
```

Expect `128 True`. The result includes full-depth CT intensity, offsets and input support. Support requires some signal in the model slab. It cannot certify continuous papyrus. Consult the depth and chart masks when deciding whether to reuse a point.

## What was checked

The [test records](../evidence/tile-reads.json) cover 116 crops across 18 archives. They include all 22 compressed tiles crossing file boundaries, all 22 stored tiles clipped at a canvas edge, empty blocks, small rectangles at block junctions and each named example. Two runs used a local HTTPS server with redirects. It served the first two physical pieces for March `20260225160055` and the remaining intervals directly from the original ZIPs, using the piece offsets. Each of the 64,470,295 output voxel values and all crop metadata matched the complete ZIP reader. The 18 named examples also passed an offline cache repeat. These are transport checks on the same underlying data.

The small reader uses a pinned [address table](../tile-addresses.json.gz) derived from the exact ZIPs. Each compressed block is checked before decoding. The decoded level-zero data, clipped at the canvas edge, must also match the release’s [reference for each block](ORDER.md). Only then can that block enter the cache. Omitted blocks require the pinned digest of an all-zero tile. A successful crop covers those blocks alone. A full delivery check still needs the file digests.

To reconstruct the index from all 18 original ZIPs, run

```bash
python build_tile_index.py Depth --save rebuilt.json.gz
```

This reads over 67 GB and prints the digest of the canonical uncompressed JSON. Compare it to `INDEX` in `read_tiles.py`. Compressed representations can differ between platforms.
