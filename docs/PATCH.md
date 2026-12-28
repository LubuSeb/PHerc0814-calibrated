# Rebuild a patch without compiling Villa

A complete March stack can exceed 10 GB. If you have a point from a [chart](CHARTS.md), sample the original scan directly. This checks every decoded voxel against the pinned full Villa export before saving a crop. It works on all six paired meshes. For an existing depth ZIP see [read_stack.py](DEPTH.md).

If the starting point comes from a published full-resolution March TIFF, use [find_point.py](POINTS.md). It calculates the corrected address and produces the historical comparison, the same validated CT crop and a native bookmark in one command.

## One point, two scans

Install the [preview dependencies](../requirements-preview.txt). From the kit directory, first try this offline estimate.

```bash
python render_patch.py 20260225160055 fine --start 3214 8131 --size 128 128 --plan
```

The result covers March row **3278**, column **8195**, the bright feature marked on surface 2 of `Six-grids.html`. The 128 × 128 request touches four 128-pixel tiles. It selects 21 raw CT blocks, **42 MiB**, plus eight headers and two small meshes. Use a new result directory for each command. A raw block budget is optional. It applies even to inputs already in the cache.

```bash
python render_patch.py 20260225160055 fine --start 3214 8131 --size 128 128 --limit-mib 42 --cache cache --fetch --output march
python render_patch.py 20260225160055 coarse28 --start 776 2036 --size 128 128 --limit-mib 24 --cache cache --fetch --output august
```

Use `coarse` with a different output directory for the 29-plane August control. Omit `--fetch` to replay from a populated cache. With existing source mirrors, replace `--cache cache --fetch` with `--ct /path/to/scan.zarr --mesh /parent/of/PHerc0814`. The mesh root holds the original, uncorrected segment directories. Use a local disk that supports hard links for the cache and outputs.

```python
from pathlib import Path
import numpy as np

for name in ("march", "august"):
    with np.load(Path(name) / "patch.npz", allow_pickle=False) as p:
        assert p["support"][64, 64]
        line = p["depth_zyx"][:, 64, 64]
        near = np.abs(p["offsets_um"]) <= 4.681
        print(p["start_yx"] + [64, 64], line[near])
```

Expect March `[3278 8195] [134 128 122]` and August `[840 2100] [110 99]`. The near-center slice has a different size because March uses smaller depth steps. Position correspondence uses the paired mesh, with the August coordinate rounded to the closest pixel. The images cover different fields of view. A central 29-plane control reads **101** at plane 14.

For a **16 MiB** alternative, run the March command with `--start 3200 8192 --size 128 128 --limit-mib 16`. The very same point is now local `[78,3]`. A one-pixel request there would still touch the same tile. Typical occupied March tiles select 10 raw blocks (20 MiB), with a maximum of 21. August has a median of 6 and a maximum of 13 in both depth conventions.

## Choose a region

- `--start` takes zero-based row and column in the full calibrated chart. `--size` takes height and width. A request outside the chart is refused. The NPZ contains the exact requested rectangle.
- Use `--plan` before downloading. The program expands to enclosing 128-pixel tiles and clips those at the far boundaries. It prices the union of their source blocks. A blank-only region can require zero scan blocks.
- To keep memory bounded, a single output array is limited to 512 MiB of uncompressed samples. Use smaller rectangles or the [full renderer](RENDER.md). Keep the source cache immutable during use. It contains selected blocks only.
- Open the [returned arrays](DEPTH.md) only after `receipt.json` appears. The receipt gives the exact block list, active area, output hash and full-canvas coordinates. No usable pixels can be inferred when `support` is entirely false.

## Cross-check with Villa

Use the [reference build](RENDER.md#build-the-reference-renderer) and a populated cache. Add `--renderer /path/to/vc_render_tifxyz` with a fresh output directory to repeat a command above. This also keeps an enclosing `stack.zarr` with six checked levels. Use `native_start_yx` to place it on the chart. The Zarr coordinates alone are local. Its origin can differ from the requested crop, whose global origin is `start_yx`. At a terminal edge, read the actual chunk dimensions in `0/.zarray`.

The Windows NumPy, Linux NumPy and unmodified Linux Villa commands agreed on all 17,153,982 requested voxels in [14 cold-cache trials](../evidence/cold-patches.json) across six segments. Each request started with a different empty cache. Both Linux passes then reused that request's checked blocks. Cases included two populated terminal slivers, two mixed blank edges, a wholly empty corner and two locations with local bending. Three example crops also matched direct reads from the corresponding portable archives. Some trial areas overlap.

## What is checked

The [NumPy sampler](../patch_numpy.py) reproduces the pinned, unrotated linear recipe at level zero. Vertex normals depend on neighbors outside a crop, so it uses the whole mesh. It bounds each straight normal track by its two endpoints and the voxel neighbors needed for trilinear interpolation. The offline index stores the union of the resulting boxes per tile. The inputs come from SHA-256-checked scan and mesh inventories.

```bash
python patch_inputs.py calibrated --segment 20260225160055
```

This regenerates and checks the index for a [restored pair](../README.md#fix-only-the-meshes). Omit `--segment` with all six pairs to check every tile, without reading CT data. The check is slower than a single request.

The [complete replay](../evidence/build-free.json) matched the native level-zero tile checksums on **52,526 of 52,526 tiles** across all 18 stacks. That includes 32,953 nonempty tiles, partial edge tiles and empty pads. It covers 84,254,937,002 decoded byte values including the two different August depth choices. This verifies the sampler on the pinned data and reference build. It cannot certify which sheet a surface follows.

Arithmetic order matters. On March tile `20250928235954` at `(2560,3200)` a standard nested trilinear implementation changed 10 bytes by one level compared with Villa. Both backends must match the [decoded reference](ORDER.md) for each whole enclosing tile. A different floating-point build may be refused. A symmetric or blank tile cannot establish which way depth runs. Use the supported recipe and [recorded conventions](DEPTH.md). This tool does not infer a physical ink-bearing side, recalculate a model or claim compatibility with arbitrary meshes.
