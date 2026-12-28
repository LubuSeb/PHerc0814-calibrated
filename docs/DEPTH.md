# Read a surface volume at full depth

For one location, the [selective reader](TILES.md) can return the same crop from individual ZIP pieces or a release server without joining the archive.

For a complete March volume, if you received `.part001` and later pieces, [join and verify the archive](HANDOFF.md#large-march-archives) before using it. For a local file-only Villa view, follow [the installation guide](HANDOFF.md).

Choose one segment and one scan. You can [sample the public CT directly](PATCH.md) without a precomputed volume. The alternative below uses a complete companion ZIP or the directory extracted from it. The two routes return the same level-zero crop fields. Install the [preview dependencies](../requirements-preview.txt) and run commands from the kit directory.

Use the [depth bundle index](../evidence/depth-bundles.json) to select a file by segment and plane count. It gives the byte count, SHA-256, crop command and decoded crop digest for each of the 18 archives. We moved each archive away from the render directories, opened it independently and checked the listed crop. The combined size is 67,317,964,912 bytes. Only one file is needed to read a given stack.

## Compare all 109 planes in a browser

Open `Planes-20260225160055.html` or `Planes-20260226123353.html` locally. Each file is about 23 MB and works on its own. Choose a calibrated point in either panel, move the plane slider and inspect the two strips below. The archive uses its nearest stored sample. The two centers can be up to 4.681 µm apart on each nominal chart axis. Each strip follows the chosen row through the full depth. Click a strip to set the column and the plane together. **Save profile CSV** exports both stored CT bytes through all 109 planes, even when the contrast window is on. The last three numeric columns give signed row and column offsets from fresh to archive, then the nominal chart distance between their centers. Physical distances in the CT can differ.

| Segment | March center, row and column | Nearest March archive pixel | Plane 54, archive → fresh |
| --- | --- | --- | --- |
| 20260225160055 | 7232, 5568 | 1853, 1426 | 135 → 137 |
| 20260226123353 | 3264, 2368 | 836, 606 | 18 → 10 |

These locations match their two [small samples](DOWNLOADS.md#one-march-example). They are different regions from those in the [six-field benchmark](RENDER.md#six-calibrated-fields-and-the-original-scanner). The left side shows the nearest old March value on the new grid. This repeats pixels to preserve the original intensities. It uses no cubic interpolation. Both sides come from the same March CT with different in-plane spacing. The archive coordinates in this table refer to **March**, even where they coincide with the nearest pixel numbers in the August example. The signed depth follows the stored order. Both calibrated crops passed the local orientation checks through all 109 planes. We did not perform these checks on the separate archival centers. The tests cannot establish whether a more distant plane intersects other papyrus. The Canonical range in the viewer describes plane indices 23 through 84. Only the fresh stack supplied the sample prediction.

To regenerate either file, extract its sample beside the kit. Install the [preview dependencies](../requirements-preview.txt) and run from the kit. The first run with an empty cache reads a header and two historical CT blocks, **3,571,918 bytes** per example, before transport overhead. Omit `--fetch` to keep a repeat offline. Use a new output name.

```bash
python view_planes.py ../PHerc0814-20260226123353-sample --cache historical --fetch --output March-layers.html
```

The generator checks the sample against the full-volume index, the historical blocks against pinned digests and each nearest center against the registered grid. The [comparison record](../evidence/sample-planes.json) gives digests for the native data, the nearest archive values on the new grid and both standalone files. The [data terms](../NOTICE.md) apply to the exported arrays, HTML and CSV.

## Find the same point in two scans

For `20260225160055` the [six-field comparison](RENDER.md#six-calibrated-fields-and-the-original-scanner) marks a point at March row **3278**, column **8195**. Its nearest August T2 sample is row **840**, column **2100**. These are zero-based, global coordinates. Each example places its point at `[64,64]` in a 128 × 128 crop. The fields span different physical widths. March covers about 0.307 mm on the flattened grid, August about 1.198 mm.

```bash
python read_stack.py PHerc0814-20260225160055-depth109.zip --start 3214 8131 --size 128 128 --save march.npz
python read_stack.py PHerc0814-20260225160055-depth28.zip --start 776 2036 --size 128 128 --save august.npz
```

Read one 8-bit intensity profile in Python.

```python
import numpy as np

with np.load("march.npz", allow_pickle=False) as patch:
    assert patch["support"][64, 64]
    y, x = patch["start_yx"] + [64, 64]
    line = patch["depth_zyx"][:, 64, 64]
    print(y, x, line[54])  # 3278 8195 128
    lo, hi = patch["input_slice"]
    model_input = patch["depth_zyx"][lo:hi]
    print(model_input.shape)  # (62, 128, 128)
```

For the August crop, the two middle readings at the same local coordinates are 110 and 99 on planes 13 and 14. They straddle the central surface. Use `depth29` if you want an exact central plane.

| File suffix | Mode in the kit | Source scan | Distance between planes | Central depth | Model slice |
| --- | --- | --- | ---: | --- | --- |
| `depth109` | `fine` | March 2026 | 2.399 µm | Plane 54 | `[23:85]`, 62 planes |
| `depth28` | `coarse28` | August 2025, T2 mesh | 9.362 µm | Between 13 and 14 | `[6:23]`, 17 planes |
| `depth29` | `coarse` | August 2025, T2 control | 9.362 µm | Plane 14 | `[6:23]`, 17 planes |

A depth index follows the flipped normal. The signed distance in µm is `(index - (depth - 1) / 2) * nominal_um`. The 17-plane Reader window has a center offset of +4.681 µm on the 28-plane stack and 0 µm on the 29-plane control. This records a sampling convention. It makes no decision about the ink-bearing side. See the [layer-order checks](ORDER.md) and [input conventions](INTEGRATION.md).

## See where a stack turns over

Run the offline viewer from the kit directory using the preview dependencies.

```bash
python depth_view.py --output Through-the-stack.html
```

Open the file locally. Choose **Outer planes**. The marker starts on plane 96 of March segment `20260226123353` at row 4213 and column 1791. Use **−** to step back. The fresh CT changes from 52 to 60 and the warning disappears at 95. Use **First warning** to return. All 62 model planes pass the local test here. **Nearby control** starts on a path that passes through all 109 planes.

- Drag on any image or click in the profile. Arrow keys move by one, Shift plus an arrow by eight. **Reset point** restores the example. **Mark** hides or shows the tint. The curve shading and interval remain visible.
- **Nearest** opens by default and reads the actual byte at the displayed historical March grid center. **Cubic** uses the fractional address on that grid, adds 0.5 to positive archive values, then applies cubic spline interpolation with mirror boundaries and rounds to uint8. It uses 18 surrounding samples for the spline prefilter where available. The archive has the same 109 depth indices but fewer samples in the surface plane. The two nearest centers follow slightly different paths. Cubic combines adjacent profiles. When a 4 × 4 neighborhood around the fractional address includes a missing column, **Cubic** shows a warning. A gap contributes zeros and can darken the estimate. Even farther gaps can affect the spline prefilter. **Contrast** changes both images together. The chart and numeric values stay unchanged.
- The upper images show a constant plane number. The lower images show a constant surface row. Both views use surface coordinates. The underlying CT scanner axes run in different directions. The curves can diverge even when both sets of samples are valid, especially where a small lateral shift moves a sharp boundary.

To reproduce the warning from raw CT, start with a fresh output directory and cache. The first download uses 46 MiB of March CT plus the mesh and headers. The final command also reads one historical block and its array header. Omit `--fetch` on a populated cache. The same viewer accepts any 128 × 128 March crop made with [render_patch.py](PATCH.md) or `read_stack.py`. If using a standalone NPZ, set `--restored` to the [restored mesh directory](../README.md#fix-only-the-meshes).

```bash
python render_patch.py 20260226123353 fine --start 4149 1727 --size 128 128 --limit-mib 46 --cache cache --fetch --output turn
python depth_guard.py turn/patch.npz --save turn/limits.npz
python depth_view.py --patch turn/patch.npz --cache cache --fetch --output turn/compare.html
```

Choose plane 96 in the new single-crop file. The default plane for a custom crop is 54. For the control, use `--start 3520 2304` and `--limit-mib 26` with a different output directory. You can compare the first example with [the same raw CT address](PATCH.md) at row 3278, column 8195.

## Read the local depth interval

`depth_guard.py` works on March and both August phases. It checks crop coordinates, shape, depth offsets, signal support and mesh identity. It assumes the CT came from a verified reader or renderer. To check voxel values against the release use that reader or renderer first.

```python
import numpy as np

with np.load("turn/limits.npz", allow_pickle=False) as t:
    assert t["projected"][64, 64] and t["support"][64, 64]
    assert [t[k][64, 64] for k in ("first_plane", "last_plane")] == [0, 95]
    assert t["model_flags"][64, 64] == 0
    assert t["full_flags"][64, 64] > 0
```

Both endpoint indices are inclusive. Require `projected` for a complete mesh cell. An absent projection and a projected point with no plane connected to offset zero both use `-1, -1`. In the 28-plane case the path starts **between** the middle planes. A distant plane can face the original direction again after a reversal. Such planes stay outside the interval.

At a fixed chart location write the offset surface as `S − d w`, where `S` is the bilinear mesh position, `w` is the normalized bilinear interpolation of the vertex normals and `d` increases along the flipped normal in voxel units. The cross product of the two surface derivatives is quadratic in `d`. The test takes its dot product with `w` (bit 1) and with the base cross product (bit 2). A bit is set if its quadratic reaches zero or below, including between sampled planes. The calculation uses pixel centers and idealized mesh derivatives. It does not bound the whole pixel, detect collisions between distinct sheets, prove correct placement, or identify an ink-bearing side.

| Phase | Projected centers | Warnings over the model slab | Warnings over the full stack | No connected plane |
| --- | ---: | ---: | ---: | ---: |
| March 109 | 453,377,993 | 54,905 | 189,191 | 29 |
| August 28 | 29,769,600 | 3,843 | 11,692 | 1 |
| August 29 | 29,769,600 | 3,730 | 12,649 | 1 |

The two August rows cover the same surface positions. Changing the phase changes which ones have a warning. A warning at a center is distinct from the [more conservative model context](CHARTS.md#interpret-the-numbers) across overlapping input windows.

For bulk use, [depth-limits.json](../evidence/depth-limits.json) gives the schema, checksums and per-plane counts. [depth-limits.npz](../evidence/depth-limits.npz) contains one integer table per `<segment>-<mode>`. Each row gives the global row and column, the inclusive interval, the model bits and the full-depth bits. Only projected centers with a full-depth warning are listed. An unlisted center passes throughout **only if it is projected**. Keep the mesh and support masks. Regenerate checks if the mesh, phase, pitch, normal convention or renderer changes.

## Decide how much to verify

1. **Check a region.** The crop command checks the exact package inventory against this kit, its registration and recipe, and the compressed and decoded bytes of every intersecting level-zero tile. Absent tiles must match a pinned all-zero tile. It recomputes support directly from the selected input planes. A crop can succeed while a distant block, a parent level or the exported mask is damaged.
2. **Check a complete volume.** Drop the crop options to validate every file, every level-zero tile, the global mask and each of the five downsampled levels. Supply a ZIP64 file or the folder directly containing `stack.zarr`. Allow time for a full read.
3. **Check delivery.** Compare the whole ZIP's SHA-256 with the independent download inventory before redistribution. The internal checks pin logical files. They allow a different ZIP container with the same files.

```bash
python read_stack.py PHerc0814-20260225160055-depth28.zip
python read_stack.py PHerc0814-20260225160055-depth28
```

The second command assumes extraction. Keep the directory intact. Use a different directory for your outputs.

Each `patch.npz` or named crop has `segment`, `mode`, `start_yx`, `full_zyx`, `nominal_um`, `offsets_um`, `input_slice`, `touched`, `depth_zyx` and `support`. The last two arrays give raw uint8 intensities and a 2D boolean mask. A single measured intensity of zero can be valid. A supported position has at least one nonzero voxel in the specified input interval, whose upper limit is excluded. In `mask.tif` these positions are 255. This mask does not establish full model context, bend safety or ink. For predictions see [March charts](CHARTS.md) and [August scores](MAPS.md).

## Open a depth stack in the Villa reader

The optional [native reader](STORE.md#fine-raster-crops) can use the extracted directories in a new, in-memory view of the [catalog](INTEGRATION.md#trace-the-public-originals). This does not change the original catalog. One folder works. To check for ambiguity you can also open both August phases together, or add March as shown. Run the command from the kit. Give the top-level folders that contain `stack.zarr`, rather than ZIP paths.

```bash
python reader_stack.py ../PHerc0814-20260225160055-depth109 \
  ../PHerc0814-20260225160055-depth28 \
  ../PHerc0814-20260225160055-depth29 --catalog metadata.json.gz --round-trip
```

This example makes one 128 × 128 crop per stack at the paired points above. The crop crosses four chunks in each case. Each byte is compared to the output of `read_stack.py` and each crop digest to the [release inventory](../evidence/depth-bundles.json). Verification repeats after serialization of the view. For the [recorded catalog](../evidence/mounted-depth.json), a request without an ID is ambiguous for both volumes.

| Volume | Layers | Crop origin (row, column) | Bytes per read | SHA-256 prefix |
| --- | ---: | --- | ---: | --- |
| March | 109 | 3214, 8131 | 1,785,856 | `9c974aa2` |
| August T2 | 28 | 776, 2036 | 458,752 | `9678dcb1` |
| August T2, centred control | 29 | 776, 2036 | 475,136 | `7b1f6dde` |

To keep the view in Python, use the exact ID returned by `attach`. The image is a Zarr pyramid. The source selects level zero explicitly. The first array coordinate runs along a surface normal, so it cannot be used as a CT z-coordinate.

```python
from vc_reader import load
from reader_stack import attach, read, verify

s = load("metadata.json.gz", use_cache=False).samples["PHerc0814"]
folder = "../PHerc0814-20260225160055-depth109"
view, tag = attach(s, folder)
check = verify(view, tag, folder, start=(3278, 8195), size=(1, 1))
profile = read(view, tag, (3278, 8195), (1, 1))
assert profile.shape == (109, 1, 1) and profile[54, 0, 0] == 128
```

`attach` checks identity and registration metadata. `verify` checks the specified region against the stored chunk digests. `read` is a plain reader call for an already checked local source. Neither mounting nor sampling verifies unrelated tiles, higher levels, or future changes on disk. Keep the extracted directory at the same path for a serialized view. If the optional native reader is unavailable, the [portable route](#find-the-same-point-in-two-scans) works with the same files.

## Use the stack elsewhere

After extraction, `stack.zarr` is a regular Zarr v2 group with scales `0` to `5`. Level zero is layer, row, column. The higher levels average only the two spatial axes. The ZIP is a transport container. Standard tools can open the extracted Zarr directory. The supplied ZIP reader accesses members directly.

This distribution leaves the compressed arrays and level headers intact. In the root attributes, `source_zarr` is now a public bucket key. Launch records use portable paths. The original source and verification digests remain in `provenance.json`. Use a new directory for new scoring jobs. An older work-in-progress job can be bound to the exact proof it originally received. To reconstruct a whole volume use [render.py](RENDER.md). Keep [credit and reuse terms](../NOTICE.md) with the data.
