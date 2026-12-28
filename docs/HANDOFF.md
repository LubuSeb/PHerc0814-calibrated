# Install a local PHerc0814 selection

[Overview](../README.md) · [Inventory](../handoff.json) · [Stack reader](DEPTH.md) · [Villa integration](INTEGRATION.md)

Choose one row with a **segment ID and renderer**. Each row binds the corrected mesh to one CT sampling grid, its input planes, the prediction and its masks. There are six segments with two proposed products each. This file-only workflow keeps all public entries and existing annotations intact. It creates a separate local selection. No network, model or compilation is needed for installation.

## Start with one August stack

From the source kit directory, using Python 3.12 or newer, see what you need before downloading anything.

```bash
python handoff.py --segment 20260226110425 --renderer coarse28
```

Put **one copy** of each named ZIP in `downloads`. The top-level directory or the listed subfolder works. Supplying both copies is ambiguous. The three inputs total 326,375,580 bytes.

| File | Role | Bytes |
| --- | --- | ---: |
| `Review/PHerc0814-Start.zip` | Corrected meshes | 1,588,534 |
| `August-scores/PHerc0814-August.zip` | Registered Reader scores | 130,142,811 |
| `Depth/PHerc0814-20260226110425-depth28.zip` | Complete August T2 surface stack | 194,644,235 |

Use a short, **new** destination, such as `C:/vc/p8` on Windows. The commands below use the relative directory `p8`. Keep it near the root of your drive. Use a location without `#` or `?` for Villa and allow space for about 208 MB of output as well as the archives. Some files have long relative paths.

```bash
python handoff.py --segment 20260226110425 --renderer coarse28 --source downloads --stage p8
python handoff.py --verify p8
python local_catalog.py p8 --output metadata.json
```

Expect one mesh, one 28-plane Zarr stack, a full-size score TIFF and an approximately 8× reduced JPEG under the local `PHerc0814` tree. Use the `measurements` subtree for analysis. Its masks and registration records stay paired with the numerical scores. A final `receipt.json` identifies the selected rows and whether CT stacks are included.

If you have the [native reader](INTEGRATION.md#add-a-temporary-villa-view), use a new name to also check selection, stack shape and both decoded images. In Villa, select the exact target volume, `artifact_kind="ink-detection"` and `model_id` from `local_recipe` in the inventory. General image discovery may return only the JPEG. Use full-size coordinates for the mark. On the example above, the preview has 3,245 nonzero pixels among 53,427 unsupported centers.

```bash
python local_catalog.py p8 --output checked-metadata.json --check-reader
```

The local catalog has absolute paths. Regenerate it after moving the files or switching hosts. Keep the metadata JSON and any application caches **outside** the installation. Verify the moved tree first. Even a maps-only August installation includes the original March volume description for surface discovery. This does not install a raw CT volume or a March prediction.

### Where does a preview pixel land?

The JPEG has no unique source pixel. For a reproducible mask check we take the nominal center of the [reduction kernel](../preview8.py), choosing the higher pixel on a tie. On each axis let `n` be the full length, `m` the preview length and `i` the zero-based preview index. Use `8*i + 4 + (n - 8*m)//2`, clipped to `[0, n-1]`. The adjustment centers the footprint after the preview size is rounded.

The example above goes from 2,300 × 3,720 to 288 × 465. The center for preview **row 37, column 442** is **row 298, column 3540**. Its JPEG value is 66, yet that full-size center has no support. Simply using eight times the index plus four lands two rows lower, on a supported pixel. This shortcut changes the mask decision at 455 preview positions here and [6,266 across all twelve outputs](../evidence/preview-centers.json). Mapping by the ratio of the two image lengths changes 1,426 decisions across all twelve. Use the original TIFF and full-size coordinates when recording a point.

### Use the model outputs

The full-size 8-bit TIFF is for display. JPEG previews are reduced from that exact TIFF. Reduction and JPEG compression can create nonzero values outside the mask. Read the numerical outputs under `measurements/<segment>/<renderer>/maps` instead.

| Requested product | Target and plane convention | What to read |
| --- | --- | --- |
| `coarse28` | August `20250804134230`, T2 revision 2, nominal 9.362 µm, 28 planes. Input `[6:23]` is centered at plane 14, +4.681 µm from the surface along the flipped normal. | `probability_u16.tif` divided by 65,535 and `mask.tif`. The 8-bit file is `score.tif`. |
| `fine` | March `20260309142202`, nominal 2.399 µm, 109 planes. Input `[23:85]` is centered at 53.5, −1.1995 µm from mesh plane 54. | `probability.tif` with `mask.tif` and the more conservative `context.tif`. See the [complete chart guide](CHARTS.md) for bends and boundaries. |

Indices are zero-based. The end of each bracketed slice is excluded. The model outputs are relative scores. Unsupported pixels have no score, even when the displayed intensity is zero. Keep the full-size source, mask and `registration.json` together for any quantitative use.

**Check the depth range as well as support.** On the six August 28-plane charts, 3,843 of 29,769,600 supported positions have an orientation warning inside the model slab. Look up `<segment>-coarse28` in the [depth tables](DEPTH.md#read-the-local-depth-interval). For example, on `20260226123353` at row 1040, column 540 the connected depth interval is empty (`-1, -1`). Do not interpret the model score there as reliable evidence of ink.

The [Scan-bridge test](BRIDGE.md) reads `[5:22]` instead. Its first layer lies one voxel earlier and its published model uses a different numeric export. The 29-plane `coarse` render is a separate centered control. In the source inventory `coarse` can also describe the **mesh grid** shared by these two renders. Select by `renderer` and verify the volume, revision and plane count. Do not select by grid name alone.

## Other useful selections

You can place every required ZIP directly in the downloads folder. If keeping subfolders, the March charts in this edition are in `Charts/Reviewed`. The short August example above is unchanged.

| Selection | ZIPs | Combined download |
| --- | ---: | ---: |
| Six August stacks with Reader maps, `--renderer coarse28` | 8 | 1,257,437,609 bytes |
| All twelve maps and meshes, `--maps-only` | 8 | 2,612,116,567 bytes |
| All twelve proposed stacks with maps and meshes | 20 | 68,764,287,030 bytes |

These totals exclude the code, browser previews outside the ZIPs, 29-plane controls and supplementary checks. Don't download the entire set for one segment. Each installation uses its own receipt. A moved installation needs a fresh catalog file.

- For the smallest complete example use `20260225160055` with `coarse28`. It takes 263,195,568 archive bytes. Its published reference is too weak to pass the Scan-bridge activity rule, even after calibration.
- For all six August installations use `--renderer coarse28` without `--segment`. The eight distinct ZIPs total 1,257,437,609 bytes. There are 29,769,600 supported **raster positions** across those six maps. Some represent overlapping material.
- For all March and August meshes and maps, omit both selectors and add `--maps-only`. A March map needs the matching `PHerc0814-<id>-chart.zip`. Large 109-plane volumes are optional for this route.
- For a complete pair on a single segment, omit `--renderer`. This also installs both sets of restored coordinates under `measurements/restored`. The installer copies the shared `receipt.json` once when both meshes are present. The [full-chart paired lookup](CHARTS.md#use-it-without-a-model) also needs the separate 29-plane control map in the original August score ZIP.

```bash
python handoff.py --renderer coarse28 --source downloads --stage august
python handoff.py --maps-only --source downloads --stage maps
python handoff.py --segment 20260225160055 --source downloads --stage pair055
```

Run each only after collecting its listed inputs. Use `--source downloads` without `--stage` to check package hashes and embedded previews without installing. With no flags, `handoff.py` prints the full inventory and byte counts.

### Read both August phases at a March point

For a compact test, install both maps without CT. Also extract `PHerc0814-August.zip` beside the installation to supply the centered 29-plane control. This assumes the archive extracts to `PHerc0814-August`.

```bash
python handoff.py --segment 20260225160055 --maps-only --source downloads --stage paired
python handoff.py --verify paired
python read_chart.py paired/measurements/20260225160055/fine/maps --start 7232 5568 --size 1 1 --coordinates paired/measurements/restored --reader-maps paired/measurements/20260225160055/coarse28/maps PHerc0814-August/20260225160055/reader29 --save point.npz
```

```python
import numpy as np
with np.load("point.npz", allow_pickle=False) as p:
    assert p["august_nearest_yx"].reshape(-1).tolist() == [1853, 1426]
    assert [round(float(p[k].item()) * 65535) for k in ("reader28", "reader29")] == [20762, 20216]
```

The point has complete local March context. You can move the selection, repeat `--verify` and replace all three `paired/` prefixes in the lookup command with the new path. Use a fresh `--save` path for each run.

## Large March archives

A March ZIP contains all depth samples and pyramid levels. If delivered in parts, get all pieces for **one** segment. Each is a consecutive range of the original ZIP and is at most 1,900,000,000 bytes. The six archives have 38 parts totaling 65,026,464,199 bytes. Keep the exact `.part001`, `.part002` and subsequent filenames.

**Install directly from pieces.** For `20260225160055`, put the five March pieces together in `downloads` with `PHerc0814-Start.zip` and `PHerc0814-20260225160055-chart.zip`. The [download guide](DOWNLOADS.md) covers automatic selection. Run

```bash
python handoff.py --segment 20260225160055 --renderer fine --source downloads --pieces downloads --stage m55
python handoff.py --verify m55
```

This avoids a 7,619,873,564-byte joined copy. The installer first verifies each piece and their combined SHA-256, then reads the ZIP across the boundaries. It validates the CT file tree and staged maps just as it does for a joined archive. Keep the inputs unchanged for the duration of the command. `--pieces` applies to all selected March stacks and ignores any joined March copies. Meshes, predictions and any August stacks still come from `--source`. If a piece is missing, the check stops. Keep the original ZIP option for tools which need one file.

**Join for other tools.** For the example below, keep all parts in `parts` and allow room in `downloads` for the original ZIP. The destination for joining must support hard links.

```bash
python depth_parts.py 20260225160055
python depth_parts.py 20260225160055 --check --source parts
python depth_parts.py 20260225160055 --join --source parts --output downloads
```

The first command lists file sizes and expected hashes. The optional second command verifies all pieces and their combined digest without writing. Joining verifies the same data and reopens the new ZIP before exposing it under its final name. Repair an interrupted download by replacing the affected piece. Existing joined ZIPs are never overwritten. For maintainers, `--split --source downloads --output parts` performs the reverse operation and rechecks any existing piece before reusing it.

Keep the original archives. The staging tree rearranges their contents for Villa. [`read_stack.py`](../read_stack.py) expects the original ZIP structure. For a small raw CT check, [a single patch](PATCH.md) is available without a March archive.

## What verification covers

`handoff.py` binds the [68 historical records](../catalog-links.json) to the [local inventory](../handoff.json), checks selected archive and preview hashes before staging, then verifies each staged file, the Zarr tree and the final installation receipt. Exact archive hashes apply to this distribution. Independently generated ZIPs can differ in timestamps or compression. Validate regenerated products through the [render](RENDER.md), [depth](DEPTH.md) and [model](MAPS.md) checks instead.

To reproduce `level0_sha256`, visit level-zero spatial blocks in row-major order. Within each block, hash the full depth in C-order `(plane, row, column)`. Include zero-fill blocks and clip boundary blocks to the array extent. Feed the block bytes to one running SHA-256 calculation. Hashing one contiguous array changes the order of the bytes.

An interrupted write can leave a partial directory. Treat it as incomplete. Use `--verify` to check its state, then choose a new destination if it fails. If a staged directory has changed, preserve it for inspection. Staging never merges directories.

Only the historical mesh and stack records for March and August T2 are paired with new candidates. Legacy August revisions retain their prior supersession. May products and historical prediction maps remain available as references. New outputs use local model names, hashes and IDs. They are additional predictions with their own sampling and support. This workflow does not assign official catalog IDs, change the public bucket or declare that any published asset has been replaced.
