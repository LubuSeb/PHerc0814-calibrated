# Rebuild a calibrated stack

[Overview](../README.md) · [Prediction maps](MAPS.md) · [Two scans](TWO-SCANS.md)

## Coordinate convention

The source [mesh list](../segments.json) identifies the exact **plain** 2.399 µm mesh on scan `20260309142202` and the **T2** 9.362 µm mesh on `20250804134230` for each segment. Use the filenames in the list. A newer scan or a similar-looking mesh name is insufficient.

The two members of each pair have the same knot indices and live support. All 76,419 live positions correspond under the public [R2 transformation](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/transforms/20260309142202-to-20250804134230-r2/fit/transform.json). The T2 coordinate intervals are about 20 coarse voxels. A [related original mesh](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/segments/20250928235953-auto_grown_20250928235953722/mesh/intermediate/tifxyz_original/meta.json) also records a source step of 20. This supports the nominal interval. Exact ancestry and a specific cause of the original error remain unproven.

In a TIFXYZ chart, scale specifies grid intervals per voxel. For a common nominal interval `20 × 9.362 = 187.24 µm`, use `scan_voxel_um / 187.24` in each axis. A single nominal interval cannot remove curvature or distortion. XYZ stays in full-resolution scan voxels. Layer spacing stays one scan voxel.

Use zero-based indices. A canvas position `(row, col)` has grid coordinates `(row + offset_y, col + offset_x) × step`. The renderer centers its rounded canvas. The coarse offset is `(0.5, 0.5)`. For fine rasters the offset depends on grid shape and single-precision centering. Use [the map reader](../read_map.py) or [the field calculation](../detail.py), including its explicit float32 round trips. Do not scale one image to the bounding box of the other.

| Segment | Knot rows × columns | Fine canvas | Coarse canvas |
| --- | ---: | ---: | ---: |
| 20250928235954 | 117 × 174 | 9,132 × 13,581 | 2,340 × 3,480 |
| 20260225160055 | 128 × 127 | 9,990 × 9,912 | 2,560 × 2,540 |
| 20260226110425 | 115 × 186 | 8,976 × 14,517 | 2,300 × 3,720 |
| 20260226113324 | 116 × 192 | 9,054 × 14,985 | 2,320 × 3,840 |
| 20260226121302 | 118 × 192 | 9,210 × 14,985 | 2,360 × 3,840 |
| 20260226123353 | 91 × 217 | 7,102 × 16,937 | 1,820 × 4,340 |

## Why use the same nominal spacing?

[The original report](https://github.com/ScrollPrize/villa/issues/3153) includes the diagnosis, experiments and a useful depth-pooling workaround. [Haifeng Cheng’s follow-up](https://github.com/ScrollPrize/villa/issues/3153#issuecomment-8119542243) and [pitch-repair tool](https://tifxyz-pitch-repair.craftbukkit.chatgpt.site/README.md) already demonstrate a coordinate-preserving scale repair, geometry tests, CT patches and a seven-layer example. The [input list](https://tifxyz-pitch-repair.craftbukkit.chatgpt.site/inputs.sha256) includes both versions of the August meshes. This kit uses the August T2 registration and **March** originals. The measurements of local intensity error use different fields and reference images. Their magnitudes cannot establish a ranking.

We compared our shared grid with the per-mesh fit on the **same cells**, independently implementing the [published method](https://tifxyz-pitch-repair.craftbukkit.chatgpt.site/README.md). The T2 fits reproduce the [published table](https://tifxyz-pitch-repair.craftbukkit.chatgpt.site/results.csv). The March extension is this kit’s calculation. Run after restoring the twelve meshes.

```bash
python pitch_check.py --restored calibrated --output pitch.json
```

| Pooled absolute diagonal pitch error | Shared grid, median / 90th | Per-mesh fit, median / 90th |
| --- | ---: | ---: |
| August T2 | 0.902% / 2.530% | 0.748% / 2.405% |
| March | 0.800% / 2.425% | 0.746% / 2.403% |

The fit reduces the typical geometric error. For paired viewing we use one nominal interval because the corrected August chart then has exactly the dimensions and nominal center convention of the original March raster. On `20260225160055` the fitted T2 chart would have 2,585 × 2,564 positions, compared with 2,560 × 2,540 here. At identical held-out cell centers that amounts to a median **18.21 pixels** difference in numerical index. Keep the chosen mesh, crop origin, masks and predictions together. A [shared address](POINTS.md) is a starting point for inspection across scans.

Each scan contributes 15,841 complete check cells. Both diagonals of each cell enter the table and are correlated. Fit and check vertices are disjoint, with the original 5 × 5 partition. The checks helped select the published solution. They therefore measure residuals on these meshes and cannot establish generalization. Both grids have isolated errors above 34%. The area and central residuals meet the published thresholds on these twelve files. No comparison of recognition quality follows from these numbers. [Per-mesh results](../evidence/pitch-check.json) · [Calculation](../pitch_check.py)

## Build the reference renderer

Use a fresh working directory inside the extracted kit. The commands below start at the kit root on x86-64 Linux. Install [Volume Cartographer's native dependencies](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/README.md) and activate a Python 3.12 environment. The reference renderer is unmodified. No retry patch is required.

```bash
set -eu
sha256sum -c SHA256SUMS
python -m pip install -r requirements-preview.txt
python -m unittest -v test_render test_inputs test_layers test_registration test_replay test_maps
ROOT="$PWD"
mkdir -p work
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git work/villa
git -C work/villa checkout --detach 54e1f07ad8097953035351f4b1db834ee1d59c99
VILLA="$ROOT/work/villa"
cmake -S "$VILLA/volume-cartographer" -B work/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF \
  -DVC_BUILD_FIBERLETS=OFF -DVC_BUILD_PYTHON=OFF -DVC_TESTING=OFF \
  -DVC_READER_ENABLE_CUDA=OFF -DCMAKE_DISABLE_FIND_PACKAGE_vc_reader=TRUE \
  -DCMAKE_DISABLE_FIND_PACKAGE_vc_object_store=TRUE \
  -DVC_DEBUG_INFO=OFF -DVC_USE_LTO=OFF -DVC_USE_PCH=ON
cmake --build work/build --target vc_render_tifxyz -j 2
RENDER="$ROOT/work/build/bin/vc_render_tifxyz"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
```

Compilation and rendering were tested on Linux. The commands select the pinned sibling libraries and CPU reader. Cache and output filesystems must support hard links. The render command tests the output parent before loading any CT. On an object mount or exFAT, put the working files on a local disk with hard-link support. A working C++ setup requires OpenCV and Ceres among other dependencies. If a Debian OpenBLAS library is missed, point `CMAKE_LIBRARY_PATH` at the actual OpenBLAS directory. For the native Python readers see [separate build steps](STORE.md).

## Start with 384 × 384

```bash
ID=20260225160055
python prepare.py "$ID" example
python first_look.py work/sample --cache work/cache --fetch --renderer "$RENDER"
```

The run gives you the page, the restored meshes, `work/sample/run/stack.zarr`, `run/launch.json`, `run/render.log`, `run/verified.json` and `comparison/metrics.json` under `work/sample`. Keep `work/sample/run` for the [four-window model example](MAPS.md). Only `complete.json` marks the whole demonstration as complete.

The `--fetch --cache` route in `render.py` keeps the eight original mesh files and the required CT blocks. It verifies both before reuse and stops on a changed file. Put outputs outside the cache. Use `prepare.py` when you also need the archived comparisons or the extra scanner section.

For an offline workstation, transfer a small cache from another machine first. Preserve hidden Zarr metadata. Prepare and verify the second example as follows.

```bash
python prepare.py 20260226123353 example --cache work/cache --fetch
python prepare.py 20260226123353 example --cache work/cache --verify
python first_look.py work/second --segment 20260226123353 \
  --cache work/cache --renderer "$RENDER"
```

## Scale up deliberately

| Mode | Output | Raw input footprint |
| --- | --- | --- |
| `example` | 109 × 384 × 384 for either demonstration | 98 or 100 raw blocks, plus a few archive blocks |
| `coarse28` | 28 × complete coarse canvas | 555–886 raw blocks per chart |
| `coarse` | 29 × complete coarse canvas | Same raw blocks as `coarse28` |
| `fine` | 109 × complete fine canvas | 10,882–16,963 raw blocks per chart |

Each uncompressed raw block is 2 MiB. The six segments together require 2,408 distinct coarse blocks (4.70 GiB) and 52,646 fine blocks (102.82 GiB). Reserve additional space for outputs, headers, comparison data and models. `prepare.py ID MODE` alone prints an estimate without downloading. A single complete fine canvas contains about 11–15 billion voxels before sparse storage.

For one complete coarse render use

```bash
python render.py "$ID" coarse28 --fetch --cache work/cache \
  --renderer "$RENDER" --output work/coarse28
python render.py "$ID" coarse --fetch --cache work/cache \
  --renderer "$RENDER" --output work/coarse29
```

For the batch below, all six segments share one verified input tree. This example uses a **new** batch output directory. With `--also`, each output sits inside its own segment directory. Replace `coarse28` with `fine` and change the destination only after budgeting for the larger data.

```bash
python render.py 20250928235954 coarse28 \
  --also 20260225160055 20260226110425 20260226113324 20260226121302 20260226123353 \
  --fetch --cache work/cache --renderer "$RENDER" --output work/all28
```

To use an existing verified mirror, replace `--fetch --cache work/cache` with `--ct PATH_TO_SCAN.zarr --mesh MIRROR_ROOT`. The scan path points directly to its Zarr root. The mesh root contains `PHerc0814/segments`. Input checks are per batch. Do not move files, create additional hard links to them or change the mirror during a render. If a file or its identity changes, repeat into a fresh output directory from a stable cache. The sparse cache alone is unsafe for other crops or other renderer settings.

### Depth and orientation

The recipe uses group 0, scale 1, slice step 1, the appropriate voxel size in micrometers, linear surface interpolation, flipped normals, strict scale checking and a six-level pyramid. For August we compared the original T2 rasters with new renders in each direction on all six historical grids. The [August measurements](../evidence/orientation.csv) favor flipped normals. A separate March test follows below. The sign is specific to these snapshots.

| Mode | Zero-based plane | Position along the flipped normal |
| --- | ---: | ---: |
| `fine` and `example` | 54 | 0 |
| `coarse28` | 13 and 14 | −4.681 and +4.681 µm |
| `coarse` | 14 | 0 |

Never compare a half-step with the centered control as though they sampled the same place. Keep 28 and 29 in separate folders even when using one checkpoint.

### Checks before accepting a stack

- SHA-256 for the mesh, required input blocks and headers. A missing required input stops the run. The scripts reject competing metadata such as consolidated `.zmetadata`.
- Zarr shape, dtype, axis order, pitch, translations, storage layout, support and every level of the XY mean pyramid. Odd edges use the last valid sample. The reader accounts for implicit fill.
- [Complete level-zero references](../layers.json) include fill and clipped edges. The digest covers decoded Z, Y, X bytes within each tile, visiting 128-pixel tiles in raster order. Layer reversal can otherwise leave a perfectly consistent pyramid.
- Two fine segments have additional pinned model inputs. The replay will withhold `verified.json` on a mismatch. Different compilers or floating-point behavior can cause genuine byte differences. Keep the failed results and diagnose them before use. A matching digest verifies a repeat of this recipe. It cannot certify the underlying segmentation.

### Compare with the archived March layers

This check compares all 109 layers at each sampled location. Starting from the [384 × 384 example](#start-with-384--384), run

```bash
python historical_depth.py 20260225160055-example \
  --stack work/sample/run/stack.zarr --cache work/cache --fetch --output work/march-order.json
```

With a full `fine` stack, replace the site with `<id>-match` for any of the six IDs. For 20260225160055 and 20260226123353, `<id>-uncovered` selects a second field. Point `--stack` at that segment's full March render. This procedure checks the decoded tiles it uses against the kit's references and fetches two archive blocks for each example or nine for a larger field.

We used the old pixel centers at their nominal mesh positions. The new stack was sampled bilinearly in XY with no fitting. Only traces with some signal in the old stack and all four new neighbors were retained. We subtracted each trace's mean and measured Pearson correlation across all positions and depths in that field. In the 62-plane check, reversing the full archive happens before selecting indices 23 through 84.

| March comparison across ten fields | As stored | Reversed |
| --- | ---: | ---: |
| 109 planes, centered correlation range | 0.966 to 0.996 | −0.200 to −0.020 |
| 62 model planes, centered correlation range | 0.986 to 0.999 | −0.220 to −0.056 |

All ten fields favored the stored order. They include eight larger patches and the two small examples. Two larger fields overlap. Reversal gave lower absolute error across the full depth in 31 of 567,877 trace comparisons. Four occurred in both fields, leaving 27 distinct archive positions favoring reversal. We retained those cases. The test excluded 581 candidates with incomplete signal support.

A separate replay counted 546,393 distinct trace locations after removing the 21,484 repeated positions. Of the 27 exceptions across the whole depth, only five also favored reversal on the model slab. A follow-up check at the eight samples immediately on either side of the center favored the stored order at all 27 locations. The nearby depths and sample counts in this follow-up were examined after seeing the exceptions. See the [coordinates and sensitivity to depth range](../evidence/depth-exceptions.json). These results support the order convention on the sampled fields. They cannot certify the local normal everywhere, identify an ink-bearing face or rule out sheet jumps.

[Coordinates, fixed rules and input identities](../depth-positions.json) · [Results by field](../evidence/history.json) · [Separate mixed-block check](ORDER.md)

## Six calibrated fields and the original scanner

From the kit directory, after installing `requirements-preview.txt`, run

```bash
python six_views.py --output Six-grids.html
```

This is offline. The images use the middle 384 × 384 pixels of six previously fixed 1024-square March fields. The older two fine examples in the atlas use different locations. Drag the marker along the intersection in any panel. The two surfaces share display settings. Each CT readout is the nearest pixel in its displayed image. The scanner panel shows an orthogonal section and covers a smaller area. Position is a geometric correspondence, so the three integer intensities can differ.

**Through the stack** plots all 109 stored planes at the calibrated pixel nearest the marker. The scanner panel and the two surface images retain their original slice while you move the depth slider. A dashed orange line is the cubic enlargement at the calibrated position. The solid green line is the calibrated render. **Difference** shows calibrated minus enlarged, with a symmetric range sized to that profile. **Reset point** returns to the central sample and plane 54.

On the second surface the reset position is row 3278, column 8195. The nearest old pixel (840, 2100) reads 125 on plane 54. Cubic enlargement at the finer coordinate gives 118. The freshly rendered value is 128. **Save CSV** exports all three for each plane. The model input flag covers planes 23 through 84. Offsets are signed micrometres in stored order, with zero at plane 54. The sign makes no assertion about the writing face.

We checked the [stored profiles](../evidence/line-depths.npz) at all 1,543 in-frame positions, a total of 168,187 calibrated samples. Each matched the value reconstructed directly from the March CT with [render_patch.py](../render_patch.py). Each marked column passed the local [depth interval check](DEPTH.md#read-the-local-depth-interval) across the full stack. This does not hold everywhere on these charts. The linked coordinates are adjacent and may share an original coarse pixel.

The next command uses all six joined March depth archives and the historical surface input cache. It recalculates both archive profiles, checks every calibrated column and requires agreement on coordinates, plane order, center samples and depth flags. If you have only one point, try the [small tile reader](TILES.md) instead.

```bash
python line_depth.py --depth Depth --cache work/six --fetch
```

To compare against original CT blocks, archived layers and meshes, allow about 340 MiB on the first run. Omit `--fetch` to reuse a completed cache.

```bash
python six_views.py --cache work/six --fetch --output work/Fresh-check.html
python six_views.py --cache work/six
```

The second command recomputes all numerical comparisons, including the scanner sections, without downloading anything. The six native planes in the kit come from actual Villa pilot renders. To check a matching plane in a complete March score export, add `--chart PATH_TO_MAPS`. This option is repeatable. It checks all 147,456 center bytes in the selected region and the map receipts. The [full renderer](#scale-up-deliberately) is a separate step.

| Segment | Top left (row, column) | Scanner Z | Cubic mean error | Villa mean error |
| --- | ---: | ---: | ---: | ---: |
| 20250928235954 | 2384, 3008 | 10801 | 2.796 | 0.250 |
| 20260225160055 | 3086, 8003 | 17277 | 3.163 | 0.247 |
| 20260226110425 | 4959, 7535 | 13197 | 3.124 | 0.249 |
| 20260226113324 | 5350, 9252 | 13498 | 3.372 | 0.250 |
| 20260226121302 | 5350, 9486 | 13403 | 3.265 | 0.250 |
| 20260226123353 | 3242, 14247 | 9836 | 3.245 | 0.250 |

Mean absolute error across these 884,736 samples is 3.161 for cubic enlargement and 0.250 for the native render. At the 223,496 points at least 0.25 archived pixels from a sample center along each axis, the means are 4.098 and 0.249. All figures use plane 54, with normal offset zero. The reference is unrounded trilinear interpolation in the same scan. The comparison adds half a gray level to positive archived bytes before cubic interpolation and clips interpolated values to the original range. It grants an interpolation margin of at least 18 archived pixels. Using whole archived images changed no displayed bytes. The kit stores a signed 16-bit residual for each reference sample. Its maximum additional display error is less than 0.000016 gray levels. The numerical source check uses the unrounded references.

The scanner images contain 301,056 raw voxels. Solving for the mesh intersection at integer scanner Z gave 1,549 points in the source windows. Six end points would extend past the last pixel center, so the viewer offers 1,543 positions. The line can cross regions of weak contrast, folds or empty space. It verifies which samples the mesh requests. It cannot certify which sheet a person intended to follow.

[Field records and raw block hashes](../evidence/six-views.json) · [Code](../six_views.py)

### Distance from the old sample

An error measured in a rough part of the sheet can be higher simply because there is more texture there. As an exploratory check, we paired near and far measurements around **the same archived sample**. Run `python sampling_distance.py --output distances.json` from the kit. This uses the six embedded fields and signed residuals. The [measured values](../evidence/sampling-distance.json) include three other choices of distance limits.

Assign each point to the nearest old sample. For each of the 54,722 neighborhoods with both subsets, average absolute error within each subset, then weight each neighborhood equally. Near means less than ⅛ of an archive pixel away on **both** axes. Far means at least ¼ away on **both**. The different weighting and the paired requirement explain why the cubic far mean here differs slightly from the pixel-weighted 4.098 above.

| Method | Near | Far |
| --- | ---: | ---: |
| Bilinear | 1.442 | 5.130 |
| Keys cubic, coefficient −0.5 | 1.131 | 4.255 |
| Cubic B-spline | 1.074 | 4.083 |
| Lanczos, radius 4 | 1.087 | 4.146 |
| Closest to the answer among those four at each pixel | 0.735 | 2.881 |
| Fresh CT, saved as a byte | 0.249 | 0.249 |

Every archive method gets the same half-level adjustment and clipping. The fifth row uses the answer to choose a method and serves only as a favorable bound on these four options. Rounding the cubic output to the display byte gives 1.107 near and 4.090 far. Continuous cubic error rose in 53,831 matched neighborhoods. The mean rose in each of the six fields. The fresh render was already close to the expected rounding error in both subsets.

These sites share the same CT, are spatially correlated and favor regions with dense overlap. This check locates the lost information in these examples. For a different test, see the [second acquisition with and without alignment](TWO-SCANS.md). Neither comparison uses ink labels.

## Checking complete March renders

The full six-level pyramids use 109 layers at every level and reduce only the two surface axes. Grid sizes include the padded parts. A live position is a complete mesh cell with a nonempty 109-plane column. A zero center can be live. Model masks impose separate requirements.

| Segment | Rows × columns | Live positions | Center probes | Other depth probes |
| --- | ---: | ---: | ---: | ---: |
| 20250928235954 | 9132 × 13581 | 78,846,175 | 4,988 | 19,952 |
| 20260225160055 | 9990 × 9912 | 52,632,002 | 3,362 | 156,800 |
| 20260226110425 | 8976 × 14517 | 78,439,563 | 4,970 | 19,880 |
| 20260226113324 | 9054 × 14985 | 80,838,844 | 5,120 | 20,480 |
| 20260226121302 | 9210 × 14985 | 81,502,389 | 5,182 | 20,728 |
| 20260226123353 | 7102 × 16937 | 81,119,020 | 5,151 | 109,516 |

Each of the 28,773 occupied level-zero blocks supplied one independent center probe against the original CT. All center probes and 347,356 off-center samples agreed within one level after rounding. Reversing the depth order raised off-center mean error from 0.250 to 49.422. Both of the larger sets of off-center probes come from the earlier, denser two-chart check. These counts describe the samples tested. The order comparison does not imply ink on either face.

All 914,358,272 bytes across eight 109 × 1024 × 1024 pilot windows matched their complete renders. Two windows overlap. The 25 cross-scan center images and nine additional centers matched the full renders at all 13,926,400 positions tested. These repeat checks measure consistency and include overlapping data.

[Detailed measurements](../evidence/complete-stacks.json) · [Decoded layer digests](../layers.json) · [Depth checker](ORDER.md)

### Why the archived blanks are a separate issue

Of 29,769,600 geometric positions on the old March grids, 435,400 (1.46%) had an all-zero archived column. All six surfaces were affected. Re-rendering with the current stock Villa binary at the **old spacing** and the recorded orientation settings already recovers all 435,400 columns. Of those, 435,274 have a positive center byte. The remaining 126 have signal elsewhere in the column. On the 29,334,200 shared nonblank columns, no center value changes by more than one.

The nearest corrected-grid column was also occupied at all 435,400 positions. Mapping to a different grid moves the sample center. Do not assign these recovered columns to recalibration, count them as new papyrus, or infer ink. These comparisons do not isolate which historical implementation detail caused each blank.

[Counts, matched controls and nearest-column checks](../evidence/archived-columns.json) · [Archived plane reader](../archive_center.py)

## What the atlas measures

At each location, cubic interpolation maps the published stack to the exact sample positions of the new chart. The two fine examples allow half a gray level for historical truncation on nonzero samples. The six coarse numbers below use unadjusted cubic interpolation. To reproduce the coarse comparison on both half-step planes, run `python fields.py work/coarse28 --cache work/cache --fetch --output work/phase-check` after the single `coarse28` render above. The comparison also records the half-level variant. A separate float64 calculation uses bilinear surface points and trilinear CT interpolation. Compare fresh and enlarged pixels with the unrounded CT values on common support. The atlas alone uses those direct samples. The renderer option adds the actual Villa result in the two fine examples.

The first two fields have 147,456 common pixels each. The broader views have 1,048,576 each. Rows and columns refer to the restored canvas. Each displayed XY cut is from the scanner at that location. All errors are in original 8-bit intensity units.

| Segment | Pitch µm | Top left (row, column) | Plane | Cubic mean error | Villa mean error |
| --- | ---: | --- | ---: | ---: | ---: |
| 20260225160055 | 2.399 | 7040, 5376 | 54 | 3.771 | 0.250 |
| 20260226123353 | 2.399 | 3072, 2176 | 54 | 2.482 | 0.250 |
| 20250928235954 | 9.362 | 518, 1098 | 14 | 8.135 | 0.250 |
| 20260225160055 | 9.362 | 758, 738 | 14 | 7.658 | 0.250 |
| 20260226110425 | 9.362 | 418, 1418 | 14 | 8.001 | 0.250 |
| 20260226113324 | 9.362 | 438, 1398 | 14 | 8.063 | 0.250 |
| 20260226121302 | 9.362 | 478, 1378 | 14 | 7.723 | 0.250 |
| 20260226123353 | 9.362 | 418, 638 | 14 | 8.192 | 0.250 |

At positions at least a quarter archived pixel away from the nearest old center in **each** in-plane axis, the fine cubic errors rise to 4.848 and 3.203. The coordinates and scan are held fixed. This is a geometric sampling test. Segmentation accuracy, character recovery and ink accuracy need their own evidence.

[Eight comparisons](../evidence/planes.json) · [Stack validation](VALIDATION.md) · [Native imports](STORE.md)
