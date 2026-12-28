# Calibrated PHerc0814

Twelve corrected meshes, complete CT stacks and registered model outputs for the six surfaces in [Villa #3153](https://github.com/ScrollPrize/villa/issues/3153). The calibrated meshes retain every published XYZ value so you can keep working from the original marks.

**[Choose your downloads](docs/DOWNLOADS.md)**. The source kit contains the tools, viewer and worked examples. Try [one 19 MB March sample](docs/DOWNLOADS.md#one-march-example) for a real stack and scores, or install an entire August surface from three data files. Both work without a model or GPU.

### Download the examples

Start with [six March comparisons](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/Open-PHerc0814.html) (5.0 MB) or [a second scan of the same scroll](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/Two-scans.html) (13.8 MB). Save the HTML files and open them locally.

To use the data, extract [one full-depth sample](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/PHerc0814-20260226123353-sample.zip) (18.9 MB) or [the region browser and masks](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/PHerc0814-Regions.zip) (18.8 MB). Open `Surface.html` or `Regions.html` in the extracted folder.

Get the [matching source kit](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/Calibrated-PHerc0814.zip) (36.2 MB) or [choose a larger download](https://github.com/LubuSeb/PHerc0814-calibrated/releases/tag/v1.0.0). Check the [file hashes](https://github.com/LubuSeb/PHerc0814-calibrated/releases/download/v1.0.0/SHA256SUMS) before use.

**[Open the six comparisons](Open-PHerc0814.html)** locally in a browser. The 5 MB file works on its own. Start on the second surface and turn on **Show errors**. Below the images, choose **Difference** to see how the two CT profiles diverge over 109 planes, or **Save CSV** to get their values.

The archived March stacks sampled the surface about every 9.4 µm on a 2.399 µm scan. We rendered them again from the original CT, taking **3.90 times as many samples per axis**. Across six 384 × 384 fields, mean absolute error against a direct calculation on the same March CT fell from **3.161 gray levels for cubic enlargement to 0.250 for the fresh render**. The latter is close to the expected rounding error.

![Two March fields. The enlarged archive and fresh CT render at left and center share a scale. A colored curve locates each surface in the scanner section on the right.](evidence/march-comparison.png)

*Rows show segments 20260225160055 and 20260226123353. Each scanner section shows a smaller region, 224 × 224 scanner pixels. The display clips intensities to 25–185 throughout. The errors under the images use all 384 × 384 field values before display adjustment. [Recreate the six comparisons](docs/RENDER.md#six-calibrated-fields-and-the-original-scanner).*

| Start here | What you get |
| --- | --- |
| [Inspect a March sample](docs/MAPS.md#verify-an-example-without-rerunning-the-model) | Check the center plane, a saved score and its location on both scans. Compare [all 109 planes](docs/DEPTH.md#compare-all-109-planes-in-a-browser) in a separate offline view. |
| [Check the result offline](#start-offline) | Compare all six regions, follow the scanner intersection and inspect the residuals. |
| [Install one complete August T2 example](docs/HANDOFF.md#start-with-one-august-stack) | Three downloads totaling 326 MB, including a 28-plane stack and a full-size score map. |
| [Repeat a downstream check](#repeat-an-external-workflow) | 6.46 MiB of public inputs to test whether Scan-bridge can place a 384 × 384 field. |
| [Start from a March mark](docs/POINTS.md) | Go from the original full-size TIFF to a calibrated pixel, check the CT and save a Villa point. |

**Scope.** The paired products use 109 March planes at 2.399 µm and 28 August planes at 9.362 µm. A second August run uses 29 centered planes as a control. All six surfaces have full-canvas predictions with support masks. The fine network predicts on a four-times coarser grid before interpolation. The selected areas on `20260225160055` and `20260226123353` have an additional check for distance to neighboring surfaces.

**What improves.** On the same public inputs, changing only the scale of these six meshes raised [Scan-bridge placement](docs/BRIDGE.md) from 13 of 19 surfaces to 18 of 19. One recovered field overlaps another surface and the sixth fails the historical activity threshold. Three of the five transferred fields have negative correlation with the historical model. **Ink accuracy remains unknown.** The [four-layer workaround](docs/VALIDATION.md#august-reader-versus-the-four-layer-workaround) remains a strong baseline.

The issue reporter identified the spacing error, tested the workaround and asked for fresh stacks and ink maps. [Haifeng Cheng’s related work](https://github.com/ScrollPrize/villa/issues/3153#issuecomment-8119542243) already covers scale repair and local CT checks on August meshes. This package supplies complete paired data products, new predictions and a route back to the original marks. [Compare nominal and per-mesh spacing](docs/RENDER.md#why-use-the-same-nominal-spacing) before mixing assets.

### Start offline

You can inspect the supplied [Open-PHerc0814.html](Open-PHerc0814.html) without Python. To regenerate it, use a fresh Python 3.12 environment and local storage that supports hard links. From this directory, run

```bash
python -m pip install -r requirements-preview.txt
python six_views.py --output Six-grids.html
```

Open `Six-grids.html` locally. Compare the same 384 × 384 field at the same contrast on each surface. Drag along the marked intersection to locate features in the scanner section. Turn on **Show errors** to see where enlargement loses detail. Once the packages are installed, this command uses only the included data. It requires no network, Villa build, weights or GPU.

The companion `PHerc0814-Start.zip` contains all twelve corrected mesh directories. Extract the archive and run `python verify.py` from the directory containing that script to verify the files with standard Python. The meshes can also be regenerated below.

Use `python depth_view.py --output Through-the-stack.html` to [compare all 109 planes](docs/DEPTH.md#see-where-a-stack-turns-over) at three locations. Try **Outer planes** and step back from 96 to 95. This example shows why the depth range matters even when all model planes pass.

### Repeat an external workflow

```bash
python check_bridge.py --cache in --fetch --output places.json
```

Keep `places.json` for the six per-surface results. Omit `--fetch` to repeat offline from the populated cache and choose a new output name.

With 6.46 MiB of public inputs, check which of the six surfaces pass [Scan-bridge’s placement rule](docs/BRIDGE.md). The repair gives five additional placements. The sixth passes geometry but its historical reference never reaches the activity threshold. The [full replay](docs/BRIDGE.md#original-code-replay) compares direct CT reads with using the 28-plane packages. This is a workflow check. No ink accuracy or new reading is inferred.

### Try fresh source data

After installing the preview dependencies, start at the marked position on the fine chart.

```bash
python find_point.py 20260225160055 3278 8195 --grid fresh --limit-mib 42 --cache cache --fetch --output march
```

Open `march/compare.html`. At plane 54 the new center reads **128**. The nearest original value is **125** at archive row 840, column 2100. The output also includes the CT array, a [Villa bookmark](docs/POINTS.md) and a receipt. The limit covers raw scanner blocks. The meshes, headers and historical layers require separate small downloads. Keep the cache, use a new output directory for each run and use `--fetch` only when downloads are needed.

For a wider field with a scanner cross section, run

```bash
python first_look.py demo --fetch
```

Open `demo/Surface-atlas.html` offline. The first example downloads about 66 MiB plus small headers and meshes. It needs no model, GPU or Villa installation. A successful run writes `demo/complete.json`.

1. Compare the enlarged published center plane with a direct sample of the CT. Both use the same coordinates and gray scale. Inspect the fibers between archived pixel centers.
2. Follow the marked intersection in the original scanner XY section. It helps locate the sample. It cannot certify which sheet a surface follows.
3. For the other fine example, run `python first_look.py second --segment 20260226123353 --fetch`. Use `--all` with a fresh output directory for both examples and six broader views. Budget about 1.7 GiB for all eight. The default cache is `ph0814-cache` beside the output directory.

To check the **actual Villa renderer**, add `--renderer /path/to/vc_render_tifxyz` on a new single-example run. This builds the 109-plane crop. The direct calculation stays independent of the renderer. [Build and replay instructions](docs/RENDER.md).

### Fix only the meshes

```bash
python restore.py all calibrated --fetch
```

This command needs only [restore.py](restore.py), [segments.json](segments.json) and Python's standard library. The 48 source files are checked against SHA-256 digests. Under `calibrated/<segment>` you get two TIFXYZ directories and a receipt. The only metadata value changed is `scale`. All three coordinate TIFFs in each mesh retain their original bytes. Keep the outputs outside the original directories. Each pair is saved separately. If a batch stops partway through, choose a new destination or replace `all` with each missing segment ID in the same parent directory. Existing pairs are never overwritten. Use `--mirror DIRECTORY` in place of `--fetch` for a local mirror.

| Published mesh suffix | Nominal grid step in the scan | Old scale | Restored scale | Intended in-plane pitch |
| --- | ---: | ---: | ---: | ---: |
| `20260309142202-2.399um` | 78.049 voxels | 0.05 | 0.01281243 | 2.399 µm |
| `20250804134230-9.362um-t2` | 20 voxels | 0.19512297 | 0.05 | 9.362 µm |

The grid interval is 187.24 µm. Correcting the units gives about **3.90 times as many samples per axis**. The requested spacing is nominal on the surface chart. Distortion and local stretching remain. This is a sampling change. It cannot increase the scanner's optical resolution.

### What changes in the data

[Compare positions near and far from the original samples](docs/RENDER.md#distance-from-the-old-sample) and [check all six displays](docs/RENDER.md#six-calibrated-fields-and-the-original-scanner). The separate `first_look.py` examples use two other locations. Their errors are

| Segment | Cubic enlargement of the archive | Fresh Villa render |
| --- | ---: | ---: |
| `20260225160055` | 3.771 | 0.250 |
| `20260226123353` | 2.482 | 0.250 |

Units are 8-bit intensity levels. Reproducing CT intensities checks coordinates and interpolation. It is an easy test for a renderer sampling those same voxels. [All eight fields and controls](docs/RENDER.md#what-the-atlas-measures).

For a harder check, a second acquisition of the same scroll supplied the comparison image. After estimating a small translation using only the perimeter, the fresh center had higher signed fine-detail agreement in **13 of 15 fields**. Eleven had both a gain and positive agreement. Without that correction the mean advantage fell from **0.1332 to 0.0049**. [Inspect all results, including the losses](docs/TWO-SCANS.md).

The four-layer averaging workaround in #3153 beat the new 9.362 µm render on a comparison with existing model outputs. Upscaling also remained competitive on some prediction measures. Use the restored stacks when spatial calibration, depth alignment or new sampling matters. Keep model outputs separate from ink labels and retain the support masks.

### Choose the next step

| Goal | Start here |
| --- | --- |
| Install a checked mesh, prediction and optional CT stack from the downloads | [Local installation](docs/HANDOFF.md) |
| Correct a specific pair, build Villa or price a larger download | [Render and verify](docs/RENDER.md) |
| Rebuild a full-depth crop from the public scan without compiling Villa | [Patch from public CT](docs/PATCH.md) |
| Retrieve a patch from individual ZIP pieces or an HTTPS release | [Read only the required blocks](docs/TILES.md) |
| Read an existing depth ZIP or extracted stack | [Stack reader](docs/DEPTH.md) |
| Check for reversed blocks in a completed render | [Layer order](docs/ORDER.md) |
| Measure detail against the independent acquisition | [Two scans, 15 locations](docs/TWO-SCANS.md) |
| Inspect two CT scans at a chosen March location | [Place a patch](docs/LOCATIONS.md) |
| Check the six T2 surfaces with an existing downstream workflow | [Scan-bridge replay](docs/BRIDGE.md) |
| Revisit 24 published coordinates and check the effect of rounding | [Published positions](docs/PUBLISHED.md) |
| Look up the public originals, read both August scores or attach a temporary Villa view | [Catalog and readers](docs/INTEGRATION.md) |
| Inspect a whole March surface and its validity masks | [Complete charts](docs/CHARTS.md) |
| Run a model and read a registered crop | [Predictions and masks](docs/MAPS.md) |
| Load the surfaces and coarse scores with Villa's native tools | [Object store](docs/STORE.md) |
| Compare the fresh model runs with a rerun on an enlarged archive | [Two-surface comparison](docs/VALIDATION.md#the-same-model-on-the-enlarged-archive) |
| Audit checks, baselines, overlap and limits | [Validation](docs/VALIDATION.md) |
| Test the same detector on other scrolls | [Seven-surface sampling experiment](docs/FOLLOWUP.md) |
| Check sources, attribution and distribution terms | [Notice](NOTICE.md) |

Use new output directories. The scripts stop if a pinned input changes. The partial CT cache is valid only for the listed recipes. The code never updates the public catalog, replaces existing assets or marks them superseded.
