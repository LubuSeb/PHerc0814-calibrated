# Run the models and keep the coordinates

[Overview](../README.md) · [Render instructions](RENDER.md) · [Native imports](STORE.md) · [Evaluation limits](VALIDATION.md)

Choose the model that matches the scan. Use the same ID, scan, depth and output directory throughout a run. Prediction values depend on model, direction, input support and normalization. No ink labels are bundled.

## Model environment

Start at the kit root after [building Villa](RENDER.md#build-the-reference-renderer). Use the same Villa source revision and a fresh Python 3.12 environment. The model scripts verify the source files they load and the SHA-256 of the checkpoint. The selected-region commands below use the upstream network with CPU float32, one patch at a time. The [complete March charts](CHARTS.md) also support a CUDA forward pass. They implement the specified windowing and blending here. These are controlled replays with their own inference loops.

```bash
VILLA="$PWD/work/villa"
ID=20260225160055
mkdir -p work/weights
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-models.txt
python -m pip check
```

Download only the weights for the branch you use. Check [model terms](../NOTICE.md). No training is required.

## Fine scan and Canonical

Run the [109-plane example](RENDER.md#start-with-384--384) with the native renderer first. The public [Canonical checkpoint](https://huggingface.co/scrollprize/ink_canonical_2um/tree/075855bc69317ef6febf39a0d9d687b27d2b7c29) is 1,549,556,213 bytes.

```bash
curl -fL 'https://huggingface.co/scrollprize/ink_canonical_2um/resolve/075855bc69317ef6febf39a0d9d687b27d2b7c29/r152_3ddec_v2_l5_epoch13.ckpt' \
  -o work/weights/canonical.ckpt
RUN=work/sample/run
DIR=work/sample
ME="$RUN/restored/$ID/$ID-on-20260309142202-2.399um.tifxyz"
python score.py "$ID" --example --stack "$RUN/stack.zarr" --proof "$RUN/verified.json" \
  --villa "$VILLA" --weights work/weights/canonical.ckpt --tiles "$DIR/tiles"
python assemble.py "$ID" --example --stack "$RUN/stack.zarr" --proof "$RUN/verified.json" \
  --tiles "$DIR/tiles" --output "$DIR/maps"
python context.py "$DIR/maps" --mesh "$ME" --output "$DIR/sensitivity"
python read_map.py "$DIR/maps" --stack "$RUN/stack.zarr" --proof "$RUN/verified.json" \
  --sensitivity "$DIR/sensitivity" --start 128 128 --size 128 128 --save "$DIR/crop.npz"
```

The result is the central 128 × 128 region of the 384 × 384 example. Its four 256-square contributors start at offsets (0,0), (0,128), (128,0) and (128,128). Their stride and placement match the full canvas. The surrounding context is input only in the example. For a second example set `ID=20260226123353`, `DIR=work/second`, `RUN="$DIR/run"` and recompute `ME`. Keep the two sets of outputs separate.

### Larger runs

For predictions covering the entire supported grid on any of the six segments, use [the complete chart workflow](CHARTS.md#regenerate-a-complete-surface). Continue here for the earlier **distance-filtered plans** targeting specific areas of `20260225160055` and `20260226123353`. They restrict inference to areas with a conservative distance from the other published meshes. For either full run

1. Set `RUN` to that segment's full `fine` render directory, choose a new `DIR`, and derive `ME` from the same corrected mesh. Remove `--example` from **both** score and assembly.
2. Run the same commands, omitting `--start` and `--size` for the corresponding full-canvas demonstration location. Use explicit row and column coordinates for other crops. The first demonstration core starts at (7168, 5504), the second at (3200, 2304).
3. There are 1,591 and 1,666 windows respectively. Allow hours on a CPU. Rerun `score.py` with exactly the same arguments and environment after an interruption. Every existing tile must validate. Use a new directory when changing the job. To divide the work on a single machine, give all workers the same job directory and `--parts N`, with distinct zero-based `--part K`. Wait for all parts before assembly.

Inputs are 62 planes, indices 23 through 84 inclusive. Plane 54 is the mesh center. The input spans offsets −31 through +30, with a midpoint of −1.1995 µm along the flipped normal. This describes the samples, without assigning a particular depth to the prediction.

Intensities are clipped at 200 and divided by 200. The 256 × 256 CT input has a nominal pitch of 2.399 µm. Canonical predicts a 64 × 64 array of logits with a nominal step of 9.596 µm. The code applies a sigmoid, then bilinear enlargement by four with `align_corners=False`. The stored 2.399 µm spacing describes the **registration grid**. Adjacent samples do not represent independent model estimates. Predictions use a normalized two-dimensional Hann blend, with all four contributing windows at a scored pixel. A column with no nonzero CT input is excluded. Zero can mean background, masked CT or lack of signal, so this is deliberately conservative.

### Read supported predictions

| File in `maps` | Meaning |
| --- | --- |
| `registration.json` | Segment, transforms, orientation, model, input identities, file and tile digests |
| `probability.tif` | Float32 model score, usable only where `mask.tif` is 255 |
| `score.tif` | Truncated 8-bit display intensity, 255 × score |
| `mask.tif` | Original geometry selection plus CT support |
| `coverage.tif` | Bit 1 for supported selection, bit 2 for later geometry, bit 4 for the local orientation check |
| `strict.tif` | 255 where all three bits are set |

For the most conservative selection use the separate `sensitivity/conservative.tif`. It removes every strict pixel sharing a prediction window with a failed depth-dependent orientation test. It leaves the original maps intact. The `--sensitivity` flag adds `conservative` to the NPZ. Apply it explicitly. Both `valid` and the stored scores keep the wider support. [Geometry and exclusions](VALIDATION.md).

The TIFFs contain zero outside support. **A masked zero means unknown.** The crop reader represents missing scores as NaN. Keep these raster files outside any TIFXYZ directory. A file named `mask.tif` there may be interpreted as a vertex mask.

```python
import numpy as np

with np.load("work/sample/crop.npz", allow_pickle=False) as crop:
    ok = crop["valid"]
    print(ok.sum(), crop["center"].shape)
    print(crop["global_start_yx"])
    print(crop["crop_pixel_to_uv"] @ np.array([0., 0., 1.]))
    assert np.isnan(crop["probability"][~ok]).all()
    p = np.where(crop["conservative"], crop["probability"], np.nan)
    print("After conservative filtering", np.isfinite(p).sum())
```

Coordinates passed to `--start` are zero-based **row, column** relative to the stored raster. The affine matrix multiplies **column, row, 1**. Use `crop_pixel_to_uv` for the NPZ crop and `raster_pixel_to_uv` for the TIFF. Avoid rounding the non-integer fine chart spacing to an integer channel scale. The [native reader](STORE.md#fine-raster-crops) can check float values directly.

### Take the result to another computer

Export the two-dimensional result once on the rendering machine. This reads the full level-zero stack and verifies every output pixel, so budget several GiB of RAM for a large surface. All commands below use the kit root and the paths from the example above.

```bash
python export_map.py "$DIR/maps" --sensitivity "$DIR/sensitivity" \
  --stack "$RUN/stack.zarr" --proof "$RUN/verified.json" --output "$DIR/registered"
python read_map.py "$DIR/registered" --portable --start 131 157 --size 89 71 --save "$DIR/point.npz"
FIELD="$DIR/$ID-fine"
python map_view.py "$DIR/registered" --field "$FIELD" --output "$DIR/Surface.html"
```

For a full map, use the full run’s own `DIR`, `RUN`, proof, stack and masks. Before running `map_view.py`, set `FIELD` to the matching `first_look.py` fine preview. Use `FIELD="work/sample/$ID-fine"` for the first segment or `FIELD="work/second/$ID-fine"` for the second. Omit `--start` to recover the same 128 × 128 core from either run. An explicit `--start` is local to the supplied raster. The viewer reports both the global position and a local extraction command. The NPZ includes `input_support` for the CT signal test, separate from the `valid` score mask. The `probability` array retains the broader scores even with the viewer's conservative filter on.

Open `Surface.html` offline, including on a computer without Python. Select **Support** and **Outside mask**. The previously visible CT remains at that location but the score is absent. Choose **Example** then **Overlay** to return to a supported pixel. On full maps, **Excluded edge** (where present) selects a point with a broader score outside the conservative mask. Switch off **Conservative scores** to inspect the difference. **Go to trace** locates the nearest pixel to the selected point on the fixed XY section of the example. The surface trace itself uses subpixel coordinates. Use the slider to follow the same intersection in both views. The CT plane is always at the surface center. Panning the full map never changes which scanner slice is shown in the inset.

The viewer stores a lossless tiled copy of the center CT, display bytes and coverage flags. Overview levels average groups of four for display. A partially supported group is hidden in the corresponding model layer. The selected pixel always uses the original grid. The contrast window only changes the display. Read `probability.tif` through `read_map.py` to recover floating-point values.

The `registered` folder contains the original five map TIFFs and registration, the conservative mask and its report, `center.tif`, `input-support.tif` and their manifest. Input support means at least one nonzero voxel in planes 23–84. It is broader than prediction support. Preserve the whole folder and [data notice](../DATA.md). The optional HTML includes XYZ mesh coordinates, CT imagery and model displays. Keep the same attribution and review publication terms for that file. No model weights or other CT planes are required for `--portable`. This mode checks file identities, geometry and masks against the local records. The checks cannot authenticate an untrusted author or resample the source CT. Use the full stack and `--native` for a new Villa check.

### Verify an example without rerunning the model

For the [smaller download](DOWNLOADS.md#one-march-example), extract the archive beside the kit. Use a fresh Python 3.12 environment. From the kit directory run

```bash
python -m pip install -r requirements-preview.txt
DIR=../PHerc0814-20260226123353-sample
RUN="$DIR"
python "$DIR/verify.py"
python check_example.py "$DIR"
python read_map.py "$DIR/registered" --portable --start 192 192 --size 1 1 \
  --coordinates "$RUN/restored" --save sample-pixel.npz
```

The last command reads March row 3264, column 2368 on the complete grid. Expect a CT value of **10** and nearest August row **836**, column **606**. The checker prints the floating score **0.130323** to within the displayed precision. The viewer shows **33 / 255**, the truncated 8-bit display code. Select **Outside mask** in `Surface.html` for a location with CT and no score. The viewer supplies a command for either point. To look up both August scores from the full-size maps, see [the integration example](INTEGRATION.md#read-the-two-august-scores-from-ordinary-files).

Both sample stacks match the full archives at all 32,145,408 decoded CT positions. Across their two 128 × 128 centers, 21,630 of 32,768 floating-point scores differ by at most 2.69 × 10⁻⁷ from the complete charts. All 8-bit codes and decisions at 0.5 agree. These two examples have low scores. They test data access and registration. The [comparison record](../evidence/example-comparison.json) also checks 4,225 nearest August values per phase and example, including repeated pixels.

For a handoff, keep the exact version of this kit with its `SHA256SUMS`, the complete `registered/` directory and the release digests. Share `restored/` as well for XYZ lookups. The [offline viewer](#take-the-result-to-another-computer) is optional. The reader checks the prediction recipe and assembly hashes. A newer checkout or an editor that changes line endings can invalidate those checks. Use the original release files. Portable reads do not need the scan, stack or weights.

After exporting either 384-square example, run `python check_example.py "$DIR"`. This checks the 109 decoded planes and pyramid against the render proof and the complete level-zero reference. It compares all nine CT blocks with the hashes for the same positions in the full March stack. You can do this offline without downloading that stack. An equivalent local render may use different compression. All nine decoded blocks must still agree. It reassembles the four local prediction windows, compares every output to the registered result, and checks both surface grids. The network and raw scan are not needed for this check. The original source kit and the files under `run/`, `tiles/` and `registered/` must stay together on the same machine. The kit can also read a review copy where the contents of `run/` sit directly beside `registered/`.

### From a viewer point to the source scans

Run this from the kit root after making a registered example. For a full map, replace `192 192` with the desired global row and column. The example uses its own local rows and columns. **Find this point on both scans** in the viewer supplies the command for your current selection. The NPZ needs a new filename on every run.

```bash
python read_map.py "$DIR/registered" --portable --start 192 192 --size 1 1 \
  --coordinates "$RUN/restored" --save "$DIR/location.npz"
```

The same option works for a rectangle. You can move the `registered` and `restored` directories to a second computer, or regenerate the matching restored pair with `restore.py`. Install only the [preview dependencies](../requirements-preview.txt). For large regions, use successive crops to limit memory. The XYZ arrays use double precision.

- `march_xyz` and `august_xyz` give the two surface positions in their own level-zero scanner voxels, in **X, Y, Z** order. Use the corresponding volume IDs `march_volume` and `august_volume`. Do not compare XYZ numerically between scans.
- `xyz_valid` requires an in-range sample and all four mesh corners. Invalid XYZ values are NaN. This flag says nothing about ink, CT signal or prediction support.
- `august_yx` is the fractional position on the calibrated August T2 raster, in **row, column** order. `august_nearest_yx` is the nearest integer address, or (-1, -1) outside its domain. Check `august_in_grid` before indexing. This is a geometric address. No August model is required to compute it.
- A zero CT value can be valid. `valid` is the broad score mask. Use `np.where(crop["conservative"], crop["probability"], np.nan)` to match the viewer’s conservative setting.

For each axis, take the **global** March pixel plus the recorded offset, multiply by the stored single-precision step and round the product to float32. This determines the knot coordinate `k` and the native interpolation cell. Use the same `k` on the paired August T2 mesh. Its nominal raster coordinate is `20 × k − 0.5` in double precision. Choose `floor(20 × k)`, rounding half-pixel ties upward on this nominal grid. This need not equal inverting the renderer’s machine-rounded 0.05. It is not a continuous CT-to-CT transformation. Finite precision, the nearest-pixel distance, chart interpolation and physical registration all limit the match. The nonlinear registration has no local accuracy certificate here.

**Include a scanner section.** With the verified March cache, add `--section` to return the raw 65 × 65 XY plane centered on the nearest voxel to the selected point. The middle of an even-sized crop is the pixel at `(height // 2, width // 2)`. The extra check requires at most one gray level of difference between the trilinear sample and the projected CT. It fails on an invalid middle point or any required block outside the verified cache. The section through a selected point is distinct from the fixed reference slice in the browser.

```bash
CT=work/cache/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr
python read_map.py "$DIR/registered" --portable --start 160 160 --size 65 65 \
  --coordinates "$RUN/restored" --section "$CT" --save "$DIR/section.npz"
python - "$DIR/section.npz" <<'PY'
import numpy as np
import sys
with np.load(sys.argv[1], allow_pickle=False) as crop:
    at = tuple(crop["section_at_yx"])
    print("Selected March XYZ", crop["march_xyz"][at])
    print("XY section origin XYZ", crop["section_origin_xyz"])
    print("Surface CT", crop["center"][at], "independent sample", crop["section_sample"])
    print("Nearest August row and column", crop["august_nearest_yx"][at])
    if crop["conservative"][at]:
        print("Canonical", crop["probability"][at])
PY
```

**Recover August predictions.** For the file-only route, use [two Reader folders](INTEGRATION.md#read-the-two-august-scores-from-ordinary-files) with `--coordinates RESTORED --reader-maps READER28 READER29`. With the [native object-store binding](STORE.md) installed and both Reader runs imported, add `--reader-store STORE_DIRECTORY` alongside `--coordinates`. The kit reads the enclosing rectangles, checks validity and returns nearest `reader29` and `reader28` scores. They have separate support from Canonical. The August surface is at zero depth. The 29-plane input is centered there. The 28-plane input has an offset of +4.681 µm along the flipped normal. See the saved `reader29_offset_um` and `reader28_offset_um`. No interpolation or search for a more favorable score is performed.

| ID ending | March global row, col | March CT | Canonical in example | Nearest August row, col | Reader 29 / 28 codes |
| --- | --- | ---: | ---: | --- | --- |
| 160055 | 7232, 5568 | 137 | 0.136707 | 1853, 1426 | 20216 / 20762 |
| 160055 | 7254, 5632 | 151 | Outside core | 1858, 1443 | 22954 / 23550 |
| 123353 | 3264, 2368 | 10 | 0.130323 | 836, 606 | 18932 / 20816 |
| 123353 | 3200, 2306 | 12 | 0.126338 | 820, 590 | 19152 / 20304 |

Divide the Reader codes by 65535 to get [relative scores](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/README.md#L139-L146). The names `probability` and `probability.tif` identify numerical model outputs. Neither model has a known calibration curve on these segments. Both examples select their first listed location at local (192,192). In the last row, matching canvas proportions would choose (820,591) and change both codes to 19642 and 20665. Matching the chart knots preserves the intended location. The examples demonstrate numerical registration only.

## Coarse scan and Reader V3

Use both [coarse render modes](RENDER.md#scale-up-deliberately) to compare phases on the same segment. The public [Reader V3 weights](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) are 138,379,659 bytes.

```bash
curl -fL 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' \
  -o work/weights/reader-v3.pth
for depth in 28 29
do
  python reader.py "work/coarse$depth" --villa "$VILLA" \
    --weights work/weights/reader-v3.pth --output "work/reader$depth"
done
```

Here `reader.py` deliberately produces one forward map. The [model author’s two-direction example](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/README.md#L134-L142) writes separate forward and reversed files. Keep those outputs distinct. Neither direction alone identifies the ink-bearing face.

The model sees indices 6–22 inclusive in the forward direction on the flipped stack. Its center lies at plane 14. With 28 planes that is +4.681 µm along the flipped normal. With 29 planes it is centered. Both render modes use the same local knot coordinates `(row + 0.5, column + 0.5) / 20`. Keep the phase-specific registration with each output.

Windows are 384 × 384, stride 192, with a final edge-aligned window. The inputs use percentile clipping and robust median scaling. The blend uses a Hann taper with a floor. A separate support mask restricts predictions to the valid chart. Divide the supported `probability_u16.tif` values by 65,535. The display score uses truncation before uint16 rounding. It can differ by one from a display reconstructed from uint16.

Use [the object store](STORE.md) to import both phases on the same coarse surface without overwriting one with the other. Reader V3 has seen data from PHerc0814. Predictions alone are insufficient evidence of letters or model accuracy.

## Use the same support in Villa

A nonempty model window can contain pixels with no CT support. The [Villa inference command](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L991-L1010) accepts a per-pixel mask. Supply the entire registered parent image, even for an ROI. The [mask loader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L1070-L1088) can pad or crop a different-sized input at the top left. A clipped mask can silently end up in the wrong place.

Use a 29-plane `coarse` render of `20260226123353` and the model above. The first step needs just the preview environment and a completed run. It checks all level-zero blocks, the layer order, the mesh and the registration. The second command needs the installed Villa inference dependencies. Use a fresh output name.

```sh
RUN=work/coarse29
WEIGHTS=work/weights/reader-v3.pth
python reader_mask.py "$RUN" --output work/parent
python -m vesuvius.ink_detection.inference.infer \
  "$RUN/stack.zarr" "$WEIGHTS" work/edge.tif \
  --overlap 0.5 --blend-mode hann --direction both --num-workers 0 \
  --no-compile --amp-dtype default --device cpu --resolution 0 \
  --mask-path work/parent/mask.tif --roi 384 576 2688 2880
```

Keep `work/edge.tif.roi.json` and `work/edge_reverse.tif.roi.json` beside their respective images. The [direction notes](INTEGRATION.md) explain the phase difference between reversing the 17 selected model layers and reversing an entire stored stack.

Repeat with `work/raw.tif` and omit `--mask-path work/parent/mask.tif`. Preserve both directions separately. The mask for this segment is 1,820 rows by 4,340 columns. If you already have the exact registered Reader map, its `mask.tif` serves the same purpose. In an existing crop, interpret values outside the mask as missing.

```python
import numpy as np
import tifffile

full = tifffile.imread("work/parent/mask.tif")
assert full.shape == (1820, 4340)
valid = full[384:576, 2688:2880] == 255
a = tifffile.imread("work/raw.tif")
b = tifffile.imread("work/edge.tif")
assert a.shape == b.shape == valid.shape
assert np.array_equal(a[valid], b[valid]) and not b[~valid].any()
print(int(valid.sum()), int(((a >= 128) & ~valid).sum()))
view = np.where(valid, b.astype("f"), np.nan)
```

In our CPU run 18,592 outputs were usable and 222 excluded pixels reached code 128 or higher. At parent row 498, column 2729, three of the four mesh corners are valid and all 29 CT values are zero. The unmasked forward score is 147. Masking leaves the contributing window inputs unchanged. It cannot certify their context, fix a wrong surface or identify ink.

[Recorded checks](../evidence/reader-command.json) cover six 192 × 192 crops. Two surfaces each contribute the same interior crop at both depth phases and one edge at 29 planes. The two edge windows were selected for near-half mask occupancy. The second edge is `20260225160055` at `--roi 1728 1920 192 384`. It has no excluded code above 127. The parent masks excluded 36,752 positions in these two crops. In both directions all 73,952 supported display values were unchanged.

For the comparison we ran the upstream inference module from the pinned tree with the real `vc_reader` on Linux CPU. The test harness set the module search paths without importing unrelated training initializers. Compared to our explicit four-window CPU replay on all six crops, 221,184 of 221,184 forward codes and 221,182 reversed codes matched. Both reversed differences were one gray level. The crops overlap between phases. These counts check numerical agreement and mask handling, with no accuracy interpretation.
