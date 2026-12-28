# Complete March charts

[Overview](../README.md) · [Stack preparation](RENDER.md) · [Two selected regions](MAPS.md) · [Villa integration](INTEGRATION.md) · [Local installation](HANDOFF.md)

Choose a `PHerc0814-<id>-chart` archive. Keep the files together. These maps retain the full March canvas, even where no score is supported. A chart contains a CT plane at 2.399 µm nominal pitch, a floating-point Canonical output, an 8-bit display derivative, local masks and the original and restored geometry needed to interpret them. It contains no manual labels. Multiple charts can depict overlapping papyrus.

## Use it without a model

Open `Chart.html` offline in a desktop browser. **Example** opens at the same March location as the [six-field comparison](RENDER.md#six-calibrated-fields-and-the-original-scanner). The left image deliberately shows nearest archive pixels so you can see the sampling intervals. The six-field comparison uses cubic enlargement and a separate scanner section. Switch the right pane between **CT**, **Overlay**, **Score** and **Masks**. Drag either image to pan both. Click to inspect, or type the zero-based row and column. The surface grid stays fixed when changing modes.

**Archive gap** finds a blank historical column with current CT support. The current renderer also recovers such columns at the old spacing. **Limited context** selects a supported point excluded by the default review mask. Use **Overlay**, then clear **Complete context only** to show the broader score. **Bend** appears where the orientation check raises a warning. **Earlier sample** marks the location of the earlier CPU example on the two applicable surfaces. The displayed score always comes from the complete chart. The green mask tests local context. It does not check clearance from other surfaces.

At reduced zoom, repeated 2 × 2 means use replicated terminal pixels. A score needs support throughout its group. A bend warning survives even at a mixed mesh edge. The cursor always reads the underlying full-resolution values. Browser memory depends on canvas size, compressed data and image decoding. For a small first look, use `Six-grids.html` or the two 384-square samples.

## Coverage and checks

Across the [six downloads](../evidence/complete-charts.json), 453,377,993 of 747,319,778 canvas sites have a supported score. Of those, 399,458,304 have complete model context. These are sample counts. The surfaces overlap and adjacent predictions share input windows. Use the context mask for comparisons and keep the broader mask to find the support boundary. A missing prediction says nothing about ink.

| March segment | Windows | Supported sites | Complete context | Start of example (row, column) |
| --- | ---: | ---: | ---: | ---: |
| `20250928235954` | 5,159 | 78,846,175 | 70,418,432 | 2384, 3008 |
| `20260225160055` | 3,519 | 52,632,002 | 45,449,216 | 3086, 8003 |
| `20260226110425` | 5,168 | 78,439,563 | 69,337,088 | 4959, 7535 |
| `20260226113324` | 5,303 | 80,838,844 | 71,352,320 | 5350, 9252 |
| `20260226121302` | 5,372 | 81,502,389 | 72,253,440 | 5350, 9486 |
| `20260226123353` | 5,361 | 81,119,020 | 70,647,808 | 3242, 14247 |
| All six | 29,882 | 453,377,993 | 399,458,304 | |

Each example is 384 × 384. All 147,456 positions have complete context and link back to both August phases. The six ZIPs total 2,480,385,222 bytes. Each opens independently. The [local catalog](HANDOFF.md) can also load all twelve score maps without any depth archives.

### Numerical checks

We rebuilt the six charts from the saved model windows using an independent assembly calculation. The largest absolute difference from a double-precision accumulation was 0.000000269 or less. This checks blending and placement. It does not repeat all 29,882 inferences on another device.

We checked 78 selected windows on CPU, including regular and end-aligned starts. Of 5,111,808 output values, 79 changed by one display level and none changed sides of 0.5. On the two charts with earlier CPU maps, we could also compare every previously masked score at its original location. Of the 34,106,143 positions under that earlier mask, 878 changed by one display level and five changed sides of 0.5. The maximum absolute probability change there was below 0.000004. All 33,781,708 positions under the earlier conservative mask also have complete context on the full charts. Five still change sides in that subset.

Here the numerical check groups an exact 0.5 with higher scores. The [separate placement procedure](BRIDGE.md) uses strictly greater than 0.5 on a filtered field. Neither rule has been validated as an ink decision on these surfaces.

## Read and verify a crop

Check the archive SHA-256. From the extracted directory run `python verify.py` using standard Python or `sha256sum -c SHA256SUMS`. The `archive.npz` array named `support` uses 3 for occupied columns and 0 for empty ones. Bit 0 checks the model slab and bit 1 checks the whole depth. They agree on these six grids. The new TIFF masks use 255 and 0. From this kit's root use the [preview environment](../requirements-preview.txt). Set `DIR` below to the extracted folder for the specified segment. Commands use a shell with Bash syntax.

```bash
ID=20260225160055
DIR="../PHerc0814-$ID-chart"
python six_views.py --chart "$DIR/maps"
python read_chart.py "$DIR/maps" --start 3086 8003 --size 384 384 \
  --coordinates "$DIR/restored" --save field.npz
python read_chart.py "$DIR/maps" --start 2943 8195 --size 1 1 \
  --basic --save limited.npz
```

The first crop has 147,456 supported points with complete context. Its center is at row 3278, column 8195. The second keeps one supported point that the default selection would hide. The float array returned by [read_chart.py](../read_chart.py) uses NaN outside the selection. The byte array uses zero there. Read `selected` to distinguish a genuine zero from an excluded value. `valid` always means broad support, `context` is the more conservative mask, and `center` always retains plane 54. On disk, both TIFF score files use zero as a placeholder outside `mask.tif`.

```python
import numpy as np
with np.load("field.npz", allow_pickle=False) as patch:
    print(patch["global_start_yx"], patch["selected"].sum())
    print(patch["march_xyz"][192,192], patch["august_nearest_yx"][192,192])
    print(patch["center"][192,192], patch["score"][192,192])
```

To add both August relative scores, set `AUG` to the extracted [August score package](INTEGRATION.md#read-the-two-august-scores-from-ordinary-files). The folders are interchangeable in argument order.

```bash
AUG="../PHerc0814-August"
python read_chart.py "$DIR/maps" --start 7232 5568 --size 1 1 \
  --coordinates "$DIR/restored" --reader-maps "$AUG/$ID/reader28" "$AUG/$ID/reader29" \
  --save paired.npz
```

This point selects August row 1853 and column 1426. The 28-plane and 29-plane scores are 20762 and 20216 in their stored 16-bit codes. The returned `reader28` and `reader29` arrays divide those codes by 65535. Their depth offsets are +4.681 and 0 µm along the flipped normal. They sample two different sets of planes.

For each axis the engine evaluates `(index + offset) × step` at native float32 precision. The nearest August pixel is `floor(20 × knot)`. Every one of the 453,377,993 live March positions on the six calibrated grids reaches a valid August score address in both phases. They map to 29,769,600 August addresses, each repeated 9, 12 or 16 times. Count multiplicity when comparing aggregates. The historical March archive uses the same address formula. It has 435,400 blank depth columns inside the projected geometry. These correspond to 6,631,017 nearest-neighbor views on the new grids. Pairing is by mesh knot. Local registration errors and distortion remain possible. [Per-surface counts](../evidence/addresses.json)

The reader checks the full compressed file digests, the transform, the model job identity and, when provided, the row completion receipt. It decompresses the tiles needed for the crop. A full-size read also verifies every decoded plane digest. These are consistency checks. Verify the distribution checksum separately before use.

## Open in Villa

With the [native Python reader and local catalog snapshot](INTEGRATION.md#add-a-temporary-villa-view), try

```bash
python reader_view.py "$DIR/maps" --chart --catalog metadata.json.gz \
  --restored "$DIR/restored" --start 2706 8404 --size 129 129 --round-trip
```

This crop crosses a mesh edge. Expect 13,937 supported points and zero with complete context. The helper adds a local image and same-grid companions without touching the source catalog or its labels. `attach_chart` and `read_chart_crop` default to locally complete context. The test command reads the broad image first to verify both selections, then serializes and checks the temporary view. Automatic VC3D menu discovery is a separate integration question.

## Regenerate a complete surface

These are large jobs. First test the [384-square render](RENDER.md#start-with-384--384) and [Canonical model](MAPS.md#fine-scan-and-canonical). Set `RENDER`, `VILLA` and `work/weights/canonical.ckpt` as there. Use a fresh directory for each segment. Inspect the download estimate before fetching the March CT. The historical stack used for the left pane is an additional download.

```bash
ID=20260225160055
OUT="work/chart-$ID"
python prepare.py "$ID" fine
python render.py "$ID" fine --fetch --cache work/cache --renderer "$RENDER" --output "$OUT/run"
python chart_geometry.py "$ID" --restored "$OUT/run/restored" --output "$OUT/geometry.npz"
python chart_scores.py "$ID" --stack "$OUT/run/stack.zarr" \
  --villa "$VILLA" --weights work/weights/canonical.ckpt --device cpu --output "$OUT/rows"
python chart_export.py "$ID" --rows "$OUT/rows" --geometry "$OUT/geometry.npz" --output "$OUT/maps"
python six_views.py --chart "$OUT/maps"
python archive_center.py "$ID" --cache work/history --fetch --output "$OUT/archive.npz"
python chart_view.py "$OUT/maps" --restored "$OUT/run/restored" \
  --archive "$OUT/archive.npz" --output "$OUT/Chart.html"
```

A complete CPU pass can take many hours. The supplied full maps use a single CUDA device, PyTorch 2.9.1+cu126, NumPy 2.5.5, deterministic float32, batch size one and TF32 disabled. For that route install the matching CUDA build of PyTorch and torchvision in place of the CPU wheels. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the process environment before starting Python and replace `--device cpu` with `--device cuda`. Host-side input checks, normalization and postprocessing are the same. The reference run used a separate resource governor to release the GPU when busy. No governor or special server is needed to use these scripts.

After interruption, repeat the same scoring command on the same device, software versions and source files. Keep one writer for the directory. Rows are committed only when complete. The scorer rechecks full-height decoded tiles, row inputs, support and recorded values. To change the input or engine use a new directory. Export requires all rows. Copy `maps/complete.json` with `maps/registration.json`. Only scoring supports this checkpoint restart. The renderer requires a new output directory.

## Interpret the numbers

- The model sees layers 23 through 84 inclusive of the 109-plane stack, after normal flipping. It clips intensities at 200, divides by 200, emits 64 × 64 logits, applies a sigmoid and interpolates to 256 × 256. The display derivative truncates 255 times the float score.
- Windows normally start every 128 pixels. The final start is flush with the far edge. This shorter step can give more than four contributors. Predictions are normalized by the sum of their separable Hann weights. The broader mask requires a complete mesh cell, some nonzero signal in the 62-plane input column and accumulated weight of at least 0.000001.
- Inspect the [depth interval](DEPTH.md#read-the-local-depth-interval) separately when using extra planes. The center at row 4213, column 1791 on `20260226123353` passes the model slab but loses local orientation before plane 96.
- Complete context requires full support in every overlapping window, including its zero-weight border, and no local orientation warning anywhere in those windows. The [orientation screen](../context.py) checks for a loss of orientation over the sampled depth at each surface pixel center. Code 1 flags the normal test, 2 the base cross product, 3 both and 4 an undefined case. Zero covers clear and absent sites. Use the other masks to distinguish them.
- [The earlier CPU comparison](MAPS.md#larger-runs) tested distances to the other available surfaces in selected areas on two charts. It has its own support policy. A locally complete window alone cannot rule out a neighboring sheet. Keep both tests distinct. All outputs are relative predictions. No cutoff has been validated against ink on these six surfaces.
