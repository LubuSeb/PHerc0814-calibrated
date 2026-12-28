# Find the right file in Villa

[Overview](../README.md) · [Full charts](CHARTS.md) · [Registered crops](MAPS.md) · [Object store](STORE.md) · [Asset table](../catalog-links.json) · [Local installation](HANDOFF.md)

To try the commands below, extract [one of the two small examples](DOWNLOADS.md#one-march-example) beside the source kit. Set `EX` to the resulting `PHerc0814-<id>-sample` directory. On Windows, replace shell variables with local paths and run each command on a single line.

## Read the two August scores from ordinary files

The four [preview dependencies](../requirements-preview.txt) suffice. Set `AUG` to the extracted `PHerc0814-August` folder or use the paths to your two [Reader V3 outputs](MAPS.md#coarse-scan-and-reader-v3). Run from the source kit.

```bash
ID=20260226123353
EX="../PHerc0814-$ID-sample"
AUG=../PHerc0814-August
python read_map.py "$EX/registered" --portable --start 128 130 --size 1 1 \
  --coordinates "$EX/restored" --reader-maps "$AUG/$ID/reader28" "$AUG/$ID/reader29" \
  --save pair.npz
```

The local row and column (128, 130) identify March (3200, 2306) and August (820, 590). The 28-plane code is **20304**. The 29-plane code is **19152**. The saved Reader values are the codes divided by 65535. Each comes from the nearest pixel on the August grid. The [model author](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/README.md#L139-L146) describes them as relative scores. A value of 0.8 does not imply an 80% chance of ink. Here is a portable check on this one point.

```python
import numpy as np
from coordinates import locate
with np.load("pair.npz", allow_pickle=False) as p:
    assert p["august_in_grid"].item()
    assert p["august_nearest_yx"][0,0].tolist() == [820,590]
    for phase in (28,29):
        print(phase, round(p[f"reader{phase}"].item()*65535))
    # Recompute the transfer from the original point even after reloading the NPZ.
    xyz = locate(p,"../PHerc0814-20260226123353-sample/restored")
    np.testing.assert_array_equal(xyz["march_xyz"],p["march_xyz"])
```

Both orders of the two folders work. The reader verifies both corrected meshes, the segment, model, input slab hashes, phase, registrations, file digests, decoded pixels and pinned support. It reads complete August TIFFs once. This checks internal consistency against the specified inputs. It cannot authenticate an arbitrary set of predictions someone re-packed with new checksums. Compare the distribution digests before using received files.

Always check `valid` or `conservative` before interpreting March scores. `august_in_grid` has its own meaning. A point may have scan coordinates without a supported prediction. The equivalent [object-store route](STORE.md) is useful for repeated rectangular access. It does not have to load four full TIFFs for each request.

## Trace the public originals

[The lookup table](../catalog-links.json) records 68 public entries for six segments. Each includes its full URL, data index in the recorded catalog, target and action. The segment number alone cannot select a unique asset.

| Key prefix | Original | Local candidate or action |
| --- | --- | --- |
| `march` | 20260309142202, plain TIFXYZ, 2.399 µm | Restore the pair and use `render.py … fine` for the full 109-plane stack. |
| `august-t2` | 20250804134230, revision 2, 9.362 µm | Restore the T2 mesh and use `coarse28` to match the archived 28-plane depth grid. |
| `august-legacy` | Earlier August registration | Keep the prior supersession to T2. Do not repair or reactivate these six meshes or stacks. |
| `may` | 20260521123630, five available charts | Preserve the separate meshes, stacks, maps and previews. Only comparison data are used. |

The `additional` section lists the separate `coarse` 29-plane control, both Reader runs, and the two partial, masked March Canonical outputs. Those earlier March runs cover selected regions of two segments. The separate [whole-chart exports](CHARTS.md) support all six surfaces with explicit local masks. The original catalog has no IDs for these new products. **Keep the full historical predictions and their previews.** No new layer needs to replace an annotation. No catalog edit is performed. The table links unmodified TIFXYZ data to the corrected metadata hash and local object UUID. Look up the corresponding decoded stack hash using `layers.json[segment][renderer]`. For a dashboard or importer keep the original file names under a new versioned directory, use explicit references to the corrected surface and record plane count, phase, orientation and masks.

To check the public metadata without fetching any CT, obtain the [catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) as a local file. The snapshot retrieved on 27 December 2026 had SHA-256 `fd5fbd617deed44d90fd9c48b30e5ff6f3a5b28ed29e1fa02d20ecb1c124c676`, 20,224,518 compressed bytes. The local verification script uses the standard library. Allow space in memory to expand and parse the full JSON.

```bash
python check_catalog.py metadata.json.gz
```

A plain JSON file works too. Check the reported paths if assets have been added or superseded. The tool compares the four listed artifact types. It only validates raw array indices on an identical snapshot. It cannot detect replacement bytes at a constant URL. The pinned source checks in `restore.py` and `render.py` protect their own inputs separately. The [pinned discovery code](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/catalog.cpp#L620-L630) can keep the first transformed mesh at a target, while the [image lookup](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/catalog.cpp#L963-L978) can favor downsampled previews. Resolve the exact asset. Retain the old URL for historical references and test both ordinary and superseded selections before any migration.

## Add a temporary Villa view

To check the underlying surface volume in the same reader, follow [the three-stack example](DEPTH.md#open-a-depth-stack-in-the-villa-reader). The 109, 28 and 29-plane products have distinct IDs. A registered score is a separate image on its own supported grid.

For a complete March chart, use [the `--chart` command](CHARTS.md#open-in-villa) with `maps/` and an explicit crop. The commands below use the smaller `registered/` bundles.

Use the [native reader build](STORE.md#fine-raster-crops) and the catalog file above. The overlay needs the registered rasters and the corrected fine mesh. No CT download is required. The sidecar contains the exact raster transform, including the example offset.

```bash
python reader_view.py "$EX/registered" --restored "$EX/restored" \
  --catalog metadata.json.gz --start 0 0 --size 384 384 --round-trip
```

For an example you built with [the model steps](MAPS.md), keep `DIR` and `RUN` from that run. Use the same command for a full map you built. The defaults select a scored 128 × 128 area. An origin of (0, 0) on a full surface can fall outside the mesh.

```bash
python reader_view.py "$DIR/registered" --restored "$RUN/restored" \
  --catalog metadata.json.gz --round-trip
```

For a downloaded March chart, use [the complete chart instructions](CHARTS.md#open-in-villa). The chart archive contains the maps and its own copy of the restored geometry.

To keep using the result in Python, retain the returned view. This small example uses the packaged 384 × 384 crop.

```python
from vc_reader import load
from reader_view import attach, read, verify
s = load("metadata.json.gz",use_cache=False).samples["PHerc0814"]
root = "../PHerc0814-20260226123353-sample/"
view, key, crop = attach(s, root+"registered", root+"restored", (0,0), (384,384))
verify(view,key,crop)
r = read(view,key,(128,130),(1,1))
print(r["selected"], r["probability"])
```

`attach` returns a new in-memory scroll view with one scalar image and four same-grid companions. `read` returns NaN for omitted scores, keeps supported zeroes and uses the conservative mask by default. Choose `conservative=False` for the wider mask. The source rasters stay on disk. A serialized view can refer to local paths. Reattach after moving a folder. Treat the files as immutable during use. The original scroll and the label collection stay unchanged. This exercise covers the Python reader. [VC3D chooses its overlays separately](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/overlays/InkDetectionOverlayController.cpp#L399-L443).

## Inspect the same input with Ink SDK

Use a separate environment for this optional check. The tested [Ink SDK revision](https://github.com/LimeGS/ink-sdk/tree/74a821703246a1433b191b881da77c33d8343b38) was 74a8217. The verifier takes a 384 × 384 example and requires no model weights.

```bash
python -m pip install "ink-sdk @ https://github.com/LimeGS/ink-sdk/archive/74a821703246a1433b191b881da77c33d8343b38.tar.gz"
python check_ink_sdk.py "$EX"
```

For a locally scored example, run `python check_ink_sdk.py "$DIR"` with the parent containing both `run/` and `tiles/`. The command compares all decoded level-zero values with the render proof and checks the four scoring windows. It refuses full surfaces. Use the ordinary `check_example.py` check in the kit environment for the full pyramid and the assembled predictions.

Both examples entered the SDK at native scale. All 32,145,408 uint8 values, 18 blocks, eight 62-plane windows, their support masks and two off-center crops agreed with the recorded input. The adapter reports a crop origin relative to its stack. Add the stack origin from `verified.json` in row, column order. For example, (73, 43) on the 123353 example becomes (3145, 2219) on its full canvas.

Do not infer model parity. The [SDK profile](https://github.com/LimeGS/ink-sdk/blob/74a821703246a1433b191b881da77c33d8343b38/src/ink_sdk/profiles/canonical-2um.toml) divides by 255, while the [Villa recipe](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/ink-detection/optimized_inference/inference.py#L283-L290) clips at 200 and divides by 200. Window eligibility can also differ. The tested [SDK implementation](https://github.com/LimeGS/ink-sdk/blob/74a821703246a1433b191b881da77c33d8343b38/src/ink_sdk/prepare.py#L215-L270) can materialize a full level before cropping. Use the small examples first.

### Which side is up?

The calibrated stacks here use `--flip-normals` with linear surface interpolation. The August layer-order check on the original six T2 canvases favored the flipped direction. A [separate comparison on March data](RENDER.md#compare-with-the-archived-march-layers) compared ten fields across all six segments and favored this order in each. These comparisons concern the archival convention. [Ink SDK #80](https://github.com/LimeGS/ink-sdk/issues/80) illustrates the risk of choosing an ink face from a model profile alone. The SDK mesh heuristic was inconclusive on two of these twelve corrected surfaces. Do not infer the ink-bearing side from the order check or silently flip a stored prediction.

Two distinct tests are useful. To reproduce [Villa Reader V3](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L205-L264), select the 17 layers first. `--direction both` uses indices 6 through 22 and 22 through 6, even in the 28-plane August stack. Both stay centered at index 14 (+4.681 µm there). Reversing all 28 layers before selection would give 21 through 5, centered at index 13 (−4.681 µm). Keep both `.roi.json` sidecars with their TIFFs. They contain the parent shape, ROI, direction and actual layer indices.

The March diagnostic in [historical_depth.py](../historical_depth.py) asks how a reversal of the **stored stack** changes correspondence. For that physical check reverse all 109 archived layers before selecting indices 23 through 84. This gives original indices 85 through 24. Reversing just the model input would give 84 through 23. The two comparisons differ by one plane.
