# Can another program use the repair?

[Overview](../README.md) · [Comparison data](../evidence/bridge.json) · [Stack reader](DEPTH.md) · [Source and credits](../NOTICE.md)

[Scan-bridge](https://github.com/Tyleresch/scan-bridge/tree/905cedad15d5da4b8fe1e33d23d266efceb9abbb) compares model outputs at the same physical location in two reconstructions. Its [published table](https://github.com/Tyleresch/scan-bridge/blob/905cedad15d5da4b8fe1e33d23d266efceb9abbb/evidence/data/ink.json) has a place for 13 of 19 PHerc0814 segments. The six skipped entries are exactly the six T2 surfaces repaired here.

We repeated the original choices, changed only `scale` on those six meshes and got **18 of 19 placements**. Five additional fields completed all three model runs. The sixth mesh became geometrically usable but failed a separate test on a historical prediction. There is substantial overlap with an earlier field in one case. Each count refers to a particular workflow position.

If the original reference gives no placement, the [local March reference comparison](KEYS.md) tests the new predictions under the same rule. It also compares old and new predictions at fixed positions. Use the original reference when repeating an old result.

## One small check

Use the [preview environment](../requirements-preview.txt) from the root of this kit. Use a short path such as `C:/vc/in` on Windows.

```bash
python check_bridge.py --cache in --fetch --output places.json
python check_bridge.py --cache in
```

The first command needs 6,774,011 bytes from the public bucket with an empty cache. It uses the actual [repair code](../restore.py), verifies the XYZ bytes and compares both scales. The second runs offline. Neither needs CT, weights or a GPU. Expect five coordinates and one explicit miss.

The [original selector](https://github.com/Tyleresch/scan-bridge/blob/905cedad15d5da4b8fe1e33d23d266efceb9abbb/evidence/ink.py#L163-L205) needs a square of valid knots spanning 384 pixels. At the old scale that means 76 knots on each axis. None of the six grids contains such a square. The corrected step is 20 pixels per knot, giving 21 knots on each axis. The March prediction TIFF has exactly 20 pixels per interval in this convention. The key lookup now reduces to integer cropping. The independent small check uses that identity and counts the reference pixels directly.

With the original segment name, seed and ordering, Scan-bridge tests at most 200 shuffled origins. At least 7,373 of 147,456 prediction pixels must exceed 0.5. “Pass” below counts all origins satisfying both tests, including any outside the first 200. Windows overlap heavily.

| Segment | Whole origins | Pass | First success | Start, row then column |
| --- | ---: | ---: | ---: | --- |
| 20250928235954 | 7,894 | 803 | 6 | 1180, 1080 |
| 20260225160055 | 4,554 | 0 | — | No match |
| 20260226110425 | 7,681 | 1,343 | 2 | 780, 740 |
| 20260226113324 | 7,919 | 678 | 10 | 1260, 520 |
| 20260226121302 | 8,015 | 1,254 | 1 | 640, 860 |
| 20260226123353 | 7,820 | 503 | 1 | 760, 3320 |

On `20260225160055` only 1,004 pixels in the entire old prediction exceed 0.5. The strongest whole window has 468. No seed can fix that. We kept the published threshold.

A deliberately wrong spacing can also admit the same five segments. This check answers whether the workflow can run. For physical spacing use [the CT measurements](RENDER.md#why-use-the-same-nominal-spacing).

## Original-code replay

Get a local checkout of [Scan-bridge at 905ceda](https://github.com/Tyleresch/scan-bridge/tree/905cedad15d5da4b8fe1e33d23d266efceb9abbb). The following commands assume it lives in `../scan-bridge`. The optional runner verifies the source bytes and imports the verified subset in a temporary directory. It supplies the same pinned mesh and reference filenames that the original live listing selected. It does not query today's listing or change the checkout.

```bash
git clone --no-checkout https://github.com/Tyleresch/scan-bridge.git ../scan-bridge
git -C ../scan-bridge checkout --detach 905cedad15d5da4b8fe1e33d23d266efceb9abbb
python replay_bridge.py --upstream ../scan-bridge --cache in --output original.json
```

The last command reuses the first check's six cached pairs and TIFFs. For **one direct CPU case**, add the model and codec dependencies. An empty cache needs 73,080,040 bytes for this case on the tested versions. Allow several minutes. Use `--output` with a fresh name each time.

```bash
python -m pip install onnxruntime==1.32.0 vc-delta3d==0.3.2 numcodecs==0.18.0
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260226110425 --direct --fetch --output direct.json
```

For the practical exchange test, put [the August stack](DEPTH.md) `PHerc0814-20260226110425-depth28.zip` in `Depth`. Read it directly, then run both sources side by side. These commands reuse the cached model. They need no further downloads after the direct run.

```bash
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260226110425 --depth Depth --output stack.json
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260226110425 --direct --depth Depth --output paired.json
```

For `20260226110425` the correlation of the two August predictions was 0.99947 on the central 320 square. Their mean absolute difference was 0.00177 across the entire 384 square, with 166 pixels crossing 0.5. We repeated this case from an empty input cache and then with network requests blocked. The three direct prediction hashes and the stack prediction hash all matched across the two runs on the same PC. Model floating point can vary by machine.

### Carry the meshes and reopen them

Use the same pinned checkout. These commands start with the six **repaired** pairs. Point `--restored` at `PHerc0814-Start/meshes` from the small download, or at `calibrated` from `python restore.py all calibrated --fetch`. The geometric check needs only the preview dependencies, a local checkout, and the meshes.

```bash
python carry_surfaces.py --upstream ../scan-bridge --restored PHerc0814-Start/meshes --out december --report exported.json
python carry_surfaces.py --upstream ../scan-bridge --restored PHerc0814-Start/meshes --verify december
```

The wrapper checks the original XYZ and repaired metadata hashes, stages only the six August T2 inputs, then runs the upstream `python -m scan_bridge carry` command in a clean working directory. It names the transform explicitly and uses the default direction from August into December. Use a new destination. **Never pass a folder of mixed March and August meshes directly to `carry`.** The upstream program applies one transform to all immediate surface folders. A March point uses a different coordinate system. If rerunning the author's own bulk measurement command, also start with a fresh result file. It skips records it has already processed, including skipped placements.

With the [published transform](https://github.com/Tyleresch/scan-bridge/blob/905cedad15d5da4b8fe1e33d23d266efceb9abbb/transforms/PHerc0814/20261223201937-to-20250804134230/transform.json) the small change in linear scale falls below the upstream 1% threshold. Both axes keep 20 pixels per interval. We reopened all six exports on Windows and Linux, including cross-platform reads. All **76,419 live knots** survived. Every stored XYZ value matched the independently solved coordinates rounded to float32. The maximum absolute error on mapping back to August was **0.000244 voxel**. This measures serialization and transform arithmetic. It says nothing about the fit to real tissue. [Per-mesh checks](../evidence/carried.json).

With the dependencies and `in` cache from the direct run above, compare an actual file-based CT read with the in-memory transform. Add `--fetch` if that cache is incomplete.

```bash
python replay_bridge.py --upstream ../scan-bridge --segment 20260226110425 --cache in --direct --reopened december --output reopened.json
```

On this field, saving the surface before sampling the December volume changed **3,130 of 2,506,752** CT values by one gray level. The model's two outputs differed by 0.00182 on average and by up to 0.02236. At 0.5 there were 255 threshold changes out of 147,456 scores. The earlier substitution compared two ways to obtain the **August** model inputs. This test instead isolates float32 storage of the carried **December** coordinates.

Across **nine distinct fields**, 30,182 of 22,560,768 December CT values changed after reopening the coordinates. Every change was one gray level. The mean absolute change in Reader score was 0.00224, the maximum 0.03252. Of 1,327,104 values, 3,240 crossed 0.5. Correlation between direct and reopened scores on the central 320 × 320 stayed above 0.997 in every field. This compares two representations of the same geometry. The effect matters if a single score is close to a threshold.

To repeat all nine cases, omit `--segment`. Run once with the historical activity gate and once with `--geometry`, writing to separate files. The two origins occurring in both lists gave identical CT and score hashes. Count them only once. The historical miss has no field until the geometry run.

### Other options and resources

- Omit `--segment` for the six surfaces. Direct inference requires about 232 MiB cold, or about 286 MiB for `--geometry --direct`, excluding the checkout, Python environment and local ZIPs. Cache reuse depends on request boundaries. Processing the 28-plane ZIPs alone needs about 42.4 MiB of separate public inputs, including the model.
- `--segment 20250925161630 --direct` repeats our fixed unaffected control. The reference TIFF expands to 1.38 GiB.
- `--all-19` repeats the original and updated placements and the overlap calculation. This is a separate selection-only run. It needs approximately 1,023 MiB of compressed inputs and the largest single TIFF expands to 3.94 GiB. Allow ample RAM. Start with the small check on constrained computers.
- Add `--fetch` to allow missing public inputs. Omit it for an offline run. CT data comes from two pinned level-zero, sharded, 8-bit `vc-delta3d` volumes. The reader checks the shard indices and all requested decoded CT block hashes before inference.
- `--geometry` additionally takes the first complete window in the same seeded order, regardless of prediction. This exploratory check includes the sixth surface. The original activity-based selection is retained in the report.

## What the model did

The older volume is the August 2025 reconstruction `20250804134230`. The newer volume is `20261223201937` from December 2026. **Both come from the same acquisition.** The third condition applies Scan-bridge's own inverse affine transform. The answer key is a different model's historical March prediction. It is also used to choose the field. No ink annotation is involved.

We used the original `ink.three` with the pinned [Reader V3 int8 export](https://huggingface.co/archie-fox/vesuvius-lite-onnx/tree/847cdde3d6b8b36353a7a3e53da6b6a49c92d625). Entries are Pearson correlations with that key after trimming 32 pixels at each edge. None were constant. The unaffected control matched its three published values to four decimal places.

| Segment | August | December, unchanged coordinates | December, transferred |
| --- | ---: | ---: | ---: |
| 20250925161630 (control) | 0.3668 | 0.0983 | 0.3939 |
| 20250928235954 | −0.2282 | 0.1358 | −0.1411 |
| 20260225160055 | — | — | — |
| 20260226110425 | 0.3378 | −0.3224 | −0.1248 |
| 20260226113324 | −0.1384 | −0.2627 | −0.0108 |
| 20260226121302 | 0.6504 | 0.1991 | 0.6209 |
| 20260226123353 | 0.3310 | −0.0142 | 0.7129 |

Transfer improved agreement with the historical key in four of the five recovered cases. Three transferred correlations remained negative. The median for the five went from −0.0142 to −0.0108. Of the 102,400 scored positions on `20250928235954`, 94,256 lie within two August voxels of the previously evaluated `20250925182632` field. Omitting that overlapping window gives medians of −0.1385 and 0.3051 over the other four. The complete result includes it.

For context, appending our five four-decimal rows to the 13 published rows gives a transferred median of 0.5676 instead of 0.5716. Only the reserved control was rerun among those 13.

## Check without the activity gate

This check was specified after seeing the first unfavorable result. It asks a different question. Does the December reconstruction resemble the August reconstruction at the corresponding field? Here the reference is the August output of the same model. The six origins come from geometry alone. The last two also occur in the previous table.

| Segment | First whole origin | Unchanged vs August | Transferred vs August |
| --- | --- | ---: | ---: |
| 20250928235954 | 740, 1240 | 0.1190 | 0.0310 |
| 20260225160055 | 1180, 1680 | −0.1053 | 0.8851 |
| 20260226110425 | 260, 2720 | 0.2467 | 0.9691 |
| 20260226113324 | 1380, 580 | 0.2849 | 0.8698 |
| 20260226121302 | 640, 860 | 0.4734 | 0.9624 |
| 20260226123353 | 760, 3320 | 0.0747 | 0.7314 |

The median correlation rose from 0.183 to 0.877. One field worsened. Across the same 17 layers of CT, central correlations improved on all six, with medians of 0.019 and 0.938. These are consistency checks on Scan-bridge's transfer, with related data and possible training overlap. They cannot establish better ink detection, newly read letters or a new registration method.

## Reusing the 28-plane stacks

Use the zero-based half-open slice `[5:22]` in this workflow. The flipped 28-plane stack puts the mesh at 13.5. The 17 upstream offsets run from −8.5 to +7.5 voxels. The [normal exported Reader scores](MAPS.md) use `[6:23]`, shifted by one voxel. Keep the two calculations separate.

Across the nine distinct fields, 22,495,217 of 22,560,768 CT bytes from the packaged stacks matched direct sampling exactly. The other 65,551 differed by one gray level. Over central windows, using the intended planes gave mean absolute error 0.00288. Using the exporter's other phase gave 21.34 on the same 0–255 scale.

Feeding the intended planes to Scan-bridge's Reader produced a mean absolute output change of 0.00214, a maximum of 0.0296 and 2,725 threshold changes at 0.5 across 1,327,104 pixels. These are pooled comparisons of related windows. Treat the two routes as close numerical alternatives. They can disagree at individual pixels.

See the [nine records, hashes, software and both selection summaries](../evidence/bridge.json). The [compact input list](../bridge-keys.json) and [full CT replay plan](../bridge-replay.json) pin the external files used by the respective scripts.
