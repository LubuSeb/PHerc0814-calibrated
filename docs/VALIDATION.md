# Which claims survive the controls?

**The durable result is calibrated CT sampling.** The same XYZ meshes can produce one sample per nominal scan voxel on the chart. The fresh samples follow the raw scan more closely than resized historical stacks. Fine texture also agrees better on average with a second acquisition after a small, independently estimated translation. This is a useful input for inspection and future models. The existing model comparisons give mixed results.

| Question | Strongest check | What remains uncertain |
| --- | --- | --- |
| Did the surface move? | [Restore](../restore.py) pins each mesh and changes one metadata value. XYZ bytes stay the same. | The original chart may have defects. Local stretching and sheet identity are outside this test. |
| Did the stack land on the CT? | [Direct trilinear probes and full-array checks](RENDER.md). [Archived depth traces](ORDER.md) compare both directions. | Only sampled points have a direct physical check. Matching the original order does not identify the ink-bearing face. |
| Is the extra detail useful? | [A second scan](TWO-SCANS.md) and [a patch placement test](LOCATIONS.md), including losses. | Results depend on alignment, frequency band and location. A better match across a patch can make the spot under the cursor worse. |
| Do the score maps agree? | [Other charts](#match-other-charts-by-geometry) and [the same model on the enlarged archive](#the-same-model-on-the-enlarged-archive). | Both are predictions. Training and reference data can overlap. |
| Can we measure ink accuracy on the repaired patches? | [Check against available supervision](#look-for-annotations). | None of the tested matches has a usable human label. No letter or improvement in ink accuracy is claimed. |

## Look for annotations

The six March surfaces in this release had no matched ink-label raster on their own grids in the checked snapshot. A different surface, `20260226000000-46527_2um_try2`, has September 18 annotations on the March CT. We tried transferring locations from `20250928235954` using geometry alone. We used the republished 8520 × 13820 canvas as supplied. We did not apply its earlier translation a second time.

The held set had 128 matching pixels, the full accepted set 433. A more permissive geometric screen gave 14,703 distinct pixels in total. **Zero** of the 14,703 fell inside supervision. The three counts overlap. A zero outside supervision gives no information about ink. [Coverage receipt](../evidence/label-coverage.json) · [Vesuvius label guidance](https://scrollprize.org/tutorial5).

## A different chart with ink annotations

**This is a test of model sensitivity.** Segment `20260226000000-46527_2um_try2` has the correct nominal spacing. It is separate from the six repaired surfaces. The [training code](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/deprecated/ink-detection/train_resnet3d_3d_decoder.py#L200-L207) names this chart, and an evaluation mask cannot rule out training overlap. The released label workflow also used model information. Treat these numbers as conditional on this detector, chart, registration and annotation set.

We used identical XYZ from the March scan. The same Villa build rendered a native 2.399 µm grid and a deliberately coarser one with 9.362 µm in-plane steps. The only mesh edit for that comparison was multiplying `scale` by 9.362 / 2.399. The two canvases have 8520 × 13820 and 2183 × 3541 sites. Both have 109 layers at the original 2.399 µm depth increment. The coarser grid was transformed back by matching the rounded canvases through the common mesh coordinates. All comparisons used Canonical, the same global 256-pixel windows, four contributors per output core, the same Hann blend, and the original published label canvas without a second offset.

The prediction record for the first eleven conditions covers 1,100 windows. It was fixed before opening the ink values in the evaluation areas. The 77 output cores of 128 × 128 all have validation and supervision across each 384 × 384 input footprint. The 55 primary cores require that coverage across a centered 512 × 512 square. The main comparison was direct rendering versus cubic enlargement at zero shift. Positives account for 436,976 of 901,120 scored pixels. Average precision (AP) groups equal scores. AUROC assigns ties half credit.

| Input on the primary cores | AP | AUROC |
| --- | ---: | ---: |
| Direct native render | 0.7880 | 0.8364 |
| Coarser render, cubic spline | 0.7568 | 0.8290 |
| Coarser render, bilinear | 0.8294 | 0.8537 |
| Coarser render, Keys cubic | 0.7826 | 0.8372 |
| Coarser render, Lanczos-4 | 0.7537 | 0.8233 |
| Published native-pitch stack | 0.8041 | 0.8457 |
| Native render, Gaussian smoothing, digital reduction and cubic enlargement | 0.8498 | 0.8685 |
| Later check, native render with Gaussian smoothing alone | 0.8356 | 0.8630 |

The direct-minus-cubic AP difference is +0.0312 pooled. It remains positive when each of the eight 512-pixel origin groups is omitted in turn (+0.0231 to +0.0520). It drops to +0.0180 on the broad set. Only 32 primary cores contain both classes. Direct rendering wins in 18, and **the mean per-core change is −0.0024**. In the six-core check with disjoint 448-pixel contexts, cubic wins the pooled comparison (0.9954 vs 0.9933), and only two cores contain both classes. Windows in the other checks share inputs. The large pixel counts do not give independent trials.

Smoothing alone was checked **after** seeing the first results. We applied a Gaussian to each plane with σ = 1.88608 pixels and radius 8, then rounded to bytes. It improves AP over the direct render in 21 of the 32 mixed cores. Bilinear enlargement and the stored native stack also beat the direct render on pooled AP. Preserving fine CT detail and increasing an existing detector's scores are separate objectives. No model or distributed CT stack was retuned on these labels.

A [seven-surface follow-up](FOLLOWUP.md) fixes the detector and tests input smoothing on PHerc0139 and PHerc1667. It reports each chart, the two scroll means, missing comparisons and reversals. These are separate surfaces from the PHerc0814 repair.

### Recompute the annotation comparison

Extract `PHerc0814-Sampling.zip` beside the kit. From the kit directory use the [preview dependencies](../requirements-preview.txt).

```bash
python sampling_control.py ../PHerc0814-Sampling --cache cache --fetch --save sampling.json
```

This obtains the pinned [September 18 annotations](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/segments/20260226000000-46527_2um_try2/ink-labels/2.399um-volume-20260309142202/20260918/inklabels.zarr/zarr.json), validation and supervision rasters (nine files, about 79 KiB). Omit `--fetch` for a populated cache. The program validates the released score arrays and masks and checks the full numerical report, including both reversal conventions, one-pixel shifts, per-group omissions, partial-context counts, descriptive threshold counts and the later smoothing check. It recomputes the statistics from saved predictions. It runs no model.

## Match other charts by geometry

The reference is the published Canonical prediction on another PHerc0814 chart. Before scoring, we considered 13 March charts with nominal 20-voxel spacing between knots. Seven contributed to the held comparison. XYZ matching used the 2.399 µm volume frame. We did not search for an offset using either map.

1. Cast the local surface normal into bilinear cells of the other chart. Require one intersection within ±32 scan voxels, a distance no larger than four, absolute normal cosine at least 0.95 and a reciprocal projection within three voxels. Reject distorted neighborhoods, excessive sensitivity to the choice of diagonal or a plausible competing layer. Keep a single control at each parent position.
2. Check 10 × 10 denser candidate centers per accepted half-knot parent. Repeat the checks, retain local consistency in four axial neighbors and require the mapped row and column steps to stay within 25% of the measured surface step. Sample the other chart’s prediction bilinearly at `20 × knot − 0.5` in row and column. The controls were fixed before this comparison with model outputs.
3. For the primary Reader test, reserve alternate 1280-voxel cubes in XYZ. Even sums of cube indices are development and odd sums are held. Both points must stay at least 160 scan voxels from every face of the same cube. This leaves 1,051,285 held positions in 46 spatial cubes. Twenty-five of those cubes contain positions from multiple surfaces. No reference interpolation pixels are shared across this split. Overlapping model inputs remain possible. Adjacent positions and model inputs are strongly correlated. There is no independent-pixel confidence interval.

This is a geometry split on one scroll. Reader V3 has seen PHerc0814. Some controls are present in training lists. The related control `20250928235953` supplies 466,197 held positions (44.3%) on four surfaces, including 171,540 of 227,379 on `20250928235954`. The `excluding_sibling` check removes this control from every surface. [Training overlap checks](https://github.com/LimeGS/ink-sdk/blob/74a821703246a1433b191b881da77c33d8343b38/src/ink_sdk/training_overlap.py#L379-L405).

### Recompute the prediction comparisons

Unpack the optional `PHerc0814-Scores.zip`. From the source kit directory, with the [preview dependencies](../requirements-preview.txt) installed, use new report names.

```bash
python recalculate.py PATH/PHerc0814-Scores --output scores.json
python reader_subsets.py PATH/PHerc0814-Scores --output regions.json
```

These commands verify the saved score pairs and recalculate the statistics. To generate model outputs from stacks, see [Predictions and masks](MAPS.md). The optional tables support a replay of the arithmetic without the models or a new geometry search. [Segment results](../evidence/controls.json) · [Spatial omissions](../evidence/reader-subsets.json) · [Control IDs, locations and spatial offsets](../evidence/matched-context.json) · [Source map and mesh links with hashes](../evidence/matched-files.json).

**Coordinate key.** In both sets of tables, `yx` is integer row, column at 20 pixels per knot on the original March chart. The fine tables also contain `xy`. Despite its name, it stores **row, column** in floating point within the 1024-square crop. Add `crop_origin` from the linked context file to get global March chart coordinates at the new pitch. The zero-based `control` index in the Reader tables refers to `control_ids` in that file. All 138,783 fine points are a subset of the held Reader matches. Do not add these counts.

We report the average of six within-segment Spearman correlations, giving every segment equal weight. Ties use average rank. For AUROC and average precision, only the **reference** is cut at 0.5. We also count intersections where both scores reach 0.5. These are agreements with an operating point of another model. A high correlation can coexist with no such intersections.

## August Reader versus the four-layer workaround

The [issue reporter](https://github.com/ScrollPrize/villa/issues/3153) already showed that the old March stack can be useful. Its in-plane sampling is close to 9.362 µm. Averaging four adjacent depth samples gives almost isotropic inputs. We used March indices `[21,89)` in 17 groups of four, rounded to the nearest byte with ties to even. The resulting March centers are 9.596 µm apart, with the middle bin at +1.1995 µm in stored-depth order. For the August scan we used indices `[6,23)` in the centered 29-plane render. The same indices on 28 planes move the center by +4.681 µm. The primary comparison averaged the **forward predictions from the centered 29-plane August render and four-plane March shortcut**, then compared that mean with the shortcut alone.

The [author’s example](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/README.md#L134-L142) writes separate forward and reversed TIFFs when `--direction both` is selected. Our comparison fixes one direction before scoring. The `native-rev` and `pooled-rev` rows reverse the same 17 model input planes as a sensitivity check. We did not combine opposite directions or choose the better direction from the scores.

| Segment | Held positions | August | Four at a time | Equal mean |
| --- | ---: | ---: | ---: | ---: |
| 20250928235954 | 227,379 | 0.2877 | 0.3147 | 0.3345 |
| 20260225160055 | 5,731 | −0.1622 | 0.0919 | 0.0279 |
| 20260226110425 | 206,114 | 0.3958 | 0.4234 | 0.4278 |
| 20260226113324 | 258,119 | 0.5764 | 0.5868 | 0.6104 |
| 20260226121302 | 312,976 | 0.5019 | 0.4357 | 0.4763 |
| 20260226123353 | 40,966 | 0.3066 | 0.4582 | 0.4250 |
| **Mean** | **1,051,285 total** | **0.3177** | **0.3851** | **0.3836** |

**The equal mean did not improve the primary metric.** It won on four segments, but lost more on the other two. Omitting its best segment, `20260226121302`, put the mean 0.0099 below the shortcut. Joining all positions into one large sample would favor the mean (0.5335 vs 0.5108) because larger segments and differences between segments carry more weight. That was not the chosen measure.

Omitting one complete XYZ cube across all charts at a time gave only 9 positive differences out of 46. The range was −0.0058 to +0.0009. Requiring a single owner per cube gave −0.0169, retaining one parent per 32-voxel bin gave −0.0017 and removing the related control `20250928235953` gave −0.0050. Requiring absolute normal displacement and both diagonal spreads to stay within two voxels favored the mean by 0.0087. The **August-only** result lagged the shortcut in all 46 omissions.

| Input or combination | Rank correlation | AUROC | Average precision |
| --- | ---: | ---: | ---: |
| Reader on published August T2 | −0.0417 | 0.5054 | 0.1936 |
| Published score on the target March chart | 0.0207 | 0.4343 | 0.1313 |
| Centered August render | 0.3177 | 0.7699 | 0.4892 |
| August at the original 28-plane phase | 0.3321 | 0.7843 | 0.4440 |
| Four March planes at a time | 0.3851 | 0.8498 | 0.5236 |
| Equal mean | 0.3836 | 0.8424 | 0.5264 |
| March, depth bins weighted by physical overlap | 0.3912 | 0.8469 | 0.5211 |
| March CT pyramid level 2 resampled at the August pitch | 0.3265 | 0.8176 | 0.4801 |
| Centered August, depth reversed | 0.0671 | 0.5334 | 0.1352 |
| Interrupted run with mixed August depths | 0.1889 | 0.6048 | 0.2208 |

Two controls check the procedure. On the common 1,049,355-position inset, the equal mean scored 0.3838. Moving its lookup in either axis by ±30 Reader pixels gave 0.2414 to 0.3435. At ±96 pixels it gave 0.0839 to 0.1503. We also compared CPU logits with the upstream Reader model on one seeded random input and one real 17 × 384 × 384 input. Both agreed exactly. This covers the two model calls only.

The interrupted row comes from a deliberately interrupted render resumed with the opposite normal sign on an unmodified renderer. It illustrates how a good-looking center slice can conceal incompatible model inputs. We have no evidence the published stacks had that failure.

## March Canonical on six matched panels

We chose one 1024 × 1024 panel per chart by the number of accepted held positions in the central 768 × 768 area. Counts below cover matched positions in the interior. This diagnostic deliberately favors regions with dense overlap. It does not evaluate the separate regions chosen for the two large prediction maps.

| Segment | Matched | New CT | Cubic enlargement | Both above or at 0.5, new vs reference |
| --- | ---: | ---: | ---: | ---: |
| 20250928235954 | 26,797 | 0.7635 | 0.6959 | 0 |
| 20260225160055 | 3,014 | 0.7774 | 0.4780 | 0 |
| 20260226110425 | 23,774 | 0.6507 | 0.5784 | 938 |
| 20260226113324 | 36,342 | 0.8146 | 0.7895 | 2,783 |
| 20260226121302 | 30,986 | 0.8207 | 0.8467 | 4,461 |
| 20260226123353 | 17,870 | 0.3999 | 0.5971 | 0 |
| **Mean rank correlation** | **138,783 total** | **0.7045** | **0.6643** | |

On six supported 200 × 200 archive replays, CPU Canonical agreed with the published map at Pearson correlations of 0.9782 to 0.9996 and mean absolute differences of 0.00189 to 0.00196. The fresh input beat running the same network directly on the old small stack (mean −0.0259). **Cubic enlargement is a stronger comparison.** The new render's advantage over cubic reversed after dropping the 3,014-point panel (−0.0117). Requiring complete contributing windows in every replay left 65,239 points on five segments and favored enlargement (0.6054 vs 0.5938). That restriction removes the same 3,014-point panel, so these two checks are related. With clean inputs on all matched-size replays and a valid output on the original small stack, 138,332 points remained and the new render led 0.7053 to 0.6536.

Against the same thresholded reference, mean average precision was 0.6038 vs 0.6003 and mean AUROC was **lower** at 0.8684 vs 0.9614. On `20260225160055` the reference had 138 positives and the corrected scores never reached 0.5. On `20260226123353` there were 540 reference and 228 corrected positives, with zero in common. Both cases argue against using score agreement to claim ink detection.

## The same model on the enlarged archive

If we already have a stack, does resampling the original CT change which areas a model highlights? We compared March Canonical scores with the centered 29-plane August Reader run on the [two areas below](#which-areas-are-available). August is a separate acquisition. Both sides are predictions.

We reran all **3,257** CPU model windows with identical global starts, weights, order, support rules and blending. This time the input was the original 109-plane March stack enlarged to the corrected grid. For each 128-square input tile we mapped the parent coordinates through the restored float32 scale, used 20 archive pixels per mesh step and subtracted a half pixel. We applied a mirror-prefiltered cubic B-spline with 18 source pixels of margin, compensated positive archival intensities by 0.5 for historical truncation, rounded to the nearest byte with ties to even and retained the nearest support. Holes stayed holes.

Each row below compares means over the same 16 × 16 August cells, about 150 µm on a side in the flat chart. The March means weight intersecting pixels by fractional area. The primary metric is Spearman correlation with the August scores across the conservative cells on each chart. We specified that comparison after seeing the earlier results against the historical preview and before computing the enlarged-stack scores. Higher means closer rank agreement. Columns for **top tenth** count how often both methods put the same cell in the highest tenth. No ties split these cutoffs.

| Segment | Cells | Fresh | Enlarged | Fresh top tenth | Enlarged top tenth |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20260225160055 | 4,641 | 0.43961 | 0.41890 | 200 of 465 | 195 of 465 |
| 20260226123353 | 2,593 | 0.30295 | 0.27794 | 67 of 260 | 68 of 260 |

The gain in rank agreement survived omitting any one 256- or 512-pixel region, a one-pixel shift in each cardinal direction, and using the other August depth convention. Filtering for support in common removed no additional cells. Requiring intact input context in every contributing window left 4,564 and 2,499 cells. Their fresh and enlarged correlations were 0.44029 versus 0.42037 and 0.29448 versus 0.26471. There were 34 and 48 enlarged input windows with gaps.

**Local results were mixed.** Fresh scored higher in 24 of 37 and 14 of 43 individual 256-pixel regions containing at least eight cells. On the second chart the Pearson correlation dropped from 0.34485 to 0.32187, and the rank gain against reversed August depth was larger than against forward depth. Before the bend exclusions, the second chart had 2,601 cells with 67 versus 69 matches out of 261. Restricting that full starting set to 1,329 cells surrounded by all eight neighbors, then selecting the highest tenth again, gave 16 versus 19 matches out of 133. The historical preview gave 24. It uses a different prediction recipe.

The earlier shortcut of pooling four March planes and running Reader agreed more strongly with August Reader on both surfaces (0.705 and 0.761). That comparison shares a model family. The fresh and enlarged Canonical results also correlate strongly with one another. Cells share model inputs and spatial structure. These observations cannot establish a rise in accuracy or justify selecting a location for reading based on these rankings alone.

### Recalculate from area means

Extract `PHerc0814-Areas.zip`. With the preview dependencies, run

```sh
python area_scores.py PATH/PHerc0814-Areas --output areas.json
```

The [input record](../evidence/area-scores.json) pins both tables, study design and expected results. The command recomputes agreement from stored means, including each exclusion, spatial perturbation and byte sensitivity. No model or image download is needed. In the output, `conservative` uses the earlier geometry mask, `shared` also requires common support, and `complete` requires intact contributing windows. `surrounded` starts with all cells, while `surrounded_shared` first applies the shared mask. `fixed_cutoff` partitions the matches at the original chart-wide cutoff and keeps that cutoff fixed.

## The first two candidates on 055

Does the [second location](KEYS.md#try-the-sixth-segment) need a fresh depth render to pass? **No.** We held the model fixed and scored both initial locations on the same March grid. In this experiment Canonical also admitted the second window on an enlarged historical stack. The important choice for this downstream step is which prediction the selector receives.

| Draw | Position on T2 | Historical prediction | Canonical on enlarged CT | Canonical on fresh CT | Outcome with Canonical |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 1180, 1680 | 0 | 316 | 3,723 | Both below threshold |
| 2 | 1800, 1360 | 0 | 26,575 | 36,779 | Both above threshold |

Cells count positions above 0.5. The historical image uses the original one-pixel box. The two higher-resolution predictions use a four-pixel box before interpolation. The rule requires at least 7,373 of 147,456. We included all 182 and 196 overlapping input windows respectively. Their positions use the full chart stride. The first draw had no missing input columns. On the second draw one window in each arm had a missing column or columns. The archive's padded interpolation regions touched missing input in one and three windows respectively. Its local cubic stencil reached missing input in one window on draw two. The spline prefilter can still be influenced by zeros elsewhere in its padding.

The two draws use the same analytic coordinate convention as the [larger comparison](#the-same-model-on-the-enlarged-archive). The step is stored as float32 and the archive coordinates use double precision after that rounding. In a separate sensitivity run we also rounded the resulting knot positions to float32, as in the renderer. This changed 162,544 of 213,319,680 input values in the first draw and 201,366 of 228,556,800 in the second, by at most one gray level. These counts refer to the 128 × 128 tiles before assembling the overlapping windows.

Rounding the knots gave **319** and **26,570** active pixels for the archive. Respectively 3 and 23 pixels crossed 0.5 in either direction. The pass decisions stayed the same. A conservative check removed all output regions affected by a window with missing input or spline padding, as well as positions without shared support and context. This left 146,743 and 146,946 positions. All the active counts in the table survived. Comparing the fresh CPU fields with the delivered GPU scores after the same display filter gave 38 and 96 numerical differences, with zero changes to activity.

We also compared each matched March result against Reader at those same locations. These are Pearson correlations over the central 320 × 320 pixels. All were supported under the conservative check.

| Draw | August direct, enlarged → fresh | December unchanged, enlarged → fresh | December carried, enlarged → fresh |
| --- | ---: | ---: | ---: |
| 1 | 0.4818 → 0.5542 | −0.1124 → −0.1313 | 0.3481 → 0.3918 |
| 2 | 0.4170 → 0.4199 | 0.3482 → 0.3405 | 0.4537 → 0.4794 |

The whole-center Pearson correlations were higher for the fresh CT against August and the transferred surface, and lower against December at the original coordinates. **That direction depends on the metric.** Using Spearman ranks instead, both August comparisons favor the enlarged input (0.225 vs 0.194 and 0.372 vs 0.347). Subtracting each nonoverlapping 64 × 64 block mean from both maps before computing Pearson also favors the enlarged input on draw two for August (0.463 vs 0.405) and transferred December (0.512 vs 0.480). Broad spatial trends can influence these measurements. These two fields were inspected after the selection test. They cannot establish better ink detection.

The placement result was less sensitive. The 7,373rd largest score for the enlarged and fresh predictions respectively was 0.1851 and 0.2883 on draw one, and 0.9046 and 0.9280 on draw two. With the same 5% rule, every pixel threshold from 0.30 to 0.90 rejects the first and accepts the second. These additional tests are exploratory.

[Full counts and correlations](../evidence/matched-draws.json) · [Both fields, scores and masks](../evidence/matched-draws.npz)

To check the counts without running inference, open the NPZ with NumPy. Keys are prefixed with `draw1_` or `draw2_`. March predictions are `earlier` (historical), `archive` (enlarged), `rounded` (enlarged with the coordinate variant), `native` (fresh CPU) and `delivered` (fresh GPU). Reader fields are `older` (August), `same` (December unchanged) and `carried` (December transferred). The nested masks are `full`, `basic`, `common` and `conservative`.

```python
import numpy as np
from scipy.stats import spearmanr, pearsonr

def local(x):
    tiles = x.reshape(5, 64, 5, 64)
    return (tiles - tiles.mean(axis=(1, 3), keepdims=True)).reshape(x.shape)

with np.load("evidence/matched-draws.npz", allow_pickle=False) as fields:
    for p in ("draw1_", "draw2_"):
        keep = fields[p + "conservative"]
        assert keep[32:-32, 32:-32].all()
        for key in ("earlier", "archive", "rounded", "native", "delivered"):
            score = fields[p + key]
            print(p, key, np.count_nonzero((score > 0.5) & keep))
            if key not in ("archive", "native"):
                continue
            print("Boundary", np.sort(score.ravel())[-7373])
            x = score[32:-32, 32:-32].astype(float)
            for ref in ("older", "same", "carried"):
                y = fields[p + ref][32:-32, 32:-32].astype(float)
                print(ref, round(float(spearmanr(x.ravel(), y.ravel()).statistic), 5),
                      round(float(pearsonr(local(x).ravel(), local(y).ravel()).statistic), 5))
```

### Repeat the matched test

Use the original [model environment and pinned Villa source](MAPS.md#fine-scan-and-canonical), the [March depth archive](DEPTH.md) and the [local reference files](KEYS.md). Use a new directory for the CPU scores. The first command checks the input geometry and hashes without running the network. The next one uses two CPU threads and can take several hours. Keep the cache for the optional third command.

```bash
python key_control.py --stack Depth/PHerc0814-20260225160055-depth109.zip --cache in --fetch --output inputs.json
python key_control.py --stack Depth/PHerc0814-20260225160055-depth109.zip --cache in --villa "$VILLA" --weights work/weights/canonical.ckpt --tiles matched --chart PHerc0814-Chart-keys/20260225160055 --output analytic.json
python key_control.py --stack Depth/PHerc0814-20260225160055-depth109.zip --cache in --raster --villa "$VILLA" --weights work/weights/canonical.ckpt --tiles matched --chart PHerc0814-Chart-keys/20260225160055 --output rounded.json
```

Without `--fetch` the script uses only the supplied files. The archive cache here is for March surface blocks. The full March stack is read directly from the ZIP. A run interrupted during scoring can reuse complete predictions with matching input and recipe digests. Use a fresh report filename. The rounded run reuses native input predictions and stores separate archive predictions. `--draw 1` or `--draw 2` limits any run to that position.

Use [check_matched.py](../check_matched.py) to compare both draws with the saved reference. Run the first command by itself to recount positions using only the supplied arrays. The second checks all 378 pairs of input digests before inference. The third compares the two reports and reads the saved predictions as well.

```bash
python check_matched.py
python check_matched.py inputs.json
python check_matched.py analytic.json rounded.json --tiles matched
```

This comparison expects **both** draws. Leave off `--draw` when making those reports. A prediction digest checks the exact stored values. A difference may be too small to change a decision. Processor instructions and backend settings can change those low bits. Use the same processor and settings when resuming a prediction cache or create a fresh cache. The recipe digest alone does not capture those choices.

## Which areas are available?

The [separation check](../evidence/separation.json) compares positions on the two target charts with other March charts using two snapshots of the comparison geometry. The conservative mask retains the original distance test, the stricter checks against both snapshots and a check of the signed 62-plane input context. It excludes a score if any contributing window touches a flagged bend.

| Segment | Model windows | Initial mask | Before bend exclusion | Conservative |
| --- | ---: | ---: | ---: | ---: |
| 20260225160055 | 1,591 | 20,076,050 | 20,060,840 | 20,060,840 |
| 20260226123353 | 1,666 | 14,030,093 | 13,775,692 | 13,720,868 |
| **Combined** | **3,257** | **34,106,143** | **33,836,532** | **33,781,708** |

Multiplying the conservative count by the nominal area of one pixel gives about **194.4 mm²** at 2.399 µm pitch. Integrating each footprint on the bilinear mesh gives about **195.44 mm²** (116.46 and 78.98). Both measures count overlapping chart positions with multiplicity. The >100 µm margin from comparison geometry in the defined comparison set does not establish a distinct sheet or previously unseen material. Predictions stay masked outside the selected areas. [How to inspect the inputs and exclusions](MAPS.md).

At the edge of `20260226123353`, 37,350 model input positions had a local projected or volumetric differential that became nonpositive somewhere across the tested depth. None of those positions was a selected output. Six contributing windows still reached 54,824 otherwise conservative scores, so those scores are excluded too. This is potential exposure to a geometric defect. The screen does not certify every point between raster centers or rule out folds elsewhere.

## Separate rendering changes from scale

At the [original incorrect March scale](../evidence/matched-context.json), a current render with interpolated normals recovered all 435,400 previously all-zero columns inside the 29,769,600-position geometric mask. Of the recovered columns, 435,274 were nonzero at the center. All 29,334,200 common center values agreed within one gray level. **Credit that coverage change to the newer rendering recipe.** The case for the scale correction is the additional sampling between those old positions.

These settings apply to the pinned twelve meshes. A matching problem on another scan can involve remeshing, local distortion or a different center convention. In particular we do not apply this scalar correction to the 1.129 µm mesh family or PHerc0500P2.
