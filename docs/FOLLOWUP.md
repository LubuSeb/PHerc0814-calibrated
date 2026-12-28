# Does smoothing help the same detector on other scrolls?

[Back to the release](../README.md) · [Earlier annotated control](VALIDATION.md#a-different-chart-with-ink-annotations) · [Source names](../evidence/followup-identifiers.json) · [Data credit](../NOTICE.md)

**The earlier smoothing gain did not repeat.** Across seven charts, mean average precision fell from **0.86072** on native CT to **0.84493** with smoothing. Six charts declined. Only `1667-w031` improved (+0.00401). Both scroll means declined. The change remained negative when each chart or each sampled group was left out in turn. We keep the original sampling in the data release.

The stricter interior check **reversed the average** (+0.00744). This restriction changes the surrounding annotation coverage. All 815 cores already had full raw CT support. One chart, `0139-w045`, retained just **one of nine** selected cores, at row 4992, column 20992. Its +0.12748 change contributed one seventh of the mean. Omitting that chart makes the interior mean −0.01256. The primary comparison includes all nine.

Smaller regions tell a mixed story. Of 285 cores containing both classes, smoothing raised average precision in 143 and lowered it in 142. Among the 73 groups, 23 improved, 30 worsened and 20 contained only one class.

At a score cutoff of 0.5, smoothing added **71,440 true positives** and **272,283 false positives** across the selected pixels. PHerc0139 gained 106,297 true positives. PHerc1667 lost 34,857 and gained 220,453 false positives. These counts give each pixel a vote. The primary metric gives each chart a vote.

Digital reduction and enlargement also lowered mean AP (−0.01046). The mean change on PHerc0139 was positive (+0.01724), while that on PHerc1667 was negative (−0.02155). The experiment cannot determine an optimal physical pitch or the accuracy of ink detection on the six PHerc0814 repairs.

This is a supplementary check of **Canonical 2 µm** on seven existing surfaces of PHerc0139 and PHerc1667. None of the seven is one of the six repaired PHerc0814 surfaces. We kept the published CT stacks, source masks, chart coordinates, model and decision threshold fixed. The release preserves the sampled CT.

## Why these seven?

On a [different PHerc0814 chart](VALIDATION.md#a-different-chart-with-ink-annotations), a filtered and resized input gave higher average precision than the native input. We planned a follow-up on all seven other eligible 2.399 µm charts with validation masks in the catalog snapshot. This choice followed the earlier experiment. The plan was saved before that earlier chart’s smoothing-only result was known. Predictions on the seven were fixed and backed up before downloading their ink rasters. All dates and commitments below are local records, without independent time stamps.

| Record | UTC | SHA-256 |
| --- | --- | --- |
| Selection plan | 2026-12-27 10:29:37 | `74a23c5ff395da30d25c2c1f82d15686ea1cf4c1e020e1e5b195538f9a66da6a` |
| Analysis specification | 2026-12-27 14:26:49 | `dcfe4ec400179a884502bb72c8f8d0baffef8ac991a79c55900e8585f1c89116` |
| Frozen scores | 2026-12-28 08:09:27 | `f4a4766ac53bf25a0074908e69b50b0c18172323463121c9441c31974687d2c0` |
| Access gate | 2026-12-28 08:15:54 | `d7845fc613c623c49a0089cf59b193c12e42efe9027d30b658eb1465795bcbc8` |

Each chart has one vote in the mean change in **average precision (AP)**. The primary comparison is Gaussian smoothing minus the native input at zero shift. We required a positive mean on both scrolls and a positive overall mean after leaving out any one chart. A one-class comparison has undefined AP and area under the receiver operating characteristic curve (AUROC). We omit only undefined changes from means and show all seven charts. No test treats the pixels or adjacent groups as independent replicates.

## Results

| Chart | Positive | Native AP | Smooth AP | Reduce and enlarge AP | Smooth ΔAP | Mean ΔAP without chart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0139-w044 | 43.1% | 0.83318 | 0.82343 | 0.82519 | -0.00975 | -0.01680 |
| 1667-w023 | 36.1% | 0.85372 | 0.83451 | 0.81886 | -0.01920 | -0.01523 |
| 1667-w028 | 39.8% | 0.89143 | 0.88651 | 0.87781 | -0.00492 | -0.01761 |
| 0139-w045 | 61.3% | 0.81503 | 0.78950 | 0.85751 | -0.02553 | -0.01417 |
| 1667-w031 | 40.8% | 0.80659 | 0.81061 | 0.80535 | +0.00401 | -0.01910 |
| 1667-w029 | 35.9% | 0.92295 | 0.90138 | 0.89450 | -0.02158 | -0.01483 |
| 1667-w018 | 32.2% | 0.90217 | 0.86857 | 0.87259 | -0.03360 | -0.01283 |
| **Mean change** | — | — | — | — | -0.01579 | — |

Smooth minus native AP across charts. **Higher 1 · Lower 6 · Tied 0 · Undefined 0**. The means on PHerc0139 and PHerc1667 were **-0.01764** and **-0.01506**. The means after omitting one chart ranged from -0.01910 to -0.01283. Each of the 73 group omissions keeps all other charts unchanged. The resulting means ranged from -0.02062 to -0.00386.

### Sensitivity checks

| Mask | Contrast | Defined charts | Mean ΔAP | Mean ΔAUROC |
| --- | ---: | ---: | ---: | ---: |
| Primary | Smooth minus native | 7 | -0.01579 | -0.00282 |
| Primary | Reduce and enlarge minus native | 7 | -0.01046 | -0.00112 |
| Primary | Reduce and enlarge minus smooth | 7 | +0.00533 | +0.00170 |
| Interior | Smooth minus native | 7 | +0.00744 | +0.02614 |
| Interior | Reduce and enlarge minus native | 7 | +0.00401 | +0.02318 |
| Interior | Reduce and enlarge minus smooth | 7 | -0.00343 | -0.00296 |

| Chart | Native AUROC | Smooth AUROC | Reduce and enlarge AUROC | Interior ΔAP | Interior ΔAUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0139-w044 | 0.87899 | 0.87399 | 0.87055 | +0.00380 | +0.00297 |
| 1667-w023 | 0.89396 | 0.89226 | 0.87381 | -0.02516 | -0.00587 |
| 1667-w028 | 0.92141 | 0.90560 | 0.90165 | -0.00315 | -0.01489 |
| 0139-w045 | 0.70942 | 0.73357 | 0.77733 | +0.12748 | +0.22970 |
| 1667-w031 | 0.83762 | 0.84319 | 0.83728 | +0.00290 | +0.00251 |
| 1667-w029 | 0.94789 | 0.93613 | 0.93485 | -0.02279 | -0.01580 |
| 1667-w018 | 0.92821 | 0.91299 | 0.91421 | -0.03098 | -0.01565 |

The last two columns of the AUROC table compare smooth with native on the stricter 640-pixel interior. At the 0.5 cutoff, TP and FP count true and false positives. Group columns show the direction of the within-group AP change for smoothing.

| Chart | Native TP / FP | Smooth TP / FP | Reduce and enlarge TP / FP | Groups higher | Lower | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0139-w044 | 390,227 / 77,172 | 497,947 / 142,527 | 480,185 / 135,789 | 5 | 4 | 2 |
| 1667-w023 | 468,239 / 36,029 | 467,445 / 68,328 | 435,709 / 68,286 | 5 | 4 | 3 |
| 1667-w028 | 780,841 / 297,721 | 760,004 / 329,382 | 757,978 / 327,267 | 3 | 5 | 4 |
| 0139-w045 | 77,899 / 47,383 | 76,476 / 33,858 | 75,879 / 31,014 | 1 | 1 | 0 |
| 1667-w031 | 591,149 / 214,089 | 607,784 / 266,244 | 595,038 / 254,161 | 2 | 6 | 4 |
| 1667-w029 | 654,758 / 120,804 | 668,516 / 205,807 | 666,625 / 206,037 | 5 | 4 | 3 |
| 1667-w018 | 628,215 / 93,490 | 584,596 / 112,825 | 590,993 / 109,810 | 2 | 6 | 4 |

The second alternative, **reduce and enlarge**, is diagnostic. So are the 640-pixel interior, AUROC, threshold counts and group summaries. The full report includes results for every core, group, omitted group and chart. Scores equal to 0.5 count as positive. We calculate AP after grouping equal scores, and ties earn half credit in AUROC.

## What was sampled?

Each core is 128 × 128 at a multiple of 128 in the archived image. The supervision and validation masks must cover the surrounding 512 × 512 square in full. There were 2,416 eligible cores in 222 groups. Group a core by the 512 × 512 cell containing its top-left pixel. Within a chart, order group indices by the SHA-256 of `sampling-20261227/<chart>/<row>/<column>`, using zero-based decimal indices. Keep up to 12 whole groups.

| Chart | Eligible | Selected | Interior | Groups | Drawn | Windows per method |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0139-w044 | 101 | 101 | 74 | 11 | 11 | 127 |
| 1667-w023 | 382 | 157 | 146 | 32 | 12 | 223 |
| 1667-w028 | 201 | 133 | 100 | 18 | 12 | 181 |
| 0139-w045 | 9 | 9 | 1 | 2 | 2 | 19 |
| 1667-w031 | 280 | 127 | 108 | 32 | 12 | 187 |
| 1667-w029 | 150 | 132 | 109 | 14 | 12 | 175 |
| 1667-w018 | 1293 | 156 | 144 | 113 | 12 | 243 |

The 815 selected cores span 73 groups and 13,352,960 positions. All have a nonzero CT voxel somewhere in the 62-plane column at every location across the 640-pixel footprint. This criterion checks for empty columns. It cannot certify sheet identity. Both annotation masks also cover the full 640 × 640 square on 682 cores.

Each output core uses four overlapping, globally positioned 256 × 256 predictions and the same Hann blend. That gives 1,155 distinct input windows per method and 3,465 runs, all on CPU. The model sees stored planes `[23,85)`. See the [fixed transformations](../sampling_transform.py) and [Canonical implementation](../canonical.py).

- **Native** uses the original bytes.
- **Smooth** filters the image axes only. The Gaussian standard deviation is `0.5 × sqrt((9.362 / 2.399)² − 1)` pixels, with radius 8. Round to the nearest byte, ties to even.
- **Reduce and enlarge** uses the same blur, cubic resampling to the nominal 9.362 µm grid and cubic interpolation back, with both axes anchored to the whole chart. There is no search for a favorable shift.

## Limits on interpretation

The [September 18 annotations](https://scrollprize.org/tutorial5) use transferred registrations. Review of some transfers used prediction information. Validation masks restrict which pixels we use, but they cannot establish which locations this particular checkpoint saw during training.

**Both PHerc0139 charts have relevant source names in older training code.** The catalog combines `w028_20260115221` with another annotation on `0139-w044`. Its entry for `0139-w045` uses `w029_202601261946`. Both identifiers appear in [Villa’s archived fragment list](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/deprecated/ink-detection/train_resnet3d_3d_decoder.py#L200-L207). The [checkpoint card](https://huggingface.co/scrollprize/ink_canonical_2um/tree/075855bc69317ef6febf39a0d9d687b27d2b7c29) describes the model and recipe. It does not identify an exact per-pixel training split. The names alone prove neither training on our selected positions nor independence elsewhere.

## Repeat the checks

Use the [preview dependencies](../requirements-preview.txt) and extract `PHerc0814-Followup.zip` beside the kit. Work in the kit directory. The CT, scores and annotation checks are independent of one another. Omit `--fetch` to require a populated local cache. The reference checksums bind the measurement to this snapshot. Updated public files may require a new comparison.

### Recreate the selection

The [selection checker](../followup_selection.py) reads only 42 public support files totaling 2,647,020 bytes. It recomputes all 384, 512 and 640 grids, their exact hashes, the ranked groups, the four-window coverage and 2,427 CT block addresses. It uses no ink, CT or model files.

```bash
python followup_selection.py ../PHerc0814-Followup --cache cache --fetch --save selection.json
```

### Recalculate every score comparison

Use the published `replay.json` SHA-256 below. The [replay](../replay_followup.py) verifies the sealed scores and registered selection, obtains all three raster sets, and compares the complete recalculation with `evaluation/report.json`. A cold cache requires 4,296,605 bytes in total, including the two support masks. No detector or CT download is required for this step.

```bash
python replay_followup.py ../PHerc0814-Followup --sha256 76f0f3b969f4c8663092c3dee9dbed149f9086281347a4db980871e05be2cbd2 --cache cache --fetch --save repeat.json
```

### Rebuild one core from the public CT

For the first core of `0139-w044`, this [check](../rebuild_followup.py) needs 25 raw blocks totaling 44,646,400 bytes. It reconstructs the twelve model inputs for the three methods and checks their full byte digests.

```bash
python rebuild_followup.py ../PHerc0814-Followup --sha256 76f0f3b969f4c8663092c3dee9dbed149f9086281347a4db980871e05be2cbd2 --chart 0139-w044 --core 0 --cache cache --fetch --save inputs.json
```

To include CPU inference, first follow [model setup](MAPS.md#model-environment) and supply `--villa` and `--weights` together. Use a new result filename. A mismatched CPU output reports the largest difference. Numerical libraries and processors can affect the final digits. The default fetch limit is 48 MiB. `--all-cores` replaces `--core 0` for one chart, and larger selections may require `--max-mib`. All seven charts together use 4,334,272,512 bytes of raw CT blocks.

### How strict is a repeat?

For a [sensitivity check on one core](../evidence/followup-cpu.json), we used the first 128 × 128 region of `0139-w044`, at row 12672, column 17920. We kept the twelve inputs and model fixed. In a separate process we set `ATEN_CPU_CAPABILITY=default` and requested an AVX ceiling with `ONEDNN_MAX_CPU_ISA=AVX` and `DNNL_MAX_CPU_ISA=AVX`. PyTorch reported `DEFAULT`. The actual oneDNN instruction set was not independently confirmed.

Across the three methods, **31,473 of 49,152** stored scores differed. The largest absolute change was **6.71 × 10⁻⁸**. No decision at 0.5 changed. That result applies to this region and environment only. The command above with `--villa` and `--weights` requires exact scores. When it sees a different score digest it writes the requested report before exiting with an error. Check `verified_inputs`, `different`, `max_difference` and `changed_calls` in that report.
