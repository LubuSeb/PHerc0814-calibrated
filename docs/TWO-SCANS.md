# Does the detail recur in another scan?

**Yes on average after local alignment, with two losses.** A new render has higher signed agreement with a second acquisition in 13 of 15 areas. The margin almost disappears without alignment. These are measurements of CT texture at selected locations on one scroll. They cannot establish better ink detection, newly legible text or a new optical resolution.

| Same 15 centers | Fresh March | Enlarged archive | Difference | Higher | Higher and positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| May level 1, original registration | 0.02128 | 0.01643 | +0.00485 | 8 | 8 |
| May level 1, perimeter fit | 0.15090 | 0.01766 | +0.13325 | 13 | 11 |
| May level 0, original registration | 0.01865 | 0.01582 | +0.00283 | 8 | 7 |
| May level 0, same fitted shifts | 0.14431 | 0.01599 | +0.12833 | 13 | 11 |

The [field scores](../evidence/agreement.json) use the same positions and March inputs. Level 0 is an additional sensitivity check within the May acquisition. Each mean gives one vote to each 384 × 384 center. Differences are computed before rounding.

## Repeat just one field

With the [preview dependencies](../requirements-preview.txt) installed, run from the kit root.

```bash
python detail.py 20260225160055-h1 --cache work/cache --output work/direct --fetch
```

This transfers about 293 MiB to a new cache. It uses direct unrounded CT interpolation. That check can run without Villa. At this site direct agreement falls from about 0.220 to 0.081 after the fit. There is no rule discarding an unfavorable shift.

## Reproduce the table and images

Set `RENDER` to the [built Villa executable](RENDER.md#build-the-reference-renderer). Use new output paths. `--fetch` only downloads missing source files. Keep the unmodified cache for subsequent checks.

```bash
python detail.py all --cache work/cache --output work/fields --renderer "$RENDER" --save --fetch
python detail_gallery.py work/fields --output work/Two-scans.html
python field_checks.py work/fields --cache work/cache --output work/planned.json
python grid_check.py --cache work/cache --output work/grids.json --fetch
python sensitivity.py work/fields --cache work/cache --output work/alternatives.json
python mismatch.py work/fields --output work/wrong-locations.json
python raw_control.py work/fields --site all --cache work/cache --output work/full-resolution.json --fetch
```

The first command uses about 3.7 GiB of unique scan and archive blocks before cache reuse. It renders a single sheet-center plane at each of 15 locations, downloads no model weights and checks each decoded native image against its recorded digest. The registration check adds up to 60 MiB plus supporting geometry. The final command needs 1,174 level-zero blocks, about 2.3 GiB before reuse. Substitute `--site 20260225160055-h1` for a 172 MiB check. The level-zero script needs the native saved fields. The smaller direct-only run above is insufficient.

Open `work/Two-scans.html` locally. Switch between the published grid and the fresh render. Compare the second scan at nominal and fitted positions. The grayscale view uses the same intensity range. The detail view inverts each scored tile's selected frequency bins with a separate RMS normalization per image. The visible tile edges are a consequence of the taper. Use the signed scores for quantitative comparisons.

## Where the result holds

The shift is the integer **row, column** offset applied to the May image on the March chart. Gain equals fresh agreement minus cubic agreement. A less negative value can win without showing positive recurrence.

| Field | Shift | Original gain | Fitted cubic | Fitted fresh | Fitted gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20250928235954-h1 | 1, 2 | +0.0443 | 0.0512 | 0.2026 | +0.1514 |
| 20250928235954-h2 | 0, -1 | +0.0713 | 0.0735 | 0.3400 | +0.2665 |
| 20250928235954-h3 | 0, -2 | +0.0156 | -0.0104 | 0.1726 | +0.1830 |
| 20260225160055-h1 | 0, -2 | +0.1613 | 0.0381 | 0.0808 | +0.0428 |
| 20260225160055-h2 | 1, -3 | -0.1625 | 0.0100 | 0.2896 | +0.2795 |
| 20260225160055-h3 | 1, -3 | +0.0700 | 0.0320 | 0.0141 | -0.0179 |
| 20260226110425-h1 | 1, -1 | +0.1339 | 0.0600 | 0.2761 | +0.2161 |
| 20260226110425-h2 | 2, 1 | -0.0125 | -0.0565 | -0.0244 | +0.0321 |
| 20260226110425-h3 | 1, 3 | +0.0226 | -0.0351 | 0.0386 | +0.0737 |
| 20260226113324-h1 | 2, 1 | -0.0582 | -0.0217 | 0.1010 | +0.1226 |
| 20260226113324-h2 | 2, -3 | -0.0259 | 0.0455 | 0.2282 | +0.1826 |
| 20260226113324-h3 | 2, 0 | -0.0162 | -0.0441 | -0.0074 | +0.0367 |
| 20260226121302-h1 | 2, 3 | +0.0330 | 0.0064 | -0.0232 | -0.0297 |
| 20260226121302-h2 | 1, -1 | -0.0792 | 0.0617 | 0.3650 | +0.3033 |
| 20260226121302-h3 | 2, -2 | -0.1248 | 0.0543 | 0.2102 | +0.1559 |

All five segment means are positive after fitting. The smallest mean after omitting a whole segment is +0.11648. Dropping the single best field gives +0.12110. These repeated locations belong to five surface charts on a single scroll. Treating them as 15 independent scrolls would overstate the evidence.

## What was fixed in advance

An earlier eight-field trial at nominal alignment gave fresh 0.02974 and enlarged 0.03089. Two additional planned fields lacked May source blocks and were excluded before scoring. A perimeter fit tried on those eight favored the fresh render in seven. That result motivated the [15-field plan](../study/holdout-plan.json).

The later selection required complete May data. It used geometry, spatial spread and availability. There were three new fields on each of five March charts with May equivalents. The sixth priority surface, `20260226123353`, has no usable May pair. The [site list](../study/reserved.json) and [input inventory](../study/reserved-sources.json) precede the new alignment and center scores. The 971 March level-zero and 839 May level-one CT blocks are disjoint between these fields and the development regions on each respective scan. Some historical archive chunks also contain earlier field locations. Their sampled areas and interpolation margins are distinct. These sites are held out for this comparison only.

The [offsets](../study/locked15.json) were [recorded](../study/locked15.lock.json) before the center comparisons. File hashes make later changes detectable. The sequence is a local record, without an external timestamp authority.

### Geometry

* March is `20260309142202` at 2.399 µm. Compare a native single-plane render with plane 54 of the historical 109-plane stack. Give the archive half a gray level for historical truncation and enlarge it by cubic B-spline interpolation at the same chart positions. Include a ten-pixel halo.
* May is `20260521123630` at 1.129 µm. Its resized meshes inherit the same geometry after the inverse [R1 transform](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/transforms/20260521123630-to-20260309142202-r1/fit/transform.json) and a half-pixel resize. Map March knot coordinate `k` to `(k + 0.5) * nMay / nMarch - 0.5` in each axis. Bilinearly evaluate May XYZ at that position. The [geometry replay](../evidence/grids.json) reproduces all 276,651 non-sentinel vertices with zero mask disagreements and less than 0.01 µm maximum coordinate error. This checks how a file was made. It says little about physical registration accuracy.
* For May level 1 sample `(XYZ - 0.5) / 2` by trilinear interpolation. Fifteen block checks reproduce 3,932,160 level-one values from level zero by averaging 2 × 2 × 2 neighbors and rounding ties to even. This verifies the convention on those blocks. May level 0 uses XYZ directly on the same March-pitched chart.

### Alignment and measurement

Use 28 outer 64 × 64 tiles of the 640 × 640 field. Compare only the enlarged archive and the May target. Search all 81 integer offsets in [−4, 4]² using radial frequencies from 2/64 through 0.10 cycles per pixel. Maximize the signed score, breaking ties by shortest shift and then row and column. The fresh March render never enters this fit.

Score a disjoint 384 × 384 center in 36 nonoverlapping 64 × 64 tiles. Subtract each tile mean, multiply by a separable Hann window and compute an orthonormal 2-D Fourier transform. Keep bins where the larger absolute axis frequency is at least 12/64 and the radial frequency is at most 0.29 cycles per March pixel. The nominal old-grid limit on each axis is about 0.1281. Concatenate the complex coefficients and take the real part of their normalized inner product. This rewards matching phase and sign. Leakage, aliasing and correlated reconstruction effects remain possible.

The [planned checks](../evidence/planned.json) passed all 16 conditions. May interpolation uses disjoint voxel neighborhoods for fit and evaluation, even with the shift range, ±16-pixel controls and half-plane offsets. This check includes zero-weight trilinear corners. Cubic prefiltering on the archive has long tails. Refitting with compact Keys and Lanczos-4 resampling returned the same shifts at all 15 sites.

## What might explain the difference?

* **One interpolation choice.** The mean advantage falls to +0.1179 against the best per-field result of five controls, including a generous unrounded sample on the historical grid. The mean advantage over a projection bound for one linear mixture per field is +0.0920. The comparison only covers that family. An exploratory fit that sees the answer and learns separate coefficients per tile can exceed the fresh score in sample.
* **Leakage and shape.** A DCT low-pass component of the fresh image restricted to the old Nyquist square gives a mean leakage bound of 0.0123 for this decomposition. Removing projections onto the six surface coordinates within each tile still leaves a positive difference. The bound does not cover every way that shape or resampling can generate similar texture.
* **Bandwidth.** [Alternative analyses](../evidence/alternatives.json) reduce the fitted gain to +0.0887 for a single large Hann window. A stricter 14/64 cutoff gives +0.0472 and only nine wins. The magnitude depends on the band and window.
* **Fitting to noise.** Repeating the perimeter search on [210 directed wrong-location pairs](../evidence/mismatch.json) gives mean fitted gain +0.00344. The search reaches its boundary in 191 wrong pairs and zero matched pairs. Individual wrong pairs reach +0.08243. These controls reuse the same 15 fields. They test location specificity and are unsuitable for an independent-sample significance test.
* **Averaging.** The [full-resolution repeat](../evidence/may-level-zero.json) uses the [same sites](../study/raw-sites.json), the original fitted shifts and the masked May reconstruction before 2× downsampling. It uses the same acquisition, without a new fit. This checks sensitivity to that averaging step.

The practical case for another render is stronger when the task needs the original voxel spacing or local texture. Keep the cheaper workaround in consideration for ink predictions. See [model comparisons and limits](VALIDATION.md).
