# Find the same patch in two scans

[Overview](../README.md) · [Detail experiment](TWO-SCANS.md) · [Reference scores](../evidence/locations.json) · [Edge cases](../evidence/edge-windows.json)

Use a March row and column to inspect the corresponding May CT in a browser. The reader can also take the position back into both scanner volumes. It starts at the published paired geometry and offers a small translation for comparison. It never writes a new surface or decides which point is on the right sheet.

[Open the selected point in the original CT](SCANNERS.md). Only the May link changes when switching between the two alignments. The link opens the full-resolution raw scanner volume online.

## Try a location

From the source-kit directory with [the preview requirements](../requirements-preview.txt) installed, run

```bash
python locate_patch.py --list
python locate_patch.py --at 20260225160055 7232 5568 --cache inputs --output estimate --plan --fetch
python locate_patch.py --at 20260225160055 7232 5568 --cache inputs --output paired --fetch
```

The first command lists nine measured sites. The second uses small reference files to count the required blocks, without fetching CT blocks. The last downloads 54 March and 63 May blocks on a cold cache, 234 MiB plus small reference files. Leave out `--fetch` for offline use. Each output folder must be new and separate from the cache.

Open `paired/Inspect.html` locally. Switch between **Mesh start** and **Local candidate** in the **Overlay** view. Red shows March texture and cyan shows May. A gray region has similar filtered texture. Switch to **CT** for intensities. The overlay subtracts a Gaussian blur with σ = 1.5 chart pixels for display only. The table uses the signed frequency test described below.

Click in either image, use the arrows to move and Shift for ten pixels. Space toggles the two positions while an image has focus. Check **Outline the 64 × 64 area** for a local comparison at the cursor. The outline stays inside the image. At a border the square moves inward. The local readout is exploratory, especially after inspecting many points. A dash means no measurable texture for that comparison.

- `location.json` records the chosen row and column, the offset, the next-best choice, the search scores, band comparisons and warnings. A margin is a score difference, not confidence.
- `inputs.json` records hashes for the geometry index and CT inputs. The kit pins SHA-256 for the benchmark and first demo. Elsewhere some May blocks have only a listed single-part S3 object identifier in the frozen index. Each is checked for its identifier and length before use and receives a SHA-256 digest in the output.
- `pair.npz` contains March, both May views and the three scans' full-resolution XYZ positions, including separate May arrays for the two placements. August contributes coordinates only. The `--no-html` option produces the numeric files without embedding them in a viewer.

The row and column are **zero-based full-chart coordinates** on the corrected 2.399 µm March raster. The sampled patch has 640 × 640 pixels. Its displayed interior has 384 × 384, with the requested coordinate at local (192,192). The browser shows level-zero XYZ, in voxels. May intensities use the 2.258 µm level-one grid at `(xyz + 0.5) / 2 - 0.5`. A shift of (1, −2) samples May one March chart row farther down and two columns to the left. It is not a scanner translation. The continuous chart calculation keeps intermediate coordinates in double precision. The native renderer rounds some knot coordinates to float32. For the example above, all 147,456 center-plane intensities were within one 8-bit count.

## Expect disagreement

On one real edge case, the two best perimeter placements differed by only 0.00068. The suggested shift increased whole-patch fine agreement from 0.141 to 0.180 but decreased fine agreement around the cursor from 0.160 to 0.038. Middle-band agreement also fell. A stronger whole-patch score cannot establish the local depth, the best position of each fiber, or the ink side.

To reproduce that example, explicitly request the [public R2 transform](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d) as the starting geometry.

```bash
python locate_patch.py --at 20260226110425 6384 8288 --r2 --cache inputs --output edge --fetch
```

R2 uses the inverse of the published May-to-March warp in full-resolution XYZ. The program can evaluate it when the March chart and May CT are available but the paired May mesh has a gap. It does not extrapolate new CT. The [transform file](https://github.com/ericnyt/vesuvius-volreg-130-atlas/blob/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/transforms/PHerc0814/20260521123630-to-20260309142202-r2/fit/transform.json) is pinned at SHA-256 `306608def3566880dbe4a67f4d08cd6f8357f50deb44d53e24bf35b19782d297`. See the [upstream inverse](https://github.com/ericnyt/vesuvius-volreg-130-atlas/blob/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/src/volreg_atlas/crossres_volreg.py#L2150-L2176) and [license](ATLAS-LICENSE.txt).

The supplementary check considered 735 disjoint windows on a tiling anchored at the first missing-grid case. Five additional complete windows passed using R2. The table shows changes in signed agreement relative to each **unshifted R2** start. All five used real CT. The 541 block requests include repeated blocks across tests.

| Segment | March row, col | Gap in the original window | Candidate row, col | Fine Δ | Mid Δ | Broad Δ |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 20260225160055 | 3824, 1888 | 285 fit pixels | 0, −1 | −.031 | +.013 | +.009 |
| 20260226121302 | 3184, 14048 | Unused margin | 0, 0 | .000 | .000 | .000 |
| 20260225160055 | 2544, 2528 | 141 fit pixels | 0, −1 | +.146 | +.055 | −.014 |
| 20260225160055 | 5104, 1248 | Unused margin | 0, 1 | +.139 | −.006 | −.035 |
| 20260226110425 | 6384, 8288 | Unused margin | 0, −2 | +.040 | −.092 | −.054 |

**No new centers were demonstrated.** In a separate overlapping search, all 210 center-gap cases crossed at least one May volume boundary. These are geometry checks, not independent samples. Of the five extra windows, only two needed R2 for the actual fitting perimeter. No nonzero move improved all three bands. Removing tiles with at least 1% endpoint intensities preserved all whole-patch change signs. The smaller 64-pixel square can still disagree.

There is no paired May view for 20260226123353. See the [public coverage discussion](https://github.com/ScrollPrize/villa/issues/1892#issuecomment-5994145299). Use the [paired August lookup](INTEGRATION.md) instead. On segment 20260226121302, March positions (1249,11005) and (4293,10693) required 12 and 27 missing May blocks respectively. The locator refuses those requests. It also checks the actual interpolation domain inside the final block.

## What was measured

[The 15-field experiment](TWO-SCANS.md) checked whether extra **March** detail survives comparison to a second acquisition after a common alignment. The following **nine additional sites** address a different question. Can that detail help choose a better **May location**, holding the scored March image fixed? The two experiments must not be added together as one win count.

1. Select the nine locations by geometry and data availability. Use five charts with 3, 3, 1, 1 and 1 fields. Keep a 2 mm center guard and disjoint block sets from the earlier comparison. Freeze locations before obtaining the new May values.
2. Fit integer shifts from −4 to +4 along each axis on 28 outer 64 × 64 tiles. The balanced score is the mean of the low and fine signed agreements. Break exact ties by shorter displacement, then row and column. The near-perimeter, low-only and spatial correlation comparisons run separately. No shift uses the center score.
3. Compute each tile's mean-subtracted Hann-windowed Fourier transform. Use one half-plane. With frequencies in cycles per pixel, let `r` be the radial frequency and `m` the maximum absolute axial frequency. Broad uses `2/64 ≤ r ≤ .10`, mid uses `r > .10` and `m < 12/64`, fine uses `m ≥ 12/64` and `r ≤ .29`. Normalize each band's concatenated complex coefficients once, and take their real inner product. The held center uses 36 disjoint tiles and the same direct unrounded March samples for every method.
4. Save the 324 choices before scoring the centers. The direct fitting and center sampling stencils remained disjoint, including the permitted shifts. Global B-spline prefiltering has long tails. The CT comparison does not imply statistical independence or identify physical registration error.

The [reference](../evidence/locations.json) includes the plan and placement digests, recorded choices and scores. The table uses center **fine** agreement. “Cubic low” fits broad texture from the enlarged archive. “Cubic balanced” gives that archive the same fitting rule. “Direct” fits newly sampled March CT. The archived and CT versions are scored against the same target at the chosen displacement.

| Site | No move | Cubic low | Cubic balanced | Direct | Direct row, col |
| --- | ---: | ---: | ---: | ---: | --- |
| 20250928235954-r1 | .2631 | .2631 | .2631 | .4116 | 0, −1 |
| 20250928235954-r2 | .1728 | .0670 | .1543 | .2099 | 1, 1 |
| 20250928235954-r3 | .0276 | .2934 | .1637 | .2934 | 1, −2 |
| 20260225160055-r1 | .2359 | −.1417 | .0834 | .2995 | 1, 0 |
| 20260225160055-r2 | −.0119 | −.0748 | .0807 | .2000 | 0, 1 |
| 20260225160055-r3 | .2044 | .2217 | .3285 | .3285 | 0, −3 |
| 20260226110425-r1 | −.0565 | .1295 | .1577 | .1295 | 1, 1 |
| 20260226113324-r1 | .1952 | .1995 | .3013 | .3013 | 1, −1 |
| 20260226121302-r1 | −.0308 | .1122 | .2063 | .2063 | 2, −1 |
| Mean | .1111 | .1189 | .1932 | .2644 | |

Direct gained on seven fields and tied two against cubic low. Against the balanced cubic control it gained on five, tied three and lost one. **The gains over that stronger control came from just two charts.** The chart-weighted mean difference was +.0390. Middle agreement improved by .0387 over cubic low, broad agreement fell by .0086. The native Villa perimeter picked the same nine balanced positions. Using the original May level-zero acquisition at the frozen shifts gave .2519 for direct and .1835 for balanced cubic.

### Stronger comparisons and limits

- [Additional phase-correlation settings](../evidence/phase-correlation.json) yielded a strongest archive mean of .2110 on the nine sites. Direct at .2644 won three, tied four and lost two. A conventional phase fit on the fresh samples reached .2492. Removing one chart can erase the small advantage over that fresh-data alternative. The conclusion concerns **input sampling**, without establishing a superior registration algorithm.
- [Fixed-depth comparisons](../evidence/fixed-depth.json) inspired by [the public canvas matcher](https://github.com/slchicoineau-creator/tifxyz-canvas-map/blob/21083f2de92c0bedf3081e7843ce84dd48c48e82/meshpair/ct.py#L217-L308) reached .2212 with fractional shifts. They did better on some broader features. This does not evaluate that project’s multi-depth workflow.
- On the nine sites the unshifted R2 start gave .1641 fine, .5422 mid and .8763 broad. Applying the same balanced rule gave .2402, .5345 and .8608. The paired-mesh result had higher average fine agreement and lower average mid and broad agreement. R2 samples different depths locally. Differences cannot establish which surface is closer to the papyrus.

Those additional comparisons are supplementary analyses on reused sites. Only the single-location, standard nine-site, raw May and R2 runs below are replayed by these scripts. The separate sensitivity tables are numeric exhibits.

## Reproduce the benchmark

```bash
python locate_patch.py --site 20260225160055-r1 --cache inputs --output perimeter --fetch
python location_benchmark.py all --cache inputs --output nine.json --original --fetch
python location_benchmark.py all --cache inputs --output r2.json --r2 --fetch
```

Replace `all` with one listed site for a smaller download. Allow several GiB for all sites and the original May controls. To add the actual renderer to a fixed-site replay, use `--renderer /path/to/vc_render_tifxyz` with the [pinned build](RENDER.md). The portable replay checks direct and archive controls. Its native counterpart also tests the rendered March samples. A mismatch in a stored shift or a score differing by 10⁻⁸ or more stops the benchmark.
