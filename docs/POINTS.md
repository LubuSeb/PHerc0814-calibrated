# Follow a March mark to a calibrated chart

[Overview](../README.md) · [Read a full chart](CHARTS.md) · [Raw CT](PATCH.md) · [Scanner coordinates](STORE.md) · [24 published positions](PUBLISHED.md)

Start from a full-size, unrotated March prediction TIFF on volume **20260309142202**. Use **row first, column second**, counting from zero. The [Atlas gallery](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/scrollprize.org/src/components/atlas/InkSegmentsGallery.js) also offers preview images. A preview, an earlier crop and a different scan each have their own addresses. Use the original TIFF for the chosen segment.

## Open an existing point

Open `Find-a-point.html` locally. Start with `20260225160055`, row **840**, column **2100**. Press **Locate**, then **Open full chart**. Keep the matching `Chart-20260225160055.html` beside the finder. If using the HTML from the chart ZIP, copy `Chart.html` under that name. The finder compares two display codes on the original grid. The complete chart opens at the corresponding fresh pixel and lets you switch to CT.

| Starting point | Original pixel | Fresh pixel | Original CT | Fresh CT |
| --- | --- | --- | ---: | ---: |
| Mark on the original TIFF | 840, 2100 | 3279, 8196 | 125 | 126 |
| Example on the full chart | 840, 2100 | 3278, 8195 | 125 | 128 |

Both rows use **plane 54**. They share an original pixel, yet are different locations. On this part of the surface, rows 3278–3281 and columns 8195–8198 all map back to one original address. **Example** in a complete chart returns to the comparison area. Follow **Open full chart** to keep the matched pixel. The new network predicts at a coarser spacing than the CT. A change in the display code does not establish a change in ink.

With the [preview dependencies](../requirements-preview.txt), run the first line for addresses alone. The second also reads the original scanner data and historical layers and creates a 109-plane comparison.

```bash
python find_point.py 20260225160055 840 2100 --grid archive
python find_point.py 20260225160055 840 2100 --grid archive --cache cache --fetch --limit-mib 42 --output mark
```

Open `mark/compare.html`, then inspect `mark/point.json`. The 128 × 128 crop puts the selected fresh pixel at `[64,64]`. Add `--tiff original.tif` to verify the original TIFF’s size, SHA-256, orientation and support. This example reports the original model display code **42**. The download limit covers the raw CT blocks. Budget up to another 6.8125 MiB for historical tiles, plus headers and mesh files. Use a new output directory each time.

**Archive gap** selects a position with valid mesh support but no old signal. In that case the command uses the fresh grid. The finder explicitly marks partial context. Clear **Complete context only** in the full chart to inspect those raw scores, and keep the warning with them. A zero center value alone cannot identify a blank column.

## Keep the right anchor

A point saved by **Save Villa point** or the archive command stores the original nominal center on the March bilinear mesh. The CT crop is centered at the nearest corrected pixel. For a fine-grid selection keep `--grid fresh` throughout, including when the archive has a gap.

```bash
python find_point.py 20260226123353 4043 2153 --grid fresh --restored calibrated --bookmark bend.json
python recover_point.py bend.json calibrated
python recover_point.py mark/bookmark.json mark/restored --cache cache --limit-mib 42 --output reopened
```

Use [restored meshes](../README.md#fix-only-the-meshes) for the first two commands. The last uses only the example above and its existing cache. `recover_point.py` checks the original segment, source-derived UUID, scan, point ID, grid, address, support and exact scanner XYZ against the verified mesh. It accepts a single unchanged point or its corresponding native export. It refuses edited geometry and other collections. These checks test internal consistency. Keep the original file if the point will be edited.

### Native round trip

Use the [geometry store and Python binding](STORE.md) with linking enabled. Keep the original store closed. The checker uses a temporary copy and restricts both ends of a link. The following commands assume the all-six `work/geometry` store and `work/restored` meshes. Run on a native Linux filesystem.

```bash
python check_bookmark.py work/geometry work/restored mark/bookmark.json --require-link --output mark-check.json
python bookmark_cases.py mixed work/restored mixed
python check_bookmark.py work/geometry work/restored mixed/*.json --output mixed-check.json
python bookmark_cases.py published work/restored published
python check_bookmark.py work/geometry work/restored published/*.json --require-link --output published-check.json
```

The point itself can survive even if the automatic surface link misses. Villa projects onto triangles. The rendered chart uses bilinear interpolation. On `20260226123353` a link from **4043, 2153** returned **4030, 2133** at a reported distance of just 1.97 voxels. Reopening its exported bookmark with the recovery code returned **4043, 2153**. The `near_link_limit` warning measures a different quantity, the gap at the same chart position. A small gap cannot guarantee where the closest triangle lands.

| Original selection | Exact point and recovered address | Link to same pixel | Link to different pixel | No link |
| --- | ---: | ---: | ---: | ---: |
| [Mixed examples, including extreme bends](../evidence/bookmarks-mixed.json) | 36 / 36 | 21 | 5 | 10 |
| [Two routes for 24 published sites plus a rounding control](../evidence/bookmarks-published.json) | 49 / 49 | 49 | 0 | 0 |

These sets deliberately have different selection rules. Neither estimates the automatic link failure rate. The checker verifies a conflicting scan is rejected, imports each point, attempts the link twice, exports the geometry, independently recovers the address and reopens the store read-only. `--require-link` additionally requires the native projection to return to the same pixel. `--no-export` omits the native export and recovery check.

## How the grids meet

Our [nominal grid convention](RENDER.md#why-use-the-same-nominal-spacing) has 20 original March centers per mesh interval. For each axis, an original index `i` has coordinate `(i + 0.5) / 20`. Divide that by the fine step and subtract the renderer’s centering offset. Round only the final index, with exact half ties upward. The offset includes a float32 conversion. Going back, take the floor of 20 times the actual float32 fine raster coordinate in mesh intervals. See [the implementation](../find_point.py) for the exact operations. Multiplying an address by 3.90 loses the pixel-center offset.

All **29,334,200** occupied original positions across the six images return to the same original integer pixel after the forward and reverse steps. Each covers three or four fresh positions per axis. The reverse sequence can move a fine mark by up to two pixels per axis. Another 435,400 nominal archive positions have geometry but no original signal. [Support records](../evidence/pin-domains.json) come from the stack columns. Padding remains outside the domain. The reader reports half-open fresh rectangles in JSON and inclusive ranges in the browser.

The **corrected** August T2 grid uses the same nominal indices as the original March chart. The published August raster uses a different spacing. Start at the corresponding calibrated address and check nearby tissue in the other acquisition. Never use a March scanner XYZ as an August position.

## Rebuild the offline finder

Extract a [complete chart](CHARTS.md). Use its `maps` directory, the original TIFF and [restored mesh pair](../README.md#fix-only-the-meshes). Repeat `--pair` for other segments in the same command.

```bash
python pin_view.py --pair 20260225160055 original.tif chart/maps --restored calibrated --output Find-a-point.html
```
The lookup includes direct [original CT links](SCANNERS.md) for March and the August T2 mesh at supported marks. The page omits online scanner links for archive gaps and hides the old destination during edits. Add `--may-cache inputs --fetch-may` to include the published May geometry where available. This optional step retrieves mesh files only. The five eligible surfaces have about 5.4 MiB of May XYZ files in total. Omit `--fetch-may` with a populated local cache. Segment `20260226123353` has no May mesh in this set.

The August address uses the same mesh location on the paired grid. In [18 checks against actual August CT](PAIRED-TEXTURE.md), the original address beat every tested nonzero offset in 17 fields. One field at segment `20260225160055`, row 2176 and column 1536 (tile start), lined up better one row above. Inspect the neighborhood before moving a mark. For the May estimate, transfer each unrounded March knot coordinate `q` to `(q + 0.5) × May size / March size − 0.5` before interpolating XYZ from four complete corners. Only positions inside the scanner dimensions are linked. The direct links do not check for a masked voxel or apply a fitted shift. Use [the two-scan test](LOCATIONS.md) to compare nearby positions before relying on an alignment.
