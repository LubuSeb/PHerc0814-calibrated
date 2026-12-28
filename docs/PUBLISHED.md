# Check positions chosen by another team

Open `Published-sites.html` from the chart bundle. Start at **Site 19** with **Perimeter fit** and switch between **Image pixel** and **Published fraction**. The first preserves a pixel on the original March image. The second keeps the printed position until the final sampling step. Here the apparent gain changes sign, from **+0.08937** to **−0.08897**. Keep the coordinate convention with the result.

The starting points are [24 public control positions](https://github.com/ChaseHendrick/Scrolls/blob/c1361e4224bd7749d63ba94d5155e055f5003763/docs/data/mesh-hypothesis/shift.json#L3421-L3465) on `20260225160055` from the [ChaseHendrick/Scrolls study](https://github.com/ChaseHendrick/Scrolls/blob/c1361e4224bd7749d63ba94d5155e055f5003763/scripts/experiments/2026-10-07-mesh-hypothesis/run_shift.py#L64-L84). We use the positions only. They were chosen where signal was visible, so the numbers describe selected locations on one chart. The May CT comes from a second acquisition of the same scroll. Shared geometry, uneven illumination and reconstruction artifacts can influence agreement.

## Two ways to keep a mark

The [sampling routine](https://github.com/ChaseHendrick/Scrolls/blob/c1361e4224bd7749d63ba94d5155e055f5003763/kit/meshaudit.py#L770-L798) uses fractions measured from image edges. The study records them to five decimal places.

* To follow a mark on the old image, multiply `v` by 2560 and `u` by 2540. Take the integer parts to find a zero-based row and column. Transfer the center of that pixel to the calibrated chart. At an exact tie choose the larger index.
* To follow a normalized position, map the fraction directly to the fine chart and then round. These positions can differ by a few fine pixels. Use `sites.json` to see both addresses, including their fractional values.
* The printed position at site 04 allows a second historical column. We preserve it as `04-alt1` and keep it out of the aggregates. It gives +0.13050 versus +0.12299 at the primary address after fitting. Direct snaps near a rounding boundary also remain uncertain.

All 24 positions, their 24 direct counterparts and the alternate column produced [49 recoverable bookmarks](../evidence/bookmarks-published.json). The software can recover their saved addresses. That alone cannot prove sheet identity.

## What repeats across scans?

Each field supplies a 640 × 640 patch around the March address. Compare the newly sampled CT at March plane 54 and the cubic enlargement of the historical layer against the same May level 1 samples. Use the [existing signed fine-detail score](TWO-SCANS.md) on the central 384 × 384 pixels. Positive values mean the selected frequencies agree in sign and phase on average.

| Image-pixel route | Fresh | Cubic | Difference | Higher | Higher than all four enlargements |
| --- | ---: | ---: | ---: | ---: | ---: |
| All sites, original placement | 0.14055 | 0.01237 | +0.12817 | 19/24 | 19/24 |
| All sites, perimeter fit | 0.13257 | 0.02114 | +0.11143 | 22/24 | 22/24 |
| Separated sites, original placement | 0.11591 | 0.00251 | +0.11340 | 10/13 | 10/13 |
| Separated sites, perimeter fit | 0.12899 | 0.01791 | +0.11108 | 12/13 | 12/13 |

Each field has equal weight. Differences use unrounded scores. The four alternatives are linear, Keys, cubic and Lanczos-4. The last column lets the archive pick the strongest interpolation separately for each field.

**The fit increases the win count but reduces the mean advantage.** It chooses a May shift from ±4 pixels on each axis using the perimeter of the old cubic image at lower frequencies. The fitted center is scored once using that shift for every March method. Sites 05 and 18 favor cubic (−0.04822 and −0.01416). Pairing each May center with the farthest new March center gives mean agreement 0.00387. The direct-fraction sensitivity check gives 21 of 24 wins and +0.10445 on average after fitting. The fitted direct route also loses at site 19.

Sixteen pairs of 640-pixel fields overlap. The separated comparison excludes overlaps with the earlier same-chart checks, then keeps nonoverlapping fields in source order. These are 01, 02, 04, 05, 06, 07, 08, 09, 10, 14, 16, 17 and 22. These counts describe the observations. They are unsuitable for independent-trial confidence estimates. See the [frequency and mesh-cell controls](FIELD_SPECTRUM.md) for a stricter test of how much agreement remains.

## Repeat with the public inputs

Use the [preview dependencies](../requirements-preview.txt) from the source directory. Obtain the [original March TIFF](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/segments/20260225160055-auto_grown_20260225160055913/ink-detection/PHerc0814-20260225160055-2.399um-0.22m-78keV-volume-20260309142202-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif) as `original-march.tif` and [shift.json](https://raw.githubusercontent.com/ChaseHendrick/Scrolls/c1361e4224bd7749d63ba94d5155e055f5003763/docs/data/mesh-hypothesis/shift.json) under its original name. Keep the original file bytes. Both inputs are hash-checked. Supply the meshes from `PHerc0814-Start.zip` and the maps from `PHerc0814-20260225160055-chart.zip`. The following example uses their original extracted folder names.

```bash
python published_sites.py shift.json original-march.tif PHerc0814-Start/meshes locations --maps PHerc0814-20260225160055-chart/maps
python published_fields.py shift.json original-march.tif PHerc0814-20260225160055-chart/maps --cache inputs --fetch --site 1 --output first.json
```

The first command is offline. The second checks a single location. It used 65 files and 121,812,892 bytes of additional inputs on a cold cache. The full comparison uses about 2.5 GB including those files. Supply new outputs and keep the cache. Omit `--fetch` when all files are present.

```bash
python published_fields.py shift.json original-march.tif PHerc0814-20260225160055-chart/maps --cache inputs --fetch --output primary.json --direct direct.json --view Published-sites.html
```

[Primary results](../evidence/published-fields.json) · [Direct sensitivity](../evidence/published-direct.json) · [Pinned inputs and design](../study/published-check.json.gz) · [Original-point guide](POINTS.md) · [Credits and limits](../NOTICE.md)

Compare the addresses, shifts and central pixel hashes exactly. Allow small floating-point differences in scores. The predictions are used for their original coordinate frame and for locating the CT section. No ink labels enter this comparison.
