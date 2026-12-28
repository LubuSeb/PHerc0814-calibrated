# Which files do I need?

[Overview](../README.md) · [Install a selection](HANDOFF.md) · [Small CT crops](TILES.md) · [March coordinates](POINTS.md) · [Attribution](../NOTICE.md)

Start with **one** surface. The source archive `Calibrated-PHerc0814.zip` contains the programs, this guide, [an offline viewer](../Open-PHerc0814.html) and small worked examples. Complete meshes, model outputs and depth stacks are separate assets. Verify the files against the hashes in this version of the kit. Use the original release assets, including their exact filenames. A source tree alone cannot replace a data asset.

| I want to… | Download |
| --- | --- |
| See the difference and export a profile | Just `Open-PHerc0814.html`, about 5 MB. Open locally. |
| Inspect a real March stack offline | [One 19 MB ZIP](#one-march-example) with 109 CT planes, predicted scores and a saved point. |
| Install a full August stack and score map | Source kit and the [three files below](#three-files-for-the-first-install). |
| Try a 128 × 128 March field at full depth | Kit, then [four compressed blocks](TILES.md#try-a-march-mark) totaling 7,083,463 bytes from a host supporting HTTP ranges. |
| Check whether another workflow can place the surfaces | Kit and 6.46 MiB of public inputs using [check_bridge.py](../README.md#repeat-an-external-workflow). |
| Find a mark in a March TIFF | `Find-a-point.html` and the matching `PHerc0814-<id>-chart.zip`. Copy its `Chart.html` beside the finder as `Chart-<id>.html`. [Example](POINTS.md#open-an-existing-point). |
| Look at one full March map | Its `PHerc0814-<id>-chart.zip` alone. Extract it and open `Chart.html` locally. |
| Install map files and meshes without their CT | Kit, `PHerc0814-Start.zip` and the selected map archive. Use `--maps-only`. |

## One March example

Download `PHerc0814-20260226123353-sample.zip` (18,931,289 bytes). Extract it and open `Surface.html`. Pick **Overlay**, then **Outside mask**. The CT remains visible when predictions are missing. Choose **Example** to return to the center of the scored area. Each sample has an independent viewer, a 384 × 384 × 109 CT stack, a scored 128 × 128 center, the two restored meshes and a saved point with scores from both scans.

The viewer inside the ZIP shows **plane 54**. For every plane and its archived counterpart, open the separate `Planes-20260226123353.html` download in a browser. It works offline on its own. Both sample locations differ from the regions in the six-field benchmark. The [stack comparison](DEPTH.md#compare-all-109-planes-in-a-browser) explains the registration.

For a second region use `PHerc0814-20260225160055-sample.zip` (19,542,263 bytes). Unpack either example beside the extracted kit to [check it offline](MAPS.md#verify-an-example-without-rerunning-the-model). Its companion is `Planes-20260225160055.html`. Both sample archives are separate from the full-size downloads. Their SHA-256 digests are in the [sample comparison](../evidence/example-comparison.json).

## Three files for the first install

Pick **August T2** on segment `20260226110425`. Put these three archives in a folder named `downloads`. Keep them zipped. Their combined size is 326,375,580 bytes. Allow another 208 MB plus filesystem overhead for the installed tree. The installed map has a support mask. The reduced JPEG is for browsing.

- `PHerc0814-Start.zip` provides the corrected meshes.
- `PHerc0814-August.zip` provides the registered Reader maps.
- `PHerc0814-20260226110425-depth28.zip` provides all 28 CT planes and their pyramid levels.

With Python 3.12 or newer, from the extracted kit, run

```bash
python get_selection.py --segment 20260226110425 --renderer coarse28 --folder downloads
python handoff.py --segment 20260226110425 --renderer coarse28 --source downloads --stage p8
python handoff.py --verify p8
```

The first command lists missing files and checks local copies without using the network. The second verifies all three archives and writes a new directory. The third checks the installed tree. On Windows choose a short new destination such as `C:/vc/p8`. For full size and mask paths or native Villa checks continue with the [local catalog](HANDOFF.md#start-with-one-august-stack).

## Download a selection by name

To use an HTTPS release, replace `RELEASE_DIRECTORY` below with the common prefix of the asset links. For GitHub releases this is `https://github.com/OWNER/REPOSITORY/releases/download/TAG`. Choose the release tag from the asset link. Avoid the temporary address after a redirect. The downloader uses the standard library. The download drive must support hard links.

```bash
python get_selection.py --segment 20260226110425 --renderer coarse28 --folder downloads --base "RELEASE_DIRECTORY" --fetch
```

Only the missing files are requested. Every new file must match its expected length and SHA-256 before it appears under its final name. After an interruption, repeat the command. Completed files are retained and an interrupted file starts again. A conflicting local file stops the command. Check and move that file aside yourself before retrying. Keep one copy of each file.

The default limit is **512 MiB** of new file payload, excluding headers, redirects and overhead. Use a plan first and raise `--max-mib` explicitly for larger selections. `--segment` selects one ID. `--all` selects all six IDs. Omit `--renderer` to select both scans. `--maps-only` omits depth stacks. The shared August map ZIP includes predictions from both depth conventions. The separate 29-plane CT stacks and supplementary analyses are outside the download selection.

## March installation without a joined ZIP

**Already have the joined ZIP?** Put it in `downloads` or `downloads/Depth`. The planner verifies and reuses it instead of requesting the pieces. Leave `--pieces` out of the installation command. If the ZIP is elsewhere, use `--maps-only` to download just the mesh and map files. Put them alongside the joined ZIP and install from there without `--maps-only`. For a mix of joined and split surfaces, install each segment in its own directory.

The next example takes **7,911,344,481 bytes** of archives plus the space reported by `handoff.py` for the installed tree. To plan, download and install from the five pieces, use

```bash
python get_selection.py --segment 20260225160055 --renderer fine --folder downloads
python handoff.py --segment 20260225160055 --renderer fine
python get_selection.py --segment 20260225160055 --renderer fine --folder downloads --base "RELEASE_DIRECTORY" --fetch --max-mib 7600
python handoff.py --segment 20260225160055 --renderer fine --source downloads --pieces downloads --stage m55
```

`--pieces` applies only to March CT. Leave it out for a joined ZIP, for August alone or for maps alone. Each piece is at most 1,900,000,000 bytes. Keep all pieces together. [How to verify or join them](HANDOFF.md#large-march-archives).

## Bytes per selection

The counts include the starter mesh archive, even for one surface. March maps include the complete chart archive. Paired installs share the starter archive. The last column counts depth pieces alone. Use the plan to see which files carry over between selections.

| Surface | August 28 | March map and mesh | March with CT | Both with CT | March pieces |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20250928235954 | 327,250,238 | 422,641,111 | 11,683,952,147 | 12,009,613,851 | 6 |
| 20260225160055 | 263,195,568 | 291,470,917 | 7,911,344,481 | 8,172,951,515 | 5 |
| 20260226110425 | 326,375,580 | 430,919,638 | 11,636,815,456 | 11,961,602,502 | 6 |
| 20260226113324 | 332,311,754 | 448,704,340 | 12,007,339,159 | 12,338,062,379 | 7 |
| 20260226121302 | 333,958,833 | 449,087,469 | 12,123,774,334 | 12,456,144,633 | 7 |
| 20260226123353 | 333,002,361 | 447,092,951 | 12,153,155,048 | 12,484,568,875 | 7 |

All twelve installations together use **52 distinct files**, 68,764,287,030 bytes. That is [20 original ZIPs](../handoff.json) with the six March depth archives sent as [38 pieces](../depth-parts.json). The source, optional checks and standalone viewers are extra. The original acquisition data and model checkpoints are separate.

## Optional checks

- `PHerc0814-Chart-keys.zip` has the small [placement references](KEYS.md). Use these when you do not have the full charts.
- `PHerc0814-Followup.zip` contains sealed predictions and comparison records for the [seven-surface follow-up](FOLLOWUP.md). The replay reads the annotations separately.
- `PHerc0814-<id>-depth29.zip` is a [centered August comparison](DEPTH.md). An August installation needs `depth28`.
- `PHerc0814-Sampling.zip`, `PHerc0814-Scores.zip` and `PHerc0814-Areas.zip` supply the [supplementary measurement checks](VALIDATION.md).

The CT data, derived meshes, predictions, masks and excerpts retain their [source credit and terms](../NOTICE.md). Include the scan credit when sharing a derived view or CSV.
