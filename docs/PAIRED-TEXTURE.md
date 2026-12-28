# Does the same address find similar texture in August?

A historical March pixel and a calibrated August T2 pixel share a nominal chart address. We compared the CT itself at 18 locations. The original address had the strongest central texture agreement in **17 of 18** fields, including a comparison with every nonzero integer offset in the search. Use this correspondence to find a neighborhood. Keep the original bookmark and check local anatomy.

## Repeat the check

From the kit root with the [preview dependencies](../requirements-preview.txt) installed, run

```bash
python paired_texture.py --august evidence/paired-august.npz --cache inputs --fetch --output texture.json
python -m unittest test_paired_texture
```

The sample contains three 29 × 128 × 128 uint8 CT tiles per segment from the centered August control. Each tile is checked against the kit's full-depth pixel hashes. The command reads 18 historical March blocks, up to 30.66 MiB before retries. Omit `--fetch` with a populated cache. Supply a new output name. Add `--restored calibrated` to repeat selection from the [restored meshes](../README.md#fix-only-the-meshes).

For a separate replay, replace `evidence/paired-august.npz` with a directory containing all six [depth29 ZIPs](DEPTH.md) or their extracted folders. Keep the original names and provide one copy per segment. The code checks the cropped tiles in either route. [Reference results](../evidence/paired-texture.json) include every address, candidate chosen on the perimeter, central result and control.

## What changes with the address?

| August comparison | Mean signed correlation | Fields where the original scored higher |
| --- | ---: | ---: |
| Original address | 0.5447 | — |
| Strongest of four immediately adjacent lateral positions | 0.4283 | 17/18 |
| Strongest of 48 lateral offsets | 0.4295 | 17/18 |
| Strongest of four depth offsets | 0.4359 | 18/18 |
| Strongest of all 244 nonzero offsets | 0.4547 | 17/18 |
| Next selected field on the same segment, cycling through all three | 0.0046 | 18/18 |

The strongest alternatives are post hoc stress tests. Each gets the benefit of choosing its best offset on the scored center of each field. Separately, we selected one of all 245 offsets, including zero, using only the perimeter. That choice scored **0.5505** on the center. Refitting the wrong locations in the same way gave **0.0037**.

**Exception.** On `20260225160055`, the tile starting at archive row 2176, column 1536 scored 0.4493 at zero. One August row above scored 0.5534. One column left also scored higher at 0.4594. The perimeter picked one row up. This field accounts for the entire mean gain from perimeter fitting. Keep the original location.

## Method and limits

- Each segment contributed a tile near the mean valid vertex and two more chosen successively to maximize distance from the closest prior tile. The selection used complete geometry with two spare mesh intervals and available blocks in both scans. All 18 passed the complete-column screen. A zero intensity at a particular depth is allowed.
- Compare the **old 109-plane March archive** with the **calibrated 29-plane August T2 control**. Both have 20 nominal samples per mesh interval. August plane 14 is centered. March planes are integrated as piecewise constant slices into nine bins of width 9.362 / 2.399 layers about plane 54. Subtract a Gaussian blur in each plane (sigma 1, radius 2), then compute one Pearson correlation over all nine planes in the 64 × 64 center. Average the 18 field correlations equally.
- Offsets are added to August in depth, row, column order. Search ±2 in depth and ±3 per lateral axis. The fit uses `[5,123)²` excluding `[21,107)²`. The center uses `[32,96)²`. Including the blur and all shifts, the chart pixels used by these regions are disjoint. Both scans can still share local structure across that boundary.
- These are exploratory observations on one scroll. They cannot establish exact landmark registration, subpixel precision, the correct sheet, a preferred sampling calibration or ink accuracy. The test uses no predictions. See [data credits and terms](../NOTICE.md).

