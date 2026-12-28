# Which fields can Scan-bridge use?

[Overview](../README.md) · [Original workflow](BRIDGE.md) · [All 1,200 decisions](../evidence/chart-keys.json) · [Fixed positions](../evidence/bridge-charts.json)

**The original scale correction restores five placements.** A separate change to the reference image supplies a usable sixth placement. These measure different effects. If you have an older result, keep its reference and coordinates. Changing the reference moves the first accepted window on three previously usable segments and drops some of the older candidates.

## Try the sixth segment

Extract `PHerc0814-Chart-keys.zip` (54,563,740 bytes). It contains the score, support and context TIFFs and two records for each March chart. The same five files are in each full chart's `maps` folder. Use the [pinned Scan-bridge checkout and dependencies](BRIDGE.md#original-code-replay). Run from the source kit.

```bash
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260225160055 --chart-key PHerc0814-Chart-keys/20260225160055 --fetch --output choices.json
```

Read `selection` for the historical result and `tested` for the new one. Here the historical result stays empty. The new one is `[1800, 1360]`, the top left corner in **August row, column order**. The first draw still fails. The output also preserves the full series of active counts under `key_comparison.first_200`. The candidate order comes from the original mesh name, the original seed and the restored T2 geometry. Use a new output file for every run. Omitting `--fetch` makes missing cache entries an error.

![Historical and fresh reference values for the first two draws, with Reader output in the third column](../evidence/key-selection.png)

The historical March prediction has no active pixels in either field. The first fresh field has 3,723. The second has 36,779 of 147,456, including 28,988 in the central 320 × 320 region. All positions have support, and 147,336 have complete context. None of the 120 excluded positions are active. Activity here means a filtered value over 0.5. **This is a way to choose a field. It does not show that the highlighted pixels contain ink.**

With the extra CPU packages from the [original replay](BRIDGE.md#original-code-replay), repeat the model runs at that second field.

```bash
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260225160055 --chart-key PHerc0814-Chart-keys/20260225160055 --direct --fetch --output second.json
```

Our empty cache needed 96,853,093 bytes of public inputs for this segment, excluding the local chart, source checkouts and dependencies. The three Reader correlations with the local key were 0.4199 on August, 0.3405 at unchanged coordinates in December and 0.4794 after carrying the surface into December. August and December are reconstructions of the same acquisition. The reference is a separate March prediction. Adding `--depth Depth` with the 28-plane August product gave 0.4192 from that stack. All correlations use the central 320 × 320.

## Same 200 candidates per surface

We changed only the input image of the upstream `Key` on the restored step-20 T2 mesh. The original [selection rule](https://github.com/Tyleresch/scan-bridge/blob/905cedad15d5da4b8fe1e33d23d266efceb9abbb/evidence/ink.py#L163-L205) accepts a 384 × 384 window when at least 7,373 pixels are active. We repeated it with the calibrated March `score.tif` and checked the same first 200 origins per surface even after a successful placement. These windows overlap. A passing window on one chart may depict the same material as one on another chart.

| Segment | Both pass | Historical only | Fresh only | Neither | First passing draw, old → fresh | Fresh start |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 20250928235954 | 9 | 5 | 67 | 119 | 6 → 3 | 400, 1720 |
| 20260225160055 | 0 | 0 | 188 | 12 | none → 2 | 1800, 1360 |
| 20260226110425 | 29 | 6 | 119 | 46 | 2 → 1 | 260, 2720 |
| 20260226113324 | 19 | 0 | 171 | 10 | 10 → 1 | 1380, 580 |
| 20260226121302 | 25 | 0 | 171 | 4 | 1 → 1 | 640, 860 |
| 20260226123353 | 12 | 4 | 159 | 25 | 1 → 1 | 760, 3320 |
| Total | 94 | 15 | 875 | 216 | | |

Historical choices pass on 109 draws. Fresh choices pass on 969. The two prediction recipes have different score distributions. **More passes do not imply better discrimination.** In particular, re-running the same Canonical model on an enlarged archived stack also admits the second position on `20260225160055`. See the [matched input comparison](VALIDATION.md#the-first-two-candidates-on-055).

### Controls on selection

- The unchanged upstream filter uses the shape ratio, an even four-pixel box and interpolation. Repeating the old display values on the new grid before that filter gave the same 1,200 decisions as the old grid.
- Correcting the box centroid to the registered position, or taking the nearest registered display byte, preserved all 1,200 fresh decisions. At the second position on `20260225160055` the activity counts were 36,747 and 36,753, respectively. Neither equals the upstream count.
- We required **every** contributor to the filter to have support, then repeated the check with complete context. We kept the original denominator and treated excluded samples as inactive. Basic support changed no decision. With complete context one previously passing draw on `20260226123353` failed. The first choice on each surface stayed fixed. Across all six surfaces, 23 rejected draws have enough excluded context that they could pass if all those sites were active. The [full record](../evidence/chart-keys.json) reports them as ambiguous.
- Intersecting that strict mask with historical column support left all six first selections unchanged. On `20260226110425` this retained 49,418 of 50,245 active positions. Record the mask and reference if using these coordinates in another analysis.

## Repeat the first selection on each chart

The [six direct replays](../evidence/bridge-replays.json) use the first accepted location under the fresh key, then keep it fixed within each row. The columns give Pearson correlation of Reader with that filtered March prediction in the central 320 × 320 region. August and December refer to two reconstructions of the same acquisition. “Carried” uses the surface transformed into December coordinates. “From ZIP” uses the August depth package with the [Scan-bridge slab convention](BRIDGE.md).

| Segment | August direct | From ZIP | December unchanged | December carried |
| --- | ---: | ---: | ---: | ---: |
| 20250928235954 | 0.6119 | 0.6190 | 0.1246 | 0.6461 |
| 20260225160055 | 0.4199 | 0.4192 | 0.3405 | 0.4794 |
| 20260226110425 | 0.3994 | 0.3992 | 0.0435 | 0.4200 |
| 20260226113324 | 0.6351 | 0.6351 | 0.2917 | 0.5548 |
| 20260226121302 | 0.4050 | 0.4010 | 0.0157 | 0.4858 |
| 20260226123353 | 0.5064 | 0.5029 | 0.0257 | 0.6484 |

All six first choices can be scored from the August packages. On the full fields, using the ZIP in place of direct August sampling changed 2,930 of 884,736 classifications at the diagnostic threshold of 0.5. Saving and reopening the carried mesh before reading December changed 3,152 classifications relative to the in-memory transfer. These are counts of score changes across a threshold. They have no ground-truth interpretation.

The results above depend on which field passes first. Comparing them to a different position chosen by a historical map would change two variables at once. The next test holds the location fixed.

## Keep the position fixed instead

This answers a different question. Take the five older placements and the six first whole fields chosen by geometry alone. Two coincide, leaving nine distinct fields. Keep Reader unchanged. Compare its output with both the historical key and the **nearest registered floating-point** March prediction on the same pixels. We required complete local context and historical column support in the 320-square interior. This route does not use a four-pixel display filter.

```bash
python replay_bridge.py --upstream ../scan-bridge --cache in --segment 20260225160055 --geometry --direct --compare-chart PHerc0814-20260225160055-chart/maps --fetch --output fixed.json
```

Use the full extracted chart. `--geometry` puts this example at `[1180, 1680]`. Without that option the historical key on this surface supplies no location. On the other five segments omit `--geometry` for the original placement. The `fixed_position` record gives the sample count and both correlations for each mask. The prepared results include this [comparison for all nine fields](../evidence/bridge-charts.json).

Median Pearson correlation with the carried December prediction went from −0.011 to 0.418 across the nine fields. Seven improved. The two losses were `20260226121302` and `20260226123353`. Among the five historical choices alone the medians were −0.011 and 0.486, with three improvements. Among the six geometry choices the medians were 0.171 and 0.452, with four improvements. These sets overlap. This measures agreement between models at fixed locations, with no labeled answer.
