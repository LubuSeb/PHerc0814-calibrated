# Can smooth texture or mesh seams account for the agreement?

This post hoc check uses the same 13 separated fields on PHerc0814 segment
`20260225160055`. The March and May images come from different scans of one
chart with shared geometry. These are repeated measurements on a single surface.

## Repeat the comparison

Run from the calibrated kit using the [same cache](PUBLISHED.md) and inputs, including
[Original published positions](https://raw.githubusercontent.com/ChaseHendrick/Scrolls/c1361e4224bd7749d63ba94d5155e055f5003763/docs/data/mesh-hypothesis/shift.json),
the original full March prediction TIFF, complete calibrated maps with
`complete.json`, and the archive, May CT and May mesh cache. The optional
`--remap` check also reads the original March fine mesh from the same
`inputs/PHerc0814` tree. Use a new report path. Keep `--fetch` to obtain missing pinned inputs. Once the cache is complete, omit it for an offline run.

```sh
python -m unittest test_field_spectrum
python field_spectrum.py shift.json original-march.tif registered/maps --cache inputs --fetch --remap --output spectrum.json
```

The underlying study visits all positions. The supplement keeps the fixed
13, verifies their starts and perimeter fits and scores CT alone. Each field
has equal weight. The comparator takes the best signed cosine **per field**
over linear, Keys, cubic and Lanczos-4 enlargements, giving it access to May
when choosing among the four.

| March vs May | Fresh | Best archive | Mean gain | Fresh losses |
|---|---:|---:|---:|---|
| Whole, zero shift | .09364 | .02572 | .06791 | 01, 04, 05, 16, 22 |
| Whole, fitted | .09888 | .03027 | .06861 | 05, 06, 17, 22 |
| Cell interiors, zero shift | .11394 | .01814 | .09580 | 01, 04, 05, 16 |
| Cell interiors, fitted | .11616 | .03985 | .07631 | 05, 07, 17 |

## What changes

- **Whole field** uses an orthonormal DCT-II on the central 384 × 384 pixels. Keep
  frequencies reaching 12/64 cycles per pixel on either axis and radius at
  most .29. The archive grid’s nominal one-axis limit is .128124. The
  half-sample Hann taper moves each DCT index at most two places. Modes
  through 141 on both axes cannot enter the first retained index of 144.
- **Cell interiors** split both axes at every cell change in either mesh after
  applying the May shift. Pool coefficients from rectangles at least 22 pixels
  each way. On at least one axis of length N, require an index above
  `floor(.32 N) + 2` to exclude leakage from modes at or below .16 on
  both axes. This retains 64.4% of pixels at zero shift and 63.0% fitted,
  changing the weighting as well as avoiding seams.
- **Archive span** projects the whole March vector off the four enlarged
  archives at all nine one-pixel offsets including zero. Normalize the 36
  columns and keep singular values above `1e-10` times the largest.
  The fitted residual dot product divided by the *original* norms is .09211.
  March retains 96.5% of its band energy.

## Smooth control

Give both scans exactly the same smooth chart texture, constant through
depth. Keep DCT modes up to .16 per axis from March or .128124 from the
cubic archive on a 448 square. Project the eight neighboring CT voxels onto
each scan’s local tangent, evaluate the texture by cubic spline and combine
trilinearly. At fitted placement the two mean absolute dot products in observed
units are .000048 and .000029. Even the mean products of simulated-to-observed
norm ratios are only .00167 and .00089. These bound just those simulations.
The checks cannot rule out nonlinear reconstruction, depth-dependent texture,
registration errors or image-driven mesh effects. They establish neither
instrument resolution nor ink identity.

[Reference results](../evidence/published-spectrum.json) · [Back to the 24 sites](PUBLISHED.md)
