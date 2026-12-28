# Registered PHerc0814 export

This folder contains derived CT images, support masks and model scores. The bundle records the exact segment, scan and crop. It omits the original scan, full rendered depth stack and model weights.

### Data credit

G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. [Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge.

Source data and geometry come from the [Vesuvius Challenge collection](https://scrollprize.org/data), volume `PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr` on [public S3](https://vesuvius-challenge-open-data.s3.amazonaws.com/). The source kit's `segments.json` and `sources.json` identify the relevant TIFXYZ files and block manifests. See `bundle.json` for the identifiers and `maps/registration.json` for the transforms and file identities.

The [data terms](https://scrollprize.org/data#licenses) specify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless a particular asset states otherwise. Keep the notices and indicate changes. The workflow software license does not relicense the data or model.

### Changes

Mesh sampling was recalibrated while keeping the XYZ coordinates. The [Villa renderer](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) produced surface-aligned CT. [Canonical](https://huggingface.co/scrollprize/ink_canonical_2um/tree/075855bc69317ef6febf39a0d9d687b27d2b7c29) produced interpolated model scores on the selected region. The export adds masks and a center plane. Some bundles contain only a small crop. Predictions have no ink ground truth here. No reading is claimed.

See [Villa #3153](https://github.com/ScrollPrize/villa/issues/3153) for the original report by daskaersan. Review the [publication guidance](https://scrollprize.org/faq) before sharing derived material.
