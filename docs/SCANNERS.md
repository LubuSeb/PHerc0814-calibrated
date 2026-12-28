# Open the original CT at the selected point

Open `Inspect.html` from [the example below](#rebuild-the-comparison) locally. Move the crosshair with the arrow keys. Choose **Mesh start** or **Local candidate** to change the proposed correspondence in May. The March address and its August companion stay fixed. Only the May link moves.

The links beside the coordinates open the [public Neuroglancer viewer](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/_apps/ng/index.html) online. The page works offline until you choose a link. The viewer downloads image blocks as needed. Its traffic depends on window size, zoom, caching and panning. Wait for the image to load before interpreting a zero. The viewer URL contains the selected coordinates and public volume path. It may be visible in browser history.

## One check that catches a half-voxel error

The starting point is March chart `20260225160055` at row 5775, column 7883. Use the original mesh position for this check. On all three scans, the viewer uses level-zero XYZ with integer voxel centers. A surface value is generally an interpolation and can differ from the value at the nearest voxel. May's displayed surface is sampled on level 1. Its link still goes to full-resolution coordinates.

| Scanner | Nearest X, Y, Z | Byte from CT | After adding 0.5 on all three axes |
| --- | --- | ---: | ---: |
| March 2026 | 11306, 11444, 18771 | 115 | 112 |
| August 2025 | 3161, 3379, 5035 | 158 | 150 |
| May 2026 | 8696, 9870, 31617 | 117 | 110 |

Run the following command next to [the recorded observations](../atlas-proof.json). It reads three SHA-256 verified raw blocks, 6 MiB in total, using Python 3 and the standard library.

```sh
python check_atlas.py --fetch
```

Alternatively use `python check_atlas.py --cache inputs` with a local mirror. The directory immediately below `inputs` must be `PHerc0814`. The test reads the archived values returned by the Atlas viewer on these blocks, then compares them to the public voxel bytes without launching a browser. The observations were made with the viewer build identified in the JSON, served locally with the original metadata and one real block per scan. Each set of 21 covers the mesh address, its nearest voxel, six axis neighbors, 12 positions bracketing the rounding boundaries and one deliberately shifted point.

## Rebuild the comparison

From the full calibrated kit with the preview dependencies, run

```sh
python locate_patch.py --at 20260225160055 5775 7883 --cache inputs --output paired --fetch
```

Open `paired/Inspect.html`. This reproduction reads 56 March blocks and 64 May blocks, 240 MiB excluding headers and meshes. The August mesh supplies positions. August and full-resolution May voxels for the smaller check need separate data. The link carries continuous XYZ. The viewer stores position at single precision. Keep the original row, column and `pair.npz` for exact return.

**Scope**  
This checks coordinate handling at one location. The perimeter fit moves May by one row down and one column left. Broader features prefer a different shift, and some values reach the limits of the intensity range. Use the two placements to inspect nearby tissue. Neither establishes which sheet is correct or whether a feature is ink.

[Source and reuse](../NOTICE.md)
