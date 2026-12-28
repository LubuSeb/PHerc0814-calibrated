# Work with Villa directly

[Overview](../README.md) · [Render](RENDER.md) · [Predictions](MAPS.md)

Keep the geometry, scan identifier, sampling phase, score and support together. The twelve original mesh folders all use `output_tifxyz` internally. Ingesting that string as the sole ID would make different surfaces indistinguishable. [to_store.py](../to_store.py) assigns a separate deterministic namespace per source and repair version. XYZ stays in full-resolution voxels with scale factor 1 and the appropriate volume ID.

The coarse grid admits an exact 20-pixels-per-knot channel layout. The fine grid does not. This kit keeps fine predictions as registered external rasters. The following workflows exercise the command-line tools and native Python interfaces. Automatic selection or display by a particular VC3D build has not been tested.

## Ingest calibrated meshes and coarse results

For the Python steps, start at the kit root and install the [preview dependencies](../requirements-preview.txt) with `python -m pip install -r requirements-preview.txt`. The import checks use NumPy and tifffile.

Use the pinned [Villa checkout](RENDER.md#build-the-reference-renderer) and a native Linux filesystem with normal SQLite locking and support for no-replace renames. The export path requires those features. A Windows Subsystem for Linux 1 filesystem failed that rename here. A full Linux kernel succeeded without source edits. See [object-store build requirements](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store) and [ingestion instructions](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/docs/ingestion.md). Install the C++ dependencies, including Boost, concurrentqueue, SQLite and OpenCV, first.

```bash
VILLA="$PWD/work/villa"
cmake -S "$VILLA/vc_object_store" -B work/tools -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVC_OBJECT_STORE_BUILD_TOOLS=ON \
  -DVC_OBJECT_STORE_BUILD_SERVER=OFF -DVC_OBJECT_STORE_BUILD_ADAPTERS=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_vc_reader=TRUE \
  -DVC_OBJECT_STORE_BUILD_LINKING=OFF -DVC_OBJECT_STORE_BUILD_TESTS=OFF \
  -DVC_OBJECT_STORE_BUILD_PYTHON=OFF -DVC_READER_ENABLE_CUDA=OFF
cmake --build work/tools --target vc_object_ingest vc_object_export -j 2
python restore.py all work/restored --fetch
python to_store.py all --restored work/restored \
  --ingest work/tools/bin/vc_object_ingest --export work/tools/bin/vc_object_export \
  --author "local-replay" --output work/geometry
```

The author value is a local edit label. Use a new directory for the store. A successful export checks each vertex and the coordinate frame, then checks the SQLite database and writes `index.json`. The database can contain absolute machine paths. Treat it as a local working copy.

For a **single pair** with both phases, finish [both Reader runs](MAPS.md#coarse-scan-and-reader-v3) for `20260225160055` first.

```bash
python check_import.py --restored work/restored --reader work/reader28
python check_import.py --restored work/restored --reader work/reader29
python to_store.py 20260225160055 --restored work/restored \
  --ingest work/tools/bin/vc_object_ingest --export work/tools/bin/vc_object_export \
  --reader work/reader28 --reader work/reader29 --require-both \
  --author "local-replay" --output work/paired
```

For the twelve-map version, use `all` with twelve `--reader` arguments, two for each segment. Keep `--require-both`. The coarse surface has four channels, `reader28_prob`, `reader28_support`, `reader29_prob` and `reader29_support`. Each pair has a registration in `registrations/`. The fine surface is geometry only.

## Read actual stored rectangles

A Python binding is optional. The [object-store wheel](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/pyproject.toml) at this revision requires Python 3.14 or newer. The test here used the native CMake target with CPython 3.13, independently of the Python 3.12 model environment. The examples below show the CMake path. Use a separate environment with the corresponding Python development headers, CMake, Ninja, NumPy and nanobind.

```bash
python -m pip install numpy 'nanobind>=2.10.2'
cmake -S "$VILLA/vc_object_store" -B work/store-python -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVC_OBJECT_STORE_BUILD_TOOLS=OFF \
  -DVC_OBJECT_STORE_BUILD_SERVER=OFF -DVC_OBJECT_STORE_BUILD_ADAPTERS=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_vc_reader=TRUE \
  -DVC_OBJECT_STORE_BUILD_LINKING=ON -DVC_OBJECT_STORE_BUILD_TESTS=OFF \
  -DVC_OBJECT_STORE_BUILD_PYTHON=ON -DVC_READER_ENABLE_CUDA=OFF \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build work/store-python --target vc_object_bindings -j 2
export PYTHONPATH="$PWD/work/store-python/python"
export LD_LIBRARY_PATH="$PWD/work/store-python${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python read_coarse.py work/paired 20260225160055 28 --check-store --save work/center.npz
python verify_store.py work/paired --output work/store-check.json
```

`read_coarse.py` decodes the grid and the requested channel rectangles. Supply `--box ROW COL HEIGHT WIDTH` for a custom area. A missing score is NaN. `--check-store` also verifies the whole database byte-for-byte against its own index. Reopening for edits can change the file even when geometry is the same. Keep a clean copy of the complete folder for this check.

The full validation read 150 horizontal stripes, up to 193 rows at a time, via `vc_object_store`. All 12 score digests and 12 mask digests matched their original TIFF pixel arrays. Each phase retained 29,769,600 supported sites. The two phases cover the same sites. At `20260226123353`, 29 planes, `--box 27 135 9 15`, 90 scores were valid and the remaining 45 were absent. [Full readback](../evidence/store.json).

## Fine raster crops

The default [crop reader](../read_map.py) needs the preview environment. The optional `--native` and `--ct` checks need [vc_reader](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) and the companion Python source from the same commit. Here is the x86-64 Linux build layout used in the test. Use a fresh binding destination, with Python development headers and the preview dependencies installed.

```bash
python -m pip install -r requirements-preview.txt 'nanobind>=2.10.2'
cmake -S "$VILLA/vc_reader" -B work/reader-python -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVC_READER_BUILD_PYTHON=ON \
  -DVC_READER_ENABLE_CUDA=OFF -DVC_READER_BUILD_NATIVE_TESTS=OFF \
  -DVC_READER_BUILD_EXAMPLES=OFF -DPython_EXECUTABLE="$(command -v python)"
cmake --build work/reader-python --target _catalog _reader _thinning _views _transforms -j 2
mkdir work/reader-bindings
cp -R "$VILLA/vc_reader/src/vc_reader" work/reader-bindings/
cp work/reader-python/_*.so work/reader-bindings/vc_reader/
export PYTHONPATH="$PWD/work/reader-bindings"
export LD_LIBRARY_PATH="$PWD/work/reader-python${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DIR=work/sample
RUN="$DIR/run"
ID=20260225160055
python read_map.py "$DIR/maps" --stack "$RUN/stack.zarr" --proof "$RUN/verified.json" \
  --start 131 157 --size 89 71 --sensitivity "$DIR/sensitivity" --native \
  --save "$DIR/native.npz"
```

This tests the unresampled float raster, masks and exact center of the native stack. It needs no raw CT. For a separate surface-coordinate check add the following options on a new run with another `--save` path.

```bash
--ct work/cache/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr \
--mesh "$RUN/restored/$ID/$ID-on-20260309142202-2.399um.tifxyz"
```

The surface sampler accepts integer UV. Its samples are near the native pixel centers, so the additional check evaluates the independent sampler at those integer UV coordinates. `reader_valid` denotes available geometry. Use `valid` for prediction support. This check is restricted to the verified raw region. It cannot certify arbitrary requests elsewhere on a sparse mirror.
