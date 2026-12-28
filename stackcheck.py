"""Verify every stored byte and every voxel of a Villa uint8 surface pyramid.

Works one tile at a time. Level zero receives a callback for additional
coordinate checks. Higher levels are compared by exact quadrant hashes.
"""
from pathlib import Path
import hashlib, json, time
import numpy as np
import imagecodecs


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def check_v2_root(root):
    """Only direct Villa v2 headers are supported. Refuse ambiguous alternate views."""
    for name in (".zmetadata","zarr.json","0/zarr.json",".zarray","0/.zgroup"):
        try:
            (root/name).read_bytes()
        except FileNotFoundError:
            continue
        raise ValueError(f"Unexpected {name} in the stack. Use a clean Villa v2 output.")
    group = json.loads((root/".zgroup").read_bytes())
    require(isinstance(group,dict) and group.get("zarr_format")==2, "Expected a v2 group")


def read_tile(blob, shape):
    decoded = imagecodecs.blosc_decode(blob)
    require(len(decoded) == int(np.prod(shape)), "Decoded tile has the wrong length")
    return np.frombuffer(decoded, np.uint8).reshape(shape)


def mean2(a):
    # Partial edges average the available rows/columns. Replicating the
    # last row or column gives exactly the same mean. Z is kept intact.
    if (a.shape[1] | a.shape[2]) & 1:
        a = np.pad(a, ((0,0), (0,a.shape[1]%2), (0,a.shape[2]%2)), mode="edge")
    total = a[:,::2,::2].astype(np.uint16)
    total += a[:,1::2,::2]
    total += a[:,::2,1::2]
    total += a[:,1::2,1::2]
    # At exactly .5, increment only an odd integer part.
    return ((total+1+((total >> 2) & 1)) >> 2).astype(np.uint8)


def check_registration(attrs, spacing):
    """Match the six-level unrotated Villa layout, including the series frame."""
    series, = attrs["multiscales"]
    require("coordinateTransformations" not in series, "Unexpected series transformation")
    require(series["metadata"]["downsampling_method"]=="mean", "Expected a mean pyramid")
    require([a["name"] for a in series["axes"]]==list("zyx"), "Invalid axes")
    require(all(a["unit"]=="micrometer" and a["type"]=="space" for a in series["axes"]),
            "Invalid scale units or axis type")
    require(len(series["datasets"])==6, "Missing levels")

    def vector(v, expected):
        # Scalar and nested arrays can broadcast against a valid vector.
        return (isinstance(v,list) and len(v)==3 and all(type(x) in (float,int) for x in v)
                and np.allclose(v,expected,atol=1e-7,rtol=0))

    for level, dataset in enumerate(series["datasets"]):
        xy = spacing * 2**level
        a, b = dataset["coordinateTransformations"]
        require(dataset["path"]==str(level) and a["type"]=="scale" and b["type"]=="translation",
                "Bad level placement")
        require(vector(a["scale"], [spacing,xy,xy]), "Scale changed")
        require(vector(b["translation"], [0,(xy-spacing)*.5,(xy-spacing)*.5]),"Translation changed")


def check_stack(path, shape, spacing, visit=None, verbose=False):
    """Check all six levels, including absent chunks with fill value zero."""
    path = Path(path)
    files = {f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file()}
    return check_stored(files, lambda key: (path/key).read_bytes(), shape, spacing, visit, verbose)


def check_stored(files, read, shape, spacing, visit=None, verbose=False):
    """Use one validator for ordinary directories and immutable archive members."""
    evidence = {}
    def get(key):
        require(key in files, f"Missing {key}")
        body = read(key)
        evidence[key] = sha(body)
        return body
    start = time.monotonic()
    group = json.loads(get(".zgroup"))
    attrs = json.loads(get(".zattrs"))
    require(group["zarr_format"]==2 and attrs["source_group"]==0 and attrs["slice_step"]==1,
            "Unsupported source group or step")
    nz, ny, nx = map(int, shape)
    require(attrs["canvas_size"]==[nx,ny] and attrs["num_slices"]==nz, "Canvas or slice mismatch")
    check_registration(attrs, spacing)
    previous = {}
    summaries = []
    for level, dataset in enumerate(attrs["multiscales"][0]["datasets"]):
        a,b = dataset["coordinateTransformations"]
        header = json.loads(get(f"{level}/.zarray"))
        chunks = [nz, min(ny,128), min(nx,128)]
        require(header["chunks"]==chunks and header["shape"]==[nz,ny,nx], "Wrong chunk layout")
        require(header["dtype"]=="|u1" and header["fill_value"]==0 and header["order"]=="C"
                and header["dimension_separator"]=="/" and header["compressor"]["id"]=="blosc"
                and not header["filters"] and header["zarr_format"]==2, "Unexpected array encoding")
        if f"{level}/.zattrs" in files:
            json.loads(get(f"{level}/.zattrs"))
        tile_count = stored = nonzero = 0
        following = {}
        for r in range(0,ny,128):
            for c in range(0,nx,128):
                key = f"{level}/0/{r//128}/{c//128}"
                tile_count += 1
                populated = key in files
                h,w = min(128,ny-r),min(128,nx-c)
                if populated:
                    blob = get(key)
                    tile = read_tile(blob, chunks)[:,:h,:w]
                    stored += 1
                    nonzero += int(np.count_nonzero(tile))
                else:
                    tile = np.zeros((nz,h,w),np.uint8)
                if level==0:
                    if visit is not None:
                        visit(r,c,tile,key,evidence.get(key))
                else:
                    for dy in range(0,h,64):
                        for dx in range(0,w,64):
                            region = tile[:,dy:dy+64,dx:dx+64]
                            size, expected = previous.pop((r+dy,c+dx))
                            require(region.shape==size and (sha(region.tobytes())==expected if expected
                                    else not np.any(region)), f"Mean mismatch in {key}, offset {dy},{dx}")
                if level<5:
                    if populated:
                        child = mean2(tile)
                        record = (child.shape,sha(child.tobytes()))
                    else:
                        record = ((nz,(h+1)//2,(w+1)//2),None)
                    following[r//2,c//2] = record
                if verbose and tile_count % 512 == 0:
                    print("pyramid", level, tile_count, stored, round(time.monotonic()-start,1), flush=True)
        require(not previous, "Incomplete pyramid comparison")
        previous = following
        summaries.append(dict(level=level, shape=[nz,ny,nx], grid=tile_count, stored=stored,
                              nonzero=nonzero, checked_voxels=nz*ny*nx,
                              pitch_zyx_um=a["scale"], origin_zyx_um=b["translation"]))
        if verbose:
            print("verified",level,ny,nx,"chunks",stored,"voxels",nz*ny*nx,flush=True)
        ny,nx = (ny+1)//2,(nx+1)//2
    require(set(evidence)==files, "Unexpected files " + str(sorted(files-set(evidence))[:3]))
    return dict(levels=summaries, files=evidence)
