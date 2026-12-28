"""Read the fixed, public September 2026 raster snapshots.

Only for the recorded Zarr v3 single-shard arrays. Read complete, pinned
shard bytes, including their index. Decode 512-pixel blocks on demand.
Each role has a separate header and shard hash. Missing files are errors.
"""
from functools import lru_cache
import json
from pathlib import Path
import re
from urllib.request import urlopen

import imagecodecs
import numpy as np

from windows import publish, require, sha


BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PARTS = ("zarr.json","0/zarr.json","0/c/0/0")
SENTINEL = 2**64 - 1


def get(path, digest, cache, fetch):
    require(re.fullmatch(r"[a-zA-Z0-9._/-]+", path) and
            path.split("/")[0] in ("PHerc0814","PHerc0139","PHerc1667") and
            all(t not in ("",".","..") for t in path.split("/")), "Unexpected source key")
    name = Path(cache)/path
    if name.is_file():
        blob = name.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(f"Missing {path}. Use --fetch to populate this cache.")
        with urlopen(BUCKET+path, timeout=60) as response:
            require(response.status == 200, "Expected a complete download")
            blob = response.read(32*1024**2+1)
        require(sha(blob)==digest, f"Source changed at {path}")
        name.parent.mkdir(exist_ok=True,parents=True)
        publish(name,lambda f:f.write(blob))
    require(sha(blob)==digest, f"Incorrect cached bytes at {path}")
    return blob


class Raster:
    def __init__(self, header, data, shape):
        require(header["shape"]==list(shape) and len(shape)==2 and min(shape)>0 and
                header["dimension_names"]==["y","x"] and header["data_type"]=="uint8" and
                header["fill_value"]==0 and header["zarr_format"]==3 and
                header["node_type"]=="array", "Unexpected label grid")
        codec, = header["codecs"]
        conf = codec["configuration"]
        require(codec["name"]=="sharding_indexed" and conf["index_location"]=="end" and
                conf["chunk_shape"]==[512,512] and
                [t["name"] for t in conf["codecs"]]==["bytes","blosc"] and
                conf["index_codecs"]==[{"name":"bytes","configuration":{"endian":"little"}},
                                       {"name":"crc32c"}], "Unexpected shard format")
        outer = header["chunk_grid"]["configuration"]["chunk_shape"]
        require(len(outer)==2 and all(w<=q and q%512==0 for w,q in zip(shape,outer,strict=True)),
                "Expected one complete shard")
        n,m = (q//512 for q in outer)
        length = n*m*16+4
        require(len(data)>=length, "Truncated shard")
        # Whole-object SHA-256 covers both the raw Blosc chunks and the index.
        self.grid = np.frombuffer(data[-length:-4], "<u8").reshape(n,m,2)
        require(np.array_equal(self.grid[...,0]==SENTINEL,self.grid[...,1]==SENTINEL),
                "Incomplete absence markers")
        self.height,self.width = shape
        self.data = data
        segments = []
        for off,amount in self.grid[self.grid[...,0]!=SENTINEL]:
            a,b = int(off),int(amount)
            require(b>0 and a+b<=len(data)-length,"Chunk outside the data section")
            segments.append((a,a+b))
        segments.sort()
        require(all(q[1]<=r[0] for q,r in zip(segments,segments[1:])), "Overlapping chunks")
        self.block = lru_cache(maxsize=32)(self._block)

    def _block(self, row, col):
        offset, size = map(int,self.grid[row,col])
        if offset==SENTINEL:
            return np.zeros((512,512),dtype=bool)
        raw = imagecodecs.blosc_decode(self.data[offset:offset+size])
        a = np.frombuffer(raw,"u1").reshape(512,512)
        require(np.isin(a,[0,1,255]).all(), "Expected a binary raster")
        return a!=0

    def crop(self, y, x, size):
        require(0<=y<y+size<=self.height and 0<=x<x+size<=self.width, "Outside label grid")
        out = np.empty((size,size),dtype=bool)
        for u in range(y//512*512,y+size,512):
            for v in range(x//512*512,x+size,512):
                top,bottom = max(u,y),min(u+512,y+size)
                left,right = max(v,x),min(v+512,x+size)
                block = self.block(u//512,v//512)
                out[top-y:bottom-y,left-x:right-x] = block[top-u:bottom-u,left-v:right-v]
        return out


def role_grid(spec, role, cache, fetch):
    require(role in ("validation","supervision","inklabels"), "Unexpected raster")
    pins = spec["pins"][role]
    base = spec["source"]+role+".zarr/"
    require(set(pins)==set(PARTS),"Missing label references")
    meta, desc, data = [get(base+k,pins[k],cache,fetch) for k in PARTS]
    require(json.loads(meta)["node_type"]=="group","Expected Zarr group")
    return Raster(json.loads(desc),data,spec["shape"])


def read_targets(spec, origins, sizes, cache, fetch):
    require(len(origins)>0 and len(origins)==len(sizes) and
            len(set(map(tuple,origins)))==len(origins),"Incomplete core selection")
    for role in ("validation","supervision"):
        grid = role_grid(spec,role,cache,fetch)
        for (y,x),size in zip(origins,sizes,strict=True):
            require(size in (384,512,640) and y%128==x%128==0, "Invalid label footprint")
            halo = (size-128)//2
            require(grid.crop(y-halo,x-halo,size).all(), f"Outside {role} at {y},{x}")
    ink = role_grid(spec,"inklabels",cache,fetch)
    t = np.stack([ink.crop(y,x,128) for y,x in origins])
    require(sha(t.tobytes())==spec["target"],"Wrong targets or ordering")
    return t
