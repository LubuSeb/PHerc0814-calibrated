"""Score every usable 2.399 µm window from a calibrated PHerc0814 stack.

Level zero is checked during a single forward pass. Checkpoints are complete
horizontal rows of windows. Rerunning the same command validates the original
source data and any finished rows before continuing. Use chart_export.py to
apply the CT support and geometric exclusion rules.
"""
import argparse
import functools
import io
import json
from pathlib import Path

import numpy as np

import canonical
from chart_geometry import starts
from check_order import block, layout, pins
from restore import verified_manifest
from stackcheck import check_registration
from windows import publish, require, sha, stamp

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_bytes())


def commit(path, data):
    blob = (json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if not path.exists():
        publish(path,lambda fp:fp.write(blob))
    require(path.read_bytes()==blob, f"Unexpected receipt at {path}")


def configure(villa, weights, device, threads):
    import torch

    require(device in ("cpu","cuda"),"Choose cpu or cuda")
    if device=="cuda":
        require(torch.cuda.is_available(),"CUDA unavailable")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    model = canonical.network(villa,weights,threads).to(device)
    model.eval()
    return model


def environment(device, threads):
    import torch

    recipe = dict(torch=str(torch.__version__),numpy=np.__version__,threads=threads,
                  device=device,model=canonical.SHA256,villa=canonical.VILLA,
                  steps=[23,85],dtype="float32",batch=1,tile=256,stride=128,
                  clip=200,order="forward after flip",grid="append last start",post="cpu",
                  code={k:canonical.file_hash(HERE/k) for k in (
                      "canonical.py","chart_scores.py","chart_geometry.py")})
    if device=="cuda":
        require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
                and torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark,
                "Unexpected GPU math settings")
        recipe.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version(),deterministic=True,tf32=False)
    return recipe


def predict(raw, model, device):
    import torch

    require(raw.shape==(62,256,256) and raw.dtype==np.uint8,"Unexpected model input")
    value = np.ascontiguousarray(np.minimum(raw,200),dtype=np.float32)/200.
    with torch.inference_mode():
        logits = model(torch.from_numpy(value)[None,None].to(device))
        require(tuple(logits.shape)==(1,1,64,64) and logits.dtype==torch.float32,
                "Unexpected model output")
        # Keep post-processing identical on both backends.
        a = torch.nn.functional.interpolate(logits.cpu().sigmoid(),size=(256,256),
                                             mode="bilinear",align_corners=False)[0,0].numpy()
    require(a.dtype==np.float32 and 0<=a.min()<=a.max()<=1,"Invalid probability")
    return a


def digest(a):
    return sha(np.ascontiguousarray(a).tobytes())


def input_rows(height, start):
    require(0<=start and start+256<=height,"Bad row")
    return range(start//128,(start+255)//128+1)


class Stack:
    """Read each native block once per uninterrupted run, even at the last start."""

    def __init__(self, path, expected):
        self.path = Path(path)
        self.shape, self.hashes = expected
        self.depth,self.h,self.w = self.shape
        self.cols = (self.w+127)//128
        require(self.depth==109 and layout(self.path)==self.shape,"Unexpected stack layout")
        require(len(self.hashes)==((self.h+127)//128)*self.cols,"Truncated block checks")
        self.headers = self.registration()
        self.status = {}
        self.strip = functools.lru_cache(maxsize=3)(self._strip)

    def registration(self):
        require(layout(self.path)==self.shape,"Changed array layout")
        keys = (".zgroup",".zattrs","0/.zarray")
        blob = {k:(self.path/k).read_bytes() for k in keys}
        attrs = json.loads(blob[".zattrs"])
        check_registration(attrs,2.399)
        series = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
        require(attrs["canvas_size"]==[self.w,self.h] and attrs["source_group"]==0
                and attrs["num_slices"]==109 and attrs["slice_step"]==1
                and series[0]["scale"]==[2.399]*3 and series[1]["translation"]==[0]*3,
                "Wrong CT registration")
        return {k:sha(v) for k,v in blob.items()}

    def _strip(self, row):
        top = row*128
        value = np.empty((62,min(self.h-top,128),self.w),np.uint8)
        seen = []
        for j in range(self.cols):
            x = j*128
            a,absent = block(self.path,self.shape,top,x)
            expected = self.hashes[row*self.cols+j]
            require(digest(a)==expected,f"Bad or missing block at row {top}, column {x}")
            value[:,:,x:x+128] = a[23:85]
            seen.append(absent)
        self.status[row] = seen
        return value

    def read(self, top):
        rows = list(input_rows(self.h,top))
        offset = top%128
        value = np.empty((62,256,self.w),np.uint8)
        n = 0
        for row in rows:
            strip = self.strip(row)
            cols = min(256-n,strip.shape[1]-offset)
            value[:,n:n+cols] = strip[:,offset:offset+cols]
            n += cols
            offset = 0
        require(n==256,"Incomplete model input")
        return value

    def finish(self):
        require(self.headers==self.registration(),"Stack header changed during scoring")
        require(len(self.status)==(self.h+127)//128,"Incomplete layer validation")
        return int(sum(sum(v) for v in self.status.values()))


def row_path(dest, y):
    return dest/f"row-{y:06d}.npz"


def positions(valid):
    require(valid.ndim==2 and valid.shape[0]==256 and valid.dtype==bool,"Bad slab mask")
    return np.array([x for x in starts(valid.shape[1]) if valid[:,x:x+256].any()],dtype="<i4")


def summary(job, y, value, arrays):
    return dict(job=job, y=int(y), input=digest(value),
                arrays={k:digest(a) for k,a in arrays.items()})


def new_row(value, x, f):
    probs = np.empty((len(x),256,256),dtype="<f4")
    for j,col in enumerate(x):
        probs[j] = f(value[:,:,col:col+256])
    return dict(x=x,prob=probs,support=np.packbits(np.any(value,axis=0)),center=value[31])


def validate_row(items, job, y, w, value=None):
    require(set(items)=={"x","prob","support","center","meta"},"Unexpected row layout")
    arrays = {k:v for k,v in items.items() if k!="meta"}
    meta = json.loads(str(items["meta"]))
    require(meta["job"]==job and meta["y"]==y and meta["arrays"]=={
        k:digest(a) for k,a in arrays.items()},f"Changed row {y}")
    x,p,s,c = (arrays[k] for k in ("x","prob","support","center"))
    require(s.dtype==np.uint8 and s.shape==(32*w,) and c.dtype==np.uint8 and c.shape==(256,w),
            "Wrong row support format")
    valid = np.unpackbits(s).view(bool).reshape(256,w)
    require(x.dtype==np.dtype("<i4") and np.array_equal(x,positions(valid)) and
            p.dtype==np.dtype("<f4") and p.shape==(len(x),256,256)
            and (not len(x) or 0<=p.min()<=p.max()<=1),"Invalid row arrays")
    require(not np.any(c[~valid]),"Signal in unsupported center")
    if value is not None:
        require(digest(value)==meta["input"] and np.array_equal(value[31],c)
                and np.array_equal(np.any(value,axis=0),valid),"Different source input")
    return x,p,valid,c,meta


def load_row(path, job, y, w, value=None, expected=None):
    data = path.read_bytes()
    signature = sha(data)
    if expected is not None:
        require(signature==expected,"Row receipt mismatch")
    with np.load(io.BytesIO(data),allow_pickle=False) as t:
        require(len(t.files)==5,"Wrong archive member count")
        return (*validate_row(dict(t),job,y,w,value),signature)

def job_record(segment, expected, engine):
    shape,hashes = expected
    return dict(segment=segment,shape=shape,blocks=stamp(hashes),engine=engine)


def score_rows(segment, stack, expected, engine, f, output, stop=None):
    """Output complete rows. External governors may pause before a fresh model call."""
    source = Stack(stack,expected)
    record = job_record(segment,expected,engine)
    fingerprint = stamp(record)
    require(not output.resolve().is_relative_to(Path(stack).resolve()),"Use a separate output")
    output.mkdir(parents=True,exist_ok=True)
    commit(output/"job.json",record)
    keys = starts(source.h)
    allowed = {"job.json","complete.json"}|{row_path(output,y).name for y in keys}
    require(all(p.name in allowed and not p.is_symlink() for p in output.iterdir()),
            "Use the original output directory or an empty one")
    previous = read_json(output/"complete.json") if (output/"complete.json").exists() else None
    if previous is not None:
        require(previous["job"]==fingerprint and set(previous["rows"])=={str(y) for y in keys},
                "Wrong completion receipt")
    records, count = {},0
    for j,y in enumerate(keys):
        path = row_path(output,y)
        value = source.read(y)
        if not path.exists():
            require(previous is None,"Missing committed row")
            items = new_row(value,positions(np.any(value,axis=0)),f)
            items["meta"] = np.asarray(json.dumps(summary(fingerprint,y,value,items),sort_keys=True))
            validate_row(items,fingerprint,y,source.w,value)
            publish(path,lambda fp:np.savez_compressed(fp,**items))
            del items
        expected_hash = None if previous is None else previous["rows"][str(y)]
        x,_,_,_,_,records[str(y)] = load_row(path,fingerprint,y,source.w,value,expected_hash)
        count += len(x)
        print(segment,j+1,"/",len(keys),"rows,",count,"windows",flush=True)
        if stop is not None and j+1==stop:
            return
    receipt = dict(job=fingerprint,rows=records,windows=count,absent_zero_blocks=source.finish())
    commit(output/"complete.json",receipt)
    print(segment,"complete",stamp(receipt),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("--stack",type=Path,required=True,help="Complete 109-plane stack.zarr")
    parser.add_argument("--villa",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    expected = pins(args.segment,"fine")
    model = configure(args.villa,args.weights,args.device,args.threads)
    engine = environment(args.device,args.threads)
    score_rows(args.segment,args.stack,expected,engine,
               lambda raw:predict(raw,model,args.device),args.output)


if __name__=="__main__":
    main()
