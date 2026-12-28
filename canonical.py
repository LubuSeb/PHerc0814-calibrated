"""CPU FP32, one 256-square Canonical window at a time. Villa supplies the model."""
import hashlib
from pathlib import Path
import sys
import numpy as np

MODEL = "scrollprize/ink_canonical_2um"
REVISION = "075855bc69317ef6febf39a0d9d687b27d2b7c29"
WEIGHTS = "r152_3ddec_v2_l5_epoch13.ckpt"
SHA256 = "36dd0de84b7b7aa6590184192c7415466cd8a1ba7c1e59f42c6373846373c3e0"
CONVERTED = "5d5d7b3efd6a0092fd17bb461c1112ea6adf2fd33618230b1020169879c70da2"
VILLA = "54e1f07ad8097953035351f4b1db834ee1d59c99"
ARCHITECTURE = {
    "model_resnet3d_3d_decoder.py": "7b2b2cfc6c7fb963a3da1bf128543ceadf8ad887f32a319bc0a38fb378f9e2ca",
    "models/resnetall.py": "2b49ac430d77bae189cf002ed9c2748f940a6cd92b809a23db6f7dba381afbf6",
}


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def network(villa, checkpoint, threads=2):
    import torch

    if threads < 1:
        raise ValueError("A positive CPU thread count is required.")
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    upstream = Path(villa).resolve(strict=True) / "ink-detection/optimized_inference"
    for filename, code in ARCHITECTURE.items():
        lf = (upstream / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() != code:
            raise ValueError(f"Check out Villa {VILLA} before inference")
    if "models" in sys.modules or "model_resnet3d_3d_decoder" in sys.modules:
        raise RuntimeError("Run as a fresh Python process to isolate the Villa imports.")
    sys.path.insert(0, str(upstream))
    from model_resnet3d_3d_decoder import RegressionModel, _strip_known_prefixes

    code = file_hash(checkpoint)
    if code == SHA256:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"]
    elif code == CONVERTED:
        # Also accept the verified, tensor-only export used for the CPU runs.
        from safetensors.torch import load_file
        state = load_file(str(checkpoint), device="cpu")
    else:
        raise ValueError(f"Expected {WEIGHTS} at revision {REVISION}. Check the file hash.")
    state = _strip_known_prefixes(state)
    with torch.device("meta"):
        model = RegressionModel(with_norm=True)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model


def predict(volume, model):
    import torch

    if volume.dtype != np.uint8 or volume.shape != (62,256,256):
        raise ValueError("Expected uint8, 62 by 256 by 256")
    used = np.any(volume, axis=0)
    if not used.any():
        return np.zeros((256,256),np.float32), used
    value = np.ascontiguousarray(np.minimum(volume,200), dtype=np.float32) / 200.
    with torch.inference_mode():
        logits = model(torch.from_numpy(value)[None,None])
        if tuple(logits.shape) != (1,1,64,64):
            raise ValueError("Unexpected Canonical output shape")
        prob = torch.nn.functional.interpolate(
            logits.sigmoid(), size=(256,256), mode="bilinear", align_corners=False
        )[0,0].float().numpy()
    if not np.all(np.isfinite(prob)):
        raise ValueError("Nonfinite prediction")
    return prob, used
