"""Fixed native, XY Gaussian and digital decimation controls on March-pitch rasters.

A tile is built once on the parent grid. Adjacent windows reuse those bytes
even where the model sees the same center in four different contexts.
"""
import numpy as np
from scipy import ndimage as ndi

MODES = ("native", "smooth", "antialias")
SIGMA = .5 * np.sqrt((9.362 / 2.399)**2 - 1)
RADIUS = int(4 * SIGMA + .5)


def gridmap(knots, scale):
    step = float(np.float32(scale))
    n = np.asarray(knots, dtype=float)
    shape = np.floor(n/step + .5).astype(int)
    offset = np.asarray(n/(2*step), np.float32).astype(float) - (shape-1)*.5
    return shape, offset, step


def low_grid(shape, start):
    """Match the two rounded canvases. The input includes a 128-pixel halo."""
    shape = np.asarray(shape)
    if np.any(shape % 20):
        raise ValueError("Requires twenty native pixels per stored knot")
    native, fine, fine_step = gridmap(shape // 20, .05)
    reduced, coarse, coarse_step = gridmap(shape // 20, .05*9.362/2.399)
    if not np.array_equal(native, shape):
        raise ValueError("Unexpected native canvas")
    r, u = [], []
    for i, t in enumerate(start):
        back = (np.arange(t, t+128) + fine[i])*(fine_step/coarse_step) - coarse[i]
        a, b = int(np.floor(back.min()))-18, int(np.ceil(back.max()))+19
        if a < 0 or b > reduced[i]:
            raise ValueError("Requested density experiment reaches the canvas edge")
        low = (np.arange(a, b) + coarse[i])*(coarse_step/fine_step) - fine[i] - (t-128)
        if low.min() < 24 or low.max() > 359:
            raise ValueError("Insufficient low-pass halo")
        r.append(low)
        u.append(back-a)
    return tuple(np.stack(np.meshgrid(*p, indexing="ij")) for p in (r, u))


def byte(z):
    return np.rint(z).clip(0, 255).astype("u1")


def unsafe_at_center(raw):
    """Return markers for holes inside the filter and native support."""
    live = raw.any(axis=0)
    ok = ndi.minimum_filter(live.astype("u1"), size=2*RADIUS+1) != 0
    return live, ok


def transform(raw, shape, start, mode):
    if mode not in MODES or raw.dtype != np.uint8 or raw.shape != (62,384,384):
        raise ValueError("Expected 62 planes and a centered native tile")
    middle = np.s_[128:256,128:256]
    if mode == "native":
        return np.ascontiguousarray(raw[:,128:256,128:256])
    valid = raw.any(axis=0)
    if mode == "antialias":
        low, high = low_grid(shape, start)
        small_valid = ndi.map_coordinates(valid.astype("u1"), low, order=0) != 0
    result = np.empty((62,128,128), dtype="u1")
    for j in range(62):
        blurred = ndi.gaussian_filter(raw[j].astype(float), SIGMA, mode="mirror", radius=RADIUS)
        if mode == "smooth":
            plane = blurred[middle]
        else:
            samples = byte(ndi.map_coordinates(blurred, low, order=3, mode="mirror"))
            samples[~small_valid] = 0
            plane = ndi.map_coordinates(samples.astype(float), high, order=3, mode="mirror")
        result[j] = np.where(valid[middle], byte(plane), 0)
    return result
