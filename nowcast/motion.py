"""Dense optical flow (motion field) and semi-Lagrangian extrapolation.

Motion is measured per pair of consecutive frames (pair_motion) and kept, so each pair
is measured once and reused by the forecast, the self-test and the map animation
(combine_motion). It is measured at reduced resolution: the field is heavily smoothed
anyway, and this is ~4x faster and uses a quarter of the memory.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FLOW_MIN_DBZ, FLOW_MAX_DBZ = 10.0, 55.0
ECHO_DBZ = 15.0
SCALE = 0.5  # motion is measured on a grid this fraction of the radar grid
FILL_SIGMA = 25.0  # smoothing, in full-resolution pixels


def _to_u8(dbz: np.ndarray) -> np.ndarray:
    x = (np.clip(dbz, FLOW_MIN_DBZ, FLOW_MAX_DBZ) - FLOW_MIN_DBZ) / (FLOW_MAX_DBZ - FLOW_MIN_DBZ)
    return cv2.GaussianBlur((x * 255).astype(np.uint8), (5, 5), 0)


@dataclass
class PairMotion:
    """Raw motion between two frames at reduced resolution."""
    flow: np.ndarray    # (h, w, 2) float16, in FULL-resolution pixels per frame interval
    weight: np.ndarray  # (h, w) float16, 1 where either frame has rain
    shape: tuple[int, int]  # full-resolution (H, W)


def pair_motion(a: np.ndarray, b: np.ndarray, scale: float = SCALE) -> PairMotion:
    h, w = a.shape
    small = (max(1, round(w * scale)), max(1, round(h * scale)))
    a8 = cv2.resize(_to_u8(a), small, interpolation=cv2.INTER_AREA)
    b8 = cv2.resize(_to_u8(b), small, interpolation=cv2.INTER_AREA)
    win = max(5, int(31 * scale) | 1)
    flow = cv2.calcOpticalFlowFarneback(a8, b8, None, pyr_scale=0.5, levels=4, winsize=win, iterations=5,
                                        poly_n=7, poly_sigma=1.5, flags=0)
    wgt = cv2.resize(((a >= ECHO_DBZ) | (b >= ECHO_DBZ)).astype(np.float32), small, interpolation=cv2.INTER_AREA)
    return PairMotion((flow / scale).astype(np.float16), wgt.astype(np.float16), (h, w))


def combine_motion(pairs: list[PairMotion], fill_sigma: float = FILL_SIGMA) -> np.ndarray:
    """Average pair motions and spread motion from rainy areas into rain-free ones
    (normalized convolution); returns full-resolution (H, W, 2) float32.
    Empty sky carries no motion information of its own."""
    H, W = pairs[0].shape
    h, w = pairs[0].weight.shape
    num = np.zeros((h, w, 2), np.float32)
    den = np.zeros((h, w), np.float32)
    for p in pairs:
        wgt = p.weight.astype(np.float32)
        num += p.flow.astype(np.float32) * wgt[..., None]
        den += wgt
    if den.sum() == 0:
        return np.zeros((H, W, 2), np.float32)
    global_mean = num.reshape(-1, 2).sum(0) / den.sum()
    sigma = fill_sigma * w / W
    num_s = np.dstack([cv2.GaussianBlur(num[..., c], (0, 0), sigma) for c in range(2)])
    den_s = cv2.GaussianBlur(den, (0, 0), sigma)
    eps = 1e-3
    small = (num_s + eps * global_mean) / (den_s + eps)[..., None]
    return cv2.resize(small.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def estimate_flow(frames: list[np.ndarray]) -> np.ndarray:
    """Motion field in pixels per frame interval, shape (H, W, 2) as (dx, dy)."""
    if len(frames) < 2:
        raise ValueError("need at least two frames")
    return combine_motion([pair_motion(a, b) for a, b in zip(frames[:-1], frames[1:])])


def interpolate(a: np.ndarray, b: np.ndarray, flow: np.ndarray, f: float) -> np.ndarray:
    """Field at fraction f (0..1) of the way from frame a to frame b, following the motion.

    Moves a forward by f of the motion and b backward by (1 - f), then blends them,
    so rain slides between the two frames instead of fading in and out.
    """
    h, w = a.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u, v = flow[..., 0], flow[..., 1]
    pa = cv2.remap(a, xs - f * u, ys - f * v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pb = cv2.remap(b, xs + (1 - f) * u, ys + (1 - f) * v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (1 - f) * pa + f * pb


def extrapolate(field: np.ndarray, flow: np.ndarray, steps: int,
                xs: np.ndarray | None = None, ys: np.ndarray | None = None) -> list[np.ndarray]:
    return list(iter_extrapolate(field, flow, steps, xs, ys))


def iter_trace(flow: np.ndarray, steps: int, shape: tuple[int, int],
               xs: np.ndarray | None = None, ys: np.ndarray | None = None):
    """Upstream source coordinates after 1..steps steps along `flow` (backward semi-Lagrangian).
    Yields (xs, ys, outside); sample any field there with sample()."""
    h, w = shape
    if xs is None:
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xs, ys = xs.astype(np.float32), ys.astype(np.float32)
    fu, fv = np.ascontiguousarray(flow[..., 0]), np.ascontiguousarray(flow[..., 1])  # split once, not per step
    for _ in range(steps):
        u = cv2.remap(fu, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        v = cv2.remap(fv, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        xs, ys = xs - u, ys - v
        yield xs, ys, (xs < 0) | (ys < 0) | (xs > w - 1) | (ys > h - 1)


def sample(field: np.ndarray, xs: np.ndarray, ys: np.ndarray, outside: np.ndarray) -> np.ndarray:
    f = cv2.remap(field, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    f[outside] = np.nan
    return f


def iter_extrapolate(field: np.ndarray, flow: np.ndarray, steps: int,
                     xs: np.ndarray | None = None, ys: np.ndarray | None = None):
    """Move `field` along `flow` for `steps` steps (one step = the flow's time unit).

    Backward semi-Lagrangian: each output pixel traces the motion field upstream
    and samples the original field there (one interpolation per step, no smearing
    from repeated resampling). Pixels whose source lies outside the grid are NaN.
    xs/ys (grid coordinates) limit the output to those points, e.g. a small window
    around one position; by default the whole grid is computed.
    """
    for x, y, out in iter_trace(flow, steps, field.shape, xs, ys):
        yield sample(field, x, y, out)
