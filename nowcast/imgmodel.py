"""Predicted radar images: a U-Net that steps the radar forward 10 minutes at a time.

Each step sees the last hour of radar (7 frames, every 10 minutes, on the ~2 km network
grid), each older frame moved along the motion so it lines up with the newest one, plus
the motion itself, the place, the time of day and the tracked rain cells (nowcast/cells.py)
of the last real radar image. It outputs how the rain at each place will look 10 minutes
later after moving with the wind (so the wind does the moving, the network only the
growing, dying and forming). That frame is moved 10 minutes forward, added to the history
as the newest frame, the oldest is dropped, and the next step runs on that: so the second
step already uses one predicted frame, the seventh uses only predicted ones.

The motion field is kept as measured from the real radar for the whole forecast.
Trained by tools/train_img.py on frames from tools/build_frames.py.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

from .config import RAIN_DBZ
from .radar import NO_ECHO

DS = 4  # same ~2 km grid as the chance network
STEP_MIN = 10
HIST_MIN = tuple(range(0, 61, STEP_MIN))  # frame ages fed to each step: now .. 60 min ago
N_HIST = len(HIST_MIN)
MAX_STEPS = 9  # 90 minutes
DBZ_SCALE = 60.0  # network works on dBZ / DBZ_SCALE
Q = 4.0  # storage: uint8 = dBZ x Q
N_CELLS = 11
N_IN = N_HIST + 2 + 3 + 2 + N_CELLS + 1  # frames, flow, x/y/footprint, hour, cells, age of the cells
# optional growth-trend maps (build(trend=True)), worked out at every step from the lined-up frames,
# so later steps see the trends of the predicted frames too:
# change in strength following the air over 10/30/60 min; change in rain area (>= 20 dBZ) over
# 30 min averaged over ~10 and ~40 km; change in strength over 30 min averaged over ~40 km
N_TREND = 6
MODEL_FILE = pathlib.Path(__file__).resolve().parent / "data" / "img_model.pt"


def to_grid(dbz: np.ndarray) -> np.ndarray:
    """Radar-grid dBZ -> network-grid dBZ (mean of the reflectivity, no echo counted as 0)."""
    d = np.clip(np.nan_to_num(dbz, nan=NO_ECHO), 0, None).astype(np.float32)
    h, w = d.shape
    return cv2.resize(d, (w // DS, h // DS), interpolation=cv2.INTER_AREA)


def encode(dbz_grid: np.ndarray) -> np.ndarray:
    return np.round(np.clip(dbz_grid, 0, 255 / Q) * Q).astype(np.uint8)


def decode(q: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) / Q


# ------------------------------------------------------------------ torch part

def _torch():
    import torch
    return torch


def upstream_grids(flow, minutes: list[int], sub: int = 5) -> dict:
    """flow (B,2,h,w) in grid px/min -> {m: sampling grid (B,h,w,2) for grid_sample} giving, for every
    pixel, where its air was m minutes earlier (traced back in `sub`-minute steps along the flow)."""
    torch = _torch()
    F = torch.nn.functional
    b, _, h, w = flow.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=flow.device, dtype=torch.float32),
                            torch.arange(w, device=flow.device, dtype=torch.float32), indexing="ij")
    px, py = xs.expand(b, h, w).clone(), ys.expand(b, h, w).clone()
    norm = lambda x, y: torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1)
    out, t = {}, 0
    for m in sorted(minutes):
        while t < m:
            v = F.grid_sample(flow.float(), norm(px, py), mode="bilinear", padding_mode="border", align_corners=True)
            px, py = px - v[:, 0] * sub, py - v[:, 1] * sub
            t += sub
        out[m] = norm(px, py)
    if 0 in minutes:
        out[0] = norm(xs.expand(b, h, w), ys.expand(b, h, w))
    return out


def warp(field, grid):
    """Sample field (B,C,h,w) at grid (outside the grid: 0 = no rain)."""
    torch = _torch()
    return torch.nn.functional.grid_sample(field, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def static_inputs(fp: np.ndarray) -> np.ndarray:
    h, w = fp.shape
    ys, xs = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    return np.stack([xs, ys, fp.astype(np.float32)])


def trend_maps(aligned):
    """aligned: lined-up frames (B,1,h,w) each, newest first, ages HIST_MIN -> (B,N_TREND,h,w)."""
    torch = _torch()
    F = torch.nn.functional
    a0, a10, a30, a60 = aligned[0], aligned[1], aligned[3], aligned[6]
    wet = lambda f: ((f * DBZ_SCALE - (RAIN_DBZ - 5)) / 10).clamp(0, 1)  # soft "raining" 15..25 dBZ
    pool = lambda x, k: F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    d30 = a0 - a30
    r30 = wet(a0) - wet(a30)
    return torch.cat([a0 - a10, d30, a0 - a60, pool(r30, 5) * 4, pool(r30, 21) * 8, pool(d30, 21) * 4], 1)


def rollout(net, hist, flow, hour, static, cells, kpp: float, steps: int, checkpoint: bool = False):
    """hist (B,N_HIST,h,w) dBZ/DBZ_SCALE, newest first (ages HIST_MIN); flow (B,2,h,w) grid px/min;
    hour (B,) local hour of the newest frame; static (3,h,w); cells (B,N_CELLS[+extra],h,w) float
    (moved with the wind during the forecast, like the cells).
    Returns predicted frames (B,steps,h,w) in dBZ/DBZ_SCALE at +10, +20, ... minutes."""
    torch = _torch()
    b, _, h, w = hist.shape
    g = upstream_grids(flow, sorted(set(HIST_MIN) | {STEP_MIN * k for k in range(1, steps)}))
    fl = flow.float() * kpp
    st = static[None].expand(b, -1, -1, -1)
    frames = [hist[:, i:i + 1].float() for i in range(N_HIST)]  # newest first
    cells = cells.float()
    outs = []

    def step(k, *frames):
        aligned = [frames[0]] + [warp(f, g[a]) for f, a in zip(frames[1:], HIST_MIN[1:])]
        ang = (hour.float() + k * STEP_MIN / 60) / 24 * 2 * np.pi
        hr = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[:, :, None, None].expand(b, 2, h, w)
        c = cells if k == 0 else warp(cells, g[STEP_MIN * k])
        age = torch.full((b, 1, h, w), k * STEP_MIN / 60, device=hist.device)
        parts = aligned + [fl, st[:, :2], hr, st[:, 2:], c, age]
        if getattr(net, "trend", False):
            parts.append(trend_maps(aligned))
        x = torch.cat(parts, 1)
        delta = net(x)
        lag = torch.relu(frames[0] + delta)  # rain 10 min later, at the air's current place
        return warp(lag, g[STEP_MIN])  # moved with the wind -> next frame

    for k in range(steps):
        if checkpoint and torch.is_grad_enabled():
            nxt = torch.utils.checkpoint.checkpoint(step, k, *frames, use_reentrant=False)
        else:
            nxt = step(k, *frames)
        outs.append(nxt)
        frames = [nxt] + frames[:-1]
    return torch.cat(outs, 1)


def build(base: int = 32, n_extra: int = 0, trend: bool = False):
    """n_extra: extra layers passed along with the cells (e.g. satellite, nowcast/satellite.py);
    trend: also feed the growth-trend maps (trend_maps)."""
    from .netmodel import build_unet
    torch = _torch()
    net = build_unet(base, N_IN + n_extra + (N_TREND if trend else 0), 1)
    net.trend = trend
    with torch.no_grad():  # start as plain wind-shifting: the network adds changes from there
        net.head.weight.zero_()
        net.head.bias.zero_()
    return net
