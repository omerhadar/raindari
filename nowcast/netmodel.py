"""Learned chance of rain: a small U-Net on motion-aligned radar (trained by tools/train_net.py).

The optical flow still does the moving. The network sees the radar on a 2 km grid with
older frames already shifted along the wind to line up with the latest one, plus where
it is and the time of day, and outputs, for every place and lead time 5..90 min, the
chance that rain will be at the place that air reaches by then ("downstream"). For a
user's spot, trace the motion upstream for the lead time (like chance.py) and read the
map there. So it only has to learn what moving forward can't explain: showers growing,
dying and starting, and where and when that tends to happen.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

from .config import RAIN_DBZ
from .motion import extrapolate, iter_trace
from .radar import NO_ECHO

DS = 4  # network grid = radar grid / DS (about 2 km)
LEADS = list(range(5, 91, 5))
OLD_MIN = (10, 20, 30)  # older frames given to the network, minutes before the latest
N_U8 = 3 + len(OLD_MIN)  # rain >= 20 dBZ, mean intensity, rain >= 35 dBZ, older rain fractions
N_IN = N_U8 + 2 + 2 + 2 + 1  # + flow, position, hour (sin/cos), footprint
BAD = 255  # target value meaning "unknown"
DATA = pathlib.Path(__file__).resolve().parent / "data"
MODEL_FILE = DATA / "net_model.pt"

# Optional extra inputs, so variants can be compared (tools/train_net.py --variant a+b).
# "static" ones never change (stored in the model file); "env" ones change with time and
# are given per radar frame on a coarser grid (network grid / ENV_DS).
EXTRAS = {
    "terrain": ("static", 5),  # elevation, land, distance to coast, slope east/north (research/fetch_env.py)
    "nwp": ("env", 11),  # weather-model conditions: instability, moisture, cold air aloft, wind, model rain
    "sst": ("env", 1),  # sea surface temperature
    "cells": ("grid", 11),  # tracked rain cells: size, peak, age, growth, merges/splits (nowcast/cells.py)
}
GRID_SCALE = 50  # "grid" extras are stored as int8, value x GRID_SCALE, on the network grid
ENV_DS = 4


def parse_variant(name: str) -> list[str]:
    extras = [] if name in ("", "base") else name.split("+")
    for e in extras:
        if e not in EXTRAS:
            raise ValueError(f"unknown extra input {e!r}; known: {', '.join(EXTRAS)}")
    return extras


def n_inputs(extras: list[str]) -> int:
    return N_IN + sum(EXTRAS[e][1] for e in extras)


def grid_latlon(dom, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Latitude/longitude of the centres of a grid with cells of step x step radar-grid pixels."""
    h, w = dom.height // step, dom.width // step
    x = np.arange(w) * step + (step - 1) / 2 + 0.5
    y = np.arange(h) * step + (step - 1) / 2 + 0.5
    n = 2 ** dom.zoom
    lon = (dom.tx0 + x / 256) / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (dom.ty0 + y / 256) / n))))
    return np.repeat(lat[:, None], w, 1), np.repeat(lon[None, :], h, 0)


def area(field: np.ndarray) -> np.ndarray:
    h, w = field.shape[:2]
    return cv2.resize(field.astype(np.float32), (w // DS, h // DS), interpolation=cv2.INTER_AREA)


def _clean(dbz: np.ndarray) -> np.ndarray:
    return np.nan_to_num(dbz, nan=NO_ECHO)


def flow_ds(flow_min: np.ndarray) -> np.ndarray:
    """Full-grid flow (px/min, H x W x 2) -> network grid (its px/min)."""
    return np.ascontiguousarray(area(flow_min) / DS)


def dynamic_inputs(frames: dict[int, np.ndarray], flow_min: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """frames: {minutes before latest: dBZ} with 0 and OLD_MIN. -> (uint8 (N_U8,h,w), flow (h,w,2))."""
    fl = flow_ds(flow_min)
    latest = _clean(frames[0])
    chans = [area(latest >= RAIN_DBZ), (area(np.clip(latest, 5, 55)) - 5) / 50, area(latest >= 35)]
    for m in OLD_MIN:
        old = area(_clean(frames[m]) >= RAIN_DBZ)
        chans.append(np.nan_to_num(extrapolate(old, fl, m)[-1], nan=0.0))
    u8 = np.clip(np.round(np.stack(chans) * 255), 0, 255).astype(np.uint8)
    return u8, fl


def targets(future: dict[int, np.ndarray | None], fl: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    """Rain fraction (x250) at the place each network pixel's air reaches after each lead; BAD = unknown."""
    h, w = fl.shape[:2]
    out = np.full((len(LEADS), h, w), BAD, np.uint8)
    for step, (xs, ys, outside) in enumerate(iter_trace(-fl, max(LEADS), (h, w)), start=1):
        if step not in LEADS or future.get(step) is None:
            continue
        rain = area(_clean(future[step]) >= RAIN_DBZ)
        t = cv2.remap(rain, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = cv2.remap(footprint, xs, ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
        ok &= ~outside
        out[LEADS.index(step)][ok] = np.round(t[ok] * 250).astype(np.uint8)
    return out


def footprint(col: np.ndarray, row: np.ndarray, img_w: int = 940, img_h: int = 940) -> np.ndarray:
    """Network-grid cells inside the IMS radar image, from the grid -> image pixel maps."""
    inside = (col >= 0) & (col <= img_w - 1) & (row >= 0) & (row <= img_h - 1)
    return (area(inside) > 0.99).astype(np.float32)


# ------------------------------------------------------------------ network (needs torch)

def _torch():
    import torch
    return torch


def static_inputs(shape: tuple[int, int], fp: np.ndarray, extras: list[str] = ()) -> np.ndarray:
    """Position, footprint, then any static extras (terrain)."""
    h, w = shape
    ys, xs = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    chans = [xs, ys, fp.astype(np.float32)]
    for e in extras:
        if EXTRAS[e][0] == "static":
            chans += list(np.load(DATA / f"{e}.npz")["maps"].astype(np.float32))
    return np.stack(chans)


def assemble(u8, fl, hour, static, kpp_ds: float, env=None, grid=None):
    """Torch batch inputs. u8 (B,N_U8,h,w) uint8, fl (B,2,h,w), hour (B,), static (S,h,w),
    env (B,E,h/ENV_DS,w/ENV_DS) or None, grid (B,G,h,w) int8 or None -> (B,n_inputs,h,w)."""
    torch = _torch()
    b, _, h, w = u8.shape
    x = u8.float() / 255
    f = fl.float() * kpp_ds  # km/min, typically 0..1.5
    ang = hour.float() / 24 * 2 * np.pi
    hr = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[:, :, None, None].expand(b, 2, h, w)
    st = static[None].expand(b, -1, -1, -1)
    parts = [x, f, st[:, :2], hr, st[:, 2:]]
    if env is not None:
        parts.append(torch.nn.functional.interpolate(env.float(), size=(h, w), mode="bilinear", align_corners=False))
    if grid is not None:
        parts.append(grid.float() / GRID_SCALE)
    return torch.cat(parts, 1)


def build_unet(base: int = 32, n_in: int = N_IN, n_out: int = len(LEADS)):
    torch = _torch()
    nn = torch.nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                             nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [base, base * 2, base * 4, base * 4, base * 8]
            self.down = nn.ModuleList()
            cin = n_in
            for c in ch:
                self.down.append(block(cin, c))
                cin = c
            self.up = nn.ModuleList()
            for i in range(len(ch) - 1, 0, -1):
                self.up.append(block(ch[i] + ch[i - 1], ch[i - 1]))
            self.drop = nn.Dropout2d(0.1)
            self.head = nn.Conv2d(ch[0], n_out, 1)

        def forward(self, x):
            skips = []
            for i, d in enumerate(self.down):
                x = d(x if i == 0 else nn.functional.avg_pool2d(x, 2))
                skips.append(x)
            for u, s in zip(self.up, reversed(skips[:-1])):
                x = nn.functional.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
                x = u(torch.cat([x, s], 1))
            return self.head(self.drop(x))

    return UNet()


class NetChance:
    """Loads a trained network; maps() once per radar frame, at() per request."""

    def __init__(self, path: pathlib.Path = MODEL_FILE, device: str | None = None):
        torch = _torch()
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.extras = ck.get("extras", [])
        self.env_names = [e for e in self.extras if EXTRAS[e][0] == "env"]
        self.grid_names = [e for e in self.extras if EXTRAS[e][0] == "grid"]
        self.net = build_unet(ck["base"], n_inputs(self.extras)).to(self.device).eval()
        self.net.load_state_dict(ck["state"])
        self.kpp_ds = ck["kpp_ds"]
        self.static = torch.from_numpy(ck["static"]).to(self.device)

    def maps(self, u8: np.ndarray, fl: np.ndarray, hour: float, env: np.ndarray | None = None,
             grid: np.ndarray | None = None) -> np.ndarray:
        """Chance maps (len(LEADS), h, w) float32 on the network grid. env: (E, h/ENV_DS, w/ENV_DS) if the
        model uses changing extras (in EXTRAS order of its variant)."""
        torch = self.torch
        if self.env_names and env is None:
            raise ValueError(f"this model needs {self.env_names} inputs")
        if self.grid_names and grid is None:
            raise ValueError(f"this model needs {self.grid_names} inputs")
        with torch.no_grad():
            x = assemble(torch.from_numpy(u8[None]).to(self.device),
                         torch.from_numpy(np.ascontiguousarray(fl.transpose(2, 0, 1))[None]).to(self.device),
                         torch.tensor([hour], device=self.device), self.static, self.kpp_ds,
                         None if env is None else torch.from_numpy(env[None]).to(self.device),
                         None if grid is None else torch.from_numpy(grid[None]).to(self.device))
            return torch.sigmoid(self.net(x))[0].float().cpu().numpy()


def sample_at(maps: np.ndarray, lead: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Chance at full-grid points (already traced upstream for this lead), linear between leads."""
    lead = float(np.clip(lead, LEADS[0], LEADS[-1]))
    i = min(int((lead - LEADS[0]) // 5), len(LEADS) - 2)
    t = (lead - LEADS[i]) / 5
    mx = ((np.asarray(xs, np.float32) - (DS - 1) / 2) / DS).reshape(1, -1)
    my = ((np.asarray(ys, np.float32) - (DS - 1) / 2) / DS).reshape(1, -1)
    a, b = (cv2.remap(maps[k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for k in (i, i + 1))
    return (1 - t) * a + t * b
