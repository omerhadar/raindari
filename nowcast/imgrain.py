"""Rain chance and amount from the predicted radar images (nowcast/imgmodel.py), for the app.

Every new IMS frame, the engine (engine.py) gives ImgRain the radar; it follows the rain
cells (cells.py), runs the image network for 10..90 minutes and turns its images into,
for every 2 km cell and lead time:
- chance of rain: the predicted rain at and around the cell plus the chance network's own
  value, through a logistic fit per lead (tools/fit_img_rain.py). On held-out days this
  beat the chance network alone by ~2% (Brier), ~7% at 10 minutes (tools/eval_img_rain.py);
- rain rate in mm/h: Marshall-Palmer from the predicted dBZ, times a fitted scale (the
  2 km averages count only ~70% of the rain). Its 60-90 minute totals beat moving the
  radar with the wind.
"""
from __future__ import annotations

import json
import logging
import pathlib

import cv2
import numpy as np

from . import cells as C
from . import imgmodel as M
from . import netmodel as N
from .motion import combine_motion, interpolate
from .radar import NO_ECHO

log = logging.getLogger("rain-nowcast")
DATA = pathlib.Path(__file__).resolve().parent / "data"
MODEL = DATA / "img_model_v2.pt"
PARAMS = DATA / "img_rain.json"
WINDOWS = (3, 7, 15)  # neighbourhoods (2 km cells, ~6/14/30 km) for the share of rain around a place
LEADS = [M.STEP_MIN * k for k in range(1, M.MAX_STEPS + 1)]
CELL_SCALE = 50  # training stored cell layers as int8 x 50: same rounding here
PAIRS = 6  # motion pairs per tracker step, as in tools/build_cells.py


def _torch():
    import torch
    return torch


def features(dbz):
    """(B,L,h,w) dBZ (torch) -> (B,L,F,h,w): own dBZ / 60, share >= 20 dBZ in each window, their logs."""
    torch = _torch()
    F = torch.nn.functional
    b, l, h, w = dbz.shape
    x = dbz.reshape(b * l, 1, h, w)
    wet = (x >= 20).float()
    shares = [F.avg_pool2d(wet, k, 1, k // 2, count_include_pad=False) for k in WINDOWS]
    fs = [x / 60] + shares + [torch.log(s + 0.02) for s in shares]
    return torch.cat(fs, 1).reshape(b, l, -1, h, w)


def rate_mm_h(dbz):
    """Marshall-Palmer Z = 200 R^1.6 (torch), 0 where there is no echo."""
    torch = _torch()
    return torch.where(dbz > 0, (10 ** (dbz / 10) / 200) ** (1 / 1.6), torch.zeros_like(dbz))


def available() -> bool:
    return MODEL.exists() and PARAMS.exists()


class ImgRain:
    def __init__(self, km_per_px: float, device: str | None = None):
        torch = _torch()
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(MODEL, map_location=self.device, weights_only=False)
        assert not ck.get("n_extra"), "this model needs extra inputs"
        self.net = M.build(ck["base"], 0, ck.get("trend", False)).to(self.device).eval()
        self.net.load_state_dict(ck["state"])
        self.kpp = ck["kpp"]
        self.static = torch.from_numpy(ck["static"]).to(self.device)
        self.fp = ck["static"][2] > 0.5
        p = json.loads(PARAMS.read_text())
        assert tuple(p["windows"]) == WINDOWS and [q["lead_min"] for q in p["leads"]] == LEADS
        self.rate_scale = float(p["rate_scale"])
        t = lambda k: torch.tensor([q[k] for q in p["leads"]], device=self.device, dtype=torch.float32)
        self.mean, self.sd, self.w = t("mean"), t("sd"), t("w")  # (L,F+1), (L,F+1), (L,F+2)
        fp_full = np.kron(self.fp.astype(np.float32), np.ones((N.DS, N.DS), np.float32))
        self.km_per_px = km_per_px
        self.tracker = C.Tracker(fp_full, km_per_px)
        self.tracked: int | None = None  # time of the last frame given to the tracker

    def track(self, times: list[int], field, pm: list, step_min: int):
        """Give the tracker every frame it hasn't seen yet. times ascending; field(t) -> dBZ;
        pm[i]: motion times[i] -> times[i+1]."""
        for i, t in enumerate(times):
            if i == 0 or (self.tracked is not None and t <= self.tracked):
                continue
            if self.tracked is not None and t - self.tracked > C.MAX_GAP_MIN * 60:
                self.tracker = C.Tracker(self.tracker_fp(), self.km_per_px)  # long gap: start over
            flow = combine_motion(pm[max(0, i - PAIRS):i]) / step_min
            self.tracker.step(t / 60, field(t), flow)
            self.tracked = t

    def tracker_fp(self):
        return np.kron(self.fp.astype(np.float32), np.ones((N.DS, N.DS), np.float32))

    def forecast(self, hist: list[np.ndarray], flow_min: np.ndarray, hour: float, net_maps: np.ndarray):
        """hist: radar-grid dBZ newest first at ages imgmodel.HIST_MIN; net_maps: the chance network's
        maps (netmodel.LEADS, h, w). -> (chance (L,h,w), rain rate mm/h (L,h,w), predicted dBZ (L,h,w))
        on the network grid, for LEADS, all for the places themselves (not upstream)."""
        torch = self.torch
        dev = self.device
        h, w = self.fp.shape
        q = np.stack([M.decode(M.encode(M.to_grid(f))) for f in hist])  # same rounding as training
        fl = np.ascontiguousarray(N.flow_ds(flow_min).transpose(2, 0, 1))
        cells = np.clip(np.round(self.tracker.layers((h, w)) * CELL_SCALE), -127, 127) / CELL_SCALE
        with torch.no_grad():
            hist_t = torch.from_numpy(q[None] / M.DBZ_SCALE).float().to(dev)
            fl_t = torch.from_numpy(fl[None]).float().to(dev)
            hr = torch.tensor([hour], device=dev, dtype=torch.float32)
            cells_t = torch.from_numpy(cells[None]).float().to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                pred = M.rollout(self.net, hist_t, fl_t, hr, self.static, cells_t, self.kpp, M.MAX_STEPS)
            pred = pred.float() * M.DBZ_SCALE * torch.from_numpy(self.fp).to(dev)
            g = M.upstream_grids(fl_t, LEADS)
            nm = torch.from_numpy(np.asarray(net_maps, np.float32)[None]).to(dev)
            # the chance network's map is for where each place's air goes: read it upstream
            ch = torch.cat([M.warp(nm[:, N.LEADS.index(L)][:, None], g[L]) for L in LEADS], 1)[0]
            f = features(pred)[0]  # (L,F,h,w)
            lg = torch.log(ch.clamp(1e-4, 1 - 1e-4) / (1 - ch.clamp(1e-4, 1 - 1e-4)))
            x = torch.cat([f, lg[:, None]], 1)  # (L,F+1,h,w)
            z = ((x - self.mean[:, :, None, None]) / self.sd[:, :, None, None] * self.w[:, :-1, None, None]).sum(1)
            chance = torch.sigmoid(z + self.w[:, -1, None, None])
            rate = rate_mm_h(pred[0]) * self.rate_scale
        return (chance.cpu().numpy().astype(np.float32), rate.cpu().numpy().astype(np.float32),
                pred[0].cpu().numpy().astype(np.float32))


SHOW_DBZ = 12.0  # predicted 2 km averages weaker than this (~0.25 mm/h) count as no rain: the averaging blurs a faint rim around every shower


def map_frames(latest: np.ndarray, pred: np.ndarray, flow_min: np.ndarray):
    """Map fields for minutes 1..LEADS[-1] after the latest radar frame, from the predicted images:
    each predicted 2 km image is brought to the radar grid, and the minutes between them (and
    between the radar frame and the first prediction) slide along the motion, like the
    interpolated minutes between radar frames."""
    h, w = latest.shape
    keys = [latest]
    for p in pred:
        g = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        keys.append(np.where(g >= SHOW_DBZ, g, NO_ECHO).astype(np.float32))
    a = np.nan_to_num(latest, nan=NO_ECHO).astype(np.float32)
    keys[0] = a
    flow = (flow_min * M.STEP_MIN).astype(np.float32)
    for k in range(len(pred)):
        for j in range(1, M.STEP_MIN + 1):
            yield keys[k + 1] if j == M.STEP_MIN else interpolate(keys[k], keys[k + 1], flow, j / M.STEP_MIN)


def sample(maps: np.ndarray, px: float, py: float) -> np.ndarray:
    """Values (L,) at a radar-grid point from network-grid maps (L,h,w)."""
    mx = np.array([[(px - (N.DS - 1) / 2) / N.DS]], np.float32)
    my = np.array([[(py - (N.DS - 1) / 2) / N.DS]], np.float32)
    return np.array([cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0, 0] for m in maps])
