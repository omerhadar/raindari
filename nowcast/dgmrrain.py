"""Rain map, chance and amount from DeepMind's DGMR fine-tuned on IMS radar, for the app.

Every new IMS frame (5 minutes apart) the engine (engine.py) gives DgmrRain the last 4 radar
frames. DGMR (dgmr.py) runs once over the whole radar area (~1 km, 768 x 640) and draws
FUTURES possible next 90 minutes, every 5 minutes. From them, for every 2 km cell and lead
time 10..90 min (imgrain.LEADS):
- chance of rain: DGMR's rain at and around the cell (imgrain.features, averaged over the
  futures) plus the chance network's own value, through a logistic fit per lead
  (research/fit_dgmr_rain.py);
- rain rate in mm/h: the futures' mean, times a fitted scale.
The map shows the first future. Needs a CUDA GPU (on a CPU a run would take ~30 s); without
one, or without the weights or fit, the engine uses the legacy image network (imgrain.py).

DGMR: Ravuri et al., Nature 2021. DeepMind's released model is licensed CC BY 4.0; the
fine-tuned weights are made by research/train_dgmr.py --all (see the README).
"""
from __future__ import annotations

import json
import logging

import cv2
import numpy as np

from . import imgmodel as M
from . import netmodel as N
from .imgrain import DATA, LEADS, WINDOWS, features
from .motion import interpolate
from .radar import NO_ECHO
from .verify import rain_rate

log = logging.getLogger("rain-nowcast")
MODEL = DATA / "dgmr_ft.pt"
PARAMS = DATA / "dgmr_rain.json"
FUTURES = 4
STEP_MIN = 5  # DGMR's frames are 5 minutes apart, inputs and outputs
CONTEXT = 4  # input frames
SHOW_RATE = 0.1  # mm/h; weaker predicted rain shows as no echo on the map
# the 1 km inputs get the same rounding as training (research/build_dgmr_data.py)
MIN_RATE, DB0, DB_STEP = 0.01, -20.0, 1 / 3


def _torch():
    import torch
    return torch


def available() -> bool:
    if not (MODEL.exists() and PARAMS.exists()):
        return False
    try:
        return _torch().cuda.is_available()
    except ImportError:
        return False


def rate_1km(dbz: np.ndarray) -> np.ndarray:
    """Radar-grid dBZ (0.52 km) -> rain rate mm/h averaged 2 x 2 (~1 km), rounded as in training."""
    d = np.nan_to_num(dbz, nan=NO_ECHO)
    r = np.where(d > NO_ECHO, rain_rate(d), 0.0).astype(np.float32)
    h, w = r.shape
    r = r.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    k = np.clip(np.round((10 * np.log10(200 * np.maximum(r, MIN_RATE) ** 1.6) - DB0) / DB_STEP), 1, 255)
    q = np.where(r >= MIN_RATE, k, 0)
    return np.where(q > 0, (10 ** ((DB0 + q * DB_STEP) / 10) / 200) ** (1 / 1.6), 0).astype(np.float32)


class DgmrRain:
    def __init__(self, footprint: np.ndarray, device: str = "cuda"):
        """footprint: (h, w) bool on the 2 km network grid (where the radar sees)."""
        torch = _torch()
        from . import dgmr as D
        self.torch, self.D, self.device = torch, D, device
        ck = torch.load(MODEL, map_location="cpu", weights_only=False)
        self.gen = D.Generator().to(device).eval()
        self.gen.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        p = json.loads(PARAMS.read_text())
        assert tuple(p["windows"]) == WINDOWS and [q["lead_min"] for q in p["leads"]] == LEADS
        self.rate_scale = float(p["rate_scale"])
        t = lambda k: torch.tensor([q[k] for q in p["leads"]], device=device, dtype=torch.float32)
        self.mean, self.sd, self.w = t("mean"), t("sd"), t("w")
        self.fp = torch.from_numpy(np.asarray(footprint, np.float32)).to(device)
        self.chunk = 1  # futures per pass: one at a time is as fast (~0.25 s each on an RTX 4070 Ti) and needs ~3.6 GB, 4 at once ~13 GB
        self.lead = [L // STEP_MIN - 1 for L in LEADS]

    def _draw(self, ctx):
        torch = self.torch
        while True:
            try:
                out = []
                for s0 in range(0, FUTURES, self.chunk):
                    b = min(self.chunk, FUTURES - s0)
                    z = self.D.z_grid(b, *ctx.shape[-2:], device=self.device)
                    with torch.autocast("cuda", torch.bfloat16):
                        out.append(self.gen(ctx.expand(b, -1, -1, -1), z).float().clamp_min(0))
                return torch.cat(out)
            except torch.cuda.OutOfMemoryError:
                if self.chunk == 1:
                    raise
                self.chunk //= 2
                torch.cuda.empty_cache()
                log.warning("DGMR: out of GPU memory, now %d futures per pass", self.chunk)

    def forecast(self, fields: list[np.ndarray], flow_min: np.ndarray, net_maps: np.ndarray):
        """fields: the last CONTEXT radar-grid dBZ frames, oldest first, 5 minutes apart; net_maps:
        the chance network's maps (netmodel.LEADS, h, w). -> (chance (L,h,w), rain rate mm/h (L,h,w))
        on the network grid for LEADS, and the first future's rain rate (18, H/2, W/2) mm/h at ~1 km."""
        torch = self.torch
        F = torch.nn.functional
        dev = self.device
        with torch.no_grad():
            ctx = torch.from_numpy(np.stack([rate_1km(f) for f in fields])[None]).to(dev)
            fut = self._draw(ctx)  # (S, 18, H/2, W/2) mm/h
            lf = fut[:, self.lead]
            dbz = torch.where(lf >= SHOW_RATE, 10 * torch.log10(200 * lf.clamp_min(1e-6) ** 1.6), torch.zeros_like(lf))
            dbz = (F.avg_pool2d(dbz, 2).clamp(0, 63.75) * 4).round() / 4 * self.fp  # as in the fit's data
            f = features(dbz).mean(0)  # (L,F,h,w)
            fl_t = torch.from_numpy(np.ascontiguousarray(N.flow_ds(flow_min).transpose(2, 0, 1))[None]).float().to(dev)
            g = M.upstream_grids(fl_t, LEADS)
            nm = torch.from_numpy(np.asarray(net_maps, np.float32)[None]).to(dev)
            # the chance network's map is for where each place's air goes: read it upstream
            ch = torch.cat([M.warp(nm[:, N.LEADS.index(L)][:, None], g[L]) for L in LEADS], 1)[0]
            lg = torch.log(ch.clamp(1e-4, 1 - 1e-4) / (1 - ch.clamp(1e-4, 1 - 1e-4)))
            x = torch.cat([f, lg[:, None]], 1)
            z = ((x - self.mean[:, :, None, None]) / self.sd[:, :, None, None] * self.w[:, :-1, None, None]).sum(1)
            chance = torch.sigmoid(z + self.w[:, -1, None, None])
            rate = F.avg_pool2d(lf, 2).mean(0) * self.rate_scale * self.fp
        return (chance.cpu().numpy().astype(np.float32), rate.cpu().numpy().astype(np.float32),
                fut[0].cpu().numpy().astype(np.float32))


def _to_dbz(rate: np.ndarray) -> np.ndarray:
    return np.where(rate >= SHOW_RATE, 10 * np.log10(200 * np.maximum(rate, SHOW_RATE) ** 1.6), NO_ECHO).astype(np.float32)


def map_frames(latest: np.ndarray, pred: np.ndarray, flow_min: np.ndarray):
    """Map fields for minutes 1..len(pred) * STEP_MIN after the latest radar frame: each 5-minute
    DGMR frame brought to the radar grid, and the minutes between them sliding along the motion."""
    h, w = latest.shape
    prev = np.nan_to_num(latest, nan=NO_ECHO).astype(np.float32)
    flow = (flow_min * STEP_MIN).astype(np.float32)
    for p in pred:
        key = _to_dbz(cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR))
        for j in range(1, STEP_MIN + 1):
            yield key if j == STEP_MIN else interpolate(prev, key, flow, j / STEP_MIN)
        prev = key
