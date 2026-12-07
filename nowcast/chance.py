"""Calibrated chance of rain at a point, learned from archived IMS forecasts.

Past ~20 minutes, single showers are born and die faster than they move, so "is the
rain I see now going to be over you?" stops being a yes/no question. Instead:
- feature maps are computed once per radar frame: how much of the area around each
  place is raining, at several distances (2..40 km), how hard, and whether rain there
  grew or shrank over the last 15 minutes (moved along the motion);
- for a position and lead time, the place the air comes from is found by tracing the
  motion upstream, and the features there go through a small logistic model per lead
  time, fitted on past rainy days (tools/fit_chance.py).
"""
from __future__ import annotations

import json
import math
import pathlib

import cv2
import numpy as np

from .config import RAIN_DBZ
from .motion import extrapolate
from .radar import NO_ECHO

RADII_KM = (2, 5, 10, 20, 40)
FEATURES = [f"f{r}" for r in RADII_KM] + ["dbz", "trend10"]
MODEL_FILE = pathlib.Path(__file__).resolve().parent / "data" / "chance_model.json"


def _frac(rain: np.ndarray, radius_km: float, kpp: float) -> np.ndarray:
    """Fraction of rainy pixels in a box with the area of a disc of this radius."""
    half = max(0, int(round(radius_km * math.sqrt(math.pi) / 2 / kpp)))
    return cv2.boxFilter(rain, -1, (2 * half + 1, 2 * half + 1), borderType=cv2.BORDER_CONSTANT)


def feature_maps(latest: np.ndarray, older: np.ndarray, flow_min: np.ndarray, kpp: float,
                 older_min: int = 15) -> np.ndarray:
    """(n, H, W) feature maps from the latest frame and one `older_min` minutes before it."""
    rain = (np.nan_to_num(latest, nan=NO_ECHO) >= RAIN_DBZ).astype(np.float32)
    fr = [_frac(rain, r, kpp) for r in RADII_KM]
    dbz = (np.clip(np.nan_to_num(latest, nan=NO_ECHO), 5, 55) - 5) / 50
    moved = extrapolate(older, flow_min, older_min)[-1]
    old_rain = (np.nan_to_num(moved, nan=NO_ECHO) >= RAIN_DBZ).astype(np.float32)
    trend = fr[RADII_KM.index(10)] - _frac(old_rain, 10, kpp)
    return np.ascontiguousarray(np.stack(fr + [dbz, trend]).astype(np.float32))


def sample_maps(maps: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Features at (possibly fractional) grid points; (N, n)."""
    mx = np.asarray(xs, np.float32).reshape(1, -1)
    my = np.asarray(ys, np.float32).reshape(1, -1)
    out = [cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
           for m in maps]
    return np.stack(out, axis=1)


def design(feat: np.ndarray) -> np.ndarray:
    """Model inputs from features: fractions on a log-odds-like scale, plus the rest."""
    fr = np.clip(feat[:, :len(RADII_KM)], 0, 1)
    lf = np.log(fr + 0.01)
    return np.column_stack([np.ones(len(feat)), lf, feat[:, len(RADII_KM):]])


class ChanceModel:
    def __init__(self, path: pathlib.Path = MODEL_FILE):
        m = json.loads(path.read_text())
        self.leads = np.array(m["leads"], np.float32)
        self.coef = np.array(m["coef"], np.float32)  # (n_leads, n_inputs)

    def coef_at(self, lead: float) -> np.ndarray:
        """Coefficients for any lead time (linear between fitted leads)."""
        lead = float(np.clip(lead, self.leads[0], self.leads[-1]))
        i = int(np.searchsorted(self.leads, lead, side="right")) - 1
        i = min(i, len(self.leads) - 2)
        t = (lead - self.leads[i]) / (self.leads[i + 1] - self.leads[i])
        return (1 - t) * self.coef[i] + t * self.coef[i + 1]

    def predict(self, feat: np.ndarray, lead: float) -> np.ndarray:
        z = design(feat) @ self.coef_at(lead)
        return 1 / (1 + np.exp(-z))
