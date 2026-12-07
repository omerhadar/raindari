"""Israel Meteorological Service (IMS) radar: 5-minute frames, ~0.6 km pixels.

The IMS website's radar map loads its frame list from /<lang>/radar_satellite and
draws each frame (a PNG with a smooth mm/h color scale) as an image overlay with
fixed bounds. We decode the colors back to mm/h, convert to dBZ (Marshall-Palmer)
so the rest of the pipeline is source-independent, and resample onto the
Web-Mercator grid of a Domain.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import io
import math
import re
import zoneinfo

import cv2
import httpx
import numpy as np
from PIL import Image

from .radar import CACHE, NO_ECHO, TILE, USER_AGENT, Domain, Frame

BASE = "https://ims.gov.il"
ISRAEL = zoneinfo.ZoneInfo("Asia/Jerusalem")  # needs the tzdata package on Windows
LIST_URL = BASE + "/en/radar_satellite"
ARCHIVE = CACHE.parent / "archive" / "ims"
# [[north, east], [south, west]] of the IMSRadar PNG, from the IMS site's own map code
NORTH, EAST, SOUTH, WEST = 34.5318966003582659, 37.864813247553009, 29.4468656950938161, 31.7662931774178858
# IMS color scale: mm/h at each color stop (from the list response's radar_colorbar)
STOPS = [(0.1, "#0165ef"), (0.2, "#00c3c9"), (0.7, "#00a09b"), (1.2, "#008c4d"), (2, "#00b02c"),
         (4, "#01d31c"), (6, "#12f218"), (9, "#7cff21"), (13, "#fefd19"), (18, "#ffcf00"),
         (24, "#ffa800"), (30, "#ff7d01"), (40, "#fb3f00"), (50, "#e10a12"), (100, "#d00078"),
         (200, "#ff00fe")]
_RGB = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for _, h in STOPS], np.float32)
_LOGV = np.log([v for v, _ in STOPS]).astype(np.float32)


def _merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def mmh_to_dbz(r: np.ndarray) -> np.ndarray:
    return 10 * np.log10(200 * np.power(r, 1.6))


def national_domain() -> Domain:
    """Fixed Web-Mercator grid covering the whole IMS radar image (shared by all users)."""
    z = IMSRadar.zoom
    n = 2 ** z
    tx = lambda lon: (lon + 180.0) / 360.0 * n
    ty = lambda lat: (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    x0, x1 = int(tx(WEST)), int(math.ceil(tx(EAST)))
    y0, y1 = int(ty(NORTH)), int(math.ceil(ty(SOUTH)))
    return Domain((NORTH + SOUTH) / 2, (WEST + EAST) / 2, z, x0, y0, x1 - x0, 0.0, 0.0, ntiles_y=y1 - y0)


def covers(lat: float, lon: float, margin_deg: float = 0.3) -> bool:
    return SOUTH + margin_deg <= lat <= NORTH - margin_deg and WEST + margin_deg <= lon <= EAST - margin_deg


def decode(rgba: np.ndarray) -> np.ndarray:
    """IMS PNG (RGBA) -> rain rate in mm/h (0 where transparent).

    Each colored pixel is projected onto the piecewise-linear path through the
    scale's colors; its position along a segment interpolates log(mm/h).
    """
    out = np.zeros(rgba.shape[:2], np.float32)
    m = rgba[..., 3] > 0
    px = rgba[m][:, :3].astype(np.float32)
    best_d = np.full(len(px), np.inf, np.float32)
    best_v = np.zeros(len(px), np.float32)
    for i in range(len(_RGB) - 1):
        p, d = _RGB[i], _RGB[i + 1] - _RGB[i]
        t = np.clip(((px - p) @ d) / (d @ d), 0, 1)
        dist = np.linalg.norm(px - (p + t[:, None] * d), axis=1)
        better = dist < best_d
        best_d[better] = dist[better]
        best_v[better] = _LOGV[i] + t[better] * (_LOGV[i + 1] - _LOGV[i])
    out[m] = np.exp(best_v)
    return out


class Palette:
    """dBZ -> IMS colors, for drawing frames the way the IMS site does."""

    def __init__(self):
        self.min_dbz, self.max_dbz = -32, 223  # 256 palette entries
        self.dbz_to_rgba = {}
        for d in range(self.min_dbz, self.max_dbz + 1):
            r = (10 ** (d / 10) / 200) ** (1 / 1.6)
            if r < STOPS[0][0]:
                self.dbz_to_rgba[d] = (0, 0, 0, 0)
                continue
            lv = min(math.log(r), float(_LOGV[-1]))
            i = min(int(np.searchsorted(_LOGV, lv, side="right")) - 1, len(_RGB) - 2)
            t = (lv - _LOGV[i]) / (_LOGV[i + 1] - _LOGV[i])
            c = _RGB[i] + t * (_RGB[i + 1] - _RGB[i])
            self.dbz_to_rgba[d] = (int(c[0]), int(c[1]), int(c[2]), 255)

    def encode_png(self, dbz: np.ndarray) -> bytes:
        n = self.max_dbz - self.min_dbz + 1
        pal = [self.dbz_to_rgba[self.min_dbz + i] for i in range(n)]
        d = np.nan_to_num(dbz, nan=NO_ECHO)
        idx = (np.clip(np.round(d).astype(int), self.min_dbz, self.max_dbz) - self.min_dbz).astype(np.uint8)
        img = Image.fromarray(idx, "P")
        img.putpalette([c for rgba in pal for c in rgba[:3]])
        buf = io.BytesIO()
        img.save(buf, "PNG", transparency=bytes(rgba[3] for rgba in pal), compress_level=6)
        return buf.getvalue()


class IMSRadar:
    name = "IMS radar"
    zoom = 8  # ~0.5 km grid pixels, close to the IMS image's ~0.6 km

    def __init__(self, workers: int = 6):
        self.client = httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                                   follow_redirects=True)
        self.palette = Palette()
        self.workers = workers

    def list_frames(self) -> list[dict]:
        """Valid frames, oldest first: [{"time": unix seconds, "url": ...}]."""
        items = self.client.get(LIST_URL).json()["data"]["types"]["IMSRadar"]
        if isinstance(items, dict):
            items = list(items.values())
        out = []
        for it in items:
            if not it["file_name"].endswith("_0.png"):  # the IMS site skips other frames too
                continue
            out.append({"time": _to_unix(it["forecast_time"]), "url": BASE + it["file_name"]})
        out.sort(key=lambda f: f["time"])
        # keep the newest run of evenly spaced frames, so motion is measured per fixed interval
        if len(out) >= 2:
            step = out[-1]["time"] - out[-2]["time"]
            k = len(out) - 1
            while k > 0 and out[k]["time"] - out[k - 1]["time"] == step:
                k -= 1
            out = out[k:]
        return out

    def _png(self, url: str) -> np.ndarray:
        f = CACHE / "ims" / url.rsplit("/", 1)[-1]
        if not f.exists():
            r = self.client.get(url)
            r.raise_for_status()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(r.content)
            m = re.search(r"_(\d{12})_0\.png$", url)
            if m:  # kept for retraining the chance model (tools/collect.py); ~12 MB a day
                ARCHIVE.mkdir(parents=True, exist_ok=True)
                a = ARCHIVE / f"{m.group(1)}.png"
                if not a.exists():
                    a.write_bytes(r.content)
        return np.array(Image.open(io.BytesIO(f.read_bytes())).convert("RGBA"))

    def _maps(self, dom: Domain, h: int, w: int):
        """Pixel coordinates in the IMS image for every Domain grid cell."""
        n = 2 ** dom.zoom
        xs, ys = np.meshgrid(np.arange(dom.width) + 0.5, np.arange(dom.height) + 0.5)
        lon = (dom.tx0 + xs / TILE) / n * 360 - 180
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (dom.ty0 + ys / TILE) / n))))
        col = (lon - WEST) / (EAST - WEST) * w - 0.5
        # the IMS map stretches the image linearly in Web-Mercator, so rows are linear in mercator y
        row = (_merc(NORTH) - _merc(lat)) / (_merc(NORTH) - _merc(SOUTH)) * h - 0.5
        return col.astype(np.float32), row.astype(np.float32)

    def load(self, frames: list[dict], dom: Domain) -> list[Frame]:
        with cf.ThreadPoolExecutor(self.workers) as ex:
            imgs = list(ex.map(lambda f: self._png(f["url"]), frames))
        col, row = self._maps(dom, *imgs[0].shape[:2])
        out = []
        for f, img in zip(frames, imgs):
            mmh = decode(img)
            grid = cv2.remap(mmh, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            dbz = np.where(grid >= STOPS[0][0], mmh_to_dbz(np.maximum(grid, 1e-6)), NO_ECHO).astype(np.float32)
            out.append(Frame(f["time"], dbz))
        return out


def _to_unix(local_str: str) -> int:
    """IMS frame times are Israel local time."""
    local = dt.datetime.strptime(local_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=ISRAEL)
    return int(local.timestamp())
