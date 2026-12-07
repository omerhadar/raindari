"""Fetch RainViewer radar frames around a position and decode them to dBZ grids."""
from __future__ import annotations

import concurrent.futures as cf
import csv
import io
import math
import pathlib
from dataclasses import dataclass

import httpx
import numpy as np
from PIL import Image

API = "https://api.rainviewer.com/public/weather-maps.json"
TILE = 256
MAX_ZOOM = 7  # RainViewer's free tiles stop at zoom 7 (~1 km/px over Israel)
NO_ECHO = -32.0
USER_AGENT = "rain-nowcast-dev/0.1"

ROOT = pathlib.Path(__file__).resolve().parent
CACHE = ROOT.parent / ".cache"
COLORS_CSV = ROOT / "data" / "rainviewer_colors.csv"
COLOR_SCHEME = "Universal Blue"  # the only scheme the free tiles serve now
SCHEME_ID = 2


def _pack(rgba: np.ndarray) -> np.ndarray:
    rgba = rgba.astype(np.uint32)
    return (rgba[..., 0] << 24) | (rgba[..., 1] << 16) | (rgba[..., 2] << 8) | rgba[..., 3]


class ColorTable:
    """Maps tile colors <-> dBZ using RainViewer's published color table."""

    def __init__(self, path: pathlib.Path = COLORS_CSV, scheme: str = COLOR_SCHEME):
        rows = list(csv.reader(open(path, newline="")))
        col = rows[0].index(scheme)
        by_color: dict[int, float] = {}
        self.dbz_to_rgba: dict[int, tuple[int, int, int, int]] = {}
        for r in rows[1:]:
            dbz, hexc = int(r[0]), r[col].lstrip("#")
            rgba = tuple(int(hexc[i:i + 2], 16) for i in (0, 2, 4, 6))
            self.dbz_to_rgba[dbz] = rgba
            if rgba[3] == 0:
                continue
            key = int(_pack(np.array(rgba)))
            by_color.setdefault(key, float(dbz))  # duplicates: keep the lowest dBZ
        self.keys = np.array(sorted(by_color), dtype=np.uint32)
        self.vals = np.array([by_color[k] for k in self.keys], dtype=np.float32)
        self.min_dbz, self.max_dbz = min(self.dbz_to_rgba), max(self.dbz_to_rgba)

    def decode(self, rgba: np.ndarray) -> tuple[np.ndarray, int]:
        """RGBA tile array -> dBZ array. Returns (dbz, number of unknown colors)."""
        packed = _pack(rgba)
        idx = np.clip(np.searchsorted(self.keys, packed), 0, len(self.keys) - 1)
        found = (self.keys[idx] == packed) & (rgba[..., 3] > 0)
        unknown = int(((rgba[..., 3] > 0) & ~found).sum())
        return np.where(found, self.vals[idx], NO_ECHO).astype(np.float32), unknown

    def encode_png(self, dbz: np.ndarray) -> bytes:
        """dBZ array -> small paletted PNG (one palette entry per dBZ value)."""
        n = self.max_dbz - self.min_dbz + 1
        if n > 256:
            raise ValueError("color table too large for a paletted PNG")
        pal = [self.dbz_to_rgba[self.min_dbz + i] for i in range(n)]
        d = np.nan_to_num(dbz, nan=NO_ECHO)
        idx = (np.clip(np.round(d).astype(int), self.min_dbz, self.max_dbz) - self.min_dbz).astype(np.uint8)
        img = Image.fromarray(idx, "P")
        img.putpalette([c for rgba in pal for c in rgba[:3]])
        buf = io.BytesIO()
        img.save(buf, "PNG", transparency=bytes(rgba[3] for rgba in pal), compress_level=6)
        return buf.getvalue()

    def encode(self, dbz: np.ndarray) -> np.ndarray:
        """dBZ array (NaN allowed) -> RGBA for display."""
        lut = np.zeros((self.max_dbz - self.min_dbz + 1, 4), np.uint8)
        for d, c in self.dbz_to_rgba.items():
            lut[d - self.min_dbz] = c
        d = np.nan_to_num(dbz, nan=NO_ECHO)
        i = np.clip(np.round(d).astype(int), self.min_dbz, self.max_dbz) - self.min_dbz
        return lut[i]


@dataclass
class Domain:
    """A block of Web-Mercator tiles: square around a position, or any rectangle."""
    lat: float  # reference latitude (for km per pixel); the position for per-user grids
    lon: float
    zoom: int
    tx0: int
    ty0: int
    ntiles: int  # tiles across
    px: float  # position in grid pixels
    py: float
    ntiles_y: int | None = None  # tiles down (default: square)

    @property
    def size(self) -> int:  # square grids only
        return self.ntiles * TILE

    @property
    def width(self) -> int:
        return self.ntiles * TILE

    @property
    def height(self) -> int:
        return (self.ntiles_y or self.ntiles) * TILE

    def to_pixel(self, lat: float, lon: float) -> tuple[float, float]:
        n = 2 ** self.zoom
        xf = (lon + 180.0) / 360.0 * n
        yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
        return (xf - self.tx0) * TILE, (yf - self.ty0) * TILE

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        n = 2 ** self.zoom
        lon = (self.tx0 + x / TILE) / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (self.ty0 + y / TILE) / n))))
        return lat, lon

    @property
    def km_per_px(self) -> float:
        return 40075.016686 * math.cos(math.radians(self.lat)) / (TILE * 2 ** self.zoom)

    def tiles(self):
        for j in range(self.ntiles_y or self.ntiles):
            for i in range(self.ntiles):
                yield i, j, self.tx0 + i, self.ty0 + j


def make_domain(lat: float, lon: float, ntiles: int = 3, zoom: int = MAX_ZOOM) -> Domain:
    n = 2 ** zoom
    xf = (lon + 180.0) / 360.0 * n
    yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    half = ntiles // 2
    tx0, ty0 = int(xf) - half, int(yf) - half
    return Domain(lat, lon, zoom, tx0, ty0, ntiles, (xf - tx0) * TILE, (yf - ty0) * TILE)


@dataclass
class Frame:
    time: int  # unix seconds
    dbz: np.ndarray


class RainViewer:
    def __init__(self, workers: int = 6):
        self.client = httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        self.table = ColorTable()
        self.workers = workers

    def list_frames(self) -> tuple[str, list[dict]]:
        meta = self.client.get(API).json()
        return meta["host"], meta["radar"]["past"]

    def _get_png(self, url: str, cache_file: pathlib.Path) -> np.ndarray:
        if not cache_file.exists():
            r = self.client.get(url)
            r.raise_for_status()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(r.content)
        return np.array(Image.open(io.BytesIO(cache_file.read_bytes())).convert("RGBA"))

    def _tile(self, host: str, path: str, z: int, x: int, y: int) -> np.ndarray:
        # 0_0 = no smoothing (keeps exact table colors), no snow recolouring
        url = f"{host}{path}/{TILE}/{z}/{x}/{y}/{SCHEME_ID}/0_0.png"
        return self._get_png(url, CACHE / "radar" / path.strip("/").replace("/", "_") / f"{z}_{x}_{y}.png")

    def load(self, host: str, frames: list[dict], dom: Domain) -> list[Frame]:
        jobs = {}
        with cf.ThreadPoolExecutor(self.workers) as ex:
            for f in frames:
                for i, j, x, y in dom.tiles():
                    jobs[(f["time"], i, j)] = ex.submit(self._tile, host, f["path"], dom.zoom, x, y)
        out, unknown = [], 0
        for f in frames:
            grid = np.full((dom.height, dom.width), NO_ECHO, np.float32)
            for i, j, _, _ in dom.tiles():
                dbz, u = self.table.decode(jobs[(f["time"], i, j)].result())
                unknown += u
                grid[j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE] = dbz
            out.append(Frame(f["time"], grid))
        if unknown:
            print(f"warning: {unknown} pixels had colors not in the table (treated as no echo)")
        return out

    def basemap(self, dom: Domain) -> np.ndarray:
        """Grey OpenStreetMap background for the domain (cached on disk)."""
        img = np.zeros((dom.height, dom.width, 3), np.uint8)
        for i, j, x, y in dom.tiles():
            url = f"https://tile.openstreetmap.org/{dom.zoom}/{x}/{y}.png"
            try:
                t = self._get_png(url, CACHE / "osm" / f"{dom.zoom}_{x}_{y}.png")[..., :3]
            except httpx.HTTPError:
                t = np.full((TILE, TILE, 3), 230, np.uint8)
            img[j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE] = t
        return img
