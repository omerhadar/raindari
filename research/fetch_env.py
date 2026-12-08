"""Extra inputs for the network variants (nowcast/netmodel.py EXTRAS), from Open-Meteo (free, no key).

    python research/fetch_env.py terrain   elevation (open map tiles) -> nowcast/data/terrain.npz (once)
    python research/fetch_env.py nwp       weather-model conditions for every training example
    python research/fetch_env.py sst       sea surface temperature for every training example

Changing inputs are written to archive/net/env/{name}/{day}.npz, one row per example in
archive/net/{day}.npz, on the network grid / ENV_DS (they are smooth; the network upsamples).
"""
from __future__ import annotations

import datetime as dt
import sys
import time
import zoneinfo

import cv2
import httpx
import numpy as np

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import netmodel as N

NET = E.ROOT / "archive" / "net"
RAW = E.ROOT / "archive" / "env"
ISRAEL = zoneinfo.ZoneInfo("Asia/Jerusalem")
client = httpx.Client(timeout=120, headers={"User-Agent": "rain-nowcast-dev/0.1"})

# coarse grid for weather data (the model data is ~0.25-0.5 degrees anyway)
GLAT = np.arange(28.0, 35.51, 0.5)
GLON = np.arange(31.0, 38.01, 0.5)

NWP_VARS = ["cape", "lifted_index", "convective_inhibition", "freezing_level_height", "precipitation", "showers",
            "relative_humidity_700hPa", "temperature_500hPa", "temperature_850hPa",
            "wind_speed_700hPa", "wind_direction_700hPa"]
NWP_MODEL = "gfs_seamless"  # has instability fields; same model at run time


def get(url: str, params: dict) -> list | dict:
    for attempt in range(5):
        r = client.get(url, params=params)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(60)
            continue
        r.raise_for_status()
    raise RuntimeError("Open-Meteo keeps refusing (rate limit)")


# ------------------------------------------------------------------ terrain (static)

TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"  # open data, metres in RGB


def terrain():
    """Elevation from the open Terrarium map tiles: same zoom and tiles as the radar grid."""
    import io
    from PIL import Image
    dom = E.DOM
    nx, ny = dom.width // 256, dom.height // 256
    elev = np.zeros((dom.height, dom.width), np.float32)
    for j in range(ny):
        for i in range(nx):
            r = client.get(TILES.format(z=dom.zoom, x=dom.tx0 + i, y=dom.ty0 + j))
            r.raise_for_status()
            rgb = np.array(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(np.float32)
            elev[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
    lat, lon = N.grid_latlon(dom, 1)
    # the tiles include sea-floor depths; below sea level is land only in the Jordan valley / Dead Sea
    land_full = ((elev > 0) | ((lon > 35.2) & (lat > 29.4) & (lat < 33.0) & (elev > -450))).astype(np.float32)
    z_full = np.where(land_full > 0, elev, 0)
    z, land = N.area(z_full), N.area(land_full)
    kpp = E.KPP * N.DS
    lm = (land > 0.5).astype(np.uint8)
    inland = cv2.distanceTransform(lm, cv2.DIST_L2, 5) * kpp
    offshore = cv2.distanceTransform(1 - lm, cv2.DIST_L2, 5) * kpp
    coast = np.tanh((inland - offshore) / 30)  # +1 far inland, -1 far at sea
    zs = cv2.GaussianBlur(z, (0, 0), 2)
    gy, gx = np.gradient(zs, kpp * 1000)  # metres per metre
    maps = np.stack([z / 1000, land, coast, gx * 20, -gy * 20]).astype(np.float32)  # east, north slopes
    np.savez(N.DATA / "terrain.npz", maps=maps, names=np.array(["elev_km", "land", "coast", "slope_e", "slope_n"]))
    print("saved", N.DATA / "terrain.npz", "elevation", z.min().round(), z.max().round(), "land", land.mean().round(2))


# ------------------------------------------------------------------ changing inputs

def examples() -> dict[str, list[str]]:
    return {p.stem: list(np.load(p)["stamp"]) for p in sorted(NET.glob("*.npz"))}


def utc_hours(stamp: str) -> float:
    """Archive stamps are Israel local time -> hours since 1970 UTC."""
    t = dt.datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=ISRAEL)
    return t.timestamp() / 3600


def fetch_grid(url: str, variables: list[str], start: str, end: str, extra: dict) -> tuple[np.ndarray, np.ndarray]:
    """(hours since 1970 UTC, data[var, time, lat, lon]) on GLAT x GLON; NaN where there is no value."""
    pts = [(a, b) for a in GLAT for b in GLON]
    out, hours = None, None
    for i in range(0, len(pts), 40):
        chunk = pts[i:i + 40]
        js = get(url, {"latitude": ",".join(f"{a}" for a, _ in chunk), "longitude": ",".join(f"{b}" for _, b in chunk),
                       "start_date": start, "end_date": end, "hourly": ",".join(variables), "timezone": "GMT", **extra})
        js = js if isinstance(js, list) else [js]
        if hours is None:
            hours = np.array([dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc).timestamp() / 3600
                              for t in js[0]["hourly"]["time"]])
            out = np.full((len(variables), len(hours), len(GLAT) * len(GLON)), np.nan, np.float32)
        for k, loc in enumerate(js):
            for v, name in enumerate(variables):
                vals = loc["hourly"][name]
                out[v, :, i + k] = [np.nan if x is None else x for x in vals]
        print(f"{url.split('/')[2]}: {min(i + 40, len(pts))}/{len(pts)} points", flush=True)
        time.sleep(1)
    return hours, out.reshape(len(variables), len(hours), len(GLAT), len(GLON))


def fill_nan(a: np.ndarray) -> np.ndarray:
    """Fill NaN cells (e.g. land for sea temperature) from the nearest cells with values."""
    a = a.copy()
    while np.isnan(a).any():
        ok = ~np.isnan(a)
        if not ok.any():
            return np.zeros_like(a)
        v = np.where(ok, a, 0).astype(np.float32)
        s = cv2.blur(v, (3, 3), borderType=cv2.BORDER_REPLICATE)
        c = cv2.blur(ok.astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE)
        grow = ~ok & (c > 0)
        a[grow] = s[grow] / c[grow]
    return a


def to_env_grid(field: np.ndarray, rlat: np.ndarray, rlon: np.ndarray) -> np.ndarray:
    """(lat, lon) grid field -> env grid by bilinear interpolation."""
    mx = ((rlon - GLON[0]) / (GLON[1] - GLON[0])).astype(np.float32)
    my = ((rlat - GLAT[0]) / (GLAT[1] - GLAT[0])).astype(np.float32)
    return cv2.remap(field.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def nwp_channels(raw: np.ndarray) -> np.ndarray:
    """Raw NWP_VARS (var, ...) -> scaled network channels (11, ...)."""
    g = dict(zip(NWP_VARS, raw))
    rad = np.radians(g["wind_direction_700hPa"])
    spd = g["wind_speed_700hPa"]
    return np.stack([
        np.clip(g["cape"], 0, 3000) / 1000,
        np.clip(g["lifted_index"], -10, 15) / 10,
        np.clip(g["convective_inhibition"], 0, 500) / 100,
        g["freezing_level_height"] / 3000,
        np.clip(g["precipitation"], 0, 20) / 2,
        np.clip(g["showers"], 0, 20) / 2,
        g["relative_humidity_700hPa"] / 100,
        (g["temperature_500hPa"] + 20) / 10,
        g["temperature_850hPa"] / 10,
        -spd * np.sin(rad) / 50,  # wind towards east, km/h / 50
        -spd * np.cos(rad) / 50,  # towards north
    ])


def changing(name: str):
    ex = examples()
    days = sorted(ex)
    first = dt.date.fromisoformat(f"{days[0][:4]}-{days[0][4:6]}-{days[0][6:]}") - dt.timedelta(days=1)
    last = dt.date.fromisoformat(f"{days[-1][:4]}-{days[-1][4:6]}-{days[-1][6:]}") + dt.timedelta(days=1)
    RAW.mkdir(parents=True, exist_ok=True)
    raw_file = RAW / f"{name}_{first:%Y%m%d}_{last:%Y%m%d}.npz"
    if raw_file.exists():
        d = np.load(raw_file)
        hours, data = d["hours"], d["data"]
    else:
        if name == "nwp":
            hours, data = fetch_grid("https://historical-forecast-api.open-meteo.com/v1/forecast", NWP_VARS,
                                     str(first), str(last), {"models": NWP_MODEL})
        else:
            hours, data = fetch_grid("https://marine-api.open-meteo.com/v1/marine", ["sea_surface_temperature"],
                                     str(first), str(last), {})
        np.savez(raw_file, hours=hours, data=data)
    rlat, rlon = N.grid_latlon(E.DOM, N.DS * N.ENV_DS)
    out_dir = NET / "env" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for day, stamps in ex.items():
        rows = []
        for s in stamps:
            th = utc_hours(s)
            i = int(np.clip(np.searchsorted(hours, th) - 1, 0, len(hours) - 2))
            f = float(np.clip(th - hours[i], 0, 1))
            raw = (1 - f) * data[:, i] + f * data[:, i + 1]  # (var, lat, lon)
            if name == "nwp":
                ch = nwp_channels(np.stack([fill_nan(r) for r in raw]))
            else:
                ch = ((fill_nan(raw[0]) - 22) / 4)[None]
            rows.append(np.stack([to_env_grid(c, rlat, rlon) for c in ch]))
        np.savez(out_dir / f"{day}.npz", env=np.stack(rows).astype(np.float16), stamp=np.array(stamps))
        print(day, len(rows), "examples", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "terrain":
        terrain()
    elif what in ("nwp", "sst"):
        changing(what)
    else:
        raise SystemExit(__doc__)
