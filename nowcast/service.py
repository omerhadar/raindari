"""Nowcast for one position, packaged for the web app: JSON summary + PNG map frames.

Source: IMS radar (5-minute frames) inside its coverage, RainViewer elsewhere.
IMS: one shared forecast for the whole radar area is computed in the background
(engine.py); a request only moves a small spot around its position (milliseconds).
RainViewer: computed per position, cached per position and radar frame.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import math
import threading
import time
import uuid

import numpy as np

from . import chance, imgrain, ims, netmodel
from .config import (HINDCAST_MIN, MAP_KM, MAX_AGE, MINUTES, MOTION_MIN, PAST_MIN, RAIN_DBZ,
                     SCORE_RADIUS_KM, finite_or_none, map_field)
from .engine import WIN, IMSEngine
from .motion import combine_motion, extrapolate, interpolate, iter_trace, pair_motion
from .radar import TILE, Domain, RainViewer, make_domain
from .verify import rain_rate, score

IMS_MAX_OLD_S = 3600  # shared IMS run older than this (IMS down): use RainViewer instead


class _RainViewerSource:
    name = "RainViewer radar"
    zoom = 7

    def __init__(self):
        self.rv = RainViewer()
        self.palette = self.rv.table

    def list_frames(self) -> list[dict]:
        host, meta = self.rv.list_frames()
        return [{**m, "host": host} for m in meta]

    def load(self, frames: list[dict], dom: Domain):
        return self.rv.load(frames[0]["host"], frames, dom)


class Busy(Exception):
    """Too many forecasts are being calculated at once."""


_engine = IMSEngine()
_chance_model = chance.ChanceModel()
_rvs = _RainViewerSource()
_lock = threading.Lock()
_compute_slots = threading.BoundedSemaphore(2)  # forecasts are CPU heavy; cap them
_runs: dict[str, dict] = {}  # run id -> {"frames": [png bytes]}
_by_key: dict[tuple, dict] = {}  # (source, rounded position, latest radar frame) -> full result


def _tile_to_latlon(x: float, y: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def _point_stats(f: np.ndarray, dist: np.ndarray, minutes: int) -> dict:
    at = f[dist <= 2.0]
    radius = 3.0 + 0.15 * minutes  # uncertainty radius grows with lead time
    ring = f[dist <= radius]
    rate = float(np.nanmean(rain_rate(at))) if np.isfinite(at).any() else None
    chance = float(np.nanmean(ring >= RAIN_DBZ)) if np.isfinite(ring).any() else None
    return {"rate_mm_h": rate, "chance": chance, "radius_km": radius}


def start_background():
    """Start the shared IMS forecast, so the first visitor doesn't wait for it."""
    _engine.start()


def frame_png(run_id: str, i: int) -> bytes | None:
    png = _engine.frame_png(run_id, i)
    if png is not None:
        return png
    run = _runs.get(run_id)
    return run["frames"][i] if run and 0 <= i < len(run["frames"]) else None


def nowcast(lat: float, lon: float, now: float | None = None) -> dict:
    """Forecast as seen from the real current time.

    Radar frames arrive minutes after they are taken, so "now" is itself a
    prediction: the latest radar frame moved forward to the current minute.
    """
    now = time.time() if now is None else now
    note = None
    if ims.covers(lat, lon):
        run = _engine.get()
        if run is not None and now - run.latest_time < IMS_MAX_OLD_S:
            view = _view(_ims_spot(run, lat, lon), now)
            view["source_note"] = None
            return view
        logging.getLogger("rain-nowcast").warning("IMS unavailable: %s", _engine.error or "no recent run")
        note = "IMS radar is unavailable right now; using RainViewer (less accurate)."
    src, frames = _rvs, _rvs.list_frames()

    key = (src.name, round(lat, 2), round(lon, 2), frames[-1]["time"])
    with _lock:
        full = _by_key.get(key)
    if full is None:
        if not _compute_slots.acquire(timeout=45):
            raise Busy()
        try:
            with _lock:  # another request may have finished the same forecast while we waited
                full = _by_key.get(key)
            if full is None:
                full = _compute(src, frames, lat, lon)
        finally:
            _compute_slots.release()
        with _lock:
            _by_key[key] = full
            while len(_by_key) > 20:
                _by_key.pop(next(iter(_by_key)))
    view = _view(full, now)
    view["source_note"] = note
    return view


def _ims_spot(run, lat: float, lon: float) -> dict:
    """This position's forecast from the shared run: only a small spot is moved along the motion."""
    dom = _engine.dom
    px, py = dom.to_pixel(lat, lon)
    kpp = 40075.016686 * math.cos(math.radians(lat)) / (TILE * 2 ** dom.zoom)
    steps = MAX_AGE + MINUTES
    cx, cy = int(round(px)), int(round(py))
    # rain rate right at the position (within 2 km), moving the radar field
    r = int(2.0 / kpp) + 2
    gy, gx = np.mgrid[cy - r:cy + r + 1, cx - r:cx + r + 1].astype(np.float32)
    near = np.hypot(gx - px, gy - py) * kpp <= 2.0
    now_f = run.latest[np.clip(gy.astype(int), 0, dom.height - 1), np.clip(gx.astype(int), 0, dom.width - 1)]
    rates = [f[near] for f in [now_f] + extrapolate(run.latest, run.flow_min, steps, gx, gy)]
    # chance of rain at the position: features where the air comes from, through the fitted model
    # (the network, when loaded, from 5 min on; blended in over the first 5 minutes)
    chances = [float(_chance_model.predict(chance.sample_maps(run.chance_maps, [px], [py]), 0)[0])]
    for m, (xs, ys, _) in enumerate(iter_trace(run.flow_min, steps, run.latest.shape,
                                               np.array([px]), np.array([py])), start=1):
        p = float(_chance_model.predict(chance.sample_maps(run.chance_maps, xs, ys), m)[0])
        if run.net_maps is not None:
            w = min(m / netmodel.LEADS[0], 1.0)
            p = (1 - w) * p + w * float(netmodel.sample_at(run.net_maps, m, xs, ys)[0])
        chances.append(p)
    rates = [float(np.nanmean(rain_rate(r))) if np.isfinite(r).any() else None for r in rates]
    if run.img_chance is not None:
        chances, rates = _with_images(run, px, py, chances, rates)
    timeline = []
    for m, (rate, p) in enumerate(zip(rates, chances)):
        timeline.append({"time": run.latest_time + m * 60,
                         "rate_mm_h": finite_or_none(rate),
                         "chance": p,
                         "radius_km": 2.0})

    iy, ix = min(max(cy, 0), dom.height - 1), min(max(cx, 0), dom.width - 1)
    dx, dy = run.flow_min[iy, ix]
    speed = float(np.hypot(dx, dy) * kpp * 60)
    heading = float((np.degrees(np.arctan2(dx, -dy)) + 360) % 360)

    R = int(SCORE_RADIUS_KM / kpp)
    y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, dom.height), max(cx - R, 0), min(cx + R + 1, dom.width)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = np.hypot(xx - px, yy - py) * kpp <= SCORE_RADIUS_KM
    cover = float(100 * (run.latest[y0:y1, x0:x1][near] >= RAIN_DBZ).mean()) if near.any() else 0.0

    o = _engine.window_for(px, py)
    wid = run.windows[o]
    north, west = dom.to_latlon(o[0], o[1])
    south, east = dom.to_latlon(o[0] + WIN, o[1] + WIN)
    return {
        "run_id": wid,
        "source": _engine.src.name,
        "position": {"lat": lat, "lon": lon},
        "bounds": [[south, west], [north, east]],
        "step_min": run.step_min,
        "pairs": run.pairs,
        "chance_model": ("network + DGMR" if run.img_chance is not None and run.model == "dgmr"
                         else "network + images (v2)" if run.img_chance is not None
                         else "network" if run.net_maps is not None else "simple"),
        "rain_dbz": RAIN_DBZ,
        "motion": {"speed_kmh": speed, "heading_deg": heading},
        "rain_cover_pct": cover,
        "timeline": timeline,
        "hindcast": run.hindcast,
        "radar_time": run.latest_time,
        "radar_index": run.radar_index,
        "frames": [{**m, "url": f"/api/frame/{wid}/{i}.png"} for i, m in enumerate(run.frames)],
    }


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _with_images(run, px: float, py: float, chances: list, rates: list) -> tuple[list, list]:
    """Per-minute chance and rate at a spot, using the image network's maps (every 10 min).

    Chance: at 10, 20, .. 90 min it is the fitted image + network value; in between, the
    difference it makes to the network's chance (in log-odds) is interpolated, from none at 0.
    Rate: the images' rate, interpolated between their times; over the first 10 minutes it
    takes over gradually from the radar moved with the wind (sharper, and right at the spot)."""
    leads = imgrain.LEADS
    c = imgrain.sample(run.img_chance, px, py)
    r = imgrain.sample(run.img_rate, px, py)
    lt = [0] + leads
    delta = [0.0] + [_logit(float(c[i])) - _logit(chances[L]) for i, L in enumerate(leads)]
    out_c, out_r = [], []
    for m, (p, rate) in enumerate(zip(chances, rates)):
        d = float(np.interp(m, lt, delta))
        out_c.append(1 / (1 + math.exp(-(_logit(p) + d))))
        img = float(np.interp(m, leads, r))  # before 10 min: the 10-minute value
        w = min(m / leads[0], 1.0)
        out_r.append(img if rate is None else (1 - w) * rate + w * img)
    return out_c, out_r


def _view(full: dict, now: float) -> dict:
    radar_time = full["radar_time"]
    real_age = (now - radar_time) / 60
    age = int(min(max(real_age, 0), MAX_AGE))
    now_index = full["radar_index"] + age
    timeline = [{**p, "lead_min": i, "radar_lead_min": age + i}
                for i, p in enumerate(full["timeline"][age:age + MINUTES + 1])]
    return {
        **{k: v for k, v in full.items() if k not in ("timeline", "frames", "radar_index")},
        "radar_age_min": round(real_age),
        "radar_stale": real_age > MAX_AGE,
        "timeline": timeline,
        "rain_mm_hour": round(sum((p["rate_mm_h"] or 0) for p in timeline[:MINUTES]) / 60, 2),
        "now_index": now_index,
        "frames": full["frames"][:now_index + MINUTES + 1],
    }


def _compute(src, frame_list: list[dict], lat: float, lon: float, ntiles: int = 3) -> dict:
    step_min = round((frame_list[-1]["time"] - frame_list[-2]["time"]) / 60)
    pairs = max(1, MOTION_MIN // step_min)
    hind_steps = HINDCAST_MIN // step_min
    need = max(PAST_MIN // step_min, hind_steps + pairs) + 1
    frame_list = frame_list[-need:]

    dom: Domain = make_domain(lat, lon, ntiles, zoom=src.zoom)
    frames = src.load(frame_list, dom)
    latest = frames[-1]
    ys, xs = np.mgrid[0:dom.size, 0:dom.size]
    dist = np.hypot(xs - dom.px, ys - dom.py) * dom.km_per_px
    mask = dist <= SCORE_RADIUS_KM

    # Forecast: flow is per radar interval; dividing by its length gives 1-minute steps
    pm = [pair_motion(a.dbz, b.dbz) for a, b in zip(frames[:-1], frames[1:])]  # each pair measured once
    flow = combine_motion(pm[-pairs:])
    fc = extrapolate(latest.dbz, flow / step_min, MAX_AGE + MINUTES)
    iy, ix = int(dom.py), int(dom.px)
    dx, dy = flow[iy, ix]
    speed = float(np.hypot(dx, dy) * dom.km_per_px / step_min * 60)
    heading = float((np.degrees(np.arctan2(dx, -dy)) + 360) % 360)

    timeline = []
    for m, f in enumerate([latest.dbz] + fc):
        timeline.append({"time": latest.time + m * 60, **_point_stats(f, dist, m)})

    # Hindcast: how well did the same method predict the latest frame?
    hindcast = []
    for k in range(1, hind_steps + 1):
        base = len(frames) - 1 - k
        if base - pairs < 0:
            break
        start = frames[base].dbz
        pred = extrapolate(start, combine_motion(pm[base - pairs:base]), k)[-1]
        s, p = score(pred, latest.dbz, RAIN_DBZ, mask), score(start, latest.dbz, RAIN_DBZ, mask)
        hindcast.append({"lead_min": k * step_min, "csi": finite_or_none(s.csi),
                         "csi_persistence": finite_or_none(p.csi)})

    # Map frames, one per minute: recent past (radar frames + motion-interpolated minutes
    # between them), the latest radar frame, then the forecast (which includes "now").
    first = len(frames) - (PAST_MIN // step_min) - 1
    past = frames[first:]
    fields, map_frames = [], []
    for i, (a, b) in enumerate(zip(past[:-1], past[1:])):
        pair_flow = combine_motion([pm[first + i]])
        for j in range(step_min):
            fields.append(a.dbz if j == 0 else interpolate(a.dbz, b.dbz, pair_flow, j / step_min))
            map_frames.append({"time": a.time + j * 60, "kind": "observed", "exact": j == 0})
    fields.append(latest.dbz)
    map_frames.append({"time": latest.time, "kind": "observed", "exact": True})
    for m, f in enumerate(fc, start=1):
        fields.append(f)
        map_frames.append({"time": latest.time + m * 60, "kind": "forecast", "exact": False})

    map_px = min(dom.size, int(MAP_KM / dom.km_per_px) // 2 * 2)
    off = (dom.size - map_px) // 2

    def to_png(f: np.ndarray) -> bytes:
        g = f[off:off + map_px, off:off + map_px]
        return src.palette.encode_png(map_field(g))

    with cf.ThreadPoolExecutor(8) as ex:
        pngs = list(ex.map(to_png, fields))

    t0, t1 = off / TILE, (off + map_px) / TILE
    north, west = _tile_to_latlon(dom.tx0 + t0, dom.ty0 + t0, dom.zoom)
    south, east = _tile_to_latlon(dom.tx0 + t1, dom.ty0 + t1, dom.zoom)
    run_id = uuid.uuid4().hex[:12]
    result = {
        "run_id": run_id,
        "source": src.name,
        "position": {"lat": lat, "lon": lon},
        "bounds": [[south, west], [north, east]],
        "step_min": step_min,
        "pairs": pairs,
        "rain_dbz": RAIN_DBZ,
        "motion": {"speed_kmh": speed, "heading_deg": heading},
        "rain_cover_pct": float(100 * (latest.dbz[mask] >= RAIN_DBZ).mean()),
        "timeline": timeline,
        "hindcast": hindcast,
        "radar_time": latest.time,
        "radar_index": len(map_frames) - 1 - (MAX_AGE + MINUTES),
        "frames": [{**m, "url": f"/api/frame/{run_id}/{i}.png"} for i, m in enumerate(map_frames)],
    }
    with _lock:
        _runs[run_id] = {"frames": pngs}
        while len(_runs) > 10:  # keep memory bounded (~150 small PNGs per run)
            _runs.pop(next(iter(_runs)))
    return result
