"""One shared IMS forecast for the whole radar area, computed in the background.

A thread checks IMS every POLL_S seconds. When a new radar frame appears it computes,
once for everybody:
- the motion field (pair motions are cached, so each new frame adds one pair),
- the forecast motion in pixels per minute (requests extrapolate their own small spot),
- the self-test (hindcast) over the whole area,
- map frames (PNGs) for a set of overlapping map windows; past-hour frames are cached
  across runs, so only the newest radar interval and the forecast are drawn again.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from . import chance, dgmrrain, imgrain, ims, netmodel
from .config import (HINDCAST_MIN, MAX_AGE, MINUTES, MOTION_MIN, PAST_MIN, RAIN_DBZ, finite_or_none,
                     map_field)
from .motion import PairMotion, combine_motion, extrapolate, interpolate, iter_extrapolate, pair_motion
from .verify import score

log = logging.getLogger("rain-nowcast")
POLL_S = 30
WIN = 768  # map window side in grid pixels (~400 km)
WIN_STRIDE = 256  # windows overlap; a position is never more than ~65 km from its window's centre


def _origins(size: int) -> list[int]:
    last = max(size - WIN, 0)
    out = list(range(0, last + 1, WIN_STRIDE))
    return out if out[-1] == last else out + [last]


def _load_net():
    """The trained chance network if it and torch are available (else the simple model is used)."""
    if not netmodel.MODEL_FILE.exists():
        return None
    try:
        net = netmodel.NetChance()
        log.info("chance network loaded (%s)", net.device)
        return net
    except Exception:
        log.exception("could not load the chance network; using the simple chance model")
        return None


def _load_img(km_per_px: float):
    """Rain from the predicted radar images (imgrain.py) if its model and fit are there."""
    if not imgrain.available():
        return None
    try:
        r = imgrain.ImgRain(km_per_px)
        log.info("image network loaded (%s)", r.device)
        return r
    except Exception:
        log.exception("could not load the image network; using the chance network alone")
        return None


def _load_dgmr(net):
    """The fine-tuned DGMR (dgmrrain.py) if its weights, fit and a CUDA GPU are there."""
    if net is None or not dgmrrain.available():
        return None
    try:
        r = dgmrrain.DgmrRain(net.static[2].cpu().numpy() > 0.5)  # the chance network's radar footprint
        log.info("DGMR loaded (%s)", r.device)
        return r
    except Exception:
        log.exception("could not load DGMR; using the legacy image network")
        return None


@dataclass
class Run:
    latest_time: int
    step_min: int
    pairs: int
    latest: np.ndarray  # float32 dBZ, whole grid
    flow_min: np.ndarray  # forecast motion, grid pixels per minute
    hindcast: list
    frames: list[dict]  # [{time, kind, exact}], one per minute
    radar_index: int
    chance_maps: np.ndarray | None = None  # features for the point chance model (chance.py)
    net_maps: np.ndarray | None = None  # learned chance maps per lead, network grid (netmodel.py)
    img_chance: np.ndarray | None = None  # chance from the predicted images + network, per imgrain.LEADS
    img_rate: np.ndarray | None = None  # rain rate (mm/h) from the predicted images, per imgrain.LEADS
    model: str | None = None  # what predicted the images: "dgmr", "v2" (legacy) or None
    windows: dict = field(default_factory=dict)  # (x0, y0) -> window id
    computed_s: float = 0.0


class IMSEngine:
    def __init__(self):
        self.src = ims.IMSRadar()
        self.dom = ims.national_domain()
        self.origins = [(x, y) for y in _origins(self.dom.height) for x in _origins(self.dom.width)]
        self.run: Run | None = None
        self.error: str | None = None
        self._tried = False
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        # caches, touched only by the background thread
        self._dbz: dict[int, np.ndarray] = {}  # radar time -> float16 dBZ
        self._pairs: dict[tuple[int, int], PairMotion] = {}
        self._obs_png: dict[tuple[int, tuple[int, int]], bytes] = {}  # (minute, window origin) -> PNG
        # window id -> PNG list; read by requests
        self._png: dict[str, list[bytes]] = {}
        self._net = _load_net()
        self._img = _load_img(self.dom.km_per_px) if self._net is not None else None  # legacy v2, the fallback
        self._dgmr = _load_dgmr(self._net)

    # ---- used by requests ----

    def start(self):
        with self._cond:
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="ims-engine", daemon=True)
                self._thread.start()

    def get(self, timeout: float = 90) -> Run | None:
        """The current run; waits for the first one after startup."""
        self.start()
        with self._cond:
            self._cond.wait_for(lambda: self.run is not None or self._tried, timeout)
            return self.run

    def window_for(self, px: float, py: float) -> tuple[int, int]:
        return min(self.origins, key=lambda o: max(abs(o[0] + WIN / 2 - px), abs(o[1] + WIN / 2 - py)))

    def frame_png(self, wid: str, i: int) -> bytes | None:
        pngs = self._png.get(wid)
        return pngs[i] if pngs is not None and 0 <= i < len(pngs) else None

    # ---- background ----

    def _loop(self):
        while True:
            try:
                self.update()
                self.error = None
            except Exception as e:  # keep serving the last run; service falls back if it gets old
                self.error = str(e)
                log.warning("IMS engine: %s", e)
            with self._cond:
                self._tried = True
                self._cond.notify_all()
            time.sleep(POLL_S)

    def _field(self, t: int) -> np.ndarray:
        return self._dbz[t].astype(np.float32)

    def _encode(self, g: np.ndarray) -> dict:
        g = map_field(g)
        return {o: self.src.palette.encode_png(g[o[1]:o[1] + WIN, o[0]:o[0] + WIN]) for o in self.origins}

    def _net_maps(self, times: list[int], step_min: int, flow_min: np.ndarray) -> np.ndarray | None:
        """Learned chance maps, or None (no model/torch, or frames the network needs are missing)."""
        if self._net is None:
            return None
        try:
            frames = {0: self._field(times[-1])}
            for m in netmodel.OLD_MIN:
                k = m // step_min
                if m % step_min or k >= len(times) or times[-1] - times[-1 - k] != m * 60:
                    return None
                frames[m] = self._field(times[-1 - k])
            u8, fl = netmodel.dynamic_inputs(frames, flow_min)
            lt = datetime.datetime.fromtimestamp(times[-1], ims.ISRAEL)  # trained on Israel local time
            return self._net.maps(u8, fl, lt.hour + lt.minute / 60)
        except Exception:
            log.exception("network chance failed; using the simple chance model")
            return None

    def _dgmr_maps(self, times: list[int], step_min: int, flow_min: np.ndarray, net_maps):
        """(chance, rate, first future mm/h at ~1 km) from DGMR, or None."""
        if self._dgmr is None or net_maps is None or step_min != dgmrrain.STEP_MIN:
            return None
        ts = [times[-1] - k * step_min * 60 for k in range(dgmrrain.CONTEXT - 1, -1, -1)]
        if any(t not in self._dbz for t in ts):
            return None
        try:
            return self._dgmr.forecast([self._field(t) for t in ts], flow_min, net_maps)
        except Exception:
            log.exception("DGMR failed; using the legacy image network")
            return None

    def _img_maps(self, times: list[int], step_min: int, pm: list, flow_min: np.ndarray, net_maps,
                  predict: bool = True):
        """(chance, rate, predicted dBZ) maps from the legacy image network, or (None, None, None).
        The cell tracker is kept up to date every run, so the network is ready when it is needed."""
        if self._img is None or net_maps is None:
            return None, None, None
        try:
            self._img.track(times, self._field, pm, step_min)
            if not predict:
                return None, None, None
            hist = []
            for a in imgrain.M.HIST_MIN:
                t = times[-1] - a * 60
                if t not in self._dbz:
                    return None, None, None
                hist.append(self._field(t))
            lt = datetime.datetime.fromtimestamp(times[-1], ims.ISRAEL)
            return self._img.forecast(hist, flow_min, lt.hour + lt.minute / 60, net_maps)
        except Exception:
            log.exception("image network failed; using the chance network alone")
            return None, None, None

    def update(self) -> bool:
        """Compute a new run if IMS has a new frame. True if it did."""
        frames = self.src.list_frames()
        if len(frames) < 3:
            raise RuntimeError("too few IMS frames")
        if self.run is not None and self.run.latest_time == frames[-1]["time"]:
            return False
        t_start = time.monotonic()
        step_min = round((frames[-1]["time"] - frames[-2]["time"]) / 60)
        pairs = max(1, MOTION_MIN // step_min)
        hind_steps = HINDCAST_MIN // step_min
        past_n = PAST_MIN // step_min
        frames = frames[-(max(past_n, hind_steps + pairs) + 1):]
        times = [f["time"] for f in frames]

        missing = [f for f in frames if f["time"] not in self._dbz]
        for fr in self.src.load(missing, self.dom) if missing else []:
            self._dbz[fr.time] = fr.dbz.astype(np.float16)
        for ta, tb in zip(times[:-1], times[1:]):
            if (ta, tb) not in self._pairs:
                self._pairs[(ta, tb)] = pair_motion(self._field(ta), self._field(tb))
        pm = [self._pairs[(ta, tb)] for ta, tb in zip(times[:-1], times[1:])]  # pm[i]: times[i] -> times[i+1]
        latest = self._field(times[-1])
        flow_min = combine_motion(pm[-pairs:]) / step_min
        older = times[-1 - max(1, 15 // step_min)]
        chance_maps = chance.feature_maps(latest, self._field(older), flow_min, self.dom.km_per_px,
                                          older_min=(times[-1] - older) // 60)
        net_maps = self._net_maps(times, step_min, flow_min)
        t_net = time.monotonic()
        dg = self._dgmr_maps(times, step_min, flow_min, net_maps)
        img_chance, img_rate, img_pred = self._img_maps(times, step_min, pm, flow_min, net_maps, predict=dg is None)
        if dg is not None:
            img_chance, img_rate, dg_pred = dg
            model = "dgmr"
        else:
            model = "v2" if img_pred is not None else None
        t_motion = time.monotonic()

        # self-test over the whole area: forecast the latest frame from older ones
        hindcast = []
        n = len(times)
        for k in range(1, hind_steps + 1):
            base = n - 1 - k
            if base - pairs < 0:
                break
            start = self._field(times[base])
            pred = extrapolate(start, combine_motion(pm[base - pairs:base]), k)[-1]
            s, p = score(pred, latest, RAIN_DBZ), score(start, latest, RAIN_DBZ)
            hindcast.append({"lead_min": k * step_min, "csi": finite_or_none(s.csi),
                             "csi_persistence": finite_or_none(p.csi)})
        t_hind = time.monotonic()

        # map frames: past hour (cached across runs), latest radar frame, forecast
        meta, pngs = [], []
        past = times[-past_n - 1:]

        def add(job):  # at most ~16 fields wait for drawing, so memory stays bounded
            pngs.append(job)
            if len(pngs) > 16 and isinstance(pngs[-17], cf.Future):
                pngs[-17].result()

        with cf.ThreadPoolExecutor(8) as ex:
            for i, (ta, tb) in enumerate(zip(past[:-1], past[1:])):
                pair_flow = None
                for j in range(step_min):
                    t = ta + j * 60
                    meta.append({"time": t, "kind": "observed", "exact": j == 0})
                    if all((t, o) in self._obs_png for o in self.origins):
                        pngs.append({o: self._obs_png[(t, o)] for o in self.origins})
                        continue
                    if j == 0:
                        g = self._field(ta)
                    else:
                        if pair_flow is None:
                            pair_flow = combine_motion([pm[times.index(ta)]])
                        g = interpolate(self._field(ta), self._field(tb), pair_flow, j / step_min)
                    add(ex.submit(self._encode, g))
            meta.append({"time": times[-1], "kind": "observed", "exact": True})
            add(ex.submit(self._encode, latest))
            # forecast: DGMR's first future, else the legacy network's predicted radar, else the radar
            # moved with the wind
            map_model = model
            if model == "dgmr" and len(dg_pred) * dgmrrain.STEP_MIN == MAX_AGE + MINUTES:
                fc = dgmrrain.map_frames(latest, dg_pred, flow_min)
            elif model == "v2" and len(img_pred) * imgrain.M.STEP_MIN == MAX_AGE + MINUTES:
                fc = imgrain.map_frames(latest, img_pred, flow_min)
            else:
                map_model = None
                fc = iter_extrapolate(latest, flow_min, MAX_AGE + MINUTES)
            for m, g in enumerate(fc, start=1):
                meta.append({"time": times[-1] + m * 60, "kind": "forecast", "exact": False,
                             "predicted": map_model is not None, "model": map_model})
                add(ex.submit(self._encode, g))
            pngs = [p.result() if isinstance(p, cf.Future) else p for p in pngs]
        for m, p in zip(meta, pngs):
            if m["kind"] == "observed" and m["time"] < times[-1]:
                for o, b in p.items():
                    self._obs_png[(m["time"], o)] = b

        windows = {o: uuid.uuid4().hex[:12] for o in self.origins}
        run = Run(times[-1], step_min, pairs, latest, flow_min.astype(np.float32), hindcast, meta,
                  radar_index=len(meta) - 1 - (MAX_AGE + MINUTES), chance_maps=chance_maps, net_maps=net_maps,
                  img_chance=img_chance, img_rate=img_rate, model=model, windows=windows)
        run.computed_s = time.monotonic() - t_start
        new_png = {wid: [p[o] for p in pngs] for o, wid in windows.items()}
        keep = set(self.run.windows.values()) if self.run else set()  # pages may still load the previous run
        self._png = {**{k: v for k, v in self._png.items() if k in keep}, **new_png}
        with self._cond:
            self.run = run
            self._cond.notify_all()

        # drop what the next run can't use
        self._dbz = {t: v for t, v in self._dbz.items() if t in times}
        self._pairs = {k: v for k, v in self._pairs.items() if k[0] in times}
        self._obs_png = {k: v for k, v in self._obs_png.items() if k[0] >= past[0]}
        log.info("IMS engine: new run for %s in %.1fs (motion %.1fs, %s %.1fs, self-test %.1fs, maps %.1fs)",
                 time.strftime("%H:%M", time.localtime(times[-1])), run.computed_s, t_net - t_start,
                 model or "no images", t_motion - t_net, t_hind - t_motion, time.monotonic() - t_hind)
        return True
