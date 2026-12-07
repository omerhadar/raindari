"""Replay the forecast on archived IMS frames and score it against what happened.

    python tools/evaluate.py [method ...]

For base times every 30 minutes with rain, each method forecasts 10..60 minutes ahead
(1-minute steps, like the app), scored inside EVAL_KM of central Israel:
- CSI: pixel hits / (hits + misses + false alarms) at 20 dBZ (what the self-test shows)
- FSS 10/40 km: are rain areas in about the right place at that scale (1 = perfect)
- Brier at points: the "chance" the app shows vs whether it rained at that point
  (lower is better), and point CSI of the headline (chance >= 0.3 means "rain").
"""
from __future__ import annotations

import io
import math
import multiprocessing as mp
import pathlib
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nowcast import ims  # noqa: E402
from nowcast.config import RAIN_DBZ  # noqa: E402
from nowcast.motion import combine_motion, extrapolate, pair_motion  # noqa: E402
from nowcast.radar import NO_ECHO  # noqa: E402

ARCHIVE = ROOT / "archive" / "ims"
LEADS = [10, 20, 30, 45, 60]
HIST_MIN = 60  # history available to methods
EVAL_KM = 160
CENTER = (32.0, 34.9)
POINT_STEP = 20  # sample a point every this many pixels
DOM = ims.national_domain()
KPP = DOM.km_per_px


# ---------------------------------------------------------------- data

class Loader:
    def __init__(self):
        img = np.array(Image.open(next(ARCHIVE.glob("*.png"))))
        self.col, self.row = ims.IMSRadar._maps(None, DOM, img.shape[0], img.shape[1])
        self.cache: dict[str, np.ndarray] = {}

    def dbz(self, stamp: str) -> np.ndarray:
        if stamp not in self.cache:
            rgba = np.array(Image.open(io.BytesIO((ARCHIVE / f"{stamp}.png").read_bytes())).convert("RGBA"))
            mmh = ims.decode(rgba)
            g = cv2.remap(mmh, self.col, self.row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            self.cache[stamp] = np.where(g >= ims.STOPS[0][0], ims.mmh_to_dbz(np.maximum(g, 1e-6)),
                                         NO_ECHO).astype(np.float32)
            if len(self.cache) > 40:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[stamp]


def full_days(min_frames: int = 200) -> list[str]:
    """Days downloaded in full (the rainy-day scan also leaves one frame per hour of other days)."""
    counts: dict[str, int] = {}
    for p in ARCHIVE.glob("*.png"):
        counts[p.stem[:8]] = counts.get(p.stem[:8], 0) + 1
    return sorted(d for d, n in counts.items() if n >= min_frames)


def day_folds(days: list[str], k: int = 4) -> dict[str, int]:
    """Days -> k blocks of consecutive days (a storm lasting days stays in one block)."""
    return {d: i * k // len(days) for i, d in enumerate(sorted(days))}


def stamp_at(t: float) -> str:
    return time.strftime("%Y%m%d%H%M", time.gmtime(t))


def stamp_time(s: str) -> float:
    return float(time.mktime(time.strptime(s, "%Y%m%d%H%M")) - time.timezone)


def cases(day: str) -> list[str]:
    have = {p.stem: p.stat().st_size for p in ARCHIVE.glob(f"{day}*.png")}
    out = []
    for s in sorted(have):
        t = stamp_time(s)
        if int(s[-2:]) % 30 or have[s] < 15000:
            continue
        need = [stamp_at(t + m * 60) for m in range(-HIST_MIN, max(LEADS) + 1, 5)]
        if all(n in have or (ARCHIVE / f"{n}.png").exists() for n in need):
            out.append(s)
    return out


# ---------------------------------------------------------------- scoring

def eval_mask() -> np.ndarray:
    cx, cy = DOM.to_pixel(*CENTER)
    ys, xs = np.mgrid[0:DOM.height, 0:DOM.width]
    return np.hypot(xs - cx, ys - cy) * KPP <= EVAL_KM


MASK = eval_mask()
_ys, _xs = np.nonzero(MASK)
_keep = (_ys % POINT_STEP == 0) & (_xs % POINT_STEP == 0)
PY, PX = _ys[_keep], _xs[_keep]


def box_mean(field: np.ndarray, half: int) -> np.ndarray:
    k = 2 * half + 1
    return cv2.boxFilter(field.astype(np.float32), -1, (k, k), borderType=cv2.BORDER_CONSTANT)


def chance_at_points(rain: np.ndarray, radius_km: float) -> np.ndarray:
    """Fraction of rainy pixels in a box with the same area as the app's disc."""
    half = max(0, int(round(radius_km * math.sqrt(math.pi) / 2 / KPP)))
    ii = cv2.integral(rain.astype(np.uint8))
    y0, y1 = np.clip(PY - half, 0, DOM.height), np.clip(PY + half + 1, 0, DOM.height)
    x0, x1 = np.clip(PX - half, 0, DOM.width), np.clip(PX + half + 1, 0, DOM.width)
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return s / ((y1 - y0) * (x1 - x0))


def score_into(acc: dict, name: str, lead: int, pred: dict, obs: np.ndarray):
    """pred: {"dbz": field} and/or {"prob": rain probability field}."""
    o = obs >= RAIN_DBZ
    a = acc[(name, lead)]
    if "dbz" in pred:
        p = np.nan_to_num(pred["dbz"], nan=NO_ECHO) >= RAIN_DBZ
        a["hits"] += int((p & o & MASK).sum())
        a["miss"] += int((~p & o & MASK).sum())
        a["fa"] += int((p & ~o & MASK).sum())
        pf = p.astype(np.float32)
    else:
        pf = None
    prob = pred.get("prob", pf)
    for km in (10, 40):
        h = int(km / KPP / 2)
        fp, fo = box_mean(prob, h)[MASK], box_mean(o, h)[MASK]
        a[f"fss{km}_n"] += float(((fp - fo) ** 2).sum())
        a[f"fss{km}_d"] += float((fp ** 2).sum() + (fo ** 2).sum())
    # point chance (app style: neighbourhood fraction with radius growing with lead)
    o_pt = o[PY, PX]
    if "point_prob" in pred:
        pp = pred["point_prob"]
    elif "prob" in pred:
        pp = pred["prob"][PY, PX]
    else:
        pp = chance_at_points(p, 3.0 + 0.15 * lead)
    a["brier"] += float(((pp - o_pt) ** 2).sum())
    a["npt"] += len(o_pt)
    say = pp >= 0.3
    a["p_hits"] += int((say & o_pt).sum())
    a["p_miss"] += int((~say & o_pt).sum())
    a["p_fa"] += int((say & ~o_pt).sum())
    a["obs_rate"] += int(o_pt.sum())


# ---------------------------------------------------------------- methods
# A method gets (hist, pms, ctx): hist = dBZ frames 5 min apart ending at the base time,
# pms[i] = PairMotion hist[i] -> hist[i+1]. Returns {lead: {"dbz"/"prob"/"point_prob": ...}}.

def m_persistence(hist, pms, ctx):
    return {L: {"dbz": hist[-1]} for L in LEADS}


def advect(hist, pms, pairs=6, sigma=None):
    flow = combine_motion(pms[-pairs:], **({} if sigma is None else {"fill_sigma": sigma})) / 5
    fc = extrapolate(hist[-1], flow, max(LEADS))
    return {L: fc[L - 1] for L in LEADS}, flow


def m_current(hist, pms, ctx):
    fc, _ = advect(hist, pms)
    return {L: {"dbz": fc[L]} for L in LEADS}


def m_pairs(k):
    def f(hist, pms, ctx):
        fc, _ = advect(hist, pms, pairs=k)
        return {L: {"dbz": fc[L]} for L in LEADS}
    return f


def m_sigma(sg):
    def f(hist, pms, ctx):
        fc, _ = advect(hist, pms, sigma=sg)
        return {L: {"dbz": fc[L]} for L in LEADS}
    return f


def m_oracle(hist, pms, ctx):
    """Diagnostic: the motion that really happened next (unknowable in practice)."""
    ld, t = ctx["loader"], ctx["t"]
    out = {}
    for L in LEADS:
        fr = [ld.dbz(stamp_at(t + m * 60)) for m in range(0, L + 1, 5)]
        fut = [pair_motion(a, b) for a, b in zip(fr[:-1], fr[1:])]
        out[L] = {"dbz": extrapolate(hist[-1], combine_motion(fut) / 5, L)[-1]}
    return out


def m_radius(k):
    """Current forecast, point chance with radius 3 + k * lead km."""
    def f(hist, pms, ctx):
        fc, _ = advect(hist, pms)
        return {L: {"dbz": fc[L], "point_prob": chance_at_points(fc[L] >= RAIN_DBZ, 3 + k * L)} for L in LEADS}
    return f


def m_spread(km_per_min=0.3, base_km=1.0):
    """Moved rain map, spread by a Gaussian that widens with lead time -> probability."""
    def f(hist, pms, ctx):
        fc, _ = advect(hist, pms)
        out = {}
        for L in LEADS:
            r = (np.nan_to_num(fc[L], nan=NO_ECHO) >= RAIN_DBZ).astype(np.float32)
            sg = (base_km + km_per_min * L) / KPP
            out[L] = {"dbz": fc[L], "prob": cv2.GaussianBlur(r, (0, 0), sg)}
        return out
    return f


METHODS = {**{f"spread{k}": m_spread(k) for k in (0.1, 0.2, 0.3, 0.5)},
           "persistence": m_persistence, "current": m_current, "oracle_motion": m_oracle,
           "pairs3": m_pairs(3), "pairs12": m_pairs(12), "sigma12": m_sigma(12.0), "sigma50": m_sigma(50.0),
           **{f"radius{k}": m_radius(k) for k in (0.3, 0.5, 0.8)}}


# ---------------------------------------------------------------- run

def run_day(args):
    day, names = args
    ld = Loader()
    acc = defaultdict(lambda: defaultdict(float))
    pm_cache = {}
    n = 0
    for s in cases(day):
        t = stamp_time(s)
        hs = [stamp_at(t + m * 60) for m in range(-HIST_MIN, 1, 5)]
        hist = [ld.dbz(h) for h in hs]
        if (hist[-1][MASK] >= RAIN_DBZ).mean() < 0.01:
            continue  # almost no rain near the centre: nothing to learn
        pms = []
        for a, b, sa, sb in zip(hist[:-1], hist[1:], hs[:-1], hs[1:]):
            if (sa, sb) not in pm_cache:
                pm_cache[(sa, sb)] = pair_motion(a, b)
            pms.append(pm_cache[(sa, sb)])
        if len(pm_cache) > 30:
            for k in sorted(pm_cache)[:-20]:
                del pm_cache[k]
        ctx = {"stamps": hs, "loader": ld, "t": t}
        obs = {L: ld.dbz(stamp_at(t + L * 60)) for L in LEADS}
        for name in names:
            out = METHODS[name](hist, pms, ctx)
            for L in LEADS:
                score_into(acc, name, L, out[L], obs[L])
        n += 1
    return n, {k: dict(v) for k, v in acc.items()}


def report(total: dict, names: list[str], ncases: int):
    print(f"\n{ncases} forecasts from {ARCHIVE.name}; scores within {EVAL_KM} km of central Israel")
    print(f"{'method':<22}{'lead':>5}{'CSI':>7}{'FSS10':>7}{'FSS40':>7}{'Brier':>8}{'ptCSI':>7}{'POD':>6}{'FAR':>6}{'bias':>6}")
    for L in LEADS:
        for name in names:
            a = total[(name, L)]
            csi = a["hits"] / max(1, a["hits"] + a["miss"] + a["fa"]) if a.get("hits") is not None else float("nan")
            f10 = 1 - a["fss10_n"] / max(a["fss10_d"], 1e-9)
            f40 = 1 - a["fss40_n"] / max(a["fss40_d"], 1e-9)
            br = a["brier"] / a["npt"]
            h, m, f = a["p_hits"], a["p_miss"], a["p_fa"]
            print(f"{name:<22}{L:>5}{csi:>7.2f}{f10:>7.2f}{f40:>7.2f}{br:>8.4f}"
                  f"{h / max(1, h + m + f):>7.2f}{h / max(1, h + m):>6.2f}{f / max(1, h + f):>6.2f}"
                  f"{(a['hits'] + a['fa']) / max(1, a['hits'] + a['miss']):>6.2f}")
        print()


def main(names: list[str]):
    names = names or list(METHODS)
    days = full_days()
    t0 = time.time()
    with mp.Pool(min(len(days), 10)) as pool:
        res = pool.map(run_day, [(d, names) for d in days])
    total = defaultdict(lambda: defaultdict(float))
    for _, acc in res:
        for k, v in acc.items():
            for kk, vv in v.items():
                total[k][kk] += vv
    report(total, names, sum(n for n, _ in res))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
