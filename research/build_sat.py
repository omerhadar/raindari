"""Satellite infrared layers for every example of archive/net (needs research/fetch_sat.py first).

    python research/build_sat.py [day ...]

For each example time t: the newest IMS infrared picture that would have been online at t
(its time <= t - LATENCY_MIN, at most MAX_AGE_MIN old) and the one an hour before it,
on the network grid. Both are moved by the picture's age times the average radar motion
(one shift for the whole map: the motion field is unreliable away from rain), so the
clouds sit about where they are at t. archive/net/sat/{day}.npz:
  b     uint8 (N,h,w)  brightness of the newest picture (brighter = colder cloud top)
  db    int8  (N,h,w)  its change since the hour before / 2 (positive = tops got colder)
  age   float (N,)     minutes since the picture's time (0 where there is none)
  have  bool  (N,)
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import netmodel as N
from nowcast import satellite as S

NET = E.ROOT / "archive" / "net"
SAT = E.ROOT / "archive" / "sat"
OUT = NET / "sat"


def run_day(day: str, mx, my) -> tuple[int, int]:
    net = np.load(NET / f"{day}.npz")
    stamps, flow = net["stamp"], net["flow"]
    n, (h, w) = len(stamps), flow.shape[2:]
    b = np.zeros((n, h, w), np.uint8)
    db = np.zeros((n, h, w), np.int8)
    age = np.zeros(n, np.float32)
    have = np.zeros(n, bool)
    cache = {}

    def pic(s):
        if s not in cache:
            f = SAT / f"{s}.jpeg"
            cache[s] = S.clean(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)).astype(np.float32) if f.exists() else None
        return cache[s]

    fp = net["footprint"] > 0.5
    for j, st in enumerate(stamps):
        t = E.stamp_time(st)
        t_pic = (t - S.LATENCY_MIN * 60) // 3600 * 3600
        while t - t_pic <= S.MAX_AGE_MIN * 60 and pic(E.stamp_at(t_pic)) is None:
            t_pic -= 3600
        if t - t_pic > S.MAX_AGE_MIN * 60:
            continue
        a = (t - t_pic) / 60
        fl = flow[j].astype(np.float32)
        shift = (float(fl[0][fp].mean()) * a, float(fl[1][fp].mean()) * a)  # grid px moved since the picture
        now = S.to_grid(pic(E.stamp_at(t_pic)), mx, my, shift)
        prev = pic(E.stamp_at(t_pic - 3600))
        d = np.zeros_like(now) if prev is None else now - S.to_grid(prev, mx, my, shift)
        b[j] = np.clip(np.round(now), 0, 255).astype(np.uint8)
        db[j] = np.clip(np.round(d / 2), -127, 127).astype(np.int8)
        age[j], have[j] = a, True
    np.savez(OUT / f"{day}.npz", b=b, db=db, age=age, have=have, stamp=stamps)
    return n, int(have.sum())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sys.argv[1:] or sorted(p.stem for p in NET.glob("*.npz"))
    lat, lon = N.grid_latlon(E.DOM, N.DS)
    mx, my = S.sampler(lat, lon)
    t0 = time.time()
    for d in days:
        n, h = run_day(d, mx, my)
        print(d, h, "of", n, "examples have a picture", f"({time.time() - t0:.0f}s)", flush=True)
