"""Training examples for the network (nowcast/netmodel.py) from the archived IMS frames.

    python tools/build_dataset.py            -> archive/net/{day}.npz, one file per rainy day

A base time every 10 minutes with rain somewhere: network inputs (radar on the 2 km grid,
older frames lined up along the motion, the motion itself) and targets (where rain really
was 5..90 minutes later, moved back to the place that air came from).
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import netmodel as N
from nowcast.config import RAIN_DBZ
from nowcast.motion import combine_motion, pair_motion

OUT = E.ROOT / "archive" / "net"
STRIDE_MIN = 10
MIN_RAIN = 0.002  # skip base times with less rain than this over the whole grid


def exists(stamp: str) -> bool:
    return (E.ARCHIVE / f"{stamp}.png").exists()


def run_day(day: str) -> tuple[str, int]:
    ld = E.Loader()
    fp = N.footprint(ld.col, ld.row)
    pm_cache: dict = {}
    keep = {k: [] for k in ("u8", "flow", "hour", "tgt", "stamp")}
    stamps = sorted(p.stem for p in E.ARCHIVE.glob(f"{day}*.png"))
    for s in stamps:
        if int(s[-2:]) % STRIDE_MIN:
            continue
        t = E.stamp_time(s)
        hs = [E.stamp_at(t + m * 60) for m in range(-30, 1, 5)]
        if not all(exists(h) for h in hs):
            continue
        latest = ld.dbz(s)
        if (latest >= RAIN_DBZ).mean() < MIN_RAIN:
            continue
        hist = [ld.dbz(h) for h in hs]
        pms = []
        for a, b, sa, sb in zip(hist[:-1], hist[1:], hs[:-1], hs[1:]):
            if (sa, sb) not in pm_cache:
                pm_cache[(sa, sb)] = pair_motion(a, b)
            pms.append(pm_cache[(sa, sb)])
        for k in [k for k in pm_cache if k[0] < hs[0]]:
            del pm_cache[k]
        flow = combine_motion(pms) / 5
        frames = {0: latest, **{m: hist[-1 - m // 5] for m in N.OLD_MIN}}
        u8, fl = N.dynamic_inputs(frames, flow)
        future = {}
        for L in N.LEADS:
            f = E.stamp_at(t + L * 60)
            future[L] = ld.dbz(f) if exists(f) else None
        keep["u8"].append(u8)
        keep["flow"].append(fl.transpose(2, 0, 1).astype(np.float16))
        keep["hour"].append(int(s[8:10]) + int(s[10:12]) / 60)
        keep["tgt"].append(N.targets(future, fl, fp))
        keep["stamp"].append(s)
    if keep["u8"]:
        np.savez(OUT / f"{day}.npz", **{k: np.stack(v) if k != "stamp" else np.array(v) for k, v in keep.items()},
                 footprint=fp)
    return day, len(keep["u8"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sys.argv[1:] or E.full_days()
    t0 = time.time()
    with mp.Pool(min(len(days), 12)) as pool:
        for day, n in pool.imap_unordered(run_day, days):
            print(day, n, "examples", f"({time.time() - t0:.0f}s)", flush=True)
