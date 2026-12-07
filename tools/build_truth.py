"""What really fell, per 2 km cell, for scoring rain chance and amount (tools/eval_img_rain.py).

    python tools/build_truth.py [day ...]      all days of archive/img by default

archive/img/truth/{day}.npz, for the same 5-minute frames as archive/img/{day}.npz:
  f20   uint8  (n,h,w)  share of the cell's radar pixels with rain >= 20 dBZ, x 250
                        (what the chance network is trained on)
  rate  uint16 (n,h,w)  mean rain rate in the cell, mm/h x 10 (IMS colour scale)
  have  bool   (n,)
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import imgmodel as M
from nowcast.config import RAIN_DBZ
from nowcast.radar import NO_ECHO
from nowcast.verify import rain_rate

IMG = E.ROOT / "archive" / "img"
OUT = IMG / "truth"


def area(x: np.ndarray) -> np.ndarray:
    h, w = x.shape
    return cv2.resize(x.astype(np.float32), (w // M.DS, h // M.DS), interpolation=cv2.INTER_AREA)


def run_day(day: str) -> tuple[str, int]:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    ld = E.Loader()
    img = np.load(IMG / f"{day}.npz")
    stamps, have = img["stamp"], img["have"]
    n, h, w = img["q"].shape
    f20 = np.zeros((n, h, w), np.uint8)
    rate = np.zeros((n, h, w), np.uint16)
    for i, s in enumerate(stamps):
        if not have[i]:
            continue
        d = np.nan_to_num(ld.dbz(s), nan=NO_ECHO)
        r = np.where(d > NO_ECHO, rain_rate(d), 0.0)
        f20[i] = np.round(area(d >= RAIN_DBZ) * 250).astype(np.uint8)
        rate[i] = np.round(np.clip(area(r) * 10, 0, 65535)).astype(np.uint16)
    np.savez(OUT / f"{day}.npz", f20=f20, rate=rate, have=have, stamp=stamps)
    return day, int(have.sum())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sys.argv[1:] or sorted(p.stem for p in IMG.glob("*.npz"))
    t0 = time.time()
    with mp.Pool(min(len(days), 4)) as pool:  # 4 of the machine's cores, below-normal priority
        for day, h in pool.imap_unordered(run_day, days):
            print(day, h, "frames", f"({time.time() - t0:.0f}s)", flush=True)
