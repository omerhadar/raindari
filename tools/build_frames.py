"""Radar frames on the network grid (~2 km) for the image-predicting network (nowcast/imgmodel.py).

    python tools/build_frames.py [day ...]      all days of archive/net by default

archive/img/{day}.npz: every 5-minute frame from 60 min before the day to 90 min after it
(history and future for examples near midnight), as uint8 dBZ x 4 (0 = no rain echo),
with a flag per frame saying whether the archive has it.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

import numpy as np

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import imgmodel as M

NET = E.ROOT / "archive" / "net"
OUT = E.ROOT / "archive" / "img"
BEFORE, AFTER = 60, 90  # minutes


def run_day(day: str) -> tuple[str, int, int]:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    ld = E.Loader()
    t0 = E.stamp_time(day + "0000") - BEFORE * 60
    n = (24 * 60 + BEFORE + AFTER) // 5 + 1
    stamps = [E.stamp_at(t0 + 300 * i) for i in range(n)]
    q = np.zeros((n, E.DOM.height // M.DS, E.DOM.width // M.DS), np.uint8)
    have = np.zeros(n, bool)
    for i, s in enumerate(stamps):
        if (E.ARCHIVE / f"{s}.png").exists():
            q[i] = M.encode(M.to_grid(ld.dbz(s)))
            have[i] = True
    np.savez(OUT / f"{day}.npz", q=q, have=have, stamp=np.array(stamps))
    return day, n, int(have.sum())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sys.argv[1:] or sorted(p.stem for p in NET.glob("*.npz"))
    t0 = time.time()
    with mp.Pool(min(len(days), 4)) as pool:
        for day, n, h in pool.imap_unordered(run_day, days):
            print(day, h, "of", n, "frames", f"({time.time() - t0:.0f}s)", flush=True)
