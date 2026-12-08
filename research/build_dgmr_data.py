"""Radar on DGMR's ~1 km grid, for fine-tuning DGMR (research/train_dgmr.py).

    python research/build_dgmr_data.py [day ...]      all days of archive/net by default

archive/dgmr/frames/{day}.npy + .npz: every 5-minute frame from 15 min before the day to 90 min after it
(the 4 context frames and 18 targets of forecasts made during the day), the IMS radar's rain
rate averaged 2 x 2 (0.52 -> 1.04 km, 768 x 640), stored as uint8 by encode() below (.npy, read
memory-mapped: all days together don't fit in memory), with the time and a flag per frame saying
whether the archive has it (.npz).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

import numpy as np

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast.radar import NO_ECHO
from nowcast.verify import rain_rate

NET = E.ROOT / "archive" / "net"
OUT = E.ROOT / "archive" / "dgmr" / "frames"
BEFORE, AFTER = 15, 90  # minutes
MIN_RATE = 0.01  # mm/h; below is stored as 0
DB0, STEP = -20.0, 1 / 3  # code k >= 1 means dBZ = DB0 + k * STEP (up to ~65 dBZ)


def encode(rate: np.ndarray) -> np.ndarray:
    dbz = 10 * np.log10(200 * np.maximum(rate, MIN_RATE) ** 1.6)
    k = np.clip(np.round((dbz - DB0) / STEP), 1, 255)
    return np.where(rate >= MIN_RATE, k, 0).astype(np.uint8)


def decode(q):
    """uint8 codes (numpy or torch) -> mm/h."""
    dbz = DB0 + q * STEP
    r = (10 ** (dbz / 10) / 200) ** (1 / 1.6)
    return r * (q > 0)


def rate_1km(ld: E.Loader, stamp: str) -> np.ndarray:
    d = np.nan_to_num(ld.dbz(stamp), nan=NO_ECHO)
    r = np.where(d > NO_ECHO, rain_rate(d), 0.0).astype(np.float32)
    h, w = r.shape
    return r.reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def run_day(day: str) -> tuple[str, int, int]:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    ld = E.Loader()
    t0 = E.stamp_time(day + "0000") - BEFORE * 60
    n = (24 * 60 + BEFORE + AFTER) // 5 + 1
    stamps = [E.stamp_at(t0 + 300 * i) for i in range(n)]
    q = np.zeros((n, E.DOM.height // 2, E.DOM.width // 2), np.uint8)
    have = np.zeros(n, bool)
    for i, s in enumerate(stamps):
        if (E.ARCHIVE / f"{s}.png").exists():
            q[i] = encode(rate_1km(ld, s))
            have[i] = True
    np.save(OUT / f"{day}.npy", q)
    np.savez(OUT / f"{day}.npz", have=have, stamp=np.array(stamps))
    return day, n, int(have.sum())


def load_day(day: str):
    """(frames uint8 memory-mapped (n, 768, 640), have (n,)) for a built day."""
    with np.load(OUT / f"{day}.npz") as z:
        have, stamp = z["have"], z["stamp"]
        q = z["q"] if "q" in z.files else None
    if q is not None:  # built before frames moved to .npy
        np.save(OUT / f"{day}.npy", q)
        np.savez(OUT / f"{day}.npz", have=have, stamp=stamp)
    return np.load(OUT / f"{day}.npy", mmap_mode="r"), have


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = [d.replace("-", "") for d in sys.argv[1:]] or sorted(p.stem for p in NET.glob("*.npz"))
    days = [d for d in days if not (OUT / f"{d}.npy").exists()]
    t0 = time.time()
    with mp.Pool(min(len(days), 4)) as pool:
        for day, n, h in pool.imap_unordered(run_day, days):
            print(day, h, "of", n, "frames", f"({time.time() - t0:.0f}s)", flush=True)
