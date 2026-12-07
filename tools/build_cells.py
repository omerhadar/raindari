"""Track rain cells through every archived rainy day (nowcast/cells.py).

    python tools/build_cells.py [day ...]        all days of archive/net by default
    python tools/build_cells.py --plot STAMP [MIN]  pictures of the cells every 5 min for MIN minutes up to STAMP
                                                 -> archive/cells/*.png and an animated .gif

Writes, per day:
- archive/cells/{day}.csv: one row per cell per 5-minute frame (track id, place, size, peak,
  age, growth, merges/splits, stage), for studying cell life cycles;
- archive/net/cells/{day}.npz: the cell input layers for the network at each training example
  (int8, value x 50, on the network grid), for the "cells" variant.
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import cells as C
from nowcast import netmodel as N
from nowcast.motion import combine_motion, pair_motion

NET = E.ROOT / "archive" / "net"
OUT_CSV = E.ROOT / "archive" / "cells"
OUT_NET = NET / "cells"
SCALE = 50  # int8 storage: value * SCALE
PAIRS = 6
COLS = ["stamp", "track", "x", "y", "area_km2", "peak", "mean", "core", "elong", "angle", "entering",
        "age", "growth10", "growth20", "growth30", "dpeak10", "dpeak30", "since_merge", "since_split", "stage"]


def track_day(day: str, want: set[str] | None = None, on_frame=None):
    """Run the tracker through a day; yields (stamp, tracker) after each frame."""
    ld = E.Loader()
    fp_full = (N.footprint(ld.col, ld.row) > 0.5).astype(np.float32)
    fp_full = np.kron(fp_full, np.ones((N.DS, N.DS), np.float32))
    tr = C.Tracker(fp_full, E.KPP)
    stamps = sorted(p.stem for p in E.ARCHIVE.glob(f"{day}*.png"))
    pms: list = []
    prev, prev_s = None, None
    t0 = E.stamp_time(stamps[0]) if stamps else 0
    for s in stamps:
        t = E.stamp_time(s)
        cur = ld.dbz(s)
        if prev is not None and t - E.stamp_time(prev_s) == 300:
            pms = (pms + [pair_motion(prev, cur)])[-PAIRS:]
        # after a gap in the archive keep the last motion: tracks carry on across short gaps
        prev, prev_s = cur, s
        if not pms:
            continue
        flow = combine_motion(pms) / 5
        tr.step((t - t0) / 60, cur, flow)
        yield s, tr


def run_day(day: str) -> tuple[str, int, int]:
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    ex = np.load(NET / f"{day}.npz")
    want = set(ex["stamp"].tolist())
    h, w = ex["footprint"].shape
    layers: dict[str, np.ndarray] = {}
    n_rows = 0
    with open(OUT_CSV / f"{day}.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(COLS)
        for s, tr in track_day(day):
            for c in tr.cells:
                f = c.feats
                wr.writerow([s, c.track.id, round(c.cx, 1), round(c.cy, 1), round(c.area_km2, 1), round(c.peak, 1),
                             round(c.mean, 1), round(c.core, 3), round(c.elong, 2), round(c.angle, 2),
                             int(c.track.entering), f["age"], round(f["growth10"], 3), round(f["growth20"], 3),
                             round(f["growth30"], 3), round(f["dpeak10"], 1), round(f["dpeak30"], 1),
                             f["since_merge"], f["since_split"], f["stage"]])
                n_rows += 1
            if s in want:
                layers[s] = np.clip(np.round(tr.layers((h, w)) * SCALE), -127, 127).astype(np.int8)
    empty = np.zeros((C.N_LAYERS, h, w), np.int8)
    grid = np.stack([layers.get(s, empty) for s in ex["stamp"]])
    np.savez(OUT_NET / f"{day}.npz", grid=grid, stamp=ex["stamp"], names=np.array(C.LAYERS))
    return day, n_rows, sum(s in layers for s in ex["stamp"])


def draw(stamp: str, tr: C.Tracker, ld: E.Loader) -> np.ndarray:
    """Radar in grey with each tracked cell outlined in its stage colour (BGR image)."""
    import cv2
    d = np.nan_to_num(ld.dbz(stamp), nan=-32)
    img = np.full(d.shape + (3,), 30, np.uint8)
    lvl = np.clip((d - 10) / 45, 0, 1)
    img[d >= 10] = (70 + lvl[d >= 10, None] * 110).astype(np.uint8)
    colors = {"new": (255, 255, 0), "growing": (0, 200, 0), "mature": (255, 255, 255), "decaying": (255, 0, 0)}
    lab = cv2.resize(tr.labels.astype(np.float32), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
    for c in tr.cells:
        m = (lab == c.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = (255, 0, 255) if c.track.entering and c.feats["stage"] != "decaying" and c.feats["age"] <= C.NEW_MIN             else colors[c.feats["stage"]]
        cv2.drawContours(img, cnts, -1, col[::-1], 2)
        if c.area_km2 > 30:
            cv2.putText(img, f"{c.track.id} {c.feats['age']:.0f}m", (int(c.cx) + 6, int(c.cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def plot(stamp: str, minutes: int = 0):
    """Pictures of the cells every 5 minutes from `minutes` before `stamp` up to it, cropped to the
    rain, plus an animation (archive/cells/{stamp}_{minutes}m.gif) when there is more than one."""
    import cv2
    from PIL import Image
    end = E.stamp_time(stamp)
    want = {E.stamp_at(end - m * 60) for m in range(0, minutes + 1, 5)}
    ld = E.Loader()
    frames = {}
    for s, tr in track_day(stamp[:8]):
        if s in want:
            frames[s] = (draw(s, tr, ld), sum(c.feats["stage"] == k for c in tr.cells for k in [c.feats["stage"]]),
                         {k: sum(c.feats["stage"] == k for c in tr.cells) for k in C.STAGES})
        if s == stamp:
            break
    if stamp not in frames:
        raise SystemExit(f"{stamp} not found")
    rain = np.zeros(frames[stamp][0].shape[:2], bool)
    for s in frames:
        rain |= np.nan_to_num(ld.dbz(s), nan=-32) >= 20
    ys, xs = np.where(rain)
    y0, y1 = max(ys.min() - 60, 0), min(ys.max() + 60, rain.shape[0])
    x0, x1 = max(xs.min() - 60, 0), min(xs.max() + 60, rain.shape[1])
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    gif = []
    for s in sorted(frames):
        img = np.ascontiguousarray(frames[s][0][y0:y1, x0:x1])
        cv2.rectangle(img, (0, 0), (img.shape[1], 58), (30, 30, 30), -1)
        cv2.putText(img, f"{s[6:8]}/{s[4:6]} {s[8:10]}:{s[10:12]}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        x = 10
        for name, col in (("new", (0, 255, 255)), ("growing", (0, 200, 0)), ("mature", (255, 255, 255)),
                          ("decaying", (0, 0, 255)), ("came in", (255, 0, 255))):
            cv2.putText(img, name, (x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
            x += 20 + 11 * len(name)
        cv2.imwrite(str(OUT_CSV / f"{s}.png"), img)
        gif.append(Image.fromarray(img[..., ::-1]))
        print("saved", OUT_CSV / f"{s}.png", frames[s][2])
    if len(gif) > 1:
        out = OUT_CSV / f"{stamp}_{minutes}m.gif"
        gif[0].save(out, save_all=True, append_images=gif[1:] + [gif[-1]] * 2, duration=900, loop=0)
        print("saved", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--plot"]:
        plot(args[1], int(args[2]) if len(args) > 2 else 0)
        raise SystemExit
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_NET.mkdir(parents=True, exist_ok=True)
    days = args or sorted(p.stem for p in NET.glob("*.npz"))
    t0 = time.time()
    with mp.Pool(min(len(days), 4)) as pool:  # small pool: the GPU training also needs the CPU
        for day, rows, n in pool.imap_unordered(run_day, days):
            print(day, rows, "cell rows,", n, "examples", f"({time.time() - t0:.0f}s)", flush=True)
