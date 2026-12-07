"""Collect point features + outcomes from archived forecasts, for fitting the chance model.

    python tools/collect.py      -> archive/points.npz
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import chance
from nowcast import netmodel as N
from nowcast.motion import combine_motion, iter_trace

LEADS = list(range(5, 91, 5))
NET = E.ROOT / "archive" / "net"


def fold_net(day: str):
    """The network trained without this day's fold (train_net.py --fold K), if there is one."""
    days = sorted(p.stem for p in NET.glob("*.npz"))
    if day not in days:
        return None
    f = NET / f"fold{E.day_folds(days)[day]}.pt"
    if not f.exists():
        return None
    import torch
    torch.set_num_threads(2)
    return N.NetChance(f, device="cpu")


def run_day(day: str):
    ld = E.Loader()
    net = fold_net(day)
    rows, n = [], 0
    for s in E.cases(day):
        t = E.stamp_time(s)
        hs = [E.stamp_at(t + m * 60) for m in range(-30, 1, 5)]
        hist = [ld.dbz(h) for h in hs]
        if (hist[-1][E.MASK] >= E.RAIN_DBZ).mean() < 0.01:
            continue
        pms = [E.pair_motion(a, b) for a, b in zip(hist[:-1], hist[1:])]
        flow = combine_motion(pms) / 5
        maps = chance.feature_maps(hist[-1], hist[-4], flow, E.KPP)
        px, py = E.PX.astype(np.float32), E.PY.astype(np.float32)
        here = chance.sample_maps(maps, px, py)  # same place, no motion
        obs0 = hist[-1][E.PY, E.PX] >= E.RAIN_DBZ  # lead 0: the radar frame itself
        nan = np.full(len(obs0), np.nan)
        if net is not None:
            u8, fl = N.dynamic_inputs({0: hist[-1], **{m: hist[-1 - m // 5] for m in N.OLD_MIN}}, flow)
            nmaps = net.maps(u8, fl, int(s[8:10]) + int(s[10:12]) / 60)
        rows.append(np.column_stack([np.zeros(len(obs0)), here, here[:, 2:3], nan, obs0, np.full(len(obs0), int(day))]))
        for step, (xs, ys, _) in enumerate(iter_trace(flow, max(LEADS), hist[-1].shape, px, py), start=1):
            if step not in LEADS:
                continue
            target = E.stamp_at(t + step * 60)
            if not (E.ARCHIVE / f"{target}.png").exists():
                continue
            obs = ld.dbz(target)[E.PY, E.PX] >= E.RAIN_DBZ
            up = chance.sample_maps(maps, xs, ys)
            pn = N.sample_at(nmaps, step, xs, ys) if net is not None else nan
            rows.append(np.column_stack([np.full(len(obs), step), up, here[:, 2:3], pn, obs, np.full(len(obs), int(day))]))
        n += 1
    return n, np.concatenate(rows) if rows else np.zeros((0, 0))


if __name__ == "__main__":
    days = E.full_days()
    t0 = time.time()
    with mp.Pool(len(days)) as pool:
        res = pool.map(run_day, days)
    data = np.concatenate([r for _, r in res if len(r)])
    np.savez_compressed(E.ROOT / "archive" / "points.npz", data=data, names=np.array(["lead"] + chance.FEATURES + ["f10_here", "net", "obs", "day"]))
    print(sum(n for n, _ in res), "forecasts,", len(data), "rows", f"({time.time() - t0:.0f}s)", file=sys.stderr)
