"""Train the radar-image network (nowcast/imgmodel.py) and score it against plain shifting.

    python tools/train_img.py --fold K      trained without fold K's days, scored on them
    python tools/train_img.py --all         trained on every day -> nowcast/data/img_model.pt
    python tools/train_img.py --compare     table of all fold results (every loss version)
    add --loss v2 to train with the second loss (results in archive/img/runs/v2)
    add --sat to also feed the IMS satellite infrared layers (research/build_sat.py; runs/<loss>sat)
    add --trend to also feed growth-trend maps (imgmodel.trend_maps; runs/<loss>trend)

Needs archive/img (tools/build_frames.py), archive/net (build_dataset.py: motion, examples)
and archive/net/cells (build_cells.py). Training starts with 1-step forecasts and moves to
longer chains (each step fed the previous predictions) so it learns to cope with its own
output. Scores per lead time, inside the evaluation area, for the network and for moving
the latest real frame with the wind:
- CSI at 20 and 35 dBZ: hits / (hits + misses + false alarms) per 2 km pixel
- FSS at 20 dBZ over 10 and 40 km: rain in roughly the right place (1 = perfect)
- area ratio: predicted / real rain area at 20 dBZ (below 1 = forecast dries up)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
import train_net as T
from nowcast import imgmodel as M
from nowcast import satellite as SAT_MOD

NET = E.ROOT / "archive" / "net"
IMG = E.ROOT / "archive" / "img"
RUNS = IMG / "runs"
DEV = "cuda"
BATCH = 8
LR = 1e-3
BASE = 32
# (epochs, steps per chain): learn one step first, then chains of predicted frames
SCHEDULE = [(4, 1), (4, 3), (6, 6)]
SHARE = float(os.environ.get("RN_SHARE", "0.8"))  # share of the machine (GPU time / memory, CPU threads)
torch.set_num_threads(max(1, int((os.cpu_count() or 4) * SHARE)))
if torch.cuda.is_available() and SHARE < 1:
    torch.cuda.set_per_process_memory_fraction(SHARE)


SAT = False  # --sat: satellite infrared layers go along with the cells
TREND = False  # --trend: growth-trend maps (imgmodel.trend_maps)


def sat_layers(d: str, keep) -> np.ndarray:
    """(N, 4, h, w) float16: brightness, change over the hour before, age (h), have-a-picture."""
    z = np.load(NET / "sat" / f"{d}.npz")
    b, db, age, have = z["b"][keep], z["db"][keep], z["age"][keep], z["have"][keep]
    n, h, w = b.shape
    out = np.empty((n, SAT_MOD.N_LAYERS, h, w), np.float16)
    out[:, 0] = b / 255
    out[:, 1] = db / 32
    out[:, 2] = (age / 60)[:, None, None]
    out[:, 3] = have[:, None, None]
    return out


def load(days: list[str]) -> dict:
    """Examples: base times of archive/net that have the last hour of frames."""
    seqs, ex = [], {k: [] for k in ("seq", "idx", "flow", "hour", "cells", "sat")}
    fp = None
    for d in days:
        net, img, cel = np.load(NET / f"{d}.npz"), np.load(IMG / f"{d}.npz"), np.load(NET / "cells" / f"{d}.npz")
        assert (cel["stamp"] == net["stamp"]).all()
        pos = {s: i for i, s in enumerate(img["stamp"])}
        have = img["have"]
        fp = net["footprint"]
        flow, hour, grid = net["flow"], net["hour"], cel["grid"]  # read each array once (npz re-reads per access)
        keep = [j for j, s in enumerate(net["stamp"]) if all(have[pos[s] - a // 5] for a in M.HIST_MIN)]
        for j in keep:
            ex["seq"].append(len(seqs))
            ex["idx"].append(pos[net["stamp"][j]])
            ex["hour"].append(hour[j])
        ex["flow"].append(flow[keep])
        ex["cells"].append(grid[keep])
        if SAT:
            ex["sat"].append(sat_layers(d, keep))
        del flow, grid
        seqs.append((torch.from_numpy(img["q"]), torch.from_numpy(img["have"])))
    return {"seqs": seqs, "seq": np.array(ex["seq"]), "idx": np.array(ex["idx"]),
            "flow": torch.from_numpy(np.concatenate(ex["flow"])), "hour": torch.tensor(ex["hour"], dtype=torch.float32),
            "cells": torch.from_numpy(np.concatenate(ex["cells"])), "fp": fp,
            "sat": torch.from_numpy(np.concatenate(ex["sat"])) if SAT else None}


def batch(data: dict, j: np.ndarray, steps: int):
    """hist (B,N_HIST,h,w), targets (B,steps,h,w) in dBZ/scale, target ok (B,steps), flow, hour, cells."""
    hist, tgt, ok = [], [], []
    for e in j:
        q, have = data["seqs"][data["seq"][e]]
        i = data["idx"][e]
        hist.append(q[[i - a // 5 for a in M.HIST_MIN]])
        fut = [i + 2 * k for k in range(1, steps + 1)]
        tgt.append(torch.stack([q[f] if f < len(q) else torch.zeros_like(q[0]) for f in fut]))
        ok.append(torch.tensor([bool(have[f]) if f < len(q) else False for f in fut]))
    to = lambda x: x.to(DEV, non_blocking=True)
    s = M.Q * M.DBZ_SCALE
    cells = to(data["cells"][j]).float() / T.N.GRID_SCALE
    if data["sat"] is not None:
        cells = torch.cat([cells, to(data["sat"][j]).float()], 1)
    return (to(torch.stack(hist)).float() / s, to(torch.stack(tgt)).float() / s, to(torch.stack(ok)),
            to(data["flow"][j]), to(data["hour"][j]), cells)


def loss_fn(pred, tgt, ok, mask):
    """L1 on the reflectivity plus a rain / no rain term at 20 dBZ (keeps showers from fading away)."""
    m = (ok[:, :, None, None] & mask).float()
    l1 = (pred - tgt).abs()
    logit = (pred * M.DBZ_SCALE - 20) / 2
    bce = F.binary_cross_entropy_with_logits(logit.float(), (tgt * M.DBZ_SCALE >= 20).float(), reduction="none")
    return ((l1 * 4 + bce) * m).sum() / m.sum().clamp(min=1)


def loss_v2(pred, tgt, ok, mask):
    """Against the forecast fading away:
    - pixel L1 is only part of it; the rest compares the fields averaged over ~10 and ~40 km, so a
      shower a few km off is no longer punished twice (once where it is, once where it should be),
      which is what made the old loss prefer smearing and weakening;
    - rain / no rain at 20 and 35 dBZ, with missed rain costing more than false rain;
    - per frame, the rain area (20 and 35 dBZ) and the mean intensity must match the real frame."""
    m = (ok[:, :, None, None] & mask).float()
    msum = m.sum().clamp(min=1)
    l1 = ((pred - tgt).abs() * m).sum() / msum
    b, s_, h, w = pred.shape
    pooled = 0.0
    for win in (5, 21):
        pa = F.avg_pool2d((pred * m).reshape(b * s_, 1, h, w), win, 1, win // 2)
        pb = F.avg_pool2d((tgt * m).reshape(b * s_, 1, h, w), win, 1, win // 2)
        mm = m.reshape(b * s_, 1, h, w)
        pooled = pooled + ((pa - pb).abs() * mm).sum() / msum
    o_dbz, p_dbz = tgt * M.DBZ_SCALE, pred * M.DBZ_SCALE
    cls, frac = 0.0, 0.0
    area = m.sum((2, 3)).clamp(min=1)
    okf = ok.float()
    nok = okf.sum().clamp(min=1)
    for thr, pw in ((20, 2.0), (35, 3.0)):
        logit = (p_dbz - thr) / 2
        obs = (o_dbz >= thr).float()
        bce = F.binary_cross_entropy_with_logits(logit, obs, pos_weight=torch.tensor(pw, device=pred.device),
                                                 reduction="none")
        cls = cls + (bce * m).sum() / msum
        pf = (torch.sigmoid(logit) * m).sum((2, 3)) / area
        of = (obs * m).sum((2, 3)) / area
        frac = frac + ((torch.log(pf + 0.005) - torch.log(of + 0.005)).abs() * okf).sum() / nok
    pi = (pred * m).sum((2, 3)) / area
    oi = (tgt * m).sum((2, 3)) / area
    frac = frac + ((torch.log(pi + 0.005) - torch.log(oi + 0.005)).abs() * okf).sum() / nok
    return l1 + 2 * pooled + cls + 0.3 * frac


LOSSES = {"v1": loss_fn, "v2": loss_v2}
LOSS = "v1"


def train(train_days, test_days, out, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load(train_days)
    kpp = E.KPP * M.DS
    static = torch.from_numpy(M.static_inputs(data["fp"])).to(DEV)
    mask = torch.from_numpy(data["fp"] > 0.5).to(DEV)
    n_extra = SAT_MOD.N_LAYERS if SAT else 0
    net = M.build(BASE, n_extra, TREND).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    n = len(data["idx"])
    total = sum(e for e, _ in SCHEDULE) * math.ceil(n / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=total, pct_start=0.1)
    print(f"train {n} examples ({len(train_days)} days)", flush=True)
    t0, ep = time.time(), 0
    for epochs, steps in SCHEDULE:
        for _ in range(epochs):
            ep += 1
            tot, cnt = 0.0, 0
            perm = np.random.permutation(n)
            for b0 in range(0, n, BATCH):
                j = perm[b0:b0 + BATCH]
                t_step = time.perf_counter()
                hist, tgt, ok, fl, hr, cells = batch(data, j, steps)
                with torch.autocast("cuda", torch.bfloat16):
                    pred = M.rollout(net, hist, fl, hr, static, cells, kpp, steps, checkpoint=steps > 1)
                loss = LOSSES[LOSS](pred.float(), tgt, ok, mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                if SHARE < 1:
                    torch.cuda.synchronize()
                    time.sleep((time.perf_counter() - t_step) * (1 / SHARE - 1))
                tot += float(loss.detach()) * len(j)
                cnt += len(j)
            print(f"  epoch {ep:>2} ({steps} step{'s' * (steps > 1)})  train {tot / cnt:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
    torch.save({"state": net.state_dict(), "base": BASE, "kpp": kpp, "static": static.cpu().numpy(),
                "trained_on": train_days, "schedule": SCHEDULE, "seed": seed, "loss": LOSS,
                "n_extra": n_extra, "sat": SAT, "trend": TREND}, out)
    print("  saved", out, flush=True)
    if not test_days:
        return None
    del data
    return score(net, load(test_days), static, kpp)


def fss(a, b, win):
    pa = F.avg_pool2d(a, win, 1, win // 2, count_include_pad=False)
    pb = F.avg_pool2d(b, win, 1, win // 2, count_include_pad=False)
    return pa, pb


def score(net, data, static, kpp) -> dict:
    """Sums per lead (so folds can be pooled) for the network ('net') and wind-shifting ('shift')."""
    net.eval()
    m = T.eval_mask()
    steps = M.MAX_STEPS
    names = ("net", "shift")
    keys = ("h20", "m20", "f20", "h35", "m35", "f35", "fss10_n", "fss10_d", "fss40_n", "fss40_d", "area_p", "area_o")
    acc = {k: {q: np.zeros(steps) for q in keys} for k in names}
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        n = len(data["idx"])
        for b0 in range(0, n, BATCH):
            j = np.arange(b0, min(b0 + BATCH, n))
            hist, tgt, ok, fl, hr, cells = batch(data, j, steps)
            preds = {"net": M.rollout(net, hist, fl, hr, static, cells, kpp, steps).float()}
            g = M.upstream_grids(fl, [M.STEP_MIN * k for k in range(1, steps + 1)])
            preds["shift"] = torch.cat([M.warp(hist[:, :1], g[M.STEP_MIN * k]) for k in range(1, steps + 1)], 1)
            valid = ok[:, :, None, None] & m
            o20, o35 = tgt * M.DBZ_SCALE >= 20, tgt * M.DBZ_SCALE >= 35
            for name, p in preds.items():
                a = acc[name]
                p20, p35 = p * M.DBZ_SCALE >= 20, p * M.DBZ_SCALE >= 35
                sm = lambda x: (x & valid).sum((0, 2, 3)).double().cpu().numpy()
                a["h20"] += sm(p20 & o20); a["m20"] += sm(~p20 & o20); a["f20"] += sm(p20 & ~o20)
                a["h35"] += sm(p35 & o35); a["m35"] += sm(~p35 & o35); a["f35"] += sm(p35 & ~o35)
                a["area_p"] += sm(p20); a["area_o"] += sm(o20)
                v = valid.float()
                for win, key in ((5, "fss10"), (21, "fss40")):
                    pa, pb = fss(p20.float() * v, o20.float() * v, win)
                    a[f"{key}_n"] += (((pa - pb) ** 2) * v).sum((0, 2, 3)).double().cpu().numpy()
                    a[f"{key}_d"] += (((pa ** 2) + (pb ** 2)) * v).sum((0, 2, 3)).double().cpu().numpy()
    net.train()
    return {k: {q: v.tolist() for q, v in d.items()} for k, d in acc.items()}


def summary(acc: dict) -> dict:
    a = {q: np.array(v) for q, v in acc.items()}
    return {"CSI20": a["h20"] / np.maximum(a["h20"] + a["m20"] + a["f20"], 1),
            "CSI35": a["h35"] / np.maximum(a["h35"] + a["m35"] + a["f35"], 1),
            "FSS10": 1 - a["fss10_n"] / np.maximum(a["fss10_d"], 1e-9),
            "FSS40": 1 - a["fss40_n"] / np.maximum(a["fss40_d"], 1e-9),
            "area": a["area_p"] / np.maximum(a["area_o"], 1)}


def pooled(folder) -> tuple[dict, list[str]]:
    files = sorted(folder.glob("fold*.json"))
    tot = None
    for f in files:
        r = json.loads(f.read_text())
        if tot is None:
            tot = r
        else:
            for k in r:
                for q in r[k]:
                    tot[k][q] = [x + y for x, y in zip(tot[k][q], r[k][q])]
    return tot, [f.stem for f in files]


def compare():
    rows = {}
    for v in sorted(p.name for p in RUNS.iterdir() if p.is_dir()):
        tot, folds = pooled(RUNS / v)
        if tot is None:
            continue
        print(f"{v}: held-out blocks {', '.join(folds)}")
        if "shift" not in rows:
            rows["shift"] = summary(tot["shift"])
        rows[f"net {v}"] = summary(tot["net"])
    if not rows:
        print("no results yet")
        return
    leads = [M.STEP_MIN * (k + 1) for k in range(M.MAX_STEPS)]
    print(f"{'score':<8}{'method':<12}" + "".join(f"{L:>8}" for L in leads))
    for metric in ("CSI20", "CSI35", "FSS10", "FSS40", "area"):
        for k, sm in rows.items():
            print(f"{metric:<8}{k:<12}" + "".join(f"{x:>8.3f}" for x in sm[metric]))
        print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--loss" in args:
        LOSS = args[args.index("--loss") + 1]
        assert LOSS in LOSSES, f"unknown loss {LOSS}"
    SAT = "--sat" in args
    TREND = "--trend" in args
    days = sorted(p.stem for p in NET.glob("*.npz"))
    name = LOSS + ("sat" if SAT else "") + ("trend" if TREND else "")
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--compare" in args:
        compare()
    elif "--all" in args:
        train(days, [], M.MODEL_FILE if LOSS == "v1" else M.MODEL_FILE.with_name(f"img_model_{name}.pt"))
    else:
        k = int(args[args.index("--fold") + 1])
        folds = E.day_folds(days)
        res = train([d for d in days if folds[d] != k], [d for d in days if folds[d] == k], out_dir / f"fold{k}.pt")
        (out_dir / f"fold{k}.json").write_text(json.dumps(res))
        compare()
