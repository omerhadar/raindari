"""Check that DGMR run on the whole IMS area at once scores like the 256 km square it was tested on.

    python research/dgmr_full_check.py [--run ft2] [--fold 3] [--chunk 4]
    python research/eval_dgmr.py --run ft2full --folds 3

The app runs DGMR once over the whole radar area (768 x 640 km at ~1 km) with a latent
grid drawn at that size (nowcast/dgmr.py z_grid), not on 256 km tiles. This runs the fold
version that way on the same held-out forecasts as train_dgmr.py --predict, crops its
futures to the test square and saves them as out_{run}full_fold{k}.npz for eval_dgmr.py.
Prints the time and GPU memory per forecast.
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

import build_dgmr_data as B  # noqa: E402
import eval_img_rain as R  # noqa: E402
import evaluate as E  # noqa: E402
from nowcast import dgmr as D  # noqa: E402

DIR = E.ROOT / "archive" / "dgmr"
DEV = "cuda"
LEAD = [m // 5 - 1 for m in range(10, 91, 10)]


def main(run: str, fold: int, chunk: int, samples: int = 4):
    ck = torch.load(DIR / "runs" / run / f"fold{fold}.pt", map_location=DEV, weights_only=False)
    g = D.Generator().to(DEV).eval()
    g.load_state_dict(ck["state"])
    zin = np.load(DIR / f"in_fold{fold}.npz")
    ex, x0, y0 = zin["ex"], int(zin["x0"]) // 2, int(zin["y0"]) // 2  # on the 1 km grid
    days = sorted(p.stem for p in R.NET.glob("*.npz"))
    folds = E.day_folds(days)
    test = [d for d in days if folds[d] == fold]
    data = R.load(test)
    img_stamps = [np.load(R.IMG / f"{d}.npz")["stamp"] for d in test]
    frames = {}
    for d in test:
        q, _ = B.load_day(d)
        st = np.load(B.OUT / f"{d}.npz")["stamp"]
        frames[d] = (q, {s: i for i, s in enumerate(st)})
    n = len(ex)
    qo = np.zeros((n, samples, len(LEAD), 128, 128), np.uint8)
    rate = np.zeros((n, len(LEAD), 128, 128), np.float16)
    gen = torch.Generator(device=DEV).manual_seed(fold)
    times = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i, e in enumerate(ex):
            d = test[int(data["seq"][e])]
            q, pos = frames[d]
            j = pos[img_stamps[int(data["seq"][e])][data["idx"][e]]]
            ctx = torch.from_numpy(B.decode(q[j - 3:j + 1].astype(np.float32))).to(DEV)[None]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            futs = []
            for s0 in range(0, samples, chunk):
                b = min(chunk, samples - s0)
                z = D.z_grid(b, *ctx.shape[-2:], device=DEV, generator=gen)
                with torch.autocast("cuda", torch.bfloat16):
                    futs.append(g(ctx.expand(b, -1, -1, -1), z).float().clamp_min(0)[:, LEAD])
            fut = torch.cat(futs)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            fut = fut[..., y0:y0 + 256, x0:x0 + 256]
            dbz = torch.where(fut >= 0.1, 10 * torch.log10(200 * fut.clamp_min(1e-6) ** 1.6), torch.zeros_like(fut))
            qo[i] = (F.avg_pool2d(dbz, 2).clamp(0, 63.75) * 4).round().byte().cpu().numpy()
            rate[i] = F.avg_pool2d(fut, 2).mean(0).half().cpu().numpy()
    np.savez(DIR / f"out_{run}full_fold{fold}.npz", q=qo, rate=rate, ex=ex)
    t = np.array(times[1:])
    print(f"fold {fold}: {n} forecasts -> out_{run}full_fold{fold}.npz")
    print(f"whole area {tuple(ctx.shape[-2:])}, {samples} futures in chunks of {chunk}: "
          f"{t.mean():.2f} s median {np.median(t):.2f} s; peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ft2")
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=1)
    a = ap.parse_args()
    main(a.run, a.fold, a.chunk)
