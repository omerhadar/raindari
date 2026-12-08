"""Fine-tune DeepMind's DGMR (nowcast/dgmr.py) on IMS radar.

    python research/train_dgmr.py --fold 3           # train without fold 3's days (of the 16 test days) -> archive/dgmr/runs/ft/fold3.pt
    python research/train_dgmr.py --predict 3        # its forecasts for research/eval_dgmr.py --run ft
    python research/train_dgmr.py --all --run ft2    # all days (for the app) -> archive/dgmr/runs/ft2/all.pt
    python research/train_dgmr.py --export --run ft2 # -> nowcast/data/dgmr_ft.pt (the app's weights)

As in the paper (Ravuri et al. 2021), a conditional GAN: the generator draws 18 future frames
from 4 past ones and a random z; two discriminators learn to tell real futures from drawn ones,
one looking at single frames (spatial), one at the whole sequence (temporal), and the generator
also gets the grid-cell regulariser: the mean of several futures should match the real rain,
weighted towards heavy rain. DeepMind released only the generator, so the discriminators start
from scratch: first WARMUP steps train only them against the unchanged DeepMind generator, then
both train (2 discriminator steps per generator step), with a small generator learning rate.
The generator's weights are kept as an exponential moving average, which is what is saved.

Training data (research/build_dgmr_data.py): 256 x 256 km crops of the 1 km radar, inside radar
coverage, chosen more often where it rains. Uses at most ~80% of the machine.
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import build_dgmr_data as B
import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import dgmr as D

DIR = E.ROOT / "archive" / "dgmr"
RUNS = DIR / "runs"
NET = E.ROOT / "archive" / "net"
DEV = "cuda"
SIZE = 256
SEQ = D.CONTEXT + D.STEPS  # 22 frames, 5 minutes apart
SAMPLES = 4  # futures per example for the generator's losses
BATCH = 1
WARMUP = 400  # discriminator-only steps
STEPS = 3000  # joint steps after that
LR_G, LR_D = 1e-5, 1e-4
LAMBDA = 20.0  # grid-cell regulariser weight (paper)
EMA = 0.999
SHARE = float(os.environ.get("RN_SHARE", "0.8"))
torch.set_num_threads(max(1, int((os.cpu_count() or 4) * SHARE)))
if torch.cuda.is_available() and SHARE < 1:
    torch.cuda.set_per_process_memory_fraction(SHARE)


# ---------------------------------------------------------------- data

class Data:
    def __init__(self, days: list[str], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.q, cands, weights = [], [], []
        fp2 = np.load(next(NET.glob("*.npz")))["footprint"] > 0.5
        fp = np.kron(fp2, np.ones((2, 2), bool))  # 1 km
        # crop corners every 32 px whose square is (almost) all inside radar coverage
        ii = integral(fp.astype(np.float32))
        ys, xs = np.meshgrid(np.arange(0, fp.shape[0] - SIZE + 1, 32), np.arange(0, fp.shape[1] - SIZE + 1, 32), indexing="ij")
        inside = box(ii, ys, xs) >= 0.95 * SIZE * SIZE
        self.corners = np.stack([ys[inside], xs[inside]], 1)
        for di, d in enumerate(days):
            q, have = B.load_day(d)
            self.q.append(q)
            ok = np.array([have[i:i + SEQ].all() for i in range(len(have) - SEQ + 1)])
            for i in np.where(ok)[0]:
                wet = integral((q[i + D.CONTEXT - 1] >= B.encode(np.array([1.0]))[0]).astype(np.float32))
                frac = box(wet, self.corners[:, 0], self.corners[:, 1]) / (SIZE * SIZE)
                # mostly rainy crops, some dry ones (paper: importance sampling by rain)
                w = 0.01 + np.minimum(frac * 10, 1.0)
                cands.append(np.stack([np.full(len(w), di), np.full(len(w), i), np.arange(len(w))], 1))
                weights.append(w)
        self.cands = np.concatenate(cands)
        w = np.concatenate(weights)
        self.p = w / w.sum()
        print(f"{len(days)} days, {len(self.cands)} crops ({len(self.corners)} places)", flush=True)

    def batch(self, n: int) -> torch.Tensor:
        """(n, 22, 256, 256) mm/h, randomly flipped/rotated."""
        out = []
        for k in self.rng.choice(len(self.cands), n, p=self.p):
            d, i, c = self.cands[k]
            y, x = self.corners[c]
            a = self.q[d][i:i + SEQ, y:y + SIZE, x:x + SIZE]
            a = np.rot90(a, self.rng.integers(4), (1, 2))
            if self.rng.random() < 0.5:
                a = a[:, :, ::-1]
            out.append(np.ascontiguousarray(a))
        q = torch.from_numpy(np.stack(out)).to(DEV)
        return B.decode(q.float())


def integral(a):
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def box(ii, y, x):
    return ii[y + SIZE, x + SIZE] - ii[y, x + SIZE] - ii[y + SIZE, x] + ii[y, x]


# ---------------------------------------------------------------- discriminators

def sn_conv(cin, cout, k, dim=2):
    c = (nn.Conv2d if dim == 2 else nn.Conv3d)(cin, cout, k, padding=k // 2)
    return spectral_norm(c)


class DBlock(nn.Module):
    def __init__(self, cin, cout, first=False, down=True, dim=2):
        super().__init__()
        self.first, self.down, self.dim = first, down, dim
        self.c0, self.c1, self.sc = sn_conv(cin, cout, 3, dim), sn_conv(cout, cout, 3, dim), sn_conv(cin, cout, 1, dim)

    def pool(self, x):
        if not self.down:
            return x
        return F.avg_pool2d(x, 2) if self.dim == 2 else F.avg_pool3d(x, 2)

    def forward(self, x):
        h = x if self.first else F.relu(x)
        h = self.c1(F.relu(self.c0(h)))
        return self.pool(h) + self.pool(self.sc(x))


class Spatial(nn.Module):
    """Scores N_FRAMES random lead times, each frame alone (paper: 8 of 18, at half resolution)."""
    N_FRAMES = 8

    def __init__(self):
        super().__init__()
        ch = [4, 48, 96, 192, 384, 768]
        self.blocks = nn.ModuleList([DBlock(ch[i], ch[i + 1], first=i == 0) for i in range(5)] +
                                    [DBlock(768, 768, down=False)])
        self.out = spectral_norm(nn.Linear(768, 1))

    def forward(self, fut, idx):  # fut (B, 18, 256, 256), idx (N_FRAMES,)
        b = fut.shape[0]
        x = F.avg_pool2d(fut[:, idx].flatten(0, 1)[:, None], 2)
        x = F.pixel_unshuffle(x, 2)
        for blk in self.blocks:
            x = blk(x)
        s = self.out(F.relu(x).sum((2, 3)))
        return s.view(b, -1).sum(1)


class Temporal(nn.Module):
    """Scores the whole sequence (4 context + 18 frames) in a random 128 x 128 crop."""

    def __init__(self):
        super().__init__()
        self.b3 = nn.ModuleList([DBlock(4, 48, first=True, dim=3), DBlock(48, 96, dim=3)])
        ch = [96, 192, 384, 768]
        self.b2 = nn.ModuleList([DBlock(ch[i], ch[i + 1]) for i in range(3)] + [DBlock(768, 768, down=False)])
        self.out = spectral_norm(nn.Linear(768, 1))

    def forward(self, seq, y0, x0):  # seq (B, 22, 256, 256)
        b, t = seq.shape[:2]
        x = seq[:, :, y0:y0 + 128, x0:x0 + 128]
        x = F.pixel_unshuffle(x.flatten(0, 1)[:, None], 2).view(b, t, 4, 64, 64).transpose(1, 2)  # (B,4,T,64,64)
        x = F.pad(x, (0, 0, 0, 0, 0, (-t) % 4))
        for blk in self.b3:
            x = blk(x)
        x = x.transpose(1, 2)  # (B, T', C, h, w)
        tt = x.shape[1]
        x = x.flatten(0, 1)
        for blk in self.b2:
            x = blk(x)
        s = self.out(F.relu(x).sum((2, 3)))
        return s.view(b, tt).sum(1)


# ---------------------------------------------------------------- training

def grid_reg(fakes, real):
    """fakes (S, B, 18, H, W), real (B, 18, H, W): |mean of futures - real|, weighted by clip(real + 1, 24)."""
    w = torch.clamp(real + 1, max=24)
    return ((fakes.mean(0) - real).abs() * w).mean()


def scores(dsp, dtm, ctx, fut, idx, y0, x0):
    return dsp(fut, idx) + dtm(torch.cat([ctx, fut], 1), y0, x0)


def train(days: list[str], out, steps: int = STEPS, warmup: int = WARMUP):
    data = Data(days)
    g = D.Generator().to(DEV)
    g.load_state_dict(torch.load(DIR / "dgmr_256.pt", map_location=DEV))
    g_ema = copy.deepcopy(g).eval().requires_grad_(False)
    dsp, dtm = Spatial().to(DEV), Temporal().to(DEV)
    opt_g = torch.optim.Adam(g.parameters(), LR_G, betas=(0.0, 0.999))
    opt_d = torch.optim.Adam(list(dsp.parameters()) + list(dtm.parameters()), LR_D, betas=(0.0, 0.999))
    rng = np.random.default_rng(1)
    log = {"d": [], "g": [], "reg": []}
    t0 = time.time()
    total = warmup + steps

    def rand_views():
        return (torch.from_numpy(np.sort(rng.choice(D.STEPS, Spatial.N_FRAMES, replace=False))).to(DEV),
                int(rng.integers(0, SIZE - 127)), int(rng.integers(0, SIZE - 127)))

    def d_step():
        seq = data.batch(BATCH)
        ctx, real = seq[:, :D.CONTEXT], seq[:, D.CONTEXT:]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            fake = g(ctx, torch.randn(BATCH, D.Z_DIM, device=DEV)).float().clamp_min(0)
        idx, y0, x0 = rand_views()
        with torch.autocast("cuda", torch.bfloat16):
            s_real = scores(dsp, dtm, ctx, real, idx, y0, x0).float()
            s_fake = scores(dsp, dtm, ctx, fake, idx, y0, x0).float()
        loss = F.relu(1 - s_real).mean() + F.relu(1 + s_fake).mean()
        opt_d.zero_grad(set_to_none=True)
        loss.backward()
        opt_d.step()
        return float(loss)

    def g_step():
        seq = data.batch(BATCH)
        ctx, real = seq[:, :D.CONTEXT], seq[:, D.CONTEXT:]
        idx, y0, x0 = rand_views()
        with torch.autocast("cuda", torch.bfloat16):
            fakes = torch.stack([g(ctx, torch.randn(BATCH, D.Z_DIM, device=DEV)).float() for _ in range(SAMPLES)])
            adv = -torch.stack([scores(dsp, dtm, ctx, f.clamp_min(0), idx, y0, x0).float() for f in fakes]).mean()
        reg = grid_reg(fakes, real)
        loss = adv + LAMBDA * reg
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(), 10.0)
        opt_g.step()
        with torch.no_grad():
            for pe, p in zip(g_ema.parameters(), g.parameters()):
                pe.lerp_(p, 1 - EMA)
        return float(adv), float(reg)

    for it in range(total):
        t_step = time.perf_counter()
        for _ in range(1 if it < warmup else 2):
            log["d"].append(d_step())
        if it >= warmup:
            a, r = g_step()
            log["g"].append(a)
            log["reg"].append(r)
        if SHARE < 1:
            torch.cuda.synchronize()
            time.sleep((time.perf_counter() - t_step) * (1 / SHARE - 1))
        if it % 100 == 99:
            m = lambda k: np.mean(log[k][-100:]) if log[k] else float("nan")
            print(f"step {it + 1}/{total} ({'warm-up' if it < warmup else 'joint'}): D {m('d'):.3f}  "
                  f"G adv {m('g'):.3f}  reg {m('reg'):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if it >= warmup and (it - warmup) % 1000 == 999:
            save(out, g_ema, dsp, dtm, log, days)
    save(out, g_ema, dsp, dtm, log, days)



def save(out, g_ema, dsp, dtm, log, days):
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": g_ema.state_dict(), "dsp": dsp.state_dict(), "dtm": dtm.state_dict(),
                "log": log, "days": days}, out)
    print("saved", out, flush=True)


# ---------------------------------------------------------------- forecasts for eval_dgmr.py

def predict(fold: int, run: str, samples: int = 4):
    """The fold version's futures for archive/dgmr/in_fold{k}.npz, in run_dgmr.py's format."""
    ck = torch.load(RUNS / run / f"fold{fold}.pt", map_location=DEV, weights_only=False)
    g = D.Generator().to(DEV).eval()
    g.load_state_dict(ck["state"])
    z = np.load(DIR / f"in_fold{fold}.npz")
    x = z["x"].astype(np.float32)
    n = len(x)
    lead = [m // 5 - 1 for m in range(10, 91, 10)]
    q = np.zeros((n, samples, len(lead), 128, 128), np.uint8)
    rate = np.zeros((n, len(lead), 128, 128), np.float16)
    gen = torch.Generator(device=DEV).manual_seed(fold)
    with torch.no_grad():
        for i in range(n):
            ctx = torch.from_numpy(np.maximum(x[i], 0))[None].to(DEV).expand(samples, -1, -1, -1)
            fut = g(ctx, torch.randn(samples, D.Z_DIM, device=DEV, generator=gen)).clamp_min(0)[:, lead]
            pooled_r = F.avg_pool2d(fut, 2)
            dbz = torch.where(fut >= 0.1, 10 * torch.log10(200 * fut.clamp_min(1e-6) ** 1.6), torch.zeros_like(fut))
            q[i] = (F.avg_pool2d(dbz, 2).clamp(0, 63.75) * 4).round().byte().cpu().numpy()
            rate[i] = pooled_r.mean(0).half().cpu().numpy()
    np.savez(DIR / f"out_{run}_fold{fold}.npz", q=q, rate=rate, ex=z["ex"])
    print(f"fold {fold}: {n} forecasts -> out_{run}_fold{fold}.npz", flush=True)


def export(src: pathlib.Path):
    """A trained generator -> nowcast/data/dgmr_ft.pt for the app (EMA weights in fp16, ~half the size)."""
    from nowcast import dgmrrain
    ck = torch.load(src, map_location="cpu", weights_only=False)
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["state"].items()}
    torch.save({"state": state, "from": str(src.relative_to(E.ROOT)), "days": ck.get("days")}, dgmrrain.MODEL)
    print(f"{src} -> {dgmrrain.MODEL} ({dgmrrain.MODEL.stat().st_size / 2 ** 20:.0f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--predict", type=int, nargs="*")
    ap.add_argument("--run", default="ft")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--export", action="store_true", help="save runs/RUN/all.pt for the app")
    a = ap.parse_args()
    if a.export:
        export(RUNS / a.run / "all.pt")
        return
    if a.predict is not None:
        for k in a.predict or range(4):
            predict(k, a.run)
        return
    days = sorted(p.stem for p in B.OUT.glob("*.npz"))  # every day built by build_dgmr_data.py
    if a.all:
        train(days, RUNS / a.run / "all.pt", a.steps, a.warmup)
    else:
        # held out: fold k of the 16 days the other networks are tested on (same test as eval_dgmr.py);
        # older seasons are always training days
        net_days = sorted(p.stem for p in NET.glob("*.npz"))
        folds = E.day_folds(net_days)
        test = {d for d in net_days if folds[d] == a.fold}
        train([d for d in days if d not in test], RUNS / a.run / f"fold{a.fold}.pt", a.steps, a.warmup)


if __name__ == "__main__":
    main()
