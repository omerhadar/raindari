"""Rain chance and amount calculated from the predicted radar images, scored on held-out days.

    python tools/eval_img_rain.py [--run v2]

For every held-out block (the same 4 folds as the networks), on its days only:
- the image network (archive/img/runs/<run>/foldK.pt) predicts 10..90 minutes of radar;
- "shift" moves the latest real frame with the wind (no network);
- the chance network (archive/net/runs/base_s0_foldK.pt) gives its chance directly.

Chance from an image: the predicted dBZ around each place (the cell itself, and the share
of cells >= 20 dBZ within ~6, ~14 and ~30 km) goes through a small logistic fit per lead
time. The fit for one block is made on the other three blocks' held-out forecasts, so it
never sees the days it is scored on. "combo" also gives that fit the chance network's value
(does the image add anything to the chance network?).
Target: the share of radar pixels >= 20 dBZ in each 2 km cell (what the chance network is
trained on), scored by Brier score (lower is better) inside the evaluation area.

Amount: predicted rain rate (Marshall-Palmer, from the predicted dBZ) added up over the next
60 and 90 minutes, against the radar's own rain over those minutes (archive/img/truth,
tools/build_truth.py). The scale factor between the two is fitted the same cross-block way.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
import train_img as TI
import train_net as T
from nowcast import imgmodel as M
from nowcast import netmodel as N
from nowcast.imgrain import WINDOWS, features, rate_mm_h

NET = E.ROOT / "archive" / "net"
IMG = E.ROOT / "archive" / "img"
TRUTH = IMG / "truth"
DEV = "cuda"
SHARE = TI.SHARE
STRIDE = 4  # score every 4th cell in each direction (~8 km apart): plenty of points, little memory
LEADS = [M.STEP_MIN * k for k in range(1, M.MAX_STEPS + 1)]
ACC = (60, 90)  # rain totals over these many minutes


def load(days):
    """train_img examples + the chance network's inputs and the truth for the same times."""
    TI.SAT = False
    data = TI.load(days)
    u8, truth = [], []
    for d in days:
        net, img = np.load(NET / f"{d}.npz"), np.load(IMG / f"{d}.npz")
        tr = np.load(TRUTH / f"{d}.npz")
        assert (tr["stamp"] == img["stamp"]).all()
        pos = {s: i for i, s in enumerate(img["stamp"])}
        have = img["have"]
        keep = [j for j, s in enumerate(net["stamp"]) if all(have[pos[s] - a // 5] for a in M.HIST_MIN)]
        u8.append(net["u8"][keep])
        truth.append((torch.from_numpy(tr["f20"]), torch.from_numpy(tr["rate"]), torch.from_numpy(tr["have"])))
    data["u8"] = torch.from_numpy(np.concatenate(u8))
    data["truth"] = truth
    assert len(data["u8"]) == len(data["idx"])
    return data


def truth_batch(data, j):
    """f20 at each lead (B,L,h,w) 0..1, rain totals (B,len(ACC),h,w) mm, ok per lead (B,L), ok per total (B,len(ACC))."""
    f, acc, okl, oka = [], [], [], []
    for e in j:
        f20, rate, have = data["truth"][data["seq"][e]]
        i = data["idx"][e]
        n = len(have)
        f.append(torch.stack([f20[i + L // 5] if i + L // 5 < n else torch.zeros_like(f20[0]) for L in LEADS]))
        okl.append(torch.tensor([i + L // 5 < n and bool(have[i + L // 5]) for L in LEADS]))
        tots, oks = [], []
        for a in ACC:
            fr = list(range(i + 1, i + a // 5 + 1))
            good = fr[-1] < n and bool(have[fr].all()) if fr[-1] < n else False
            tots.append(rate[fr].float().sum(0) / 10 * 5 / 60 if good else torch.zeros_like(rate[0], dtype=torch.float32))
            oks.append(good)
        acc.append(torch.stack(tots))
        oka.append(torch.tensor(oks))
    to = lambda x: torch.stack(x).to(DEV)
    return to(f).float() / 250, to(acc), to(okl), to(oka)


def totals(dbz):
    """(B,L,h,w) dBZ every 10 min -> (B,len(ACC),h,w) mm (each frame stands for its 10 minutes)."""
    r = rate_mm_h(dbz) * M.STEP_MIN / 60
    return torch.stack([r[:, :a // M.STEP_MIN].sum(1) for a in ACC], 1)


def collect(fold: int, run: str) -> dict:
    days = sorted(p.stem for p in NET.glob("*.npz"))
    folds = E.day_folds(days)
    test = [d for d in days if folds[d] == fold]
    data = load(test)
    ck = torch.load(TI.RUNS / run / f"fold{fold}.pt", map_location=DEV, weights_only=False)
    img_net = M.build(ck["base"], ck.get("n_extra", 0), ck.get("trend", False)).to(DEV).eval()
    img_net.load_state_dict(ck["state"])
    static, kpp = torch.from_numpy(ck["static"]).to(DEV), ck["kpp"]
    cc = torch.load(T.RUNS / f"base_s0_fold{fold}.pt", map_location=DEV, weights_only=False)
    assert not cc["extras"]
    ch_net = N.build_unet(cc["base"], N.n_inputs([])).to(DEV).eval()
    ch_net.load_state_dict(cc["state"])
    ch_static = torch.from_numpy(cc["static"]).to(DEV)
    m = T.eval_mask()
    pts = torch.zeros_like(m)
    pts[::STRIDE, ::STRIDE] = True
    pts &= m
    out = {k: [] for k in ("img", "shift", "chance", "y", "okl", "acc_img", "acc_shift", "acc_y", "oka")}
    n = len(data["idx"])
    with torch.no_grad():
        for b0 in range(0, n, TI.BATCH):
            t_step = time.perf_counter()
            j = np.arange(b0, min(b0 + TI.BATCH, n))
            hist, _, _, fl, hr, cells = TI.batch(data, j, M.MAX_STEPS)
            with torch.autocast("cuda", torch.bfloat16):
                pred = M.rollout(img_net, hist, fl, hr, static, cells, kpp, M.MAX_STEPS).float() * M.DBZ_SCALE
                logits = ch_net(N.assemble(data["u8"][j].to(DEV), fl, hr, ch_static, cc["kpp_ds"])).float()
            pred = pred * m  # rain outside the radar's view is not scored anyway
            g = M.upstream_grids(fl, LEADS)
            shift = torch.cat([M.warp(hist[:, :1], g[L]) for L in LEADS], 1) * M.DBZ_SCALE
            p = torch.sigmoid(logits)
            # the chance network's map is for where each place's air goes: read it upstream
            chance = torch.cat([M.warp(p[:, N.LEADS.index(L)][:, None], g[L]) for L in LEADS], 1)
            y, acc_y, okl, oka = truth_batch(data, j)
            pick = lambda x: x[..., pts]  # (..., P)
            out["img"].append(pick(features(pred)).half().cpu())
            out["shift"].append(pick(features(shift)).half().cpu())
            out["chance"].append(pick(chance).cpu())
            out["y"].append(pick(y).cpu())
            out["okl"].append(okl.cpu())
            out["acc_img"].append(pick(totals(pred)).cpu())
            out["acc_shift"].append(pick(totals(shift)).cpu())
            out["acc_y"].append(pick(acc_y).cpu())
            out["oka"].append(oka.cpu())
            if SHARE < 1:
                torch.cuda.synchronize()
                time.sleep((time.perf_counter() - t_step) * (1 / SHARE - 1))
    res = {k: torch.cat(v) for k, v in out.items()}
    print(f"fold {fold}: {n} forecasts, {int(pts.sum())} points each", flush=True)
    return res


def fit_logistic(x, y, steps=200):
    """x (n,F), y (n,) in 0..1 -> chance function, by BCE with soft targets."""
    mu, sd, w = fit_params(x, y, steps)
    return lambda xn: torch.sigmoid(((xn - mu) / sd) @ w[:-1] + w[-1])


def fit_params(x, y, steps=200):
    """-> (mean, sd, weights (F+1,)): chance = sigmoid(((x - mean) / sd) @ w[:-1] + w[-1])."""
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1] + 1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(xs @ w[:-1] + w[-1], y) + 1e-4 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return mu, sd, w.detach()


def logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def rows(r, li, src):
    """One lead's scored cells of one block: (features (n,F), target (n,))."""
    ok = r["okl"][:, li]
    y = r["y"][ok, li].reshape(-1)
    if src == "chance":
        return r["chance"][ok, li].reshape(-1, 1), y
    x = r[src][ok, li].float()  # (n, F, P)
    return x.permute(0, 2, 1).reshape(-1, x.shape[1]), y


def main(run: str):
    res = [collect(k, run) for k in range(4)]
    torch.cuda.empty_cache()
    nl = len(LEADS)
    methods = ("chance net", "shift", "image", "combo")
    se = {k: np.zeros(nl) for k in methods + ("climate",)}
    cnt = np.zeros(nl)
    rel = {k: np.zeros((2, 10, 3)) for k in methods}  # leads 30/60: per chance bin: n, sum p, sum y

    for k in range(4):
        others = [res[i] for i in range(4) if i != k]
        for li in range(nl):
            y_te = rows(res[k], li, "chance")[1].to(DEV)
            ch_te = rows(res[k], li, "chance")[0].to(DEV)[:, 0]
            preds = {"chance net": ch_te}
            clim = torch.cat([rows(o, li, "chance")[1] for o in others]).mean().to(DEV)
            preds["climate"] = clim.expand_as(y_te)
            for name, src in (("shift", "shift"), ("image", "img")):
                xtr = torch.cat([rows(o, li, src)[0] for o in others]).to(DEV)
                ytr = torch.cat([rows(o, li, src)[1] for o in others]).to(DEV)
                f = fit_logistic(xtr, ytr)
                preds[name] = f(rows(res[k], li, src)[0].to(DEV))
                if name == "image":
                    ctr = torch.cat([rows(o, li, "chance")[0] for o in others]).to(DEV)
                    f2 = fit_logistic(torch.cat([xtr, logit(ctr)], 1), ytr)
                    preds["combo"] = f2(torch.cat([rows(res[k], li, src)[0].to(DEV), logit(ch_te)[:, None]], 1))
                del xtr, ytr
            for name, p in preds.items():
                se[name][li] += float(((p - y_te) ** 2).sum())
            cnt[li] += len(y_te)
            if LEADS[li] in (30, 60):
                ri = (30, 60).index(LEADS[li])
                for name in methods:
                    b = (preds[name] * 10).clamp(max=9.999).long()
                    for q in range(10):
                        s = b == q
                        rel[name][ri, q] += [float(s.sum()), float(preds[name][s].sum()), float(y_te[s].sum())]

    print(f"\nBrier score of the chance of rain (>= 20 dBZ) per 2 km cell, lower is better; "
          f"{int(cnt[0])} cell-forecasts per lead")
    print(f"{'method':<12}" + "".join(f"{L:>8}" for L in LEADS))
    for name in ("climate",) + methods:
        print(f"{name:<12}" + "".join(f"{x:>8.4f}" for x in se[name] / cnt))
    print(f"\nskill vs the chance network (positive = better than it)")
    for name in ("shift", "image", "combo"):
        print(f"{name:<12}" + "".join(f"{x:>8.1%}" for x in 1 - se[name] / se["chance net"]))
    for ri, L in enumerate((30, 60)):
        print(f"\nreliability at +{L} min: forecast chance -> how often it rained (cells)")
        print(f"{'bin':<10}" + "".join(f"{n:>22}" for n in methods))
        for q in range(10):
            cells = []
            for name in methods:
                nn, sp, sy = rel[name][ri, q]
                cells.append(f"{sp / nn:>6.2f} -> {sy / nn:>5.2f} ({int(nn):>6})" if nn else " " * 22)
            print(f"{q / 10:.1f}-{(q + 1) / 10:.1f}   " + "".join(f"{c:>22}" for c in cells))

    print("\nRain totals per 2 km cell (mm), scale factor fitted on the other blocks")
    for ai, a in enumerate(ACC):
        acc = {"shift": {"mae": 0.0, "p": 0.0, "h": 0, "m": 0, "f": 0, "raw": 0.0},
               "image": {"mae": 0.0, "p": 0.0, "h": 0, "m": 0, "f": 0, "raw": 0.0}}
        tot_y, n_all = 0.0, 0
        for k in range(4):
            others = [res[i] for i in range(4) if i != k]
            ok = res[k]["oka"][:, ai]
            y = res[k]["acc_y"][ok, ai].reshape(-1)
            tot_y += float(y.sum())
            n_all += len(y)
            for name, key in (("shift", "acc_shift"), ("image", "acc_img")):
                ytr = torch.cat([o["acc_y"][o["oka"][:, ai], ai].reshape(-1) for o in others])
                ptr = torch.cat([o[key][o["oka"][:, ai], ai].reshape(-1) for o in others])
                scale = float(ytr.sum() / ptr.sum().clamp(min=1e-9))
                raw = res[k][key][ok, ai].reshape(-1)
                p = raw * scale
                s = acc[name]
                s["raw"] += float(raw.sum())
                s["p"] += float(p.sum())
                s["mae"] += float((p - y).abs().sum())
                pw, yw = p >= 1, y >= 1
                s["h"] += int((pw & yw).sum()); s["m"] += int((~pw & yw).sum()); s["f"] += int((pw & ~yw).sum())
        print(f"\nnext {a} min: {n_all} cell-forecasts, real mean {tot_y / n_all:.3f} mm")
        print(f"{'method':<10}{'raw/real':>10}{'MAE mm':>10}{'CSI>=1mm':>10}")
        zero_mae = tot_y / n_all
        print(f"{'no rain':<10}{0:>10.2f}{zero_mae:>10.3f}{0:>10.3f}")
        for name, s in acc.items():
            print(f"{name:<10}{s['raw'] / tot_y:>10.2f}{s['mae'] / n_all:>10.3f}"
                  f"{s['h'] / max(s['h'] + s['m'] + s['f'], 1):>10.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--run") + 1] if "--run" in a else "v2")
