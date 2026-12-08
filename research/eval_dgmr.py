"""Score DeepMind's DGMR (unchanged, trained on UK radar) against our networks on held-out days.

    python research/eval_dgmr.py                       (after dgmr_inputs.py and run_dgmr.py)
    python research/eval_dgmr.py --run ft --folds 3    fine-tuned version (train_dgmr.py --predict)

With fewer than 4 folds only the map scores are shown (the chance and amount fits need the other folds).

Same forecasts (every 2nd held-out example of each fold), same area (DGMR's 256 x 256 km
square around central Israel, inside the evaluation area), same truth as
tools/eval_img_rain.py:
- the maps: CSI at 20/35 dBZ, FSS over ~10/40 km, rain area, for moving the radar with the
  wind, our image network (v2, the fold version that never saw these days) and one DGMR future;
- chance of rain per 2 km cell (Brier): the chance network; DGMR's raw share of its 4 futures
  with rain; and, fitted on the other folds like eval_img_rain.py, v2 and DGMR features alone
  and each combined with the chance network;
- rain totals over the next 60/90 minutes: v2 vs DGMR's mean over its futures (scale fitted
  on the other folds).
"""
from __future__ import annotations

import time

import numpy as np
import torch

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import eval_img_rain as R
import evaluate as E
import train_img as TI
import train_net as T
from nowcast import imgmodel as M
from nowcast import netmodel as N

DIR = E.ROOT / "archive" / "dgmr"
DEV = R.DEV


def collect(fold: int, run: str = "") -> dict:
    days = sorted(p.stem for p in R.NET.glob("*.npz"))
    folds = E.day_folds(days)
    data = R.load([d for d in days if folds[d] == fold])
    dz = np.load(DIR / (f"out_{run}_fold{fold}.npz" if run else f"out_fold{fold}.npz"))
    zin = np.load(DIR / f"in_fold{fold}.npz")
    ex, q, drate = dz["ex"], dz["q"], dz["rate"]
    cx, cy = int(zin["x0"]) // N.DS, int(zin["y0"]) // N.DS
    ck = torch.load(TI.RUNS / "v2" / f"fold{fold}.pt", map_location=DEV, weights_only=False)
    img_net = M.build(ck["base"]).to(DEV).eval()
    img_net.load_state_dict(ck["state"])
    static, kpp = torch.from_numpy(ck["static"]).to(DEV), ck["kpp"]
    cc = torch.load(T.RUNS / f"base_s0_fold{fold}.pt", map_location=DEV, weights_only=False)
    ch_net = N.build_unet(cc["base"], N.n_inputs([])).to(DEV).eval()
    ch_net.load_state_dict(cc["state"])
    ch_static = torch.from_numpy(cc["static"]).to(DEV)
    m = T.eval_mask()
    box = torch.zeros_like(m)
    box[cy:cy + 128, cx:cx + 128] = True
    area = m & box
    pts = torch.zeros_like(m)
    pts[::R.STRIDE, ::R.STRIDE] = True
    pts &= area
    keys = ("h20", "m20", "f20", "h35", "m35", "f35", "fss10_n", "fss10_d", "fss40_n", "fss40_d", "area_p", "area_o")
    acc = {k: {q_: np.zeros(M.MAX_STEPS) for q_ in keys} for k in ("shift", "v2", "dgmr")}
    out = {k: [] for k in ("img", "dgmr", "dgmr_raw", "chance", "y", "okl", "acc_img", "acc_dgmr", "acc_y", "oka")}
    h, w = m.shape
    with torch.no_grad():
        for b0 in range(0, len(ex), TI.BATCH):
            t_step = time.perf_counter()
            j = ex[b0:b0 + TI.BATCH]
            hist, tgt, ok, fl, hr, cells = TI.batch(data, j, M.MAX_STEPS)
            with torch.autocast("cuda", torch.bfloat16):
                pred = M.rollout(img_net, hist, fl, hr, static, cells, kpp, M.MAX_STEPS).float() * M.DBZ_SCALE
                logits = ch_net(N.assemble(data["u8"][j].to(DEV), fl, hr, ch_static, cc["kpp_ds"])).float()
            pred = pred * m
            g = M.upstream_grids(fl, R.LEADS)
            shift = torch.cat([M.warp(hist[:, :1], g[L]) for L in R.LEADS], 1) * M.DBZ_SCALE
            p = torch.sigmoid(logits)
            chance = torch.cat([M.warp(p[:, N.LEADS.index(L)][:, None], g[L]) for L in R.LEADS], 1)
            b = len(j)
            dg = torch.zeros((b, q.shape[1], M.MAX_STEPS, h, w), device=DEV)
            dg[..., cy:cy + 128, cx:cx + 128] = torch.from_numpy(q[b0:b0 + b]).to(DEV).float() / 4
            dr = torch.zeros((b, M.MAX_STEPS, h, w), device=DEV)
            dr[..., cy:cy + 128, cx:cx + 128] = torch.from_numpy(drate[b0:b0 + b].astype(np.float32)).to(DEV)
            # map scores, inside the square only
            valid = ok[:, :, None, None] & area
            o20, o35 = tgt * M.DBZ_SCALE >= 20, tgt * M.DBZ_SCALE >= 35
            for name, pr in (("shift", shift), ("v2", pred), ("dgmr", dg[:, 0])):
                a = acc[name]
                p20, p35 = pr >= 20, pr >= 35
                sm = lambda x: (x & valid).sum((0, 2, 3)).double().cpu().numpy()
                a["h20"] += sm(p20 & o20); a["m20"] += sm(~p20 & o20); a["f20"] += sm(p20 & ~o20)
                a["h35"] += sm(p35 & o35); a["m35"] += sm(~p35 & o35); a["f35"] += sm(p35 & ~o35)
                a["area_p"] += sm(p20); a["area_o"] += sm(o20)
                v = valid.float()
                for win, key in ((5, "fss10"), (21, "fss40")):
                    pa, pb = TI.fss(p20.float() * v, o20.float() * v, win)
                    a[f"{key}_n"] += (((pa - pb) ** 2) * v).sum((0, 2, 3)).double().cpu().numpy()
                    a[f"{key}_d"] += (((pa ** 2) + (pb ** 2)) * v).sum((0, 2, 3)).double().cpu().numpy()
            # chance and amounts at the scoring points
            y, acc_y, okl, oka = R.truth_batch(data, j)
            pick = lambda x: x[..., pts]
            out["img"].append(pick(R.features(pred)).half().cpu())
            out["dgmr"].append(pick(torch.stack([R.features(dg[:, s]) for s in range(dg.shape[1])]).mean(0)).half().cpu())
            out["dgmr_raw"].append(pick((dg >= 20).float().mean(1)).cpu())
            out["chance"].append(pick(chance).cpu())
            out["y"].append(pick(y).cpu())
            out["okl"].append(okl.cpu())
            out["acc_img"].append(pick(R.totals(pred)).cpu())
            out["acc_dgmr"].append(pick(torch.stack([dr[:, :a // M.STEP_MIN].sum(1) * M.STEP_MIN / 60
                                                     for a in R.ACC], 1)).cpu())
            out["acc_y"].append(pick(acc_y).cpu())
            out["oka"].append(oka.cpu())
            if TI.SHARE < 1:
                torch.cuda.synchronize()
                time.sleep((time.perf_counter() - t_step) * (1 / TI.SHARE - 1))
    res = {k: torch.cat(v) for k, v in out.items()}
    res["maps"] = acc
    res["seq"] = torch.from_numpy(np.asarray(data["seq"])[ex])  # which test day each forecast is from
    print(f"fold {fold}: {len(ex)} forecasts, {int(pts.sum())} points each", flush=True)
    return res


def rows(r, li, src):
    ok = r["okl"][:, li]
    y = r["y"][ok, li].reshape(-1)
    x = r[src][ok, li].float()
    if x.dim() == 2:  # (n, P): one value per point
        return x.reshape(-1, 1), y
    return x.permute(0, 2, 1).reshape(-1, x.shape[1]), y


def main(run: str = "", folds=(0, 1, 2, 3)):
    res = [collect(k, run) for k in folds]
    torch.cuda.empty_cache()
    print("\nMaps inside DGMR's square (every 2nd held-out forecast)")
    tot = {}
    for name in ("shift", "v2", "dgmr"):
        t = None
        for r in res:
            a = r["maps"][name]
            t = {k: v.copy() for k, v in a.items()} if t is None else {k: t[k] + a[k] for k in t}
        tot[name] = TI.summary(t)
    print(f"{'score':<8}{'method':<12}" + "".join(f"{L:>8}" for L in R.LEADS))
    for metric in ("CSI20", "CSI35", "FSS10", "FSS40", "area"):
        for name, label in (("shift", "wind"), ("v2", "v2"), ("dgmr", "DGMR (1)")):
            print(f"{metric:<8}{label:<12}" + "".join(f"{x:>8.3f}" for x in tot[name][metric]))
        print()
    if len(res) < 4:
        return

    nl = len(R.LEADS)
    names = ("chance net", "DGMR raw", "v2", "DGMR", "v2 + net", "DGMR + net", "v2 + DGMR + net")
    se = {k: np.zeros(nl) for k in names}
    cnt = np.zeros(nl)
    for k in range(4):
        others = [res[i] for i in range(4) if i != k]
        for li in range(nl):
            get = lambda rs, src: (torch.cat([rows(o, li, src)[0] for o in rs]).to(DEV),
                                   torch.cat([rows(o, li, src)[1] for o in rs]).to(DEV))
            y = rows(res[k], li, "chance")[1].to(DEV)
            ch = rows(res[k], li, "chance")[0].to(DEV)
            ch_tr, y_tr = get(others, "chance")
            preds = {"chance net": ch[:, 0], "DGMR raw": rows(res[k], li, "dgmr_raw")[0].to(DEV)[:, 0]}
            xi, _ = get(others, "img")
            xd, _ = get(others, "dgmr")
            ti, td = rows(res[k], li, "img")[0].to(DEV), rows(res[k], li, "dgmr")[0].to(DEV)
            preds["v2"] = R.fit_logistic(xi, y_tr)(ti)
            preds["DGMR"] = R.fit_logistic(xd, y_tr)(td)
            lc, lt = R.logit(ch_tr), R.logit(ch)
            preds["v2 + net"] = R.fit_logistic(torch.cat([xi, lc], 1), y_tr)(torch.cat([ti, lt], 1))
            preds["DGMR + net"] = R.fit_logistic(torch.cat([xd, lc], 1), y_tr)(torch.cat([td, lt], 1))
            preds["v2 + DGMR + net"] = R.fit_logistic(torch.cat([xi, xd, lc], 1), y_tr)(torch.cat([ti, td, lt], 1))
            for name, p in preds.items():
                se[name][li] += float(((p - y) ** 2).sum())
            cnt[li] += len(y)
    print(f"Brier score of the chance of rain per 2 km cell, lower is better ({int(cnt[0])} per lead)")
    print(f"{'method':<17}" + "".join(f"{L:>8}" for L in R.LEADS))
    for name in names:
        print(f"{name:<17}" + "".join(f"{x:>8.4f}" for x in se[name] / cnt))
    print("\nskill vs the chance network (positive = better)")
    for name in names[1:]:
        print(f"{name:<17}" + "".join(f"{x:>8.1%}" for x in 1 - se[name] / se["chance net"]))

    print("\nRain totals per 2 km cell, scale fitted on the other folds")
    for ai, a in enumerate(R.ACC):
        s = {n: {"raw": 0.0, "mae": 0.0, "h": 0, "m": 0, "f": 0} for n in ("v2", "DGMR")}
        ty, n_all = 0.0, 0
        for k in range(4):
            others = [res[i] for i in range(4) if i != k]
            ok = res[k]["oka"][:, ai]
            y = res[k]["acc_y"][ok, ai].reshape(-1)
            ty += float(y.sum()); n_all += len(y)
            for name, key in (("v2", "acc_img"), ("DGMR", "acc_dgmr")):
                ytr = sum(float(o["acc_y"][o["oka"][:, ai], ai].sum()) for o in others)
                ptr = sum(float(o[key][o["oka"][:, ai], ai].sum()) for o in others)
                raw = res[k][key][ok, ai].reshape(-1)
                p = raw * (ytr / max(ptr, 1e-9))
                t = s[name]
                t["raw"] += float(raw.sum()); t["mae"] += float((p - y).abs().sum())
                pw, yw = p >= 1, y >= 1
                t["h"] += int((pw & yw).sum()); t["m"] += int((~pw & yw).sum()); t["f"] += int((pw & ~yw).sum())
        print(f"next {a} min: real mean {ty / n_all:.3f} mm")
        print(f"  {'method':<8}{'raw/real':>10}{'MAE mm':>10}{'CSI>=1mm':>10}")
        for name, t in s.items():
            print(f"  {name:<8}{t['raw'] / ty:>10.2f}{t['mae'] / n_all:>10.3f}{t['h'] / max(t['h'] + t['m'] + t['f'], 1):>10.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3])
    a = ap.parse_args()
    main(a.run, a.folds)
