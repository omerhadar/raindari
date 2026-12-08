"""Fit the app's rain-from-DGMR settings -> nowcast/data/dgmr_rain.json (used by nowcast/dgmrrain.py).

    python research/fit_dgmr_rain.py [--run ft2] [--fold 3] [--check-only]

Uses the fine-tuned DGMR's held-out forecasts of one fold (train_dgmr.py --fold k, then
--predict k): neither DGMR nor the chance network of that fold saw those days. Same layout
as nowcast/data/img_rain.json:
- per lead time 10..90 min, the chance of rain from DGMR's features (imgrain.features,
  averaged over its 4 futures) plus the chance network's value, through a logistic fit;
- one scale factor for DGMR's rain rate, fitted on the next-60-minute totals.

First a leave-one-day-out check over the fold's days: Brier skill vs the chance network
alone and vs the legacy v2 images + chance network, and rain totals vs v2.
"""
from __future__ import annotations

import json
import pathlib
import sys

import torch

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

import eval_dgmr as G  # noqa: E402
import eval_img_rain as R  # noqa: E402
from nowcast import imgrain  # noqa: E402

PARAMS = imgrain.DATA / "dgmr_rain.json"


def subset(r, keep):
    return {k: (v[keep] if torch.is_tensor(v) and len(v) == len(keep) else v) for k, v in r.items()}


def fit_leads(rs, src):
    """Per lead: (mean, sd, w) of the logistic on [src features, logit(chance net)] over results rs."""
    out = []
    for li in range(len(R.LEADS)):
        x = torch.cat([torch.cat([G.rows(r, li, src)[0], R.logit(G.rows(r, li, "chance")[0])], 1) for r in rs])
        y = torch.cat([G.rows(r, li, "chance")[1] for r in rs])
        out.append(R.fit_params(x.to(R.DEV), y.to(R.DEV)))
    return out


def apply(params, r, li, src):
    mu, sd, w = params[li]
    x = torch.cat([G.rows(r, li, src)[0], R.logit(G.rows(r, li, "chance")[0])], 1).to(R.DEV)
    return torch.sigmoid(((x - mu) / sd) @ w[:-1] + w[-1])


def scale(rs, key, ai):
    y = sum(float(r["acc_y"][r["oka"][:, ai], ai].sum()) for r in rs)
    p = sum(float(r[key][r["oka"][:, ai], ai].sum()) for r in rs)
    return y / max(p, 1e-9)


def check(r):
    days = sorted(set(r["seq"].tolist()))
    nl = len(R.LEADS)
    se = {k: torch.zeros(nl, dtype=torch.float64) for k in ("net", "v2 + net", "DGMR + net")}
    acc = {k: {"h": 0, "m": 0, "f": 0, "mae": 0.0} for k in ("v2", "DGMR")}
    n_acc = 0
    ai = R.ACC.index(60)
    for d in days:
        tr, te = subset(r, r["seq"] != d), subset(r, r["seq"] == d)
        pv, pd = fit_leads([tr], "img"), fit_leads([tr], "dgmr")
        for li in range(nl):
            ch, y = G.rows(te, li, "chance")
            y = y.to(R.DEV)
            se["net"][li] += float(((ch[:, 0].to(R.DEV) - y) ** 2).sum())
            se["v2 + net"][li] += float(((apply(pv, te, li, "img") - y) ** 2).sum())
            se["DGMR + net"][li] += float(((apply(pd, te, li, "dgmr") - y) ** 2).sum())
        ok = te["oka"][:, ai]
        y = te["acc_y"][ok, ai].reshape(-1)
        n_acc += len(y)
        for name, key in (("v2", "acc_img"), ("DGMR", "acc_dgmr")):
            p = te[key][ok, ai].reshape(-1) * scale([tr], key, ai)
            a = acc[name]
            a["mae"] += float((p - y).abs().sum())
            a["h"] += int(((p >= 1) & (y >= 1)).sum()); a["m"] += int(((p < 1) & (y >= 1)).sum())
            a["f"] += int(((p >= 1) & (y < 1)).sum())
    print(f"\nLeave-one-day-out over {len(days)} days: Brier skill vs the chance network (positive = better)")
    print(f"{'method':<12}" + "".join(f"{L:>7}" for L in R.LEADS))
    for name in ("v2 + net", "DGMR + net"):
        print(f"{name:<12}" + "".join(f"{x:>7.1%}" for x in (1 - se[name] / se["net"]).tolist()))
    print("\nnext 60 min totals per 2 km cell")
    for name, a in acc.items():
        print(f"  {name:<6} MAE {a['mae'] / n_acc:.3f} mm   CSI>=1mm {a['h'] / max(a['h'] + a['m'] + a['f'], 1):.3f}")


def main(run: str, fold: int, check_only: bool):
    r = G.collect(fold, run)
    check(r)
    if check_only:
        return
    leads = [{"lead_min": L, "mean": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}
             for L, (mu, sd, w) in zip(R.LEADS, fit_leads([r], "dgmr"))]
    s = scale([r], "acc_dgmr", R.ACC.index(60))
    out = {"run": f"{run}/fold{fold}", "windows": list(imgrain.WINDOWS), "rate_scale": s, "leads": leads}
    PARAMS.write_text(json.dumps(out, indent=1))
    print(f"\nrate scale {s:.3f}; saved {PARAMS}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ft2")
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    main(a.run, a.fold, a.check_only)
