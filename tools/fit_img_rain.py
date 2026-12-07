"""Fit the app's rain-from-images settings -> nowcast/data/img_rain.json (used by nowcast/imgrain.py).

    python tools/fit_img_rain.py [--run v2]

Uses the held-out forecasts of all 4 blocks (tools/eval_img_rain.py scores the same thing
block by block, with fits made without the scored block):
- per lead time 10..90 min, the "combo" chance: the image features around each place plus
  the chance network's value, through a logistic fit;
- one scale factor for the rain rate from the predicted dBZ (Marshall-Palmer on the 2 km
  averages counts only ~70% of the rain), fitted on the next-60-minute totals.
"""
from __future__ import annotations

import json
import sys

import torch

import eval_img_rain as R
from nowcast import imgrain


def main(run: str):
    res = [R.collect(k, run) for k in range(4)]
    leads = []
    for li, L in enumerate(R.LEADS):
        xs, ys = [], []
        for r in res:
            x, y = R.rows(r, li, "img")
            c = R.rows(r, li, "chance")[0]
            xs.append(torch.cat([x, R.logit(c)], 1))
            ys.append(y)
        mu, sd, w = R.fit_params(torch.cat(xs).to(R.DEV), torch.cat(ys).to(R.DEV))
        leads.append({"lead_min": L, "mean": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()})
        print(f"+{L} min fitted on {sum(len(y) for y in ys)} cell-forecasts", flush=True)
    ai = R.ACC.index(60)
    y = sum(float(r["acc_y"][r["oka"][:, ai], ai].sum()) for r in res)
    p = sum(float(r["acc_img"][r["oka"][:, ai], ai].sum()) for r in res)
    out = {"run": run, "windows": list(R.WINDOWS), "rate_scale": y / p, "leads": leads}
    imgrain.PARAMS.write_text(json.dumps(out, indent=1))
    print(f"rate scale {y / p:.3f}; saved {imgrain.PARAMS}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--run") + 1] if "--run" in a else "v2")
