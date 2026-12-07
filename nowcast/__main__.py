"""Radar rain nowcast for one position.

    python -m nowcast --lat 32.08 --lon 34.78

1. Hindcast: predict the latest radar frame from older frames and score it
   against what the radar actually showed (vs. "nothing moves" persistence).
2. Forecast: extrapolate the latest frame 60 minutes ahead and report rain at the position.
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib

import numpy as np
from PIL import Image, ImageDraw

from .motion import estimate_flow, extrapolate
from .radar import Domain, RainViewer
from .verify import rain_rate, score


def local(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M")


def disk_mask(dom: Domain, radius_km: float) -> np.ndarray:
    ys, xs = np.mgrid[0:dom.size, 0:dom.size]
    return np.hypot(xs - dom.px, ys - dom.py) * dom.km_per_px <= radius_km


def render(rv: RainViewer, dom: Domain, base: np.ndarray, fields, titles, radius_km, path):
    half = int(radius_km / dom.km_per_px)
    x0, y0 = max(int(dom.px) - half, 0), max(int(dom.py) - half, 0)
    x1, y1 = min(int(dom.px) + half, dom.size), min(int(dom.py) + half, dom.size)
    grey = (base.mean(-1, keepdims=True) * 0.6 + 90).astype(np.uint8).repeat(3, -1)
    panels = []
    for f, t in zip(fields, titles):
        rgba = rv.table.encode(f).astype(np.float32)
        a = rgba[..., 3:4] / 255
        img = (grey * (1 - a) + rgba[..., :3] * a).astype(np.uint8)
        img[np.isnan(f)] = (img[np.isnan(f)] * 0.4).astype(np.uint8)  # no data (came from outside)
        p = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.NEAREST)
        d = ImageDraw.Draw(p)
        cx, cy = (dom.px - x0) * 2, (dom.py - y0) * 2
        d.line([cx - 8, cy, cx + 8, cy], fill="red", width=2)
        d.line([cx, cy - 8, cx, cy + 8], fill="red", width=2)
        d.rectangle([0, 0, p.width, 22], fill=(0, 0, 0))
        d.text((6, 5), t, fill="white")
        panels.append(p)
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 4 * (len(panels) - 1), panels[0].height), "white")
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + 4
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, default=32.08, help="default: Tel Aviv")
    ap.add_argument("--lon", type=float, default=34.78)
    ap.add_argument("--pairs", type=int, default=1, help="frame pairs used for motion (1 = two images)")
    ap.add_argument("--threshold", type=float, default=20.0, help="dBZ counted as rain (20 ~ 0.6 mm/h)")
    ap.add_argument("--radius-km", type=float, default=120.0, help="area around you used for scoring")
    ap.add_argument("--tiles", type=int, default=3, help="tiles per side fetched around you")
    ap.add_argument("--steps", type=int, default=6, help="forecast steps of one frame interval")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    rv = RainViewer()
    dom = make_domain_checked(a)
    host, meta = rv.list_frames()
    frames = rv.load(host, meta, dom)
    step_min = round((frames[-1].time - frames[-2].time) / 60)
    print(f"Position {a.lat:.4f},{a.lon:.4f}  grid {dom.size}px @ {dom.km_per_px:.2f} km/px  "
          f"{len(frames)} frames {local(frames[0].time)}-{local(frames[-1].time)} every {step_min} min")
    mask = disk_mask(dom, a.radius_km)
    latest = frames[-1]
    near = latest.dbz[mask]
    print(f"Rain (>= {a.threshold:g} dBZ) covers {100 * (near >= a.threshold).mean():.1f}% "
          f"of the {a.radius_km:g} km circle right now\n")

    # 1. Hindcast: predict the latest frame from older frames, at growing lead times
    print(f"HINDCAST - predicting the {local(latest.time)} frame, motion from {a.pairs + 1} frames")
    print(f"{'lead':>5}  {'from frames':<17} {'CSI flow':>8} {'CSI persist':>11} {'POD':>5} {'FAR':>5}")
    for k in range(1, a.steps + 1):
        base = len(frames) - 1 - k
        if base - a.pairs < 0:
            break
        hist = [f.dbz for f in frames[base - a.pairs: base + 1]]
        pred = extrapolate(hist[-1], estimate_flow(hist), k)[-1]
        s = score(pred, latest.dbz, a.threshold, mask)
        p = score(hist[-1], latest.dbz, a.threshold, mask)
        used = f"{local(frames[base - a.pairs].time)}..{local(frames[base].time)}"
        print(f"{k * step_min:>3}m  {used:<17} {s.csi:8.2f} {p.csi:11.2f} {s.pod:5.2f} {s.far:5.2f}")
        if k == 1:
            hind = (hist[-1], pred)
    base_img = rv.basemap(dom)
    render(rv, dom, base_img, [hind[0], hind[1], latest.dbz],
           [f"input {local(frames[-2].time)}", f"predicted {local(latest.time)}", f"actual {local(latest.time)}"],
           a.radius_km, out / "hindcast.png")

    # 2. Forecast from the latest frames
    hist = [f.dbz for f in frames[-(a.pairs + 1):]]
    flow = estimate_flow(hist)
    fc = extrapolate(latest.dbz, flow, a.steps)
    iy, ix = int(dom.py), int(dom.px)
    speed = np.hypot(*flow[iy, ix]) * dom.km_per_px / step_min * 60
    heading = (np.degrees(np.arctan2(flow[iy, ix, 0], -flow[iy, ix, 1])) + 360) % 360
    print(f"\nFORECAST for your position (rain moving toward {heading:.0f} deg at ~{speed:.0f} km/h)")
    print(f"{'time':>6} {'rain at you':>12} {'chance nearby':>14}")
    ys, xs = np.mgrid[0:dom.size, 0:dom.size]
    dist = np.hypot(xs - dom.px, ys - dom.py) * dom.km_per_px
    for k, f in enumerate([latest.dbz] + fc):
        at = f[dist <= 2.0]
        rate = float(np.nanmean(rain_rate(at))) if np.isfinite(at).any() else float("nan")
        r = 3.0 + 1.5 * k  # uncertainty radius grows with lead time
        ring = f[dist <= r]
        chance = float(np.nanmean(ring >= a.threshold)) if np.isfinite(ring).any() else float("nan")
        t = local(latest.time + k * step_min * 60)
        label = "now" if k == 0 else f"+{k * step_min}m"
        print(f"{t:>6} {rate:9.2f} mm/h {100 * chance:11.0f} %   ({label}, within {r:.0f} km)")
    render(rv, dom, base_img, [latest.dbz] + fc[1::2],
           [f"now {local(latest.time)}"] + [f"+{(i + 1) * 2 * step_min}m" for i in range(len(fc[1::2]))],
           a.radius_km, out / "forecast.png")
    print(f"\nImages: {out / 'hindcast.png'}  {out / 'forecast.png'}")


def make_domain_checked(a) -> Domain:
    from .radar import make_domain
    if a.tiles % 2 == 0:
        raise SystemExit("--tiles must be odd so your position is in the centre tile")
    return make_domain(a.lat, a.lon, a.tiles)


if __name__ == "__main__":
    main()
