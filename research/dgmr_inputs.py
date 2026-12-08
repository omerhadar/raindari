"""Inputs for DeepMind's DGMR nowcasting model, for the test in research/eval_dgmr.py.

    python research/dgmr_inputs.py

DGMR (Ravuri et al., Nature 2021; model snapshot CC BY 4.0, from
gs://dm-nowcasting-example-data/tfhub_snapshots/256x256) takes the last 4 radar frames,
5 minutes apart, as rain rate in mm/h on a ~1 km grid, 256 x 256 pixels, and draws 90
minutes of possible futures. Here: the IMS radar (0.52 km/px) averaged 2 x 2 (1.04 km),
in a 256 x 256 square around the centre of the evaluation area, for every EVERY-th
held-out example of each fold (same examples and order as tools/eval_img_rain.py).
-> archive/dgmr/in_fold{k}.npz: x (N,4,256,256) float16 mm/h, ex (N,) example numbers.
"""
from __future__ import annotations

import numpy as np

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
import eval_img_rain as R
from nowcast.radar import NO_ECHO
from nowcast.verify import rain_rate

OUT = E.ROOT / "archive" / "dgmr"
EVERY = 2
SIZE = 256  # DGMR pixels (~1 km)


def crop_origin() -> tuple[int, int]:
    """Radar-grid (x0, y0) of the 512 x 512 px square, on the 2 km network grid's cell borders."""
    px, py = E.DOM.to_pixel(*E.CENTER)
    x0 = int(round((px - SIZE) / 4)) * 4
    y0 = int(round((py - SIZE) / 4)) * 4
    assert 0 <= x0 <= E.DOM.width - 2 * SIZE and 0 <= y0 <= E.DOM.height - 2 * SIZE
    return x0, y0


def rate_1km(ld, stamp, x0, y0) -> np.ndarray:
    d = np.nan_to_num(ld.dbz(stamp), nan=NO_ECHO)[y0:y0 + 2 * SIZE, x0:x0 + 2 * SIZE]
    r = np.where(d > NO_ECHO, rain_rate(d), 0.0).astype(np.float32)
    return r.reshape(SIZE, 2, SIZE, 2).mean((1, 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x0, y0 = crop_origin()
    days = sorted(p.stem for p in R.NET.glob("*.npz"))
    folds = E.day_folds(days)
    ld = E.Loader()
    for k in range(4):
        test = [d for d in days if folds[d] == k]
        data = R.load(test)
        stamps = [np.load(R.IMG / f"{d}.npz")["stamp"] for d in test]
        ex = np.arange(0, len(data["idx"]), EVERY)
        xs = []
        for e in ex:
            st = stamps[data["seq"][e]]
            i = data["idx"][e]
            xs.append(np.stack([rate_1km(ld, st[i - j], x0, y0) for j in (3, 2, 1, 0)]))  # oldest first
        np.savez(OUT / f"in_fold{k}.npz", x=np.stack(xs).astype(np.float16), ex=ex, x0=x0, y0=y0)
        print(f"fold {k}: {len(ex)} forecasts", flush=True)


if __name__ == "__main__":
    main()
