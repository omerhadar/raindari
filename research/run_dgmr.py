"""Run DGMR on archive/dgmr/in_fold*.npz (research/dgmr_inputs.py). Needs TensorFlow, so it runs in
its own environment (the app uses PyTorch):

    .venv-dgmr\\Scripts\\python research/run_dgmr.py

Per example, SAMPLES possible futures. Kept for every 10 minutes 10..90, on the 2 km network
grid (each 2 x 2 block of DGMR pixels):
  q     uint8 (N,S,9,128,128)  dBZ x 4 of each future, averaged like nowcast/imgmodel.to_grid
                                (no rain counted as 0 dBZ)
  rate  float16 (N,9,128,128)  mean rain rate (mm/h) over the futures
-> archive/dgmr/out_fold{k}.npz
"""
from __future__ import annotations

import os
import pathlib
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "archive" / "dgmr"
SAMPLES = 4
LEAD_IDX = [m // 5 - 1 for m in range(10, 91, 10)]  # DGMR outputs +5 .. +90 min
THREADS = max(1, int((os.cpu_count() or 4) * 0.8))  # stay under 80% of the machine
tf.config.threading.set_intra_op_parallelism_threads(THREADS)
tf.config.threading.set_inter_op_parallelism_threads(2)


def to_dbz(r):
    """mm/h -> dBZ (Marshall-Palmer), 0 below the IMS scale's 0.1 mm/h."""
    return np.where(r >= 0.1, 10 * np.log10(200 * np.maximum(r, 1e-6) ** 1.6), 0.0)


def pool2(a):
    *lead, h, w = a.shape
    return a.reshape(*lead, h // 2, 2, w // 2, 2).mean((-3, -1))


def main(folds):
    m = tf.saved_model.load(str(DIR / "model" / "256x256")).signatures["default"]
    z_size = m.structured_input_signature[1]["z"].shape[1]
    for k in folds:
        z = np.load(DIR / f"in_fold{k}.npz")
        x = z["x"].astype(np.float32)
        n = len(x)
        q = np.zeros((n, SAMPLES, len(LEAD_IDX), 128, 128), np.uint8)
        rate = np.zeros((n, len(LEAD_IDX), 128, 128), np.float16)
        t0 = time.time()
        for i in range(n):
            inp = tf.tile(tf.convert_to_tensor(np.maximum(x[i], 0)[None, ..., None]), [SAMPLES, 1, 1, 1, 1])
            out = m(z=tf.random.normal((SAMPLES, z_size)), **{"labels$onehot": tf.ones((SAMPLES, 1)),
                                                             "labels$cond_frames": inp})["default"]
            fut = np.maximum(out.numpy()[:, 4:, ..., 0], 0)[:, LEAD_IDX]  # (S, 9, 256, 256) mm/h
            q[i] = np.round(np.clip(pool2(to_dbz(fut)), 0, 63.75) * 4).astype(np.uint8)
            rate[i] = pool2(fut).mean(0).astype(np.float16)
            if i % 25 == 24:
                print(f"fold {k}: {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(DIR / f"out_fold{k}.npz", q=q, rate=rate, ex=z["ex"])
        print(f"fold {k} done: {n} forecasts in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [0, 1, 2, 3])
