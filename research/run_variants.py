"""Train every variant x seed x fold that has no result yet, a few at a time on the GPU.

    python research/run_variants.py [variant ...]      default: all of VARIANTS
    python tools/train_net.py --compare             then show the table
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "tools"  # train_net.py
RUNS = ROOT.parent / "archive" / "net" / "runs"
VARIANTS = ["base", "terrain", "nwp", "sst", "terrain+nwp+sst", "cells"]
SEEDS = [0, 1]
PARALLEL = 2
LIMIT = 0.8  # use at most this share of the GPU / CPU, split between the parallel jobs


def job(v: str, s: int, k: int) -> str:
    if (RUNS / f"{v}_s{s}_fold{k}.json").exists():
        return f"{v} s{s} fold{k}: already done"
    r = subprocess.run([sys.executable, str(ROOT / "train_net.py"), "--variant", v, "--seed", str(s), "--fold", str(k)],
                       capture_output=True, text=True, env={**os.environ, "RN_SHARE": str(LIMIT / PARALLEL)},
                       creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    last = [l for l in r.stdout.splitlines() if "test Brier" in l]
    return f"{v} s{s} fold{k}: " + (last[-1].strip() if last else "FAILED\n" + r.stderr[-2000:])


if __name__ == "__main__":
    variants = sys.argv[1:] or VARIANTS
    with cf.ThreadPoolExecutor(PARALLEL) as ex:
        for msg in ex.map(lambda a: job(*a), [(v, s, k) for v in variants for s in SEEDS for k in range(4)]):
            print(msg, flush=True)
