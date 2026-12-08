"""Train the chance-of-rain network (nowcast/netmodel.py) on archive/net/*.npz (build_dataset.py).

    python tools/train_net.py --fold K [--variant V] [--seed S]   test version: trained without fold K's days
    python tools/train_net.py --all [--variant V]                 trained on every day (base -> the app's model)
    python tools/train_net.py --compare                           table of all test results

A variant is "base" or extra inputs joined by "+", e.g. terrain, nwp, terrain+nwp+sst
(netmodel.EXTRAS; fetch them first with research/fetch_env.py). Folds are blocks of consecutive
days (evaluate.day_folds), so a test day's storm was never seen. Test results (Brier score of
the chance per lead time, inside the evaluation area) go to archive/net/runs/*.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast import netmodel as N

NET = E.ROOT / "archive" / "net"
RUNS = NET / "runs"
EPOCHS = 12  # test loss stops improving after ~12 (seen on fold 3; more starts memorising days)
BATCH = 8
LR = 2e-3
BASE = 32
DEV = "cuda"
SHOW = [10, 20, 30, 45, 60, 90]
# Share of the machine this process may use (run_variants.py sets it): GPU memory, CPU threads,
# and GPU time (it rests after each step so the GPU is busy only this share of the time).
SHARE = float(os.environ.get("RN_SHARE", "1"))
if SHARE < 1:
    torch.set_num_threads(max(1, int((os.cpu_count() or 4) * SHARE)))
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(SHARE)


def load(days: list[str], extras: list[str]):
    parts = [np.load(NET / f"{d}.npz") for d in days]
    cat = lambda k: torch.from_numpy(np.concatenate([p[k] for p in parts]))
    data = {"u8": cat("u8"), "flow": cat("flow"), "hour": cat("hour").float(), "tgt": cat("tgt")}
    env_names = [e for e in extras if N.EXTRAS[e][0] == "env"]
    if env_names:
        envs = []
        for d, p in zip(days, parts):
            per = [np.load(NET / "env" / e / f"{d}.npz") for e in env_names]
            for q in per:
                assert (q["stamp"] == p["stamp"]).all(), f"env inputs for {d} don't match its examples; refetch"
            envs.append(np.concatenate([q["env"] for q in per], axis=1))
        data["env"] = torch.from_numpy(np.concatenate(envs))
    grid_names = [e for e in extras if N.EXTRAS[e][0] == "grid"]
    if grid_names:
        grids = []
        for d, p in zip(days, parts):
            per = [np.load(NET / e / f"{d}.npz") for e in grid_names]  # tools/build_cells.py
            for q in per:
                assert (q["stamp"] == p["stamp"]).all(), f"grid inputs for {d} don't match its examples; rebuild"
            grids.append(np.concatenate([q["grid"] for q in per], axis=1))
        data["grid"] = torch.from_numpy(np.concatenate(grids))
    return data, parts[0]["footprint"]


def loss_fn(logits, tgt):
    ok = tgt != N.BAD
    y = tgt.float() / 250
    l = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    return (l * ok).sum() / ok.sum().clamp(min=1)


def batches(data, idx):
    for i in range(0, len(idx), BATCH):
        j = idx[i:i + BATCH]
        yield (data["u8"][j].to(DEV, non_blocking=True), data["flow"][j].to(DEV, non_blocking=True),
               data["hour"][j].to(DEV), data["tgt"][j].to(DEV, non_blocking=True),
               data["env"][j].to(DEV, non_blocking=True) if "env" in data else None,
               data["grid"][j].to(DEV, non_blocking=True) if "grid" in data else None)


def eval_mask() -> torch.Tensor:
    """The evaluation area (evaluate.MASK, central Israel) on the network grid."""
    m = cv2.resize(E.MASK.astype(np.float32), (E.DOM.width // N.DS, E.DOM.height // N.DS), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(m > 0.5).to(DEV)


def test_scores(net, data, static, kpp_ds) -> dict:
    """Sums of squared error and counts per lead, inside the evaluation area."""
    net.eval()
    m = eval_mask()
    se = torch.zeros(len(N.LEADS), device=DEV, dtype=torch.float64)
    cnt = torch.zeros(len(N.LEADS), device=DEV, dtype=torch.float64)
    bce, nb = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for u8, fl, hr, tg, env, grid in batches(data, torch.arange(len(data["u8"]))):
            logits = net(N.assemble(u8, fl, hr, static, kpp_ds, env, grid))
            bce += float(loss_fn(logits, tg)) * len(u8)
            nb += len(u8)
            p = torch.sigmoid(logits.float())
            ok = (tg != N.BAD) & m
            y = tg.float() / 250
            se += (((p - y) ** 2) * ok).sum((0, 2, 3)).double()
            cnt += ok.sum((0, 2, 3)).double()
    net.train()
    return {"se": se.cpu().tolist(), "n": cnt.cpu().tolist(), "bce": bce / max(nb, 1)}


def train(variant: str, train_days: list[str], test_days: list[str], out, seed: int = 0) -> dict | None:
    extras = N.parse_variant(variant)
    torch.manual_seed(seed)
    np.random.seed(seed)
    data, fp = load(train_days, extras)
    test = load(test_days, extras)[0] if test_days else None
    kpp_ds = E.KPP * N.DS
    static_np = N.static_inputs(fp.shape, fp, extras)
    static = torch.from_numpy(static_np).to(DEV)
    net = N.build_unet(BASE, N.n_inputs(extras)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * math.ceil(len(data["u8"]) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    print(f"{variant} seed {seed}: train {len(data['u8'])} examples ({len(train_days)} days), "
          f"test {len(test['u8']) if test else 0}", flush=True)
    t0 = time.time()
    for ep in range(EPOCHS):
        tot, n = 0.0, 0
        for u8, fl, hr, tg, env, grid in batches(data, torch.randperm(len(data["u8"]))):
            t_step = time.perf_counter()
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(net(N.assemble(u8, fl, hr, static, kpp_ds, env, grid)), tg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if SHARE < 1:
                torch.cuda.synchronize()
                time.sleep((time.perf_counter() - t_step) * (1 / SHARE - 1))
            tot += float(loss.detach()) * len(u8)
            n += len(u8)
        print(f"  epoch {ep + 1:>2}  train {tot / n:.5f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"state": net.state_dict(), "base": BASE, "kpp_ds": kpp_ds, "static": static_np, "extras": extras,
                "trained_on": train_days, "epochs": EPOCHS, "seed": seed}, out)
    print("  saved", out, flush=True)
    if test is None:
        return None
    res = test_scores(net, test, static, kpp_ds)
    print("  test Brier " + "  ".join(f"{L}:{res['se'][N.LEADS.index(L)] / max(res['n'][N.LEADS.index(L)], 1):.4f}"
                                     for L in SHOW), flush=True)
    return res


def compare():
    rows = {}
    for f in sorted(RUNS.glob("*.json")):
        r = json.loads(f.read_text())
        a = rows.setdefault((r["variant"], r["seed"]), {"se": np.zeros(len(N.LEADS)), "n": np.zeros(len(N.LEADS)), "folds": set()})
        a["se"] += r["se"]
        a["n"] += r["n"]
        a["folds"].add(r["fold"])
    full = {k: v for k, v in rows.items() if len(v["folds"]) == 4}
    if not full:
        print("no variant has all 4 folds yet")
        return
    variants = sorted({v for v, _ in full}, key=lambda v: (v != "base", v))
    print("Brier of the chance inside the test area, all 4 held-out blocks (lower is better).")
    print("Per variant: mean over seeds, and in brackets the change vs base in % (negative = better).\n")
    print(f"{'variant':<22}{'seeds':>6}" + "".join(f"{L:>16}" for L in SHOW))
    base = None
    for v in variants:
        seeds = [s for vv, s in full if vv == v]
        b = np.mean([full[(v, s)]["se"] / full[(v, s)]["n"] for s in seeds], axis=0)
        spread = np.ptp([full[(v, s)]["se"] / full[(v, s)]["n"] for s in seeds], axis=0) if len(seeds) > 1 else None
        if v == "base":
            base = b
        cells = []
        for L in SHOW:
            i = N.LEADS.index(L)
            c = f"{b[i]:.4f}"
            if base is not None and v != "base":
                c += f" ({100 * (b[i] / base[i] - 1):+.1f})"
            cells.append(f"{c:>16}")
        print(f"{v:<22}{len(seeds):>6}" + "".join(cells))
        if spread is not None:
            print(f"{'  seed spread':<28}" + "".join(f"{spread[N.LEADS.index(L)]:>16.4f}" for L in SHOW))


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d
    variant, seed = opt("--variant", "base"), int(opt("--seed", "0"))
    days = sorted(p.stem for p in NET.glob("*.npz"))
    if "--compare" in args:
        compare()
    elif "--all" in args:
        RUNS.mkdir(parents=True, exist_ok=True)
        train(variant, days, [], N.MODEL_FILE if variant == "base" else RUNS / f"{variant}_all.pt", seed)
    else:
        RUNS.mkdir(parents=True, exist_ok=True)
        k = int(opt("--fold", "0"))
        folds = E.day_folds(days)
        res = train(variant, [d for d in days if folds[d] != k], [d for d in days if folds[d] == k],
                    RUNS / f"{variant}_s{seed}_fold{k}.pt", seed)
        (RUNS / f"{variant}_s{seed}_fold{k}.json").write_text(json.dumps({"variant": variant, "seed": seed, "fold": k, **res}))
