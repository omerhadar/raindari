"""Fit the point chance model on archive/points.npz (from collect.py) and test it.

    python tools/fit_chance.py          compare variants (each day predicted by a model fitted on the other days)
    python tools/fit_chance.py --save   fit the chosen variant on all days -> nowcast/data/chance_model.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

import evaluate as E  # noqa: F401 (puts the project on sys.path)
from nowcast import chance

D = np.load(E.ROOT / "archive" / "points.npz")
data, names = D["data"], list(D["names"])
col = {n: i for i, n in enumerate(names)}
LEAD, OBS, DAY = data[:, col["lead"]], data[:, col["obs"]], data[:, col["day"]]
FEAT = data[:, [col[f] for f in chance.FEATURES]]
NR = len(chance.RADII_KM)

VARIANTS = {  # columns of chance.design(): 0 = constant, 1..NR = log fractions, then dbz, trend
    "f10 only": [0, 1 + chance.RADII_KM.index(10)],
    "all distances": list(range(0, 1 + NR)),
    "+ intensity": list(range(0, 2 + NR)),
    "+ intensity + trend": list(range(0, 3 + NR)),
}


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 30) -> np.ndarray:
    """Logistic regression by Newton steps (IRLS) with a little ridge."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


_net_days = sorted(p.stem for p in (E.ROOT / "archive" / "net").glob("*.npz"))  # same blocks as train_net.py
FOLD = np.vectorize(E.day_folds(_net_days or [str(int(d)) for d in np.unique(DAY)]).get)(DAY.astype(int).astype(str))


def crossval(cols: list[int]) -> np.ndarray:
    """Each block of days (evaluate.day_folds, same as the network's) predicted by a model fitted on the others."""
    X = chance.design(FEAT)[:, cols]
    pred = np.zeros(len(OBS))
    for lead in np.unique(LEAD):
        for d in np.unique(FOLD):
            tr = (LEAD == lead) & (FOLD != d)
            te = (LEAD == lead) & (FOLD == d)
            w = fit_logistic(X[tr], OBS[tr])
            pred[te] = 1 / (1 + np.exp(-(X[te] @ w)))
    return pred


def headline(p, o, thr):
    say = p >= thr
    h, m, f = (say & o).sum(), (~say & o).sum(), (say & ~o).sum()
    return h / max(1, h + m + f), h / max(1, h + m), f / max(1, h + f)


def compare():
    o = OBS.astype(bool)
    preds = {n: crossval(c) for n, c in VARIANTS.items()}
    if "net" in col and np.isfinite(data[LEAD > 0, col["net"]]).all():
        net = data[:, col["net"]].copy()
        net[LEAD == 0] = preds[list(VARIANTS)[-1]][LEAD == 0]  # the network starts at 5 min
        preds["network"] = net
    show = [0, 10, 20, 30, 45, 60, 75, 90]
    print("Brier score at points (lower is better; 'always base rate' = knowing only how often it rains)")
    print(f"{'lead':>5}{'base rate':>11}" + "".join(f"{n:>22}" for n in preds))
    for L in show:
        s = LEAD == L
        clim = OBS[s].mean() * (1 - OBS[s].mean())
        print(f"{L:>5}{clim:>11.4f}" + "".join(f"{((p[s] - OBS[s]) ** 2).mean():>22.4f}" for p in preds.values()))
    best = preds[list(preds)[-1]]
    print(f"\nHeadline ('rain' when chance >= threshold) with '{list(preds)[-1]}': CSI / POD / FAR")
    for L in show:
        s = LEAD == L
        cells = []
        for thr in (0.2, 0.3, 0.4, 0.5):
            c, pod, far = headline(best[s], o[s], thr)
            cells.append(f"{thr:.1f}: {c:.2f}/{pod:.2f}/{far:.2f}")
        print(f"{L:>5}  " + "   ".join(cells))
    print("\nReliability at 30 and 60 min (said chance -> how often it rained)")
    for L in (30, 60):
        s = LEAD == L
        bins = np.digitize(best[s], [0.05, 0.1, 0.2, 0.3, 0.5, 0.7])
        print(f"{L:>4} min: " + "  ".join(f"{best[s][bins == b].mean():.2f}->{OBS[s][bins == b].mean():.2f}"
                                          f"(n={int((bins == b).sum())})" for b in range(7) if (bins == b).any()))


def save(variant: str):
    cols = VARIANTS[variant]
    X = chance.design(FEAT)
    leads = sorted(np.unique(LEAD))
    coef = []
    for L in leads:
        s = LEAD == L
        w = np.zeros(X.shape[1])
        w[cols] = fit_logistic(X[s][:, cols], OBS[s])
        coef.append(w.round(5).tolist())
    chance.MODEL_FILE.write_text(json.dumps({
        "variant": variant, "features": chance.FEATURES, "leads": [int(x) for x in leads], "coef": coef,
        "trained_on": sorted({str(int(d)) for d in DAY}), "rows": int(len(OBS))}, indent=1))
    print("saved", chance.MODEL_FILE)


if __name__ == "__main__":
    if "--save" in sys.argv:
        save(sys.argv[sys.argv.index("--save") + 1] if len(sys.argv) > sys.argv.index("--save") + 1
             else list(VARIANTS)[-1])
    else:
        compare()
