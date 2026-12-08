"""Check the PyTorch DGMR (nowcast/dgmr.py) against DeepMind's TensorFlow output and save it.

    python research/dgmr_port.py      (after research/dgmr_export.py)

-> archive/dgmr/dgmr_256.pt (state dict)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nowcast import dgmr as D  # noqa: E402

DIR = ROOT / "archive" / "dgmr"


def main():
    g = D.load_tf(DIR / "dgmr_256.npz").eval()
    c = np.load(DIR / "dgmr_check.npz")
    frames = torch.from_numpy(c["frames"][..., 0])
    z = torch.from_numpy(c["z"])
    with torch.no_grad():
        ctx = g.context(frames)
        lat = g.latent(z)
        out = g(frames, z)
    nchw = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2)
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-9))
    for i in range(4):
        print(f"context {i}: rel. max error {rel(ctx[i], nchw(c[f'CondEncoder__Relu' + ('' if i == 0 else f'_{i}')])):.2e}")
    print(f"latent:    rel. max error {rel(lat, nchw(c['mini_conv_net__mini_conv_block_3_1__add'])):.2e}")
    ref = torch.from_numpy(c["out"][:, 4:, ..., 0])
    print(f"output:    rel. max error {rel(out, ref):.2e}, mean abs {float((out - ref).abs().mean()):.2e} mm/h "
          f"(mean rain {float(ref.mean()):.3f} mm/h)")
    torch.save(g.state_dict(), DIR / "dgmr_256.pt")
    print("saved", DIR / "dgmr_256.pt", sum(p.numel() for p in g.parameters()), "parameters")


if __name__ == "__main__":
    main()
