r"""Export DeepMind's DGMR generator (TF1 hub snapshot) to numpy, for the PyTorch port in nowcast/dgmr.py.

    .venv-dgmr\Scripts\python research/dgmr_export.py

The snapshot keeps raw weights and spectral-norm power-iteration vectors; the graph divides each
weight by its largest singular value before use. Here the graph is run once and the weights it
actually uses (EMA, already normalised) are saved, with one test forecast (fixed inputs and z) so
the port can be checked against TensorFlow's own output:
-> archive/dgmr/dgmr_256.npz  (weights by variable name, minus "Generator/" and "/ema_0.9999")
-> archive/dgmr/dgmr_check.npz  (z, frames, output and a few intermediate tensors)
"""
from __future__ import annotations

import os
import pathlib

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIR = ROOT / "archive" / "dgmr"
MODEL = DIR / "model" / "256x256"
G = "Generator_3/"
CHECK = ["CondEncoder/Relu", "CondEncoder/Relu_1", "CondEncoder/Relu_2", "CondEncoder/Relu_3",
         "mini_conv_net/mini_conv_block_3_1/add", "rnn/g_gru_0/add", "GBlock_2/add", "GBlock_11/add",
         "conv_to_rgb_wrapper_1/conv_to_rgb/BiasAdd"]


def var_of(by, name, want=("/w/ema_0.9999",), depth=12):
    """The variable a weight tensor is computed from (walks up the graph)."""
    todo, seen = [(name, 0)], set()
    while todo:
        n, d = todo.pop(0)
        n = n.split(":")[0].lstrip("^")
        if n in seen or d > depth:
            continue
        seen.add(n)
        node = by[n]
        if node.op == "VarHandleOp" and any(n.endswith(w) for w in want):
            return n
        todo += [(i, d + 1) for i in node.input]
    raise KeyError(name)


def main():
    tf.compat.v1.disable_eager_execution()
    sess = tf.compat.v1.Session()
    mg = tf.compat.v1.saved_model.loader.load(sess, [], str(MODEL))
    g = sess.graph
    by = {n.name: n for n in mg.graph_def.node}
    weights = {}  # tensor name -> variable
    for n in mg.graph_def.node:
        if n.name.startswith(G) and n.op in ("Conv2D", "MatMul") and n.input[1].startswith("Identity"):
            weights[n.input[1]] = var_of(by, n.input[1])
    sig = mg.signature_def["default"]
    rng = np.random.default_rng(0)
    frames = np.zeros((2, 4, 256, 256, 1), np.float32)
    zin = np.load(DIR / "in_fold3.npz")["x"][:2].astype(np.float32)  # two real cases
    frames[..., 0] = np.maximum(zin, 0)
    z = rng.standard_normal((2, 512)).astype(np.float32)
    feed = {sig.inputs["z"].name: z, sig.inputs["labels$onehot"].name: np.ones((2, 1), np.float32),
            sig.inputs["labels$cond_frames"].name: frames}
    fetch = {k + ":0": k + ":0" for k in weights}
    fetch["out"] = sig.outputs["default"].name
    for c in CHECK:
        fetch[c] = G + c + ":0"
    res = sess.run(fetch, feed)
    out = {}
    for t, v in weights.items():
        out[v.replace("Generator/", "").replace("/ema_0.9999", "")] = res[t + ":0"]
    handles = [n for n in mg.graph_def.node if n.op == "VarHandleOp" and n.name.startswith("Generator/")
               and "/u0" not in n.name]
    names = {n.name for n in handles}
    reads = {n.name: tf.raw_ops.ReadVariableOp(resource=g.get_tensor_by_name(n.name + ":0"), dtype=n.attr["dtype"].type)
             for n in handles}
    vals = sess.run(reads)
    for n, v in vals.items():
        key = n.replace("Generator/", "").replace("/ema_0.9999", "")
        if key in out:
            continue
        # the EMA copy where there is one (what the graph uses), else the variable itself (BN statistics)
        if n.endswith("/ema_0.9999") or (n + "/ema_0.9999") not in names:
            out[key] = np.asarray(v)
    np.savez(DIR / "dgmr_256.npz", **out)
    np.savez(DIR / "dgmr_check.npz", z=z, frames=frames, out=res["out"],
             **{c.replace("/", "__"): res[c] for c in CHECK})
    print(len(out), "arrays;", sum(v.size for v in out.values()), "values; output", res["out"].shape)


if __name__ == "__main__":
    main()
