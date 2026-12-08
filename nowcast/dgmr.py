"""DeepMind's DGMR generator (Ravuri et al., Nature 2021) in PyTorch, for fine-tuning on IMS radar.

The released model (CC BY 4.0, gs://dm-nowcasting-example-data/tfhub_snapshots/256x256) is a
TensorFlow 1 graph with only the generator. This is the same network, layer by layer, read off
that graph (research/dgmr_export.py saves the weights it uses; research/dgmr_port.py checks this module
against TensorFlow's own output):

- context: the last 4 frames (mm/h, ~1 km), each folded 2 x 2 into 4 channels at 128 x 128,
  go through 4 downsampling D blocks; at each scale the 4 frames' features are stacked and
  mixed by a 3 x 3 conv -> the starting states of 4 ConvGRUs (64/32/16/8 px).
- latent: z (512 = 8 x 8 x 8) through a small conv net with one attention layer -> 8 x 8 x 768,
  the same input to the coarsest ConvGRU at every step.
- sampler: for each of 18 steps (+5 .. +90 min), coarse to fine, a ConvGRU step, a conv, a
  residual G block and an upsampling G block, whose output is the next ConvGRU's input. Batch
  norms use fixed statistics per lead time, scaled and shifted from z[:, :256].
- the 48-channel 128 x 128 result -> 4 channels -> unfolded to 256 x 256 mm/h.

Weights are the EMA weights already divided by their spectral norm. Fine-tuning keeps the batch
norm statistics fixed (eval-mode) and does not re-apply spectral norm.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STEPS = 18  # +5 .. +90 minutes
CONTEXT = 4
Z_DIM = 512
Z_COND = 256  # batch norms are conditioned on z[:, :256]
EPS = 1e-4


def _conv(cin, cout, k, bias=True):
    return nn.Conv2d(cin, cout, k, padding=k // 2, bias=bias)


def _up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class DBlock(nn.Module):
    def __init__(self, cin, cout, first=False):
        super().__init__()
        self.first = first
        self.conv0, self.conv1, self.conv_sc = _conv(cin, cout, 3), _conv(cout, cout, 3), _conv(cin, cout, 1)

    def forward(self, x):
        h = x if self.first else F.relu(x)
        h = self.conv1(F.relu(self.conv0(h)))
        return F.avg_pool2d(h, 2) + F.avg_pool2d(self.conv_sc(x), 2)


class CondBN(nn.Module):
    """Fixed per-lead statistics; scale 1 + z W_s and offset z W_o."""

    def __init__(self, c):
        super().__init__()
        self.scale = nn.Linear(Z_COND, c, bias=False)
        self.offset = nn.Linear(Z_COND, c, bias=False)
        self.register_buffer("mean", torch.zeros(STEPS, c))
        self.register_buffer("var", torch.ones(STEPS, c))

    def forward(self, x, zc):  # x (B*T, C, H, W) batch-major, zc (B, Z_COND)
        b = zc.shape[0]
        t = x.shape[0] // b
        x = x.view(b, t, *x.shape[1:])
        s = (1 + self.scale(zc))[:, None, :, None, None] * torch.rsqrt(self.var[:t] + EPS)[None, :, :, None, None]
        o = self.offset(zc)[:, None, :, None, None] - self.mean[:t][None, :, :, None, None] * s
        return (x * s + o).flatten(0, 1)


class GBlock(nn.Module):
    def __init__(self, cin, cout, up=False):
        super().__init__()
        self.up = up
        self.bn0, self.bn1 = CondBN(cin), CondBN(cin)
        self.conv0, self.conv1 = _conv(cin, cin, 3), _conv(cin, cout, 3)
        self.conv_sc = _conv(cin, cout, 1) if up else None

    def forward(self, x, zc):
        h = F.relu(self.bn0(x, zc))
        if self.up:
            h = _up(h)
        h = self.conv1(F.relu(self.bn1(self.conv0(h), zc)))
        return h + (self.conv_sc(_up(x)) if self.up else x)


class ConvGRU(nn.Module):
    def __init__(self, cin, ch):
        super().__init__()
        self.conv_r, self.conv_u, self.conv_c = (_conv(cin + ch, ch, 3) for _ in range(3))

    def forward(self, x, h):
        xh = torch.cat([x, h], 1)
        r, u = torch.sigmoid(self.conv_r(xh)), torch.sigmoid(self.conv_u(xh))
        c = F.relu(self.conv_c(torch.cat([x, r * h], 1)))
        return u * h + (1 - u) * c


class LBlock(nn.Module):
    """Latent-stack residual block: the shortcut keeps the input and adds 1x1-conv channels."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv0, self.conv1, self.conv_sc = _conv(cin, cout, 3), _conv(cout, cout, 3), _conv(cin, cout - cin, 1)

    def forward(self, x):
        h = self.conv1(F.relu(self.conv0(F.relu(x))))
        return h + torch.cat([x, self.conv_sc(x)], 1)


class Attention(nn.Module):
    def __init__(self, c, ck):
        super().__init__()
        self.q, self.k, self.v = (_conv(c, ck, 1, bias=False) for _ in range(3))
        self.out = _conv(ck, c, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.q(x), self.k(x).flatten(2), self.v(x).flatten(2)
        a = torch.softmax(torch.einsum("bcix,bcl->bixl", q, k), -1)
        o = torch.einsum("bixl,bcl->bcix", a, v)
        return self.gamma * self.out(o) + x


class Generator(nn.Module):
    LEVELS = [(768, 384), (384, 192), (192, 96), (96, 48)]  # (ConvGRU input, state), coarse to fine

    def __init__(self):
        super().__init__()
        self.d = nn.ModuleList([DBlock(4, 48, first=True), DBlock(48, 96), DBlock(96, 192), DBlock(192, 384)])
        self.t = nn.ModuleList([_conv(CONTEXT * c, c, 3) for c in (48, 96, 192, 384)])
        self.z0 = _conv(8, 8, 3)
        self.lb = nn.ModuleList([LBlock(8, 24), LBlock(24, 48), LBlock(48, 192), LBlock(192, 768)])
        self.att = Attention(192, 48)
        self.gru = nn.ModuleList([ConvGRU(i, s) for i, s in self.LEVELS])
        self.hh = nn.ModuleList([_conv(s, 2 * s, 3) for _, s in self.LEVELS])
        self.gres = nn.ModuleList([GBlock(2 * s, 2 * s) for _, s in self.LEVELS])
        self.gup = nn.ModuleList([GBlock(2 * s, s, up=True) for _, s in self.LEVELS])
        self.bn_scale = nn.Parameter(torch.ones(48))
        self.bn_offset = nn.Parameter(torch.zeros(48))
        self.register_buffer("bn_mean", torch.zeros(STEPS, 48))
        self.register_buffer("bn_var", torch.ones(STEPS, 48))
        self.to_rgb = _conv(48, 4, 1)

    def context(self, frames):
        """frames (B, 4, 256, 256) mm/h, oldest first -> ConvGRU starting states, fine to coarse."""
        b = frames.shape[0]
        x = F.pixel_unshuffle(frames.reshape(b * CONTEXT, 1, *frames.shape[2:]), 2)
        out = []
        for d, t in zip(self.d, self.t):
            x = d(x)
            out.append(F.relu(t(x.reshape(b, CONTEXT * x.shape[1], *x.shape[2:]))))
        return out

    def latent(self, z):
        """z (B, 512) for a 256 x 256 input, or a grid (B, H/32, W/32, 8) for any size (z_grid)."""
        if z.dim() == 2:
            z = z.view(-1, 8, 8, 8)
        x = self.z0(z.permute(0, 3, 1, 2))
        for i, blk in enumerate(self.lb):
            if i == 3:
                x = self.att(x)
            x = blk(x)
        return x  # (B, 768, H/32, W/32)

    def forward(self, frames, z, steps: int = STEPS):
        """frames (B, 4, H, W) mm/h, H and W multiples of 32; z from z_grid (or (B, 512) for 256 x 256)
        -> (B, steps, H, W) mm/h for +5 .. +5*steps min."""
        b = frames.shape[0]
        states = self.context(frames)[::-1]  # coarse to fine
        zc = z.reshape(b, -1)[:, :Z_COND]  # batch norms: the first 256 values of z, as in the released model
        x = self.latent(z)[:, None].expand(b, steps, -1, -1, -1).flatten(0, 1)
        for lv in range(4):
            h = states[lv]
            xs = x.view(b, steps, *x.shape[1:])
            hs = []
            for k in range(steps):
                h = self.gru[lv](xs[:, k], h)
                hs.append(h)
            y = self.hh[lv](torch.stack(hs, 1).flatten(0, 1))
            x = self.gup[lv](self.gres[lv](y, zc), zc)
        x = x.view(b, steps, *x.shape[1:])
        s = self.bn_scale[None, None, :, None, None] * torch.rsqrt(self.bn_var[:steps] + EPS)[None, :, :, None, None]
        x = x * s + (self.bn_offset[None, None, :, None, None] - self.bn_mean[:steps][None, :, :, None, None] * s)
        x = self.to_rgb(F.relu(x.flatten(0, 1)))
        return F.pixel_shuffle(x, 2).view(b, steps, *frames.shape[2:])


def z_grid(b: int, h: int, w: int, device=None, generator=None):
    """Random latent for b forecasts of an h x w input: (b, h/32, w/32, 8), standard normal. For 256 x 256
    this is the released model's z (B, 512) reshaped."""
    return torch.randn(b, h // 32, w // 32, 8, device=device, generator=generator)


def _w(a):
    a = torch.from_numpy(np.ascontiguousarray(a))
    return a.permute(3, 2, 0, 1) if a.dim() == 4 else a


def load_tf(path) -> Generator:
    """A Generator with the weights research/dgmr_export.py saved from DeepMind's snapshot."""
    W = np.load(path)
    g = Generator()
    sd = {}

    def conv(mod, tf_name, bias=True):
        sd[mod + ".weight"] = _w(W[tf_name + "/w"])
        if bias:
            sd[mod + ".bias"] = _w(W[tf_name + "/b"])

    def block(i):
        return "" if i == 0 else f"_{i}"

    for i in range(4):
        conv(f"d.{i}.conv0", f"CondEncoder/DBlock{block(i)}/conv0_wrapper/conv0")
        conv(f"d.{i}.conv1", f"CondEncoder/DBlock{block(i)}/conv1_wrapper/conv1")
        conv(f"d.{i}.conv_sc", f"CondEncoder/DBlock{block(i)}/conv_sc_wrapper/conv_sc")
        conv(f"t.{i}", f"CondEncoder/hh_temp_{i}_wrapper/hh_temp_{i}")
    conv("z0", "mini_conv_net/sn_wrapper/conv_2d")
    for i in range(4):
        p = f"mini_conv_net/mini_conv_block{block(i)}"
        conv(f"lb.{i}.conv0", p + "/sn_wrapper/conv_2d")
        conv(f"lb.{i}.conv1", p + "/sn_wrapper_1/conv_2d")
        conv(f"lb.{i}.conv_sc", p + "/sn_wrapper_2/conv_2d")
    for name, k in (("q", ""), ("k", "_1"), ("v", "_2"), ("out", "_3")):
        conv(f"att.{name}", f"mini_conv_net/mini_attention/sn_wrapper{k}/conv_2d", bias=False)
    sd["att.gamma"] = torch.tensor(W["mini_conv_net/miniattn_gamma"])
    for lv in range(4):
        for gate in "ruc":
            conv(f"gru.{lv}.conv_{gate}", f"g_gru_{lv}/conv_{gate}_wrapper/conv_{gate}")
        conv(f"hh.{lv}", f"hh_g_{lv}_wrapper/hh_g_{lv}")
        for mod, gi in ((f"gres.{lv}", 3 * lv), (f"gup.{lv}", 3 * lv + 2)):
            p = f"GBlock{block(gi)}"
            conv(f"{mod}.conv0", p + "/conv0_wrapper/conv0")
            conv(f"{mod}.conv1", p + "/conv1_wrapper/conv1")
            if mod.startswith("gup"):
                conv(f"{mod}.conv_sc", p + "/conv_sc_wrapper/conv_sc")
            for bn, tf_bn in (("bn0", "BatchNorm"), ("bn1", "BatchNorm_1")):
                q = f"{p}/{tf_bn}"
                sd[f"{mod}.{bn}.scale.weight"] = _w(W[q + "/scale_wrapper/scale/w"]).T
                sd[f"{mod}.{bn}.offset.weight"] = _w(W[q + "/offset_wrapper/offset/w"]).T
                sd[f"{mod}.{bn}.mean"] = _w(W[q + "/accumulated_mean"]).reshape(STEPS, -1)
                sd[f"{mod}.{bn}.var"] = _w(W[q + "/accumulated_var"]).reshape(STEPS, -1)
    sd["bn_scale"] = _w(W["BatchNorm/scale"]).reshape(-1)
    sd["bn_offset"] = _w(W["BatchNorm/offset"]).reshape(-1)
    sd["bn_mean"] = _w(W["BatchNorm/accumulated_mean"]).reshape(STEPS, -1)
    sd["bn_var"] = _w(W["BatchNorm/accumulated_var"]).reshape(STEPS, -1)
    conv("to_rgb", "conv_to_rgb_wrapper/conv_to_rgb")
    g.load_state_dict(sd, strict=True)
    return g
