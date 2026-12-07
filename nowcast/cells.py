"""Rain cells: find them in each radar frame, follow them from frame to frame, describe their life.

Radar sees rain, not cloud, so a cell is a connected patch of rain (>= RAIN_DBZ) on a ~1 km
grid. Each new frame's cells are matched to the previous frame's cells moved 5 minutes
along the motion field: the biggest overlap carries the track on, other overlaps are
merges (several old cells into one) or splits (one old cell into several). Per cell this
gives its age, how its area and peak strength changed over the last 10-30 minutes, recent
merges/splits, its shape, and a stage: new, growing, mature or decaying.

Used by tools/build_cells.py (training data); layers() turns the cells into network input.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import RAIN_DBZ
from .radar import NO_ECHO

CDS = 2  # cell grid = radar grid / CDS (about 1 km)
MIN_PX = 4  # smallest cell, in cell-grid pixels (~4 km2)
CORE_DBZ = 35.0
STEP_MIN = 5
HIST_MIN = 30
MAX_GAP_MIN = 20  # follow cells across a missing frame or few; longer gaps start over
NEW_MIN = 10  # a cell this young that did not come from outside the radar is "new"
GROW = 0.15  # log area change over 15 min that counts as growing / decaying
GROW_DBZ = 3.0  # or peak change in dBZ
STAGES = ("new", "growing", "mature", "decaying")

LAYERS = ("log_area", "peak", "age", "growth10", "growth30", "dpeak10", "dpeak30",
          "merged", "split", "new", "entering")
N_LAYERS = len(LAYERS)


@dataclass
class Track:
    id: int
    born: float  # minutes
    entering: bool  # first seen at the edge of the radar's view (came in, did not form)
    hist: list = field(default_factory=list)  # (t, area_km2, peak_dbz, mean_dbz)
    last_merge: float = -1e9
    last_split: float = -1e9


@dataclass
class Cell:
    label: int
    track: Track
    area_km2: float
    peak: float
    mean: float
    core: float  # share of the cell at >= CORE_DBZ
    cx: float  # centroid, radar-grid pixels
    cy: float
    elong: float  # 0 round .. 1 a line
    angle: float  # orientation of the long axis, radians
    feats: dict = field(default_factory=dict)


def _cell_grid(dbz: np.ndarray) -> np.ndarray:
    d = np.nan_to_num(dbz, nan=NO_ECHO)
    h, w = d.shape
    return cv2.resize(d, (w // CDS, h // CDS), interpolation=cv2.INTER_AREA)


class Tracker:
    def __init__(self, footprint: np.ndarray, km_per_px: float):
        """footprint: radar-grid (H, W) array, > 0.5 where the radar can see."""
        h, w = footprint.shape
        fp = cv2.resize(footprint.astype(np.float32), (w // CDS, h // CDS), interpolation=cv2.INTER_AREA) > 0.99
        # "edge": within ~5 km of where the radar can't see
        self.edge = cv2.dilate((~fp).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        self.km2 = (km_per_px * CDS) ** 2
        self.prev_labels: np.ndarray | None = None
        self.prev_cells: dict[int, Cell] = {}
        self.prev_t: float | None = None
        self.next_id = 1
        self.labels: np.ndarray | None = None
        self.cells: list[Cell] = []

    def _new_track(self, t: float, entering: bool) -> Track:
        tr = Track(self.next_id, t, entering)
        self.next_id += 1
        return tr

    def step(self, t_min: float, dbz: np.ndarray, flow_min: np.ndarray) -> list[Cell]:
        """t_min: time in minutes; dbz: radar-grid dBZ; flow_min: radar-grid motion (px/min, H x W x 2)."""
        d = _cell_grid(dbz)
        rain = (d >= RAIN_DBZ).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(rain, connectivity=8)
        small = np.where(stats[:, cv2.CC_STAT_AREA] < MIN_PX)[0]
        keep = np.ones(n, bool)
        keep[0] = False
        keep[small] = False
        remap_ids = np.zeros(n, np.int32)
        remap_ids[keep] = np.arange(1, keep.sum() + 1)
        lab = remap_ids[lab]
        n = int(keep.sum())

        # previous labels moved forward one step along the motion
        gap = None if self.prev_t is None else t_min - self.prev_t
        shifted = None
        if self.prev_labels is not None and 0 < gap <= MAX_GAP_MIN:
            h, w = lab.shape
            fl = cv2.resize(flow_min, (w, h), interpolation=cv2.INTER_AREA) * gap / CDS
            xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            shifted = cv2.remap(self.prev_labels, xs - fl[..., 0], ys - fl[..., 1], cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # overlaps (current cell, previous cell) -> pixels
        ov: dict[tuple[int, int], int] = {}
        if shifted is not None and n:
            both = (lab > 0) & (shifted > 0)
            if both.any():
                m = int(shifted.max()) + 1
                keys, counts = np.unique(lab[both].astype(np.int64) * m + shifted[both], return_counts=True)
                ov = {(int(k // m), int(k % m)): int(c) for k, c in zip(keys, counts)}
        areas = np.bincount(lab.ravel(), minlength=n + 1)
        prev_areas = {k: c.area_km2 / self.km2 for k, c in self.prev_cells.items()}
        links = [(i, j, c) for (i, j), c in ov.items()
                 if j in self.prev_cells and (c >= 0.1 * areas[i] or c >= 0.3 * prev_areas[j])]
        parents: dict[int, list[tuple[int, int]]] = {}
        children: dict[int, list[tuple[int, int]]] = {}
        for i, j, c in links:
            parents.setdefault(i, []).append((c, j))
            children.setdefault(j, []).append((c, i))
        main_child = {j: max(ch)[1] for j, ch in children.items()}

        dl = d.ravel()
        idx = np.argsort(lab.ravel(), kind="stable")
        bounds = np.searchsorted(lab.ravel()[idx], np.arange(n + 2))
        cells = []
        for i in range(1, n + 1):
            pix = idx[bounds[i]:bounds[i + 1]]
            vals = dl[pix]
            yy, xx = np.divmod(pix, lab.shape[1])
            # shape from second moments
            if len(pix) > 2:
                cov = np.cov(np.stack([xx, yy]).astype(np.float64))
                ev, evec = np.linalg.eigh(cov)
                elong = float(1 - math.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9)))
                angle = float(math.atan2(evec[1, 1], evec[0, 1]))
            else:
                elong, angle = 0.0, 0.0
            ps = parents.get(i, [])
            if ps:
                c_main, j_main = max(ps)
                pt = self.prev_cells[j_main].track
                if main_child.get(j_main) == i:
                    tr = pt
                else:  # a piece that split off: new track, but it inherits the parent's past
                    tr = self._new_track(pt.born, pt.entering)
                    tr.hist = list(pt.hist)
                    tr.last_merge = pt.last_merge
                    tr.last_split = t_min
                    pt.last_split = t_min
                if len(ps) > 1:
                    tr.last_merge = t_min
            else:
                tr = self._new_track(t_min, bool(self.edge[yy, xx].any()) or shifted is None)
            if any(len(children.get(j, [])) > 1 for _, j in ps):
                tr.last_split = t_min
            cell = Cell(i, tr, len(pix) * self.km2, float(vals.max()), float(vals.mean()),
                        float((vals >= CORE_DBZ).mean()), (xx.mean() + 0.5) * CDS - 0.5, (yy.mean() + 0.5) * CDS - 0.5,
                        elong, angle)
            tr.hist = [h for h in tr.hist if h[0] >= t_min - HIST_MIN] + [(t_min, cell.area_km2, cell.peak, cell.mean)]
            cell.feats = features(cell, t_min)
            cells.append(cell)
        self.prev_labels, self.prev_t = lab.astype(np.int32), t_min
        self.prev_cells = {c.label: c for c in cells}
        self.labels, self.cells = lab, cells
        return cells

    def layers(self, out_shape: tuple[int, int]) -> np.ndarray:
        """Network input layers (N_LAYERS, h, w): each cell's features painted over its area,
        averaged onto a grid of out_shape (0 where there is no cell)."""
        h, w = self.labels.shape
        table = np.zeros((len(self.cells) + 1, N_LAYERS), np.float32)
        for c in self.cells:
            f = c.feats
            table[c.label] = [
                math.log10(c.area_km2) / 3, (c.peak - RAIN_DBZ) / 30, min(f["age"], 120) / 60,
                np.clip(f["growth10"], -2, 2), np.clip(f["growth30"], -2, 2),
                np.clip(f["dpeak10"] / 10, -2, 2), np.clip(f["dpeak30"] / 10, -2, 2),
                math.exp(-f["since_merge"] / 15), math.exp(-f["since_split"] / 15),
                float(f["stage"] == "new"), float(c.track.entering),
            ]
        painted = table[self.labels]  # (h, w, N_LAYERS)
        oh, ow = out_shape
        small = cv2.resize(painted, (ow, oh), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(small.reshape(oh, ow, N_LAYERS).transpose(2, 0, 1))


def _then(hist: list, t: float, minutes: int):
    """The history entry closest to `minutes` before t (within 5 min), or None."""
    best = None
    for h in hist:
        dtm = abs((t - h[0]) - minutes)
        if dtm <= STEP_MIN / 2 + 1e-6 and (best is None or dtm < best[0]):
            best = (dtm, h)
    if best is None:
        old = [h for h in hist if t - h[0] >= minutes - STEP_MIN]
        if old:
            best = (0, old[0])
    return None if best is None else best[1]


def features(cell: Cell, t: float) -> dict:
    tr = cell.track
    f = {"age": t - tr.born, "since_merge": min(t - tr.last_merge, 60), "since_split": min(t - tr.last_split, 60)}
    for m in (10, 15, 20, 30):
        h = _then(tr.hist, t, m)
        f[f"growth{m}"] = 0.0 if h is None else math.log(cell.area_km2 / h[1])
        f[f"dpeak{m}"] = 0.0 if h is None else cell.peak - h[2]
    if f["age"] <= NEW_MIN and not tr.entering:
        f["stage"] = "new"
    elif f["growth15"] > GROW or f["dpeak15"] > GROW_DBZ:
        f["stage"] = "growing"
    elif f["growth15"] < -GROW or f["dpeak15"] < -GROW_DBZ:
        f["stage"] = "decaying"
    else:
        f["stage"] = "mature"
    return f
