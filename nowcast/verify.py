"""Scores for comparing a predicted radar field with the observed one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Score:
    hits: int
    misses: int
    false_alarms: int

    @property
    def csi(self) -> float:  # critical success index: hits / (hits + misses + false alarms)
        d = self.hits + self.misses + self.false_alarms
        return self.hits / d if d else float("nan")

    @property
    def pod(self) -> float:  # probability of detection
        d = self.hits + self.misses
        return self.hits / d if d else float("nan")

    @property
    def far(self) -> float:  # false alarm ratio
        d = self.hits + self.false_alarms
        return self.false_alarms / d if d else float("nan")


def score(pred: np.ndarray, obs: np.ndarray, threshold: float, mask: np.ndarray | None = None) -> Score:
    valid = ~np.isnan(pred) & ~np.isnan(obs)
    if mask is not None:
        valid &= mask
    p, o = (pred >= threshold) & valid, (obs >= threshold) & valid
    return Score(int((p & o).sum()), int((~p & o & valid).sum()), int((p & ~o & valid).sum()))


def rain_rate(dbz: np.ndarray) -> np.ndarray:
    """Marshall-Palmer Z = 200 R^1.6 -> mm/h."""
    return (10 ** (np.asarray(dbz, dtype=np.float64) / 10) / 200) ** (1 / 1.6)
