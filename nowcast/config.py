"""Forecast settings shared by the per-position service and the shared IMS engine."""
import numpy as np

from .radar import NO_ECHO

RAIN_DBZ = 20.0  # ~0.65 mm/h
SCORE_RADIUS_KM = 120.0
PAST_MIN = 60  # radar history shown on the map
MOTION_MIN = 30  # motion is averaged over this much radar history
HINDCAST_MIN = 60  # self-test lead times up to this
MINUTES = 60  # forecast length after the real current time, in 1-minute steps
MAX_AGE = 30  # radar older than this is treated as this old (the page warns)
MAP_KM = 530  # map frames cover about this many km around the position
MAP_DBZ_STEP = 2.0  # display rounding; keeps the PNGs small, invisible on the map


def map_field(g: np.ndarray) -> np.ndarray:
    """Rounded for display: weak echoes dropped, dBZ in MAP_DBZ_STEP steps."""
    return np.where(g < -10, NO_ECHO, np.round(g / MAP_DBZ_STEP) * MAP_DBZ_STEP)


def finite_or_none(x: float):
    return None if x is None or x != x else float(x)  # NaN is not valid JSON
