"""Satellite infrared (cloud-top temperature) from the IMS website, on the network grid.

IMS publishes one EUMETSAT infrared picture of the Middle East per hour: a 600x600 grey
JPEG (brighter = colder, higher cloud top) with coastlines drawn on it, named by Israel
local time and online about 20 minutes after that time. The picture has no map
coordinates; PIXEL below was fitted by matching the coastline drawn on it to the land/sea
mask of nowcast/data/terrain.npz (median error under 1 picture pixel, ~3 km): the picture
is a Mercator map, pixel = PIXEL @ [lon (rad), ln(tan(pi/4 + lat/2)), 1].
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

URL = "https://ims.gov.il/sites/default/files/ims_data/map_images/satellite/satellite_{}_MIDDLE-EAST_IR.jpeg"
PIXEL = np.array([[1728.0544982665247, 1.5830116813982613, -606.2265173331477],
                  [2.871048409820802, -1393.2508532258662, 1226.6795156774951]])
LATENCY_MIN = 30  # use a picture only this long after its time (it appears ~20 min after)
MAX_AGE_MIN = 120  # older than this: treated as missing
LINES = pathlib.Path(__file__).resolve().parent / "data" / "sat_lines.npy"  # drawn coastline pixels
N_LAYERS = 4  # brightness, change over the hour before, age of the picture, have-a-picture
_lines = None


def clean(img: np.ndarray) -> np.ndarray:
    """Grey picture (600x600 uint8) with the drawn coastlines painted over from around them."""
    global _lines
    if _lines is None:
        _lines = cv2.dilate(np.load(LINES).astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, _lines, 2, cv2.INPAINT_TELEA)


def sampler(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Picture pixel coordinates (map_x, map_y for cv2.remap) of each lat/lon."""
    u = np.radians(lon)
    v = np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    x = PIXEL[0, 0] * u + PIXEL[0, 1] * v + PIXEL[0, 2]
    y = PIXEL[1, 0] * u + PIXEL[1, 1] * v + PIXEL[1, 2]
    return x.astype(np.float32), y.astype(np.float32)


def decode(jpeg: bytes) -> np.ndarray:
    """IMS IR JPEG -> cleaned grey picture (float32)."""
    return clean(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)).astype(np.float32)


def to_grid(pic: np.ndarray, mx: np.ndarray, my: np.ndarray, shift=(0.0, 0.0)) -> np.ndarray:
    """Cleaned picture -> brightness (float, 0..255) at the grid given by sampler(), with the
    clouds moved by shift = (dx, dy) grid pixels (sampled from the wider picture, so the
    edges stay real clouds)."""
    sx, sy = shift
    gx = (mx[:, -1] - mx[:, 0]).mean() / (mx.shape[1] - 1), (mx[-1] - mx[0]).mean() / (mx.shape[0] - 1)
    gy = (my[:, -1] - my[:, 0]).mean() / (my.shape[1] - 1), (my[-1] - my[0]).mean() / (my.shape[0] - 1)
    return cv2.remap(pic, mx - sx * gx[0] - sy * gx[1], my - sx * gy[0] - sy * gy[1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
