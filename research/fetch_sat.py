"""Hourly satellite infrared (cloud-top temperature) images from the IMS website.

    python research/fetch_sat.py [day ...]      every hour of the rainy days in archive/net (+ the 2 hours before)

IMS publishes one EUMETSAT infrared picture of the Middle East per hour (600x600 JPEG,
coastlines drawn on it, brighter = colder cloud top). The file names carry Israel local
time, like the radar archive; each picture appears on the site about 20 minutes after
its time. Saved as archive/sat/{stamp}.jpeg; files already there are skipped.
"""
from __future__ import annotations

import datetime as dt
import sys
import time

import httpx

import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent / "tools"))  # shared helpers (evaluate.py, ...)

import evaluate as E  # noqa: E402 (also puts the project on sys.path)
from nowcast.radar import USER_AGENT

URL = "https://ims.gov.il/sites/default/files/ims_data/map_images/satellite/satellite_{}_MIDDLE-EAST_IR.jpeg"
OUT = E.ROOT / "archive" / "sat"


def stamps(day: str) -> list[str]:
    d0 = dt.datetime.strptime(day, "%Y%m%d")
    return [(d0 + dt.timedelta(hours=h)).strftime("%Y%m%d%H00") for h in range(-2, 24)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = sys.argv[1:] or sorted(p.stem for p in (E.ROOT / "archive" / "net").glob("*.npz"))
    todo = sorted({s for d in days for s in stamps(d)} - {p.stem for p in OUT.glob("*.jpeg")})
    missing = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as c:
        for i, s in enumerate(todo):
            r = c.get(URL.format(s))
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/jpeg"):
                (OUT / f"{s}.jpeg").write_bytes(r.content)
            else:
                missing.append(s)
            if i % 50 == 49:
                print(f"{i + 1}/{len(todo)}", flush=True)
            time.sleep(0.3)  # be gentle with the IMS site
    have = len(list(OUT.glob("*.jpeg")))
    print(f"{have} pictures in {OUT}; missing {len(missing)}: {' '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
