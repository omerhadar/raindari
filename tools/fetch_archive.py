"""Download past IMS radar frames (IMS keeps ~4 months) for testing the forecast.

    python tools/fetch_archive.py 2026-12-02 2026-12-06 ...   whole days
    python tools/fetch_archive.py --scan 2026-08-01 2026-12-06 one frame per hour; prints the days with rain

Frames go to archive/ims/ (kept; the server's cache cleaner doesn't touch it).
"""
import concurrent.futures as cf
import datetime as dt
import pathlib
import sys
import time

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "archive" / "ims"
URL = "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{}_0.png"


RAINY_BYTES = 15_000  # frames with echoes are larger than empty ones (same rule as evaluate.cases)
client = httpx.Client(timeout=30, headers={"User-Agent": "rain-nowcast-dev/0.1"})


def fetch(stamps: list[str]) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)

    def get(s):
        f = OUT / f"{s}.png"
        if f.exists():
            return "have"
        for attempt in range(6):  # the site sometimes drops connections: back off and retry
            try:
                r = client.get(URL.format(s))
                break
            except httpx.TransportError:
                time.sleep(5 * 2 ** attempt)
        else:
            return "error"  # not saved: a later run tries again
        time.sleep(0.2)
        if r.status_code != 200:
            return "missing"
        f.write_bytes(r.content)
        return "new"

    with cf.ThreadPoolExecutor(3) as ex:  # gentle on the IMS site
        return list(ex.map(get, stamps))


def main(days: list[str]):
    stamps = []
    for d in days:
        t = dt.datetime.fromisoformat(d)
        stamps += [(t + dt.timedelta(minutes=5 * i)).strftime("%Y%m%d%H%M") for i in range(288)]
    res = fetch(stamps)
    print({k: res.count(k) for k in set(res)})


def scan(start: str, end: str):
    """Hourly frames between two dates; days with at least 2 rainy hours are printed."""
    t, t1 = dt.datetime.fromisoformat(start), dt.datetime.fromisoformat(end) + dt.timedelta(days=1)
    stamps = []
    while t < t1:
        stamps.append(t.strftime("%Y%m%d%H%M"))
        t += dt.timedelta(hours=1)
    res = fetch(stamps)
    print({k: res.count(k) for k in set(res)}, file=sys.stderr)
    hours = {}
    for s in stamps:
        f = OUT / f"{s}.png"
        if f.exists() and f.stat().st_size > RAINY_BYTES:
            hours[s[:8]] = hours.get(s[:8], 0) + 1
    days = sorted(d for d, n in hours.items() if n >= 2)
    print(" ".join(f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--scan"]:
        scan(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:])
