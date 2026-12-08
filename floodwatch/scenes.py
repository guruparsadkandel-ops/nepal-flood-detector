"""Finds usable image dates for an area and downloads them, with a local cache in data/<area>/.

If an area's bbox changes in config, its cached files no longer fit, so the folder is cleared.
"""
import io
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio

from .copernicus import EVALSCRIPT_FULL, EVALSCRIPT_SCL, S1

# Sentinel-2 scene classes (SCL) that mean "can't see the ground"
CLOUD_CLASSES = (3, 8, 9, 10)  # cloud shadow, cloud medium, cloud high, thin cirrus
MIN_COVERAGE = 0.9  # need at least 90% of the area actually imaged that day


def _d(s):
    return date.fromisoformat(s)


def area_dir(area_id, bbox, data_dir):
    """data/<area>/, wiped if it was filled for a different bbox."""
    folder = Path(data_dir) / area_id
    meta = folder / "bbox.json"
    if folder.exists():
        old = json.loads(meta.read_text()) if meta.exists() else None
        if old is not None and [round(v, 6) for v in old] != [round(v, 6) for v in bbox]:
            shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(bbox))
    return folder


# ---------------- optical ----------------

def scan(client, area_id, bbox, date_from, date_to, data_dir):
    """Cloud % over the whole box for every Sentinel-2 pass between date_from and date_to.

    Uses cheap 60 m SCL downloads, cached in data/<area>/scan.json.
    Returns list of {"date", "cloud_pct", "coverage_pct", "usable"} sorted by date.
    """
    folder = area_dir(area_id, bbox, data_dir)
    cache_file = folder / "scan.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    out = []
    for d in client.list_dates(bbox, date_from, date_to):
        if d not in cache:
            tif = client.download(bbox, d, EVALSCRIPT_SCL, res_m=60.0)
            with rasterio.open(io.BytesIO(tif)) as src:
                scl = src.read(1)
                mask = src.read(2) > 0
            coverage = float(mask.mean())
            cloud = float(np.isin(scl[mask], CLOUD_CLASSES).mean()) if mask.any() else 1.0
            cache[d] = {"cloud_pct": round(cloud * 100, 1), "coverage_pct": round(coverage * 100, 1)}
            cache_file.write_text(json.dumps(cache, indent=2, sort_keys=True))
        c = cache[d]
        out.append({"date": d, **c, "usable": c["coverage_pct"] >= MIN_COVERAGE * 100})
    return out


def pick_pair(client, area_id, bbox, event_date, data_dir,
              days_before=60, days_after=60, max_cloud_before=20.0, max_cloud_after=40.0):
    """Latest clear image before the event and first clear one after it (damage mode).

    Returns (before_date, after_date, scan_rows). Either date may be None if nothing clear exists.
    """
    ev = _d(event_date)
    rows = scan(client, area_id, bbox,
                (ev - timedelta(days=days_before)).isoformat(),
                (ev + timedelta(days=days_after)).isoformat(), data_dir)
    before = [r for r in rows if _d(r["date"]) < ev and r["usable"] and r["cloud_pct"] <= max_cloud_before]
    after = [r for r in rows if _d(r["date"]) > ev and r["usable"] and r["cloud_pct"] <= max_cloud_after]
    b = before[-1]["date"] if before else None
    a = after[0]["date"] if after else None
    return b, a, rows


def clear_dates(client, area_id, bbox, date_from, date_to, data_dir, max_cloud=20.0):
    """Passes in the range that are fully imaged and at most max_cloud % cloudy over the whole box.

    Lake watch uses a high max_cloud (e.g. 80) and then judges each lake on its own, because
    a lake can be clear while the mountains around it are under cloud.
    """
    rows = scan(client, area_id, bbox, date_from, date_to, data_dir)
    return [r["date"] for r in rows if r["usable"] and r["cloud_pct"] <= max_cloud], rows


def get_image(client, area_id, bbox, d, data_dir):
    """Full 10 m, 6-band Sentinel-2 image for one date. Cached as data/<area>/<date>.tif."""
    path = area_dir(area_id, bbox, data_dir) / f"{d}.tif"
    if not path.exists():
        path.write_bytes(client.download(bbox, d, EVALSCRIPT_FULL, res_m=10.0))
    return path


# ---------------- radar ----------------

def radar_dates(client, bbox, date_from, date_to):
    return client.list_dates(bbox, date_from, date_to, collection=S1)


def get_radar(client, area_id, bbox, d, data_dir):
    """10 m Sentinel-1 image (VV, VH, shadowMask, dataMask) for one date. Cached as data/<area>/s1_<date>.tif."""
    path = area_dir(area_id, bbox, data_dir) / f"s1_{d}.tif"
    if not path.exists():
        path.write_bytes(client.download_s1(bbox, d, res_m=10.0))
    return path
