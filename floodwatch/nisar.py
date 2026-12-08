"""NISAR (NASA-ISRO) L-band radar, free from NASA Earthdata.

A second, independent radar next to Sentinel-1: different satellite, different wavelength
(L-band, ~24 cm vs Sentinel-1's ~5.5 cm), different orbit. If both see the same new dark
water, it is far more likely to be a real lake.

Data: Level-2 GCOV product (geocoded, terrain-corrected backscatter, gamma0 linear power).
Each pass is one HDF5 file of ~5 GB. We never download it: we open it over HTTPS and read
only the small window over the watch box, then resample it onto the same 10 m grid as the
Sentinel images and cache it as data/<area>/nisar_<date>.tif - in the same 4-band layout as
the Sentinel-1 files (co-pol, cross-pol, shadow, valid), so the lake code treats it the same.

Needs a free NASA Earthdata account: EARTHDATA_USERNAME / EARTHDATA_PASSWORD in .env.
Public data starts 17 June 2026.
"""
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from .copernicus import size_for

SHORT_NAME = os.getenv("NISAR_SHORT_NAME", "NISAR_L2_GCOV_PROVISIONAL_V1")
GRID = "/science/LSAR/GCOV/grids/frequencyA"
CO_POL = ("HHHH", "VVVV")       # whichever the frame has
CROSS_POL = ("HVHV", "VHVH")
PAD_M = 300                     # read a little extra around the box before resampling


class NisarUnavailable(RuntimeError):
    pass


def login():
    """Log in to NASA Earthdata. Uses EARTHDATA_USERNAME / EARTHDATA_PASSWORD (or EARTHDATA_TOKEN)
    from the environment, else a ~/.netrc. Raises NisarUnavailable if neither is set up."""
    try:
        import earthaccess
    except ImportError as e:
        raise NisarUnavailable("earthaccess not installed (pip install -r requirements.txt)") from e
    has_env = (os.getenv("EARTHDATA_USERNAME") and os.getenv("EARTHDATA_PASSWORD")) or os.getenv("EARTHDATA_TOKEN")
    has_netrc = any((Path.home() / n).exists() for n in (".netrc", "_netrc"))
    if not has_env and not has_netrc:
        raise NisarUnavailable("no NASA Earthdata login - add EARTHDATA_USERNAME and EARTHDATA_PASSWORD to .env "
                               "(free account: https://urs.earthdata.nasa.gov/users/new), or use --no-nisar")
    try:
        auth = earthaccess.login(strategy="environment" if has_env else "netrc")
    except Exception as e:
        raise NisarUnavailable(f"Earthdata login failed: {str(e)[:200]}") from e
    if not auth or not getattr(auth, "authenticated", True):
        raise NisarUnavailable("Earthdata login failed: check EARTHDATA_USERNAME / EARTHDATA_PASSWORD in .env")
    return auth


def find(bbox, date_from, date_to):
    """{date: [h5 URLs]} for every NISAR GCOV pass over bbox in the period."""
    import earthaccess
    results = earthaccess.search_data(
        short_name=SHORT_NAME,
        bounding_box=tuple(bbox),
        temporal=(date_from, date_to),
    )
    by_date = defaultdict(list)
    for g in results:
        try:
            start = g["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"][:10]
        except (KeyError, TypeError):
            continue
        links = [l for l in g.data_links() if l.split("?")[0].endswith(".h5")]
        by_date[start].extend(links)
    return dict(sorted(by_date.items()))


def _open_https(urls):
    import earthaccess
    return earthaccess.open(urls, show_progress=False)


def _read_window(h5file, bbox):
    """Read co-pol / cross-pol over bbox from one opened GCOV file.

    Returns (co, cross, src_transform, src_crs) or None if the frame doesn't cover the box."""
    import h5py
    with h5py.File(h5file, "r") as f:
        if GRID not in f:
            return None
        g = f[GRID]
        co_name = next((n for n in CO_POL if n in g), None)
        if co_name is None:
            return None
        cross_name = next((n for n in CROSS_POL if n in g), None)
        epsg = int(np.asarray(g["projection"][()]).ravel()[0])
        x = g["xCoordinates"][:]
        y = g["yCoordinates"][:]
        xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox, densify_pts=21)
        xmin, ymin, xmax, ymax = xmin - PAD_M, ymin - PAD_M, xmax + PAD_M, ymax + PAD_M
        cols = np.nonzero((x >= xmin) & (x <= xmax))[0]
        rows = np.nonzero((y >= ymin) & (y <= ymax))[0]
        if cols.size < 2 or rows.size < 2:
            return None
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        co = g[co_name][r0:r1, c0:c1].astype("float32")
        cross = g[cross_name][r0:r1, c0:c1].astype("float32") if cross_name else np.full_like(co, np.nan)
        dx = float(x[1] - x[0])
        dy = float(y[1] - y[0])
        # coordinates are pixel centres
        transform = Affine(dx, 0, float(x[c0]) - dx / 2, 0, dy, float(y[r0]) - dy / 2)
        return co, cross, transform, f"EPSG:{epsg}"


def get(area_id, bbox, d, urls, data_dir, opener=None):
    """Cached 10 m NISAR image for one date on the watch-box grid, or None if no frame covers it."""
    from .scenes import area_dir
    folder = area_dir(area_id, bbox, data_dir)
    path = folder / f"nisar_{d}.tif"
    none_marker = folder / f"nisar_{d}.none"
    if path.exists():
        return path
    if none_marker.exists():          # checked before: no frame covers the box on this date
        return None
    w, h = size_for(bbox, 10.0)
    dst_transform = from_bounds(*bbox, w, h)
    co_out = np.full((h, w), np.nan, "float32")
    cross_out = np.full((h, w), np.nan, "float32")
    files = (opener or _open_https)(urls)
    covered = False
    for fobj in files:
        try:
            win = _read_window(fobj, bbox)
        finally:
            close = getattr(fobj, "close", None)
            if close:
                close()
        if win is None:
            continue
        co, cross, src_t, src_crs = win
        for src, out in ((co, co_out), (cross, cross_out)):
            tmp = np.full((h, w), np.nan, "float32")
            reproject(source=src, destination=tmp, src_transform=src_t, src_crs=src_crs,
                      dst_transform=dst_transform, dst_crs="EPSG:4326",
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            fill = np.isnan(out) & np.isfinite(tmp)
            out[fill] = tmp[fill]
        covered = True
    if not covered or not np.isfinite(co_out).any():
        none_marker.write_text("no NISAR data over the box on this date")
        return None
    valid = (np.isfinite(co_out) & (co_out > 0)).astype("float32")
    shadow = np.zeros((h, w), "float32")   # GCOV is terrain-corrected; no-data areas end up invalid
    profile = {"driver": "GTiff", "width": w, "height": h, "count": 4, "dtype": "float32",
               "crs": "EPSG:4326", "transform": dst_transform, "compress": "deflate"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.stack([np.nan_to_num(co_out, nan=0.0), np.nan_to_num(cross_out, nan=0.0), shadow, valid]))
    return path
