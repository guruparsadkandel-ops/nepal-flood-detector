"""Compare the damage detector with an official map (e.g. Copernicus EMS rapid mapping).

The official GeoJSON holds three feature collections (as exported from an EMS grading package):
  observedEventA   - the mapped flood / debris / landslide area
  areaOfInterestA  - where the official team looked
  notAnalysedA     - parts they could not analyse (optional)

Only pixels inside the official area of interest, outside "not analysed", and visible to us on
both dates are compared.
"""
import json

import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy import ndimage

from . import detect


def _mask(features, shape, transform):
    geoms = [(f["geometry"], 1) for f in features if f.get("geometry")]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterize(geoms, out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)


def compare(before_path, after_path, official_geojson):
    g = json.loads(open(official_geojson, encoding="utf-8").read())
    change, hidden, b, a, stats = detect.run(before_path, after_path)
    with rasterio.open(before_path) as src:
        shape, tr = (src.height, src.width), src.transform
    official = _mask(g["observedEventA"]["features"], shape, tr)
    aoi = _mask(g["areaOfInterestA"]["features"], shape, tr)
    notan = _mask(g.get("notAnalysedA", {"features": []})["features"], shape, tr)
    zone = aoi & ~notan & ~hidden
    px = stats["pixel_area_m2"] / 1e6
    o, m = official & zone, change & zone
    tp = int((o & m).sum())
    green_before = detect.ndvi(b) > detect.NDVI_BEFORE_MIN
    near = ndimage.binary_dilation(o, iterations=2)
    res = {
        "official_km2": round(float(o.sum()) * px, 2),
        "detected_km2": round(float(m.sum()) * px, 2),
        "both_km2": round(tp * px, 2),
        "precision_pct": round(100 * tp / max(int(m.sum()), 1), 1),
        "recall_pct": round(100 * tp / max(int(o.sum()), 1), 1),
        "f1": round(2 * tp / max(2 * tp + int((m & ~o).sum()) + int((o & ~m).sum()), 1), 2),
        "precision_within_20m_pct": round(100 * float((m & near).sum()) / max(int(m.sum()), 1), 1),
        "official_green_before_km2": round(float((o & green_before).sum()) * px, 2),
        "recall_on_green_before_pct": round(100 * float((o & green_before & m).sum())
                                            / max(int((o & green_before).sum()), 1), 1),
        "official_hidden_by_cloud_pct": round(100 * float((official & aoi & ~notan & hidden).sum())
                                              / max(int((official & aoi & ~notan).sum()), 1), 1),
    }
    return res, (change, hidden, a, official, aoi & ~notan)


def overlay_png(change, hidden, after, official, zone, path):
    """green = both, red = only us, blue = only the official map, yellow line = official outline."""
    from . import report
    from PIL import Image
    rgb = report.true_color(after, 2.6).astype(float)
    m = change & zone
    for mask, col, k in ((m & official, (40, 190, 90), 0.7), (m & ~official, (230, 40, 50), 0.7),
                         (official & ~m & ~hidden & zone, (60, 130, 255), 0.55)):
        rgb[mask] = rgb[mask] * (1 - k) + np.array(col) * k
    edge = ndimage.binary_dilation(official & ~ndimage.binary_erosion(official))
    rgb[edge] = (255, 235, 60)
    rows, cols = np.nonzero(zone)
    if rows.size:
        r0, r1 = max(rows.min() - 20, 0), min(rows.max() + 20, zone.shape[0])
        c0, c1 = max(cols.min() - 20, 0), min(cols.max() + 20, zone.shape[1])
        rgb = rgb[r0:r1, c0:c1]
    Image.fromarray(rgb.astype("uint8")).save(path)
