"""The detector: green vegetation (before) that became bare / mud / water (after).

Input images are 6-band GeoTIFFs: B02, B03, B04, B08, SCL, dataMask.
SCL = 255 means "no scene classification available" (e.g. files exported by hand);
then only the brightness cloud rule is used.
"""
import math

import numpy as np
import rasterio

NDVI_BEFORE_MIN = 0.5   # was clearly vegetated
NDVI_AFTER_MAX = 0.25   # now bare soil / mud / water
CLOUD_B02 = 0.2         # very bright in blue = cloud (backup rule)
CLOUD_BUFFER_PX = 6     # ~60 m safety margin around clouds
CLOUD_CLASSES = (3, 8, 9, 10)
MIN_BLOB_HA = 5.0       # automatic runs: flood debris is one big strip; harvest and haze are small scattered patches
SNOW_CLASS = 11


def load(path):
    with rasterio.open(path) as src:
        bands = src.read().astype("float32")
        profile = src.profile
        transform = src.transform
    return {
        "B02": bands[0], "B03": bands[1], "B04": bands[2], "B08": bands[3],
        "SCL": bands[4].astype("int16"), "valid": bands[5] > 0,
        "profile": profile, "transform": transform,
    }


def ndvi(img):
    return (img["B08"] - img["B04"]) / (img["B08"] + img["B04"] + 1e-6)


def dilate(mask, r):
    """Square dilation by r pixels, no wrap-around at the edges."""
    if r <= 0:
        return mask
    out = mask.copy()
    for axis in (0, 1):
        src = out.copy()
        n = src.shape[axis]
        for k in range(1, r + 1):
            if axis == 0:
                out[k:, :] |= src[:n - k, :]
                out[:n - k, :] |= src[k:, :]
            else:
                out[:, k:] |= src[:, :n - k]
                out[:, :n - k] |= src[:, k:]
    return out


def blocked(img):
    """Pixels where we can't see the ground on this date (cloud, cloud shadow, snow, no data).

    With Sentinel-2's own scene classes (SCL) available, those decide. The "bright in blue =
    cloud" backup rule (B02 > 0.2) is only used for files without SCL, because fresh flood
    debris, bare rock and milky water are bright in blue too and would be wrongly hidden.
    """
    if (img["SCL"] != 255).any():
        return np.isin(img["SCL"], CLOUD_CLASSES) | (img["SCL"] == SNOW_CLASS) | ~img["valid"]
    return (img["B02"] > CLOUD_B02) | ~img["valid"]


def pixel_area_m2(transform, height):
    """Ground area of one pixel for a lon/lat grid (uses the image's centre latitude)."""
    dx, dy = abs(transform.a), abs(transform.e)
    lat_c = transform.f - dy * height / 2
    return (dx * 111320 * math.cos(math.radians(lat_c))) * (dy * 110574)


def run(before_path, after_path):
    b, a = load(before_path), load(after_path)
    if b["B04"].shape != a["B04"].shape:
        raise ValueError(f"Images differ in size: {b['B04'].shape} vs {a['B04'].shape}")

    hidden = dilate(blocked(b) | blocked(a), CLOUD_BUFFER_PX)
    change = (ndvi(b) > NDVI_BEFORE_MIN) & (ndvi(a) < NDVI_AFTER_MAX) & ~hidden

    h, w = change.shape
    px_m2 = pixel_area_m2(b["transform"], h)
    stats = {
        "pixels_changed": int(change.sum()),
        "pixel_area_m2": round(px_m2, 1),
        "area_km2": round(float(change.sum()) * px_m2 / 1e6, 3),
        "hidden_pct": round(float(hidden.mean()) * 100, 1),
        "image_px": [w, h],
    }
    return change, hidden, b, a, stats


def persistent_change(ref_path, after1_path, after2_path, min_blob_ha=MIN_BLOB_HA):
    """For automatic runs: green in the reference image, bare in BOTH later images, visible in all
    three, and part of a connected patch of at least min_blob_ha. One hazy or foggy image can't
    fake damage this way, and scattered harvested fields are too small to count.

    Returns (change mask, hidden mask, ref image, latest image, stats)."""
    from scipy import ndimage
    r, a1, a2 = load(ref_path), load(after1_path), load(after2_path)
    if not (r["B04"].shape == a1["B04"].shape == a2["B04"].shape):
        raise ValueError("Images differ in size")
    hidden = dilate(blocked(r) | blocked(a1) | blocked(a2), CLOUD_BUFFER_PX)
    raw = (ndvi(r) > NDVI_BEFORE_MIN) & (ndvi(a1) < NDVI_AFTER_MAX) & (ndvi(a2) < NDVI_AFTER_MAX) & ~hidden
    h, w = raw.shape
    px_m2 = pixel_area_m2(r["transform"], h)
    lab, n = ndimage.label(raw)
    keep = np.zeros_like(raw)
    if n:
        sizes = ndimage.sum(raw, lab, range(1, n + 1)) * px_m2 / 1e4
        big = [i + 1 for i, s in enumerate(sizes) if s >= min_blob_ha]
        keep = np.isin(lab, big)
    stats = {
        "pixels_changed": int(keep.sum()),
        "pixel_area_m2": round(px_m2, 1),
        "area_km2": round(float(keep.sum()) * px_m2 / 1e6, 3),
        "scattered_km2_ignored": round(float((raw & ~keep).sum()) * px_m2 / 1e6, 3),
        "patches": int(len(np.unique(lab[keep])) - (0 if keep.all() else 0)) if keep.any() else 0,
        "hidden_pct": round(float(hidden.mean()) * 100, 1),
        "image_px": [w, h],
    }
    return keep, hidden, r, a2, stats
