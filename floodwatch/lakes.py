"""Upstream lake watch: the "before the flood" part.

1. Inventory: finds every lake in the watch box from the optical images (open water seen on
   at least 2 dates, at least 0.3 ha, not long and thin like a river).
2. For each lake and each date, from both satellites:
     optical (Sentinel-2): water = NDWI > 0.2 or scene class "water"
     radar   (Sentinel-1): water = very dark (VV below -18 dB after light smoothing)
   A date counts for a lake only if the lake itself is visible (90%+ of the lake free of
   cloud, shadow and snow/ice). Cloud elsewhere in the box doesn't matter.
3. Radar looks at the valley from several orbits at different angles, and steep slopes hide a
   different part of each lake from each angle. So radar passes are only ever compared with
   earlier passes from the SAME orbit ("track": passes 12 days apart).
4. Baseline per lake, satellite and track = median water in the first BASELINE_DAYS of the period.
5. Alert when a lake grows GROWTH_ALERT_PCT and GROWTH_MIN_HA over its baseline (radar: on 2
   passes in a row of the same track), or a new lake appears (baseline near zero).
   Radar only judges lakes of RADAR_MIN_LAKE_HA or more; smaller ones are optical-only.
6. If most lakes "grow" on the same pass, that's the season or the sensor, not a lake about to
   burst: those alerts are dropped and reported as "regional change".
7. Radar also flags new dark water outside the known lakes that wasn't dark on any baseline
   pass (e.g. a river dammed during the monsoon). WATCH on first sighting (noting if both
   radars saw it that day); ALERT when it is seen again on a later day, by either radar.
   One sighting = WATCH, two = ALERT. Places Sentinel-2 saw as snow on most clear dates of the
   period are ignored, because wet snow is as dark as water to radar.
"""
from datetime import date

import numpy as np
from scipy import ndimage

from . import detect

# optical water
NDWI_WATER = 0.2
WATER_CLASS = 6
SHADOW_CLASSES = (2, 3)       # terrain shadow, cloud shadow: never water
CLOUD_CLASSES = (8, 9, 10)    # cloud medium, cloud high, thin cirrus
SNOW_CLASS = 11               # snow or ice (a frozen lake is hidden, not empty)
# radar water (calm water is very dark; L-band land is darker than C-band land, so its limit is lower)
RADAR_WATER_DB = -18.0        # Sentinel-1, C-band, VV
NISAR_WATER_BELOW_MEDIAN_DB = 11.5   # NISAR: water = this much darker than the image's typical land.
                                     # (Sentinel-1's fixed -18 dB is ~11.5 dB below its typical land here;
                                     # NISAR land brightness differs with terrain, so a fixed number fails.)
NISAR_WATER_DB = "relative"
RADAR_SENSORS = ("radar", "nisar")
# lakes
MIN_LAKE_PX = 30              # 0.3 ha at 10 m
MIN_ONCE_PX = 100             # 1 ha: big enough to trust from a single date
MIN_COMPACTNESS = 0.08        # area / (longest side)^2 ; rivers are far below this
ZONE_BUFFER_PX = 3            # ~30 m around a lake's largest extent
MIN_VISIBLE = 0.9
# baseline and alerts
BASELINE_DAYS = 30
MIN_BASELINE_OBS = 2
GROWTH_ALERT_PCT = 25.0
GROWTH_MIN_HA = 0.5
NEW_LAKE_BASELINE_HA = 0.2    # a "lake" that was smaller than this at baseline counts as new
RADAR_NEW_WATER_HA = 1.0
CONFIRM_TOLERANCE_PX = 3      # ~30 m: two passes may outline the same lake slightly differently
CONFIRM_MIN_OVERLAP_PX = 10
REPEAT_SPOT_PX = 8            # ~80 m: a WATCH this close to an earlier one counts as the same spot   # at least 0.1 ha of the new sighting must touch the previous pass's dark water
CONFIRM = {"optical": 2, "radar": 2, "nisar": 2}   # passes in a row above the limit before an alert
RADAR_REPEAT_DAYS = 12        # Sentinel-1 returns to the same orbit (same viewing angle) every 12 days
REGIONAL_SHARE = 0.5
FRAGMENT_GAP_PX = 10          # ~100 m: a smaller "lake" this close to a bigger one is a piece of it
                              # (ice splits a freezing lake's open water into separate patches)
RADAR_MIN_LAKE_HA = 5.0       # radar at 10 m is too noisy (+-1 ha) to judge smaller lakes in steep terrain
RADAR_MIN_SEEN_SHARE = 0.5    # ...and only from an orbit that sees at least half the lake (rest is hidden by slopes)          # if this share of lakes "grow" on the same pass, it's season/sensor, not a lake


# ---------------- per-image water ----------------

def optical_water(img):
    """(water, hidden) masks for a Sentinel-2 image.

    With Sentinel-2's own scene classes available, hidden = cloud, cloud shadow, terrain shadow,
    snow/ice and no data. The "bright in blue = cloud" backup rule is NOT used here because milky
    glacial water and floating ice are bright in blue too.
    """
    has_scl = (img["SCL"] != 255).any()
    if has_scl:
        hidden = np.isin(img["SCL"], CLOUD_CLASSES + SHADOW_CLASSES + (SNOW_CLASS,)) | ~img["valid"]
    else:
        hidden = detect.blocked(img)
    ndwi = (img["B03"] - img["B08"]) / (img["B03"] + img["B08"] + 1e-6)
    water = ndwi > NDWI_WATER
    if has_scl:
        water |= img["SCL"] == WATER_CLASS
    return water & ~hidden, hidden


def load_radar(path):
    import rasterio
    with rasterio.open(path) as src:
        b = src.read().astype("float32")
        transform = src.transform
    vv = b[0]
    # dataMask can say "valid" where the swath has no real signal: VV comes through as 0 or NaN.
    # Zero is not "very dark water", it's "no data" - treat it as hidden.
    valid = (b[3] > 0) & np.isfinite(vv) & (vv > 0)
    return {"VV": vv, "VH": b[1], "shadow": b[2] > 0, "valid": valid, "transform": transform}


def radar_water(r, threshold_db=RADAR_WATER_DB):
    """(water, hidden, co_pol_db) masks for a radar image (Sentinel-1 or NISAR, same file layout).

    threshold_db: a fixed dB limit, or "relative" = NISAR_WATER_BELOW_MEDIAN_DB below the image median."""
    vv = np.where(r["valid"], np.maximum(r["VV"], 1e-6), np.nan)
    smooth = ndimage.uniform_filter(np.nan_to_num(vv, nan=1.0), size=3)
    vv_db = 10 * np.log10(np.maximum(smooth, 1e-6))
    hidden = r["shadow"] | ~r["valid"]
    if threshold_db == "relative":
        med = float(np.median(vv_db[~hidden])) if (~hidden).any() else 0.0
        threshold_db = med - NISAR_WATER_BELOW_MEDIAN_DB
    water = (vv_db < threshold_db) & ~hidden
    return water, hidden, vv_db


# ---------------- inventory ----------------

def inventory(optical_masks, px_m2, transform):
    """Find lakes from optical water. A lake must be seen as open water on 2+ dates, or on one
    date if it is at least MIN_ONCE_PX (1 ha) - high lakes are frozen or cloudy most of the time.
    Returns (lakes, label_image)."""
    count = None
    for water, _ in optical_masks:
        count = water.astype("int16") if count is None else count + water
    if count is None:
        return [], None
    lab, n = ndimage.label(count >= 1)
    lakes = []
    final = np.zeros_like(lab)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        seen = count[sl][comp]
        twice = comp & (count[sl] >= 2)
        if twice.sum() >= MIN_LAKE_PX:
            comp = twice              # trust the pixels seen more than once
        elif comp.sum() < MIN_ONCE_PX:
            continue
        px = int(comp.sum())
        rows, cols = np.nonzero(comp)
        h, w = rows.max() - rows.min() + 1, cols.max() - cols.min() + 1
        if px < MIN_LAKE_PX or px / max(h, w) ** 2 < MIN_COMPACTNESS:
            continue
        k = len(lakes) + 1
        final[sl][comp] = k
        r0, c0 = sl[0].start + rows.min(), sl[1].start + cols.min()
        cy, cx = r0 + h / 2, c0 + w / 2
        lakes.append({
            "id": k,
            "lat": round(transform.f + cy * transform.e, 5),
            "lon": round(transform.c + cx * transform.a, 5),
            "max_ha": round(px * px_m2 / 1e4, 2),
            "rows": [int(r0), int(r0 + h)], "cols": [int(c0), int(c0 + w)],
        })
    # biggest first, renumbered
    order = sorted(lakes, key=lambda l: -l["max_ha"])
    relabel = np.zeros_like(final)
    for new_id, l in enumerate(order, 1):
        relabel[final == l["id"]] = new_id
        l["id"] = new_id
    return order, relabel


def fragments(labels, lakes):
    """{lake id: id of the bigger lake it sits next to}, for inventory pieces within FRAGMENT_GAP_PX
    of a bigger lake. Such pieces never raise their own alerts: the bigger lake's growth covers them."""
    out = {}
    struct = np.ones((3, 3), bool)
    size = {l["id"]: l["max_ha"] for l in lakes}
    for l in lakes:
        near = ndimage.binary_dilation(labels == l["id"], structure=struct, iterations=FRAGMENT_GAP_PX)
        others = {int(v) for v in np.unique(labels[near]) if v and v != l["id"] and size.get(int(v), 0) > l["max_ha"]}
        if others:
            out[l["id"]] = max(others, key=lambda k: size[k])
    return out


def zones(labels, n):
    """Per lake: (zone, core). Water is counted in the zone (lake + ~30 m to catch growth);
    visibility is judged on the core (the lake's largest extent), so shadowed slopes around
    a lake don't make it "unreadable"."""
    struct = np.ones((2 * ZONE_BUFFER_PX + 1,) * 2, bool)
    out = {}
    for k in range(1, n + 1):
        core = labels == k
        out[k] = (ndimage.binary_dilation(core, structure=struct), core)
    return out


# ---------------- time series ----------------

def track_of(sensor, d):
    """Optical: one group. Radar: passes 12 days apart share an orbit, so they share a track.
    (Sentinel-1 and NISAR both repeat every 12 days; their tracks are kept apart.)"""
    if sensor not in RADAR_SENSORS:
        return ""
    prefix = "t" if sensor == "radar" else "n"
    return f"{prefix}{date.fromisoformat(d).toordinal() % RADAR_REPEAT_DAYS}"


def measure(obs, lake_zones, px_m2):
    """obs: list of (date, sensor, water, hidden). Returns rows per lake per observation."""
    rows = []
    for d, sensor, water, hidden in obs:
        for k, (z, core) in lake_zones.items():
            vis = 1 - float((hidden & core).sum()) / core.sum()
            rows.append({
                "date": d, "sensor": sensor, "track": track_of(sensor, d), "lake": k,
                "visible_pct": round(vis * 100, 1),
                "water_ha": round(float((water & z).sum()) * px_m2 / 1e4, 2),
                "usable": vis >= MIN_VISIBLE,
            })
    return rows


def judge(rows, period_start, lake_sizes=None, fragment_of=None):
    """Baselines and alerts per lake, sensor and track. Mutates rows; returns (baselines, alerts).

    lake_sizes: {lake id: max ha}. Radar never raises an alert for lakes under RADAR_MIN_LAKE_HA;
    their radar values are still recorded and charted ("radar: watch only").
    fragment_of: {lake id: bigger lake id} - pieces of a bigger lake raise no alerts of their own."""
    lake_sizes = lake_sizes or {}
    fragment_of = fragment_of or {}
    start = date.fromisoformat(period_start)
    baselines, alerts = {}, []
    keys = sorted({(r["lake"], r["sensor"], r.get("track", "")) for r in rows})
    for lake, sensor, track in keys:
        series = [r for r in rows if r["lake"] == lake and r["sensor"] == sensor and r.get("track", "") == track]
        usable = [r for r in series if r["usable"]]
        base = [r for r in usable if (date.fromisoformat(r["date"]) - start).days < BASELINE_DAYS]
        if len(base) < MIN_BASELINE_OBS:
            base = usable[:MIN_BASELINE_OBS] if len(usable) > MIN_BASELINE_OBS else []
        for r in series:
            r["role"] = "too cloudy" if not r["usable"] else ""
        if not base:
            for r in usable:
                r["role"] = "no baseline"
            continue
        b_ha = float(np.median([r["water_ha"] for r in base]))
        baselines[(lake, sensor, track)] = b_ha
        watch_only = sensor in RADAR_SENSORS and (lake_sizes.get(lake, 0) < RADAR_MIN_LAKE_HA
                                             or b_ha < RADAR_MIN_SEEN_SHARE * lake_sizes.get(lake, 0))
        base_dates = {r["date"] for r in base}
        streak = 0
        label = sensor if not track else f"{sensor} {track}"
        for r in usable:
            r["baseline_ha"] = round(b_ha, 2)
            if r["date"] in base_dates:
                r["role"] = "baseline"
                continue
            if lake in fragment_of:
                r["role"] = f"part of lake {fragment_of[lake]}"
                continue
            r["role"] = "radar: watch only (lake too small)" if watch_only else "checked"
            grow = r["water_ha"] - b_ha
            pct = 100 * grow / b_ha if b_ha > 0 else (100.0 if grow > 0 else 0.0)
            r["growth_pct"] = round(pct, 1)
            reason = None
            if b_ha < NEW_LAKE_BASELINE_HA and r["water_ha"] >= GROWTH_MIN_HA + b_ha:
                reason = f"new lake {r['water_ha']:.1f} ha ({label})"
            elif pct >= GROWTH_ALERT_PCT and grow >= GROWTH_MIN_HA:
                reason = f"lake {lake} up {pct:.0f}% ({b_ha:.1f} -> {r['water_ha']:.1f} ha, {label})"
            if watch_only:
                reason = None
            streak = streak + 1 if reason else 0
            r["above_limit"] = bool(reason)
            if reason and streak >= CONFIRM.get(sensor, 1):
                if CONFIRM.get(sensor, 1) > 1:
                    reason += f", {streak} passes in a row"
                r["alert"] = True
                r["reason"] = reason
                alerts.append(r)

    # regional filter: many lakes "growing" on the same pass = season / sensor, not a lake event
    lakes_seen = {}
    for r in rows:
        if r["usable"]:
            lakes_seen.setdefault((r["date"], r["sensor"]), set()).add(r["lake"])
    above = {}
    for r in rows:
        if r.get("above_limit"):
            above.setdefault((r["date"], r["sensor"]), set()).add(r["lake"])
    regional = {k for k, v in above.items()
                if len(v) >= 3 and len(v) >= REGIONAL_SHARE * len(lakes_seen.get(k, v))}
    kept = []
    for a in alerts:
        if (a["date"], a["sensor"]) in regional:
            a["alert"] = False
            a["role"] = "regional change"
            a["reason"] = a["reason"] + " - dropped: most lakes changed together (season/sensor)"
        else:
            kept.append(a)
    kept.sort(key=lambda r: r["date"])
    return baselines, kept


def snow_prone(optical_scl_valid, min_share=0.5, min_clear=2, buffer_px=3):
    """Pixels that Sentinel-2 classed as snow/ice on at least min_share of the dates it could see
    them (plus ~30 m). Wet snow is as dark as water to radar, so new radar darkness there is
    ignored. "Most of the time" matters: bright riverbed gravel is sometimes mis-classed as snow,
    and a barrier lake forms exactly there.

    optical_scl_valid: list of (SCL array, valid mask)."""
    snow = seen = None
    for scl, valid in optical_scl_valid:
        vis = ~np.isin(scl, CLOUD_CLASSES + (3,)) & valid
        s = (scl == SNOW_CLASS) & vis
        snow = s.astype("int16") if snow is None else snow + s
        seen = vis.astype("int16") if seen is None else seen + vis
    if snow is None:
        return None
    m = (seen >= min_clear) & (snow >= min_share * np.maximum(seen, 1))
    return ndimage.binary_dilation(m, iterations=buffer_px)


def radar_new_water(radar_obs, lake_zones, period_start, px_m2, confirm_days=RADAR_REPEAT_DAYS, exclude=None):
    """New dark water outside known lakes that wasn't dark on ANY baseline pass (from any orbit).

    First sighting       -> WATCH (look at it now; could also be smooth wet debris)
    Seen again on the next pass within confirm_days (any orbit) -> ALERT
    Returns (alerts, watches)."""
    if not radar_obs:
        return [], []
    start = date.fromisoformat(period_start)
    known = np.zeros(radar_obs[0][2].shape, bool)
    for z, _ in lake_zones.values():
        known |= z
    base = [o for o in radar_obs if (date.fromisoformat(o[0]) - start).days < BASELINE_DAYS]
    if not base:
        return [], []
    ever_base = np.zeros_like(known)
    for _, _, w, _ in base:
        ever_base |= w      # anything dark at baseline from any angle (river, shadows) is excluded
    if exclude is not None and exclude.shape == known.shape:
        ever_base |= exclude
    base_dates = {o[0] for o in base}

    def blobs(mask):
        lab, n = ndimage.label(mask)
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            comp = lab[sl] == i
            px = int(comp.sum())
            h, wd = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            ha = px * px_m2 / 1e4
            if ha >= RADAR_NEW_WATER_HA and px / max(h, wd) ** 2 >= MIN_COMPACTNESS:
                yield ha, sl, comp

    # Group passes by day. Sentinel-1 and NISAR can pass the same valley on the same day at a
    # similar time and angle, so a same-day match is noted but is NOT confirmation (both can see
    # the same smooth wet debris as dark). Confirmation = seen again on a LATER day.
    days = {}
    for d, sensor, w, hidden in radar_obs:
        if d in base_dates:
            continue
        days.setdefault(d, []).append((sensor, w & ~known & ~ever_base))
    alerts, watches, prev = [], [], None
    for d in sorted(days):
        near_prev = None
        if prev is not None and (date.fromisoformat(d) - date.fromisoformat(prev[0])).days <= confirm_days:
            near_prev = ndimage.binary_dilation(prev[1], iterations=CONFIRM_TOLERANCE_PX)
        day_union = np.zeros_like(known)
        for sensor, cand in days[d]:
            day_union |= cand
        for i, (sensor, cand) in enumerate(days[d]):
            others = [c for j, (_, c) in enumerate(days[d]) if j != i]
            others_near = ndimage.binary_dilation(np.logical_or.reduce(others), iterations=CONFIRM_TOLERANCE_PX) \
                if others else None
            for ha, sl, comp in blobs(cand):
                rows, cols = [sl[0].start, sl[0].stop], [sl[1].start, sl[1].stop]
                overlap = int((comp & near_prev[sl]).sum()) if near_prev is not None else 0
                same_day = others_near is not None and int((comp & others_near[sl]).sum()) >= CONFIRM_MIN_OVERLAP_PX
                if overlap >= CONFIRM_MIN_OVERLAP_PX:
                    alerts.append({"date": d, "sensor": sensor, "track": track_of(sensor, d), "lake": "new",
                                   "water_ha": round(ha, 2), "alert": True, "level": "ALERT",
                                   "reason": f"new dark water {ha:.1f} ha outside known lakes, seen on "
                                             f"{prev[0]} ({prev[2]}) and again on {d} ({sensor})",
                                   "rows": rows, "cols": cols})
                else:
                    note = ", seen by both radars the same day" if same_day else ""
                    watches.append({"date": d, "sensor": sensor, "track": track_of(sensor, d), "lake": "new",
                                    "water_ha": round(ha, 2), "alert": False, "level": "WATCH",
                                    "both_radars_same_day": same_day,
                                    "reason": f"possible new lake {ha:.1f} ha (one {sensor} pass{note}; "
                                              f"not yet seen again on a later day)",
                                    "rows": rows, "cols": cols})
        # keep everything dark that day (even under 1 ha) so a later day can confirm against it
        prev = (d, day_union, "+".join(sorted({s for s, _ in days[d]})))
    alerts.sort(key=lambda a: a["date"])
    watches.sort(key=lambda a: a["date"])
    # A spot that keeps turning up dark on later passes but never on the pass in between
    # (other orbit) is usually terrain or smooth debris seen from one angle, not a new lake.
    seen_spots = []
    for w in watches:
        cy = (w["rows"][0] + w["rows"][1]) / 2
        cx = (w["cols"][0] + w["cols"][1]) / 2
        earlier = [s for s in seen_spots if s[0] < w["date"] and abs(s[1] - cy) <= REPEAT_SPOT_PX
                   and abs(s[2] - cx) <= REPEAT_SPOT_PX]
        w["repeat_spot"] = bool(earlier)
        if earlier:
            w["reason"] += f" - same spot as {earlier[0][0]} (repeats: likely terrain/debris)"
        seen_spots.append((w["date"], cy, cx))
    return alerts, watches
