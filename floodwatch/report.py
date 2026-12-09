"""Outputs: preview PNGs, change-mask GeoTIFF, CAP 1.2 alert XML, result JSON, lake map and chart."""
import csv
import json
import uuid
from datetime import date, datetime, timezone
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from PIL import Image, ImageDraw

ALERT_MIN_KM2 = 0.05  # damage: below this we don't raise an alert (noise)


def true_color(img, gain=3.0):
    rgb = np.stack([img["B04"], img["B03"], img["B02"]], axis=-1) * gain
    return (np.clip(rgb, 0, 1) * 255).astype("uint8")


def _tint(rgb, mask, color, strength):
    out = rgb.astype("float32")
    out[mask] = out[mask] * (1 - strength) + np.array(color) * strength
    return out.astype("uint8")


def _side_by_side(*panels):
    gap = np.full((panels[0].shape[0], 8, 3), 255, "uint8")
    parts = []
    for i, p in enumerate(panels):
        if i:
            parts.append(gap)
        parts.append(p)
    return Image.fromarray(np.hstack(parts))


def preview_png(before, after, change, hidden, path):
    """before | after | after with red detections (grey = couldn't see)."""
    d = _tint(true_color(after), hidden, (128, 128, 128), 0.6)
    d = _tint(d, change, (255, 30, 45), 0.65)
    _side_by_side(true_color(before), true_color(after), d).save(path)


def mask_tif(mask, profile, path):
    p = profile.copy()
    p.update(count=1, dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(mask.astype("uint8"), 1)


def cap_xml(event_name, area_name, bbox, headline, description, severity="Severe", certainty="Observed",
            urgency="Expected", identifier=None, sent=None, web=None, point=None):
    """A CAP 1.2 alert. status = env FLOODWATCH_CAP_STATUS (default "Exercise": the system is still
    being validated; set "Actual" only when a warning authority has agreed to use it)."""
    import os
    status = os.getenv("FLOODWATCH_CAP_STATUS", "Exercise")
    now = sent or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    lon1, lat1, lon2, lat2 = bbox
    polygon = f"{lat1},{lon1} {lat1},{lon2} {lat2},{lon2} {lat2},{lon1} {lat1},{lon1}"
    web_line = f"\n    <web>{escape(web)}</web>" if web else ""
    circle_line = f"\n      <circle>{point[0]},{point[1]} 0.5</circle>" if point else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
  <identifier>{escape(identifier or str(uuid.uuid4()))}</identifier>
  <sender>guruparsadkandel@gmail.com</sender>
  <sent>{now}</sent>
  <status>{escape(status)}</status>
  <msgType>Alert</msgType>
  <scope>Public</scope>
  <info>
    <category>Geo</category>
    <event>{escape(event_name)}</event>
    <urgency>{escape(urgency)}</urgency>
    <severity>{escape(severity)}</severity>
    <certainty>{escape(certainty)}</certainty>
    <headline>{escape(headline)}</headline>
    <description>{escape(description)}</description>{web_line}
    <area>
      <areaDesc>{escape(area_name)}</areaDesc>
      <polygon>{polygon}</polygon>{circle_line}
    </area>
  </info>
</alert>
"""


# ---------------- damage (after the flood) ----------------

def write_all(out_dir, event, area, before_date, after_date, change, hidden, before, after, stats):
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_png(before, after, change, hidden, out_dir / "preview.png")
    mask_tif(change, before["profile"], out_dir / "change_mask.tif")
    alert = bool(stats["area_km2"] >= ALERT_MIN_KM2)
    if alert:
        desc = (f"Satellite image of {after_date} shows {stats['area_km2']} km2 of vegetation replaced by "
                f"mud, debris or water. {stats['hidden_pct']}% of the area was hidden by cloud.")
        (out_dir / "alert_cap.xml").write_text(
            cap_xml(event["name"], area["name"], area["bbox"],
                    f"Possible flood / debris damage detected: {area['name']}", desc), encoding="utf-8")
    result = {
        "type": "damage", "event": event["id"], "name": event["name"], "area": area["name"],
        "bbox": area["bbox"], "before": before_date, "after": after_date, "alert_raised": alert, **stats,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ---------------- lake watch (before the flood) ----------------

def lake_map_png(img, labels, lakes, path, gain=2.2):
    """Clearest optical image with every lake outlined and numbered."""
    from scipy import ndimage
    rgb = true_color(img, gain)
    edge = (labels > 0) & ~ndimage.binary_erosion(labels > 0)
    edge = ndimage.binary_dilation(edge)
    rgb[edge] = (255, 230, 0)
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for l in lakes:
        x, y = l["cols"][1] + 6, l["rows"][0]
        d.rectangle([x - 2, y - 2, x + 16, y + 12], fill=(0, 0, 0))
        d.text((x, y), str(l["id"]), fill=(255, 230, 0))
    im.save(path)


def _crop(arr, rows, cols, pad=40):
    r0, r1 = max(rows[0] - pad, 0), min(rows[1] + pad, arr.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[1] + pad, arr.shape[1])
    return arr[r0:r1, c0:c1]


def _panel(kind, src, water, rows, cols):
    if kind == "optical":
        rgb = true_color(src, 2.2)
    else:  # radar dB as grey
        g = np.clip((src + 25) / 25, 0, 1)
        rgb = (np.stack([g, g, g], -1) * 255).astype("uint8")
    rgb = _tint(rgb, water, (40, 120, 255), 0.6)
    p = _crop(rgb, rows, cols)
    scale = max(1, 300 // max(p.shape[:2]))
    return np.kron(p, np.ones((scale, scale, 1), "uint8")) if scale > 1 else p


def alert_preview_png(before_panel, after_panel, path):
    h = max(before_panel.shape[0], after_panel.shape[0])
    def pad(p):
        out = np.full((h, p.shape[1], 3), 255, "uint8")
        out[:p.shape[0]] = p
        return out
    _side_by_side(pad(before_panel), pad(after_panel)).save(path)


def lake_chart(rows, lakes, alerts, event_date, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alert_lakes = []
    for a in alerts:
        if a["lake"] != "new" and a["lake"] not in alert_lakes:
            alert_lakes.append(a["lake"])
    show = alert_lakes[:4]
    for l in lakes:
        if len(show) >= 4:
            break
        if l["id"] not in show:
            show.append(l["id"])
    if not show:
        return
    fig, axes = plt.subplots(len(show), 1, figsize=(9, 2.6 * len(show)), dpi=120, sharex=True, squeeze=False)
    for ax, k in zip(axes[:, 0], show):
        for sensor, style, color in (("optical", "o-", "#1f6fb2"), ("radar", "s--", "#7a3db8"),
                                     ("nisar", "^:", "#c0702a")):
            pts = [r for r in rows if r["lake"] == k and r["sensor"] == sensor and r["usable"]]
            if not pts:
                continue
            xs = [date.fromisoformat(r["date"]) for r in pts]
            ax.plot(xs, [r["water_ha"] for r in pts], style, color=color, lw=1.6, ms=5, label=sensor)
            b = pts[0].get("baseline_ha")
            if b is not None:
                ax.axhline(b, color=color, ls=":", lw=1)
        first = next((a for a in alerts if a["lake"] == k), None)
        if first:
            ax.axvline(date.fromisoformat(first["date"]), color="#e0262f", lw=2, label=f"alert {first['date']}")
        if event_date:
            ax.axvline(date.fromisoformat(event_date), color="#222", lw=2, ls=":", label=f"flood {event_date}")
        info = next(l for l in lakes if l["id"] == k)
        ax.set_title(f"Lake {k}  ({info['lat']}, {info['lon']}, up to {info['max_ha']} ha)", fontsize=9, loc="left")
        ax.set_ylabel("water (ha)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _where(a, lakes, labels, bbox):
    """lat/lon of an alert: the lake's centre, or the centre of a new-water blob."""
    if a.get("lake") != "new":
        info = next((l for l in lakes if l["id"] == a.get("lake")), None)
        return {"lat": info["lat"], "lon": info["lon"]} if info else {}
    if labels is None or "rows" not in a:
        return {}
    h, w = labels.shape
    return {"lat": round(bbox[3] - (a["rows"][0] + a["rows"][1]) / 2 * (bbox[3] - bbox[1]) / h, 5),
            "lon": round(bbox[0] + (a["cols"][0] + a["cols"][1]) / 2 * (bbox[2] - bbox[0]) / w, 5)}


def write_lakes(out_dir, event, area, lakes, labels, rows, alerts, map_img, previews, counts=None, watches=None):
    """previews: dict with 'before' and 'after' panels for the first alert, or None."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lakes.json").write_text(json.dumps(lakes, indent=2), encoding="utf-8")
    if map_img is not None and labels is not None and lakes:
        lake_map_png(map_img, labels, lakes, out_dir / "lake_map.png")

    with open(out_dir / "timeseries.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["date", "sensor", "lake", "visible_pct", "water_ha", "baseline_ha", "growth_pct",
                "usable", "role", "alert", "reason"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["date"], r["sensor"], str(r["lake"]))))

    lake_chart(rows, lakes, alerts, event.get("event_date"), out_dir / "chart.png")
    if previews:
        alert_preview_png(previews["before"], previews["after"], out_dir / "preview.png")

    first = alerts[0] if alerts else None
    days = None
    if first and event.get("event_date"):
        days = (date.fromisoformat(event["event_date"]) - date.fromisoformat(first["date"])).days

    if first:
        if days is not None and days > 0:
            lead = f" {days} days before the flood of {event['event_date']}."
        elif days is not None:
            lead = f" {-days} days after the flood of {event['event_date']} - possible new barrier lake."
        else:
            lead = ""
        desc = (f"Satellite image of {first['date']}: {first['reason']}.{lead} "
                f"Check the lake and the valley below it.")
        (out_dir / "alert_cap.xml").write_text(
            cap_xml(event["name"], area["name"], area["bbox"],
                    f"Glacial / blocked lake change: {area['name']}", desc), encoding="utf-8")

    def count(sensor):
        if counts and sensor in counts:
            return counts[sensor]
        return len({r["date"] for r in rows if r["sensor"] == sensor})

    def usable(sensor):
        return len({r["date"] for r in rows if r["sensor"] == sensor and r["usable"]})

    result = {
        "type": "lakes", "event": event["id"], "name": event["name"], "area": area["name"],
        "bbox": area["bbox"], "lakes_found": len(lakes),
        "optical_images": count("optical"), "optical_dates_with_a_clear_lake": usable("optical"),
        "radar_images": count("radar"), "radar_dates_with_a_clear_lake": usable("radar"),
        "nisar_images": count("nisar"), "nisar_dates_with_a_clear_lake": usable("nisar"),
        "alert_raised": bool(first), "first_alert_date": first["date"] if first else None,
        "first_alert_reason": first["reason"] if first else None,
        "all_alerts": [{"date": a["date"], "reason": a["reason"], "sensor": a.get("sensor"),
                        **_where(a, lakes, labels, area["bbox"])} for a in alerts],
        "watches": [{"date": w["date"], "reason": w["reason"], "sensor": w["sensor"],
                     "both_radars_same_day": bool(w.get("both_radars_same_day")),
                     "repeat_spot": bool(w.get("repeat_spot")),
                     "lat": round(area["bbox"][3] - (w["rows"][0] + w["rows"][1]) / 2 * (area["bbox"][3] - area["bbox"][1]) / labels.shape[0], 5),
                     "lon": round(area["bbox"][0] + (w["cols"][0] + w["cols"][1]) / 2 * (area["bbox"][2] - area["bbox"][0]) / labels.shape[1], 5)}
                    for w in (watches or [])] if labels is not None else [],
    }
    if days is not None:
        if days > 0:
            result["days_warning"] = days
        else:
            result["days_after_flood"] = -days
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
