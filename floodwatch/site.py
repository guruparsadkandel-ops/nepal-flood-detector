"""Builds the live dashboard (a static website) from the latest watch run.

    public/index.html        the dashboard (map, alert list, images, add-a-valley)
    public/data.json         everything the dashboard shows
    public/img/<area>/...    the run's images
    public/cap/<id>.xml      one CAP 1.2 file per current WATCH / ALERT
    public/feed.xml          Atom feed of those CAP files (what warning systems subscribe to)

The GitHub workflow publishes public/ to GitHub Pages after every run.
"""
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from . import report

TEMPLATE = Path(__file__).with_name("dashboard.html")
IMAGES = {
    "lake_map": ("lake_dir", "lake_map.png"),
    "lake_chart": ("lake_dir", "chart.png"),
    "lake_preview": ("lake_dir", "preview.png"),
    "damage_preview": ("damage_dir", "preview.png"),
}
LEVELS = {  # level -> CAP severity, certainty, urgency
    "ALERT": ("Severe", "Likely", "Expected"),
    "WATCH": ("Moderate", "Possible", "Future"),
}


def _slug(item):
    return hashlib.sha1(item.get("key", json.dumps(item, sort_keys=True)).encode()).hexdigest()[:12]


def build(root, out_dir, site_url=None, repo=None):
    root, out = Path(root), Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)
    (out / "cap").mkdir()

    areas_cfg = json.loads((root / "config" / "areas.json").read_text(encoding="utf-8"))
    watch_cfg = {j["area"]: j for j in json.loads((root / "config" / "watch.json").read_text(encoding="utf-8"))["areas"]}
    try:
        latest = json.loads((root / "results" / "latest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        latest = {"run_date": None, "window_days": None, "areas": [], "current": []}
    try:
        history = json.loads((root / "results" / "history.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        history = []
    status = {a["area"]: a for a in latest.get("areas", [])}
    items = sorted(latest.get("current", []), key=lambda i: (i["date"], i["level"] == "ALERT"), reverse=True)

    # CAP file per current item
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    for it in items:
        sev, cert, urg = LEVELS.get(it["level"], LEVELS["WATCH"])
        area = areas_cfg.get(it["area"], {"name": it.get("name", it["area"]), "bbox": [0, 0, 0, 0]})
        slug = _slug(it)
        point = (it["lat"], it["lon"]) if it.get("lat") is not None else None
        xml = report.cap_xml(
            f"{'Lake' if it.get('kind') == 'lake' else 'Flood damage'} {it['level'].lower()}",
            area["name"], area["bbox"],
            f"{it['level']}: {area['name']}, {it['date']}",
            f"{it['reason']}. Satellite date {it['date']}.",
            severity=sev, certainty=cert, urgency=urg,
            identifier=f"nepal-flood-detector-{slug}", sent=now,
            web=site_url, point=point)
        (out / "cap" / f"{slug}.xml").write_text(xml, encoding="utf-8")
        it["cap"] = f"cap/{slug}.xml"

    # areas + images
    areas_out = []
    for area_id, job in watch_cfg.items():
        a = areas_cfg.get(area_id)
        if not a:
            continue
        st = status.get(area_id, {})
        imgs = {}
        for name, (dir_key, fname) in IMAGES.items():
            d = st.get(dir_key)
            src = root / "output" / d / fname if d else None
            if src and src.exists():
                dst = out / "img" / area_id
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst / f"{name}.png")
                imgs[name] = f"img/{area_id}/{name}.png"
        mine = [i for i in items if i["area"] == area_id]
        level = "ALERT" if any(i["level"] == "ALERT" for i in mine) else "WATCH" if mine else "OK"
        if st and not st.get("ok", True):
            level = "ERROR"
        areas_out.append({
            "id": area_id, "name": a["name"], "bbox": a["bbox"], "note": a.get("note", ""),
            "checks": {"lakes": job.get("lakes", True), "damage": job.get("damage", False)},
            "level": level, "checked": bool(st), "error": st.get("error"),
            "lakes_found": st.get("lakes_found"), "lakes": st.get("lakes", []),
            "damage": st.get("damage"), "images": imgs,
        })

    data = {
        "generated": now, "repo": repo, "site_url": site_url,
        "run_date": latest.get("run_date"), "window_days": latest.get("window_days"),
        "areas": areas_out, "items": items,
        "runs": [{"run_date": h["run_date"], "new": len(h.get("new", [])), "errors": h.get("errors", 0)}
                 for h in history[-30:]][::-1],
    }
    (out / "data.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

    # Atom feed of CAP alerts
    base = (site_url or "").rstrip("/")
    entries = []
    for it in items:
        link = f"{base}/{it['cap']}" if base else it["cap"]
        entries.append(f"""  <entry>
    <id>urn:nepal-flood-detector:{_slug(it)}</id>
    <title>{escape(it['level'])}: {escape(it.get('name', it['area']))} ({escape(it['date'])})</title>
    <updated>{escape(it.get('first_reported', it['date']))}T00:00:00Z</updated>
    <summary>{escape(it['reason'])}</summary>
    <link rel="alternate" type="application/cap+xml" href="{escape(link)}"/>
  </entry>""")
    feed = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <id>urn:nepal-flood-detector:feed</id>
  <title>Nepal Flood Detector: current watches and alerts</title>
  <author><name>Guru Prasad Kandel</name><email>guruparsadkandel@gmail.com</email></author>
  <rights>© 2026 Guru Prasad Kandel</rights>
  <updated>{now}</updated>
  <link rel="self" href="{escape(base + '/feed.xml' if base else 'feed.xml')}"/>
{chr(10).join(entries)}
</feed>
"""
    (out / "feed.xml").write_text(feed, encoding="utf-8")

    page = TEMPLATE.read_text(encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return data
