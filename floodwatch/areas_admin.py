"""Adds a watch area from a request (the JSON block of a GitHub issue made by the dashboard).

The request text is untrusted data: only the JSON block is read, every field is checked, and
nothing from it is ever run.
"""
import json
import math
import re

MAX_KM, MIN_KM = 25.0, 1.0
NEPAL_REGION = (79.5, 26.0, 89.5, 31.0)   # lon/lat box around Nepal and the border catchments


class BadRequest(ValueError):
    pass


def parse(body):
    m = re.search(r"```json\s*(\{.*?\})\s*```", body or "", re.S)
    if not m:
        raise BadRequest("no ```json block found in the request")
    try:
        req = json.loads(m.group(1))
    except ValueError as e:
        raise BadRequest(f"the JSON block is not valid: {e}") from None
    name = str(req.get("name", "")).strip()
    if not (2 <= len(name) <= 80) or any(c in name for c in "<>{}`\\"):
        raise BadRequest("name must be 2-80 characters, without < > { } ` \\")
    bbox = req.get("bbox")
    if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
        raise BadRequest("bbox must be [west, south, east, north] in degrees")
    w, s, e, n = (round(float(v), 4) for v in bbox)
    if not (w < e and s < n):
        raise BadRequest("bbox must be west < east and south < north")
    rw, rs, re_, rn = NEPAL_REGION
    if not (rw <= w and e <= re_ and rs <= s and n <= rn):
        raise BadRequest("the box must be in or near Nepal")
    lat = math.radians((s + n) / 2)
    wkm, hkm = (e - w) * 111.32 * math.cos(lat), (n - s) * 110.57
    if not (MIN_KM <= wkm <= MAX_KM and MIN_KM <= hkm <= MAX_KM):
        raise BadRequest(f"the box is {wkm:.1f} x {hkm:.1f} km; each side must be {MIN_KM:g}-{MAX_KM:g} km")
    return {"name": name, "bbox": [w, s, e, n], "lakes": bool(req.get("lakes", True)),
            "damage": bool(req.get("damage", False)), "size_km": [round(wkm, 1), round(hkm, 1)]}


def slug(name, existing):
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "area"
    s, i = base, 2
    while s in existing:
        s, i = f"{base}-{i}", i + 1
    return s


def add(root, body, requested_by=None):
    """Validates the request and writes it into config/areas.json and config/watch.json. Returns the new id."""
    from pathlib import Path
    req = parse(body)
    root = Path(root)
    areas_f, watch_f = root / "config" / "areas.json", root / "config" / "watch.json"
    areas = json.loads(areas_f.read_text(encoding="utf-8"))
    watch = json.loads(watch_f.read_text(encoding="utf-8"))
    for a_id, a in areas.items():
        if a.get("bbox") == req["bbox"]:
            raise BadRequest(f"this exact box is already watched as '{a_id}'")
    new_id = slug(req["name"], areas)
    areas[new_id] = {"name": req["name"], "bbox": req["bbox"],
                     "note": "Added from the dashboard" + (f" by {requested_by}" if requested_by else "") + "."}
    watch["areas"].append({"area": new_id, "lakes": req["lakes"], "damage": req["damage"], "nisar": True})
    areas_f.write_text(json.dumps(areas, indent=2) + "\n", encoding="utf-8")
    watch_f.write_text(json.dumps(watch, indent=2) + "\n", encoding="utf-8")
    return new_id, req
