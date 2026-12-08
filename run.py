"""Nepal flood detector - command line.

BEFORE the flood (upstream lake watch):
  python run.py lakes  --area thame-lakes --from 2024-05-01 --to 2024-08-15 [--event 2024-08-16]

AFTER the flood (damage):
  python run.py detect --area thame --event 2024-08-16          auto-pick clear before/after images
  python run.py detect --area trishuli --before 2026-08-12 --after 2026-08-27

Automatic (what the scheduled GitHub run does):
  python run.py watch [--days 60] [--areas lhende thame-lakes]

Website, email, new valleys (used by the GitHub workflows):
  python run.py site                      build the dashboard into public/
  python run.py notify                    email ALERT_EMAILS about new items (SMTP_* settings)
  python run.py add-area --body-file F    add a valley from a dashboard request

Accuracy against an official map:
  python run.py validate --before ..\\edge-case-data\\before --after ..\\edge-case-data\\after --official validation\\emsr927_aoi03.geojson

Other:
  python run.py check                                          test your Copernicus login
  python run.py scan   --area thame --from 2024-07-01 --to 2024-09-30
  python run.py events                                         run everything in config/events.json
  python run.py local  --area trishuli --before DIR --after DIR   band files exported by hand
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

from floodwatch import detect, report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def load_cfg():
    areas = json.loads((ROOT / "config" / "areas.json").read_text(encoding="utf-8"))
    events = json.loads((ROOT / "config" / "events.json").read_text(encoding="utf-8"))
    return areas, events


def client():
    from dotenv import load_dotenv
    from floodwatch.copernicus import Client
    load_dotenv(ROOT / ".env")
    return Client()


def area_or_exit(areas, area_id):
    if area_id not in areas:
        sys.exit(f"Unknown area '{area_id}'. Known: {', '.join(areas)}")
    return areas[area_id]


def print_result(r):
    print(f"\n  {r['name']}")
    print(f"  before {r['before']}  ->  after {r['after']}")
    print(f"  changed: {r['area_km2']} km2 ({r['pixels_changed']} px)   hidden by cloud: {r['hidden_pct']}%")
    print(f"  alert raised: {'YES' if r['alert_raised'] else 'no'}")


# ---------------- damage ----------------

def detect_pair(cl, event, area_id, area, before_date, after_date):
    from floodwatch import scenes
    print(f"Downloading {before_date} and {after_date} for {area['name']} ...")
    bp = scenes.get_image(cl, area_id, area["bbox"], before_date, DATA)
    ap = scenes.get_image(cl, area_id, area["bbox"], after_date, DATA)
    change, hidden, b, a, stats = detect.run(bp, ap)
    r = report.write_all(OUT / event["id"], event, area, before_date, after_date,
                         change, hidden, b, a, stats)
    print_result(r)
    print(f"  files: {OUT / event['id']}")
    return r


def run_damage_event(cl, areas, event):
    from floodwatch import scenes
    area_id = event["area"]
    area = area_or_exit(areas, area_id)
    b, a = event.get("before"), event.get("after")
    if not (b and a):
        print(f"Looking for clear images around {event['event_date']} ({area['name']}) ...")
        pb, pa, rows = scenes.pick_pair(cl, area_id, area["bbox"], event["event_date"], DATA)
        b, a = b or pb, a or pa
        if not (b and a):
            msg = {"type": "damage", "event": event["id"], "name": event["name"], "error": "no clear image",
                   "before": b, "after": a, "passes": rows}
            (OUT / event["id"]).mkdir(parents=True, exist_ok=True)
            (OUT / event["id"] / "result.json").write_text(json.dumps(msg, indent=2), encoding="utf-8")
            print(f"  No clear {'before' if not b else 'after'} image within 60 days. "
                  f"Cloud per pass saved to output/{event['id']}/result.json")
            return msg
    return detect_pair(cl, event, area_id, area, b, a)


# ---------------- lakes ----------------

def run_lake_event(cl, areas, event, use_radar=True, use_nisar=True):
    from floodwatch import lakes, scenes
    area_id = event["area"]
    area = area_or_exit(areas, area_id)
    bbox = area["bbox"]
    print(f"Lake watch {area['name']}  {event['from']} -> {event['to']}")

    # optical: take anything up to 80% cloud over the box; each lake is judged on its own
    dates, _ = scenes.clear_dates(cl, area_id, bbox, event["from"], event["to"], DATA, max_cloud=80.0)
    print(f"  optical: {len(dates)} images up to 80% cloud. Downloading ...")
    opt_paths, opt_obs, opt_scl, px_m2, transform, best = {}, [], [], None, None, None
    for d in dates:
        p = scenes.get_image(cl, area_id, bbox, d, DATA)
        img = detect.load(p)
        water, hidden = lakes.optical_water(img)
        if px_m2 is None:
            px_m2 = detect.pixel_area_m2(img["transform"], water.shape[0])
            transform = img["transform"]
        hid = float(hidden.mean())
        if best is None or hid < best[1]:
            best = (d, hid)
        opt_paths[d] = p
        opt_obs.append((d, "optical", water, hidden))
        opt_scl.append((img["SCL"], img["valid"]))

    lake_list, labels = lakes.inventory([(w, h) for _, _, w, h in opt_obs], px_m2, transform) if opt_obs else ([], None)
    print(f"  lakes found: {len(lake_list)}")
    for l in lake_list:
        print(f"    lake {l['id']:>2}  {l['lat']}, {l['lon']}  up to {l['max_ha']} ha")
    if labels is None:
        from floodwatch.copernicus import size_for
        w_px, h_px = size_for(bbox, 10.0)
        labels = np.zeros((h_px, w_px), "int32")
    if not lake_list:
        print("  No existing lakes in the box - watching for NEW water only (radar).")
    lake_zones = lakes.zones(labels, len(lake_list))

    rad_paths, rad_obs = {}, []
    if use_radar:
        rdates = scenes.radar_dates(cl, bbox, event["from"], event["to"])
        print(f"  radar: {len(rdates)} passes. Downloading ...")
        for d in rdates:
            try:
                p = scenes.get_radar(cl, area_id, bbox, d, DATA)
            except Exception as e:  # one bad pass shouldn't kill the run
                print(f"    radar {d} skipped: {str(e)[:120]}")
                continue
            r = lakes.load_radar(p)
            if r["VV"].shape != labels.shape:
                print(f"    radar {d} skipped: size {r['VV'].shape} != {labels.shape}")
                continue
            water, hidden, _ = lakes.radar_water(r)
            rad_paths[d] = p
            rad_obs.append((d, "radar", water, hidden))

    nis_paths = {}
    if use_nisar:
        from floodwatch import nisar
        try:
            nisar.login()
            ndates = nisar.find(bbox, event["from"], event["to"])
            print(f"  NISAR: {len(ndates)} passes. Reading only the window over the box ...")
            for d, urls in ndates.items():
                try:
                    p = nisar.get(area_id, bbox, d, urls, DATA)
                except Exception as e:
                    print(f"    NISAR {d} skipped: {str(e)[:120]}")
                    continue
                if p is None:
                    continue
                r = lakes.load_radar(p)
                if r["VV"].shape != labels.shape:
                    continue
                water, hidden, _ = lakes.radar_water(r, lakes.NISAR_WATER_DB)
                nis_paths[d] = p
                rad_obs.append((d, "nisar", water, hidden))
            print(f"  NISAR: {len(nis_paths)} passes cover the box.")
        except nisar.NisarUnavailable as e:
            print(f"  NISAR skipped: {e}")
        except Exception as e:  # search/network trouble shouldn't kill the whole run
            print(f"  NISAR skipped (error): {str(e)[:200]}")
    rad_obs.sort(key=lambda o: (o[0], o[1]))

    rows = lakes.measure(opt_obs + rad_obs, lake_zones, px_m2)
    frag = lakes.fragments(labels, lake_list) if lake_list else {}
    if frag:
        print(f"  {len(frag)} small lake(s) sit next to a bigger lake and count as part of it: "
              + ", ".join(f"{k} -> {v}" for k, v in sorted(frag.items())))
    _, alerts = lakes.judge(rows, event["from"], {l["id"]: l["max_ha"] for l in lake_list}, frag)
    snow = lakes.snow_prone(opt_scl)
    new_alerts, watches = lakes.radar_new_water(rad_obs, lake_zones, event["from"], px_m2, exclude=snow)
    alerts += new_alerts
    alerts.sort(key=lambda a: a["date"])

    previews = None
    show = alerts[0] if alerts else (sorted(watches, key=lambda x: (x["date"], bool(x.get("repeat_spot")),
                                                                    not x.get("both_radars_same_day")))[0]
                                     if watches else None)
    if show:
        a = show
        if a["lake"] == "new":
            rr, cc = a["rows"], a["cols"]
        else:
            info = next(l for l in lake_list if l["id"] == a["lake"])
            rr, cc = info["rows"], info["cols"]
        base_row = next((r for r in rows if r["lake"] == a["lake"] and r["sensor"] == a["sensor"]
                         and r.get("role") == "baseline"), None)
        same = [o[0] for o in (opt_obs if a["sensor"] == "optical" else rad_obs) if o[1] == a["sensor"]]
        base_date = base_row["date"] if base_row else same[0]

        def panel(sensor, d):
            if sensor == "optical":
                img = detect.load(opt_paths[d])
                return report._panel("optical", img, lakes.optical_water(img)[0], rr, cc)
            if sensor == "nisar":
                r = lakes.load_radar(nis_paths[d])
                w, _, db = lakes.radar_water(r, lakes.NISAR_WATER_DB)
            else:
                r = lakes.load_radar(rad_paths[d])
                w, _, db = lakes.radar_water(r)
            return report._panel("radar", db, w, rr, cc)
        previews = {"before": panel(a["sensor"], base_date), "after": panel(a["sensor"], a["date"])}

    map_img = detect.load(opt_paths[best[0]]) if best else None
    r = report.write_lakes(OUT / event["id"], event, area, lake_list, labels, rows, alerts, map_img, previews,
                           counts={"optical": len(opt_obs),
                                   "radar": len([o for o in rad_obs if o[1] == "radar"]),
                                   "nisar": len(nis_paths)}, watches=watches)

    print(f"\n  {'lake':<6}{'optical ok':>11}{'radar ok':>10}{'baseline ha':>13}{'max seen ha':>13}  first alert")
    for l in lake_list:
        lr = [x for x in rows if x["lake"] == l["id"]]
        o = len([x for x in lr if x["sensor"] == "optical" and x["usable"]])
        rd = len([x for x in lr if x["sensor"] in ("radar", "nisar") and x["usable"]])
        bl = sorted({f"{x['baseline_ha']}" for x in lr if "baseline_ha" in x and x["sensor"] == "optical"})
        mx = max([x["water_ha"] for x in lr if x["usable"]], default=0)
        fa = next((a for a in alerts if a["lake"] == l["id"]), None)
        print(f"  {l['id']:<6}{o:>11}{rd:>10}{(bl[0] if bl else '-'):>13}{mx:>13}  "
              f"{fa['date'] + '  ' + fa['reason'] if fa else '-'}")
    for a in [a for a in alerts if a["lake"] == "new"][:3]:
        print(f"  ALERT {a['date']}  {a['reason']}")
    def rank(w):  # first-time, both radars, earliest first
        return (bool(w.get("repeat_spot")), not w.get("both_radars_same_day"), w["date"])
    for w in sorted(watches, key=rank)[:6]:
        print(f"  WATCH {w['date']}  {w['reason']}")
    if len(watches) > 6:
        print(f"  ... {len(watches) - 6} more WATCH entries in result.json")

    if alerts:
        if "days_warning" in r:
            lead = f", {r['days_warning']} days before the flood"
        elif "days_after_flood" in r:
            lead = f", {r['days_after_flood']} days after the flood"
        else:
            lead = ""
        print(f"\n  FIRST ALERT {alerts[0]['date']}{lead}: {alerts[0]['reason']}")
    elif watches:
        w = sorted(watches, key=lambda x: (x["date"], bool(x.get("repeat_spot")), not x.get("both_radars_same_day")))[0]
        ev_d = event.get("event_date")
        lead = ""
        if ev_d:
            from datetime import date as _date
            dd = (_date.fromisoformat(w["date"]) - _date.fromisoformat(ev_d)).days
            lead = f", {dd} days after the flood" if dd >= 0 else f", {-dd} days before the flood"
        print(f"\n  No confirmed alert. FIRST WATCH {w['date']}{lead}: {w['reason']}")
    else:
        print("\n  No alert in this period.")
    print(f"  files: {OUT / event['id']}")
    return r


def run_event(cl, areas, event, use_radar=True, use_nisar=True):
    if event.get("type") == "lakes":
        return run_lake_event(cl, areas, event, use_radar, use_nisar)
    return run_damage_event(cl, areas, event)


# ---------------- automatic watch ----------------

STATE = ROOT / "state" / "seen.json"
RESULTS = ROOT / "results"


def _load_seen():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _key(area_id, kind, item):
    lat, lon = item.get("lat"), item.get("lon")
    where = f"{lat:.3f},{lon:.3f}" if lat is not None and lon is not None else "-"
    return f"{area_id}|{kind}|{item['date']}|{where}"


def auto_damage(cl, area_id, area, today, days):
    """Automatic damage check: a reference image at least REF_GAP_DAYS before the latest two clear
    images; change must show on BOTH latest images and form a patch of 5 ha or more."""
    from datetime import date, timedelta
    from floodwatch import scenes
    start = (today - timedelta(days=days + 60)).isoformat()
    clear, _ = scenes.clear_dates(cl, area_id, area["bbox"], start, today.isoformat(), DATA, max_cloud=20.0)
    recent = [d for d in clear if d >= (today - timedelta(days=days)).isoformat()]
    if len(recent) < 2:
        print(f"  damage: fewer than 2 clear images in the last {days} days - skipped")
        return None
    a1, a2 = recent[-2], recent[-1]
    refs = [d for d in clear if (date.fromisoformat(a1) - date.fromisoformat(d)).days >= REF_GAP_DAYS]
    if not refs:
        print(f"  damage: no clear reference image {REF_GAP_DAYS}+ days before {a1} - skipped")
        return None
    ref = refs[-1]
    paths = [scenes.get_image(cl, area_id, area["bbox"], d, DATA) for d in (ref, a1, a2)]
    change, hidden, r, a, stats = detect.persistent_change(*paths)
    ev = {"id": f"watch-{area_id}-damage-{a2}", "name": f"{area['name']}: {ref} vs {a1} and {a2}"}
    res = report.write_all(OUT / ev["id"], ev, area, ref, a2, change, hidden, r, a, stats)
    res["confirmed_on"] = [a1, a2]
    print(f"  damage: {ref} -> {a1} + {a2}: {stats['area_km2']} km2 in patches of 5 ha+ "
          f"({stats['scattered_km2_ignored']} km2 scattered, ignored), {stats['hidden_pct']}% hidden")
    return res


REF_GAP_DAYS = 20


def run_watch(days=60, only=None):
    """Check every watch area in config/watch.json over the last `days` days.

    New WATCH / ALERT items (not reported on an earlier run) are listed in results/latest.md and
    results/latest.json; state/seen.json remembers what was already reported."""
    from datetime import date, timedelta
    areas, _ = load_cfg()
    jobs = json.loads((ROOT / "config" / "watch.json").read_text(encoding="utf-8"))["areas"]
    if only:
        jobs = [j for j in jobs if j["area"] in only]
    today = date.today()
    start = (today - timedelta(days=days)).isoformat()
    cl = client()
    seen = _load_seen()
    new_items, checked = [], []

    for job in jobs:
        area_id = job["area"]
        area = area_or_exit(areas, area_id)
        print("\n" + "=" * 70)
        print(f"{area['name']}  ({start} -> {today.isoformat()})")
        status = {"area": area_id, "name": area["name"]}
        try:
            if job.get("lakes", True):
                ev = {"id": f"watch-{area_id}-lakes", "type": "lakes", "name": f"Lake watch {area['name']}",
                      "area": area_id, "from": start, "to": today.isoformat()}
                r = run_lake_event(cl, areas, ev, use_radar=True, use_nisar=job.get("nisar", True))
                status["lakes_found"] = r.get("lakes_found")
                status["lake_dir"] = ev["id"]
                status["lakes"] = json.loads((OUT / ev["id"] / "lakes.json").read_text(encoding="utf-8")) \
                    if (OUT / ev["id"] / "lakes.json").exists() else []
                for a in r.get("all_alerts", []):
                    new_items.append({"area": area_id, "name": area["name"], "level": "ALERT", "kind": "lake", **a})
                for w in r.get("watches", []):
                    if w.get("repeat_spot"):
                        continue          # same spot as an earlier pass: terrain/debris, not news
                    new_items.append({"area": area_id, "name": area["name"], "level": "WATCH", "kind": "lake", **w})
            if job.get("damage", False):
                d = auto_damage(cl, area_id, area, today, job.get("damage_days", 45))
                if d:
                    status["damage"] = {k: d[k] for k in ("before", "after", "area_km2", "hidden_pct")}
                    status["damage"]["confirmed_on"] = d.get("confirmed_on")
                    status["damage_dir"] = d["event"]
                    if d["alert_raised"]:
                        lon1, lat1, lon2, lat2 = area["bbox"]
                        new_items.append({"area": area_id, "name": area["name"], "level": "WATCH", "kind": "damage",
                                          "date": d["after"], "lat": round((lat1 + lat2) / 2, 3),
                                          "lon": round((lon1 + lon2) / 2, 3),
                                          "reason": f"{d['area_km2']} km2 of green ground turned bare since "
                                                    f"{d['before']}, seen on both {d['confirmed_on'][0]} and "
                                                    f"{d['confirmed_on'][1]} ({d['hidden_pct']}% hidden)"})
            status["ok"] = True
        except Exception as e:  # one area failing shouldn't stop the others
            status["ok"] = False
            status["error"] = str(e)[:300]
            print(f"  ERROR: {status['error']}")
        checked.append(status)

    fresh = []
    for it in new_items:
        k = _key(it["area"], it["kind"], it)
        it["key"] = k
        if k not in seen:
            seen[k] = today.isoformat()
            fresh.append(it)
        it["first_reported"] = seen[k]
    for it in new_items:          # drop pixel boxes; keep what people read
        it.pop("rows", None)
        it.pop("cols", None)

    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(seen, indent=1, sort_keys=True), encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    summary = {"run_date": today.isoformat(), "window_days": days, "areas": checked, "new": fresh,
               "current": new_items}
    (RESULTS / "latest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hist_file = RESULTS / "history.json"
    try:
        history = json.loads(hist_file.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        history = []
    history.append({"run_date": today.isoformat(), "areas_checked": len(checked),
                    "errors": sum(1 for c in checked if not c.get("ok")), "new": fresh})
    hist_file.write_text(json.dumps(history[-200:], indent=1), encoding="utf-8")

    lines = [f"# Flood watch run {today.isoformat()}", "",
             f"Checked {len(checked)} areas over the last {days} days.", ""]
    if fresh:
        lines += ["## New since the last run", "", "| Level | Area | Date | Where | What |", "|---|---|---|---|---|"]
        for it in sorted(fresh, key=lambda x: (x["level"] != "ALERT", x["date"])):
            where = f"{it.get('lat')}, {it.get('lon')}" if it.get("lat") is not None else ""
            lines.append(f"| {it['level']} | {it['name']} | {it['date']} | {where} | {it['reason']} |")
    else:
        lines.append("Nothing new since the last run.")
    lines += ["", "## Areas", "", "| Area | Status | Lakes found | Latest damage check |", "|---|---|---|---|"]
    for c in checked:
        dmg = c.get("damage")
        dtxt = f"{dmg['before']} to {dmg['after']}: {dmg['area_km2']} km2 ({dmg['hidden_pct']}% hidden)" if dmg else ""
        lines.append(f"| {c['name']} | {'ok' if c.get('ok') else 'error: ' + c.get('error', '')} | "
                     f"{c.get('lakes_found', '')} | {dtxt} |")
    (RESULTS / "latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return summary


# ---------------- local files ----------------

def stack_local(folder, out_path):
    """Turn Copernicus Browser band exports (B02/B03/B04/B08 .tiff) into one 6-band file."""
    def band(name):
        hits = glob.glob(str(Path(folder) / f"*{name}*.tif*"))
        if not hits:
            sys.exit(f"No {name} file in {folder}")
        with rasterio.open(hits[0]) as src:
            return src.read(1).astype("float32"), src.profile
    b02, prof = band("B02")
    bands = [b02, band("B03")[0], band("B04")[0], band("B08")[0],
             np.full(b02.shape, 255, "float32"),          # no SCL in browser exports
             np.ones(b02.shape, "float32")]
    prof.update(count=6, dtype="float32")
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(np.stack(bands))
    return out_path


def main():
    p = argparse.ArgumentParser(description="Nepal flood detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("scan"); s.add_argument("--area", required=True)
    s.add_argument("--from", dest="date_from", required=True); s.add_argument("--to", dest="date_to", required=True)
    d = sub.add_parser("detect"); d.add_argument("--area", required=True)
    d.add_argument("--event"); d.add_argument("--before"); d.add_argument("--after")
    k = sub.add_parser("lakes"); k.add_argument("--area", required=True)
    k.add_argument("--from", dest="date_from", required=True); k.add_argument("--to", dest="date_to", required=True)
    k.add_argument("--event", help="flood date, to measure how early the alert came")
    k.add_argument("--no-radar", action="store_true", help="no Sentinel-1 radar")
    k.add_argument("--no-nisar", action="store_true", help="no NISAR radar (needs a NASA Earthdata login)")
    sub.add_parser("events")
    va = sub.add_parser("validate", help="compare damage detection with an official map")
    va.add_argument("--before", required=True, help="6-band .tif, or a folder of B02/B03/B04/B08 exports")
    va.add_argument("--after", required=True)
    va.add_argument("--official", required=True, help="GeoJSON with observedEventA / areaOfInterestA / notAnalysedA")
    va.add_argument("--name", default="validation")
    st = sub.add_parser("site", help="build the dashboard website into public/")
    st.add_argument("--out", default="public")
    nt = sub.add_parser("notify", help="email the alert list about new items in results/latest.json")
    ad = sub.add_parser("add-area", help="add a watch area from a request text (dashboard / GitHub issue)")
    ad.add_argument("--body-file", required=True)
    ad.add_argument("--by", default=None)
    wt = sub.add_parser("watch", help="check every area in config/watch.json over the last N days")
    wt.add_argument("--days", type=int, default=60)
    wt.add_argument("--areas", nargs="*", help="only these area ids")
    l = sub.add_parser("local"); l.add_argument("--area", required=True)
    l.add_argument("--before", required=True); l.add_argument("--after", required=True)
    args = p.parse_args()

    areas, events = load_cfg()

    if args.cmd == "check":
        client().token()
        print("Login OK.")

    elif args.cmd == "scan":
        from floodwatch import scenes
        area = area_or_exit(areas, args.area)
        rows = scenes.scan(client(), args.area, area["bbox"], args.date_from, args.date_to, DATA)
        print(f"{'date':<12}{'cloud %':>9}{'covered %':>11}")
        for r in rows:
            flag = "" if r["usable"] else "   (partly outside image)"
            print(f"{r['date']:<12}{r['cloud_pct']:>9}{r['coverage_pct']:>11}{flag}")

    elif args.cmd == "detect":
        area = area_or_exit(areas, args.area)
        if args.before and args.after:
            ev = {"id": f"{args.area}-{args.before}-{args.after}",
                  "name": f"{area['name']} {args.before} to {args.after}"}
            detect_pair(client(), ev, args.area, area, args.before, args.after)
        elif args.event:
            ev = {"id": f"{args.area}-{args.event}", "name": f"{area['name']} event {args.event}",
                  "area": args.area, "event_date": args.event}
            run_damage_event(client(), areas, ev)
        else:
            sys.exit("Give --event DATE, or both --before and --after.")

    elif args.cmd == "lakes":
        area_or_exit(areas, args.area)
        ev = {"id": f"lakes-{args.area}-{args.date_from}-{args.date_to}", "type": "lakes",
              "name": f"Lake watch {areas[args.area]['name']}", "area": args.area,
              "from": args.date_from, "to": args.date_to}
        if args.event:
            ev["event_date"] = args.event
        run_lake_event(client(), areas, ev, use_radar=not args.no_radar, use_nisar=not args.no_nisar)

    elif args.cmd == "site":
        import os
        from floodwatch import site
        d = site.build(ROOT, ROOT / args.out, site_url=os.getenv("SITE_URL"), repo=os.getenv("GITHUB_REPOSITORY"))
        print(f"Dashboard built in {args.out}/: {len(d['areas'])} areas, {len(d['items'])} current items")

    elif args.cmd == "notify":
        import os
        from floodwatch import notify
        print("  " + notify.from_file(RESULTS / "latest.json", os.getenv("SITE_URL")))

    elif args.cmd == "add-area":
        from floodwatch import areas_admin
        body = Path(args.body_file).read_text(encoding="utf-8")
        try:
            new_id, req = areas_admin.add(ROOT, body, args.by)
        except areas_admin.BadRequest as e:
            print(f"REJECTED: {e}")
            sys.exit(2)
        print(f"ADDED: '{new_id}' {req['name']} {req['bbox']} ({req['size_km'][0]} x {req['size_km'][1]} km), "
              f"lakes={req['lakes']} damage={req['damage']}")

    elif args.cmd == "validate":
        from floodwatch import validate
        tmp = DATA / "validate"
        tmp.mkdir(parents=True, exist_ok=True)
        bp = Path(args.before) if Path(args.before).is_file() else stack_local(args.before, tmp / "before.tif")
        ap = Path(args.after) if Path(args.after).is_file() else stack_local(args.after, tmp / "after.tif")
        res, parts = validate.compare(bp, ap, args.official)
        out = OUT / args.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        validate.overlay_png(*parts, out / "overlay.png")
        for k, v in res.items():
            print(f"  {k:32}{v}")
        print(f"  files: {out}")

    elif args.cmd == "watch":
        run_watch(args.days, args.areas)

    elif args.cmd == "events":
        cl = client()
        results = []
        for ev in events:
            print("\n" + "=" * 70)
            results.append(run_event(cl, areas, ev))
        OUT.mkdir(exist_ok=True)
        (OUT / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSummary: {OUT / 'summary.json'}")

    elif args.cmd == "local":
        area = area_or_exit(areas, args.area)
        tmp = DATA / args.area / "local"
        tmp.mkdir(parents=True, exist_ok=True)
        bp = stack_local(args.before, tmp / "before.tif")
        ap = stack_local(args.after, tmp / "after.tif")
        ev = {"id": f"{args.area}-local", "name": f"{area['name']} (local files)"}
        change, hidden, b, a, stats = detect.run(bp, ap)
        r = report.write_all(OUT / ev["id"], ev, area, "local", "local", change, hidden, b, a, stats)
        print_result(r)
        print(f"  files: {OUT / ev['id']}")


if __name__ == "__main__":
    main()
