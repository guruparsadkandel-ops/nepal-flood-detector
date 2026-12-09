# Nepal flood detector

Built by **Guru Prasad Kandel** (guruparsadkandel@gmail.com). © 2026, all rights reserved: see [LICENSE](LICENSE).

Free Sentinel-2 satellite images, checked automatically, for two jobs:

1. **Before the flood (lake watch):** tracks the water in glacial and blocked lakes upstream on every
   clear image, and raises an alert when a lake grows fast or a new lake appears, for example a river
   dammed by a landslide or avalanche.
2. **After the flood (damage):** flags places where green vegetation turned into mud, rock or water,
   and measures the area.

The tool downloads the images itself and picks the cloud-free dates.

**Live map:** https://guruparsadkandel-ops.github.io/nepal-flood-detector/ (updated every 3 days).

## How it decides

**Lake watch**
- **Finds the lakes itself.** It maps open water on every image. A lake counts if it is seen on
  2+ dates, or once if it is at least 1 ha (high lakes are frozen or under cloud most of the
  time). Long, thin shapes like rivers are skipped. The lakes are numbered biggest first and
  shown on `lake_map.png`.
- **Two satellites:**
  - **Optical (Sentinel-2):** water = NDWI = (B03 − B08) / (B03 + B08) above 0.2, or classed as
    water by Sentinel-2.
  - **Radar (NISAR, NASA–ISRO):** a second, independent radar. It uses a different wavelength
    (L-band, about 24 cm, vs Sentinel-1's 5.5 cm) and a different orbit, and its data is public
    from 17 June 2026. Each pass is a ~5 GB file on NASA's servers; only the small window over the
    watch box is read. Water = 11.5 dB darker than the image's typical land (a fixed limit fails
    because NISAR land brightness depends on terrain; Sentinel-1's −18 dB is about the same gap).
  - **Radar (Sentinel-1):** sees through cloud. Water = very dark (VV below −18 dB, lightly
    smoothed). Radar shadow behind steep slopes is ignored.
  - **Same orbit only:** the radar sees the valley from several orbits at different angles,
    and in steep terrain each angle hides a different part of a lake. A radar pass is only
    compared with earlier passes from the same orbit (12 days apart).
  - **Big lakes only for radar:** radar alerts are given only for lakes of 5 ha or more.
    Smaller lakes swing by about ±1 ha between passes, so they are optical-only (radar values
    are still recorded and charted).
- **Each lake is judged on its own.** A date counts for a lake only if 90% or more of *that lake*
  is visible: no cloud, shadow or snow/ice on it. Cloud elsewhere in the box doesn't matter, so
  optical images up to 80% cloudy are used.
- **Frozen lakes** show as snow/ice and are treated as "can't see", not as "empty".
- **Baseline:** the median water area in the first 30 days of the period, per lake and per
  satellite. Start the period after the spring thaw (about mid-May at 5,000 m).
- **Alert** when either happens:
  - A lake grows **25% or more and by at least 0.5 ha** over its baseline. Radar must show this
    on 2 passes in a row from the same orbit.
  - A **new lake** appears (it was under 0.2 ha at baseline). A small "lake" within 100 m of a
    bigger one counts as part of it, because ice splits a freezing lake into patches.
  - Optical alerts need two clear dates.
  - **Radar, new water:** 1 ha or more of new dark water appears outside the known lakes,
    where it wasn't dark on any baseline pass, for example a river dammed by a landslide or
    flood debris.
    - **WATCH** after one radar pass. It could also be smooth wet debris, so look at it.
    - **ALERT** when dark water overlapping it is seen again on a **later day**, by either radar.
    - **Same day isn't confirmation.** Over Nepal, Sentinel-1 and NISAR often pass on the same day
      at a similar time, and both can see smooth wet debris as dark. A same-day match is noted as
      "seen by both radars the same day", but it stays a WATCH.
    - **Repeat spots:** a WATCH at a spot that already had one on an earlier pass is tagged
      "repeats: likely terrain/debris". A real new lake shows up from all angles; a terrain effect
      comes back from the same angle every 12 days.
    - Places Sentinel-2 saw as snow on most clear dates are ignored, because wet monsoon snow is
      as dark as water to radar. "Most dates" matters: bright riverbed gravel is sometimes
      mis-classed as snow, and barrier lakes form exactly there.
- **Season filter:** if most lakes "grow" on the same pass, that's the season or the sensor, not
  a lake about to burst. Those alerts are dropped and marked "regional change" in
  `timeseries.csv`.

**Damage**
- NDVI = (B08 − B04) / (B08 + B04).
- **Flagged** where NDVI was above 0.5 before, below 0.25 after, and the ground was visible on both dates.
- **Hidden ground** (cloud, cloud shadow, snow, no data) uses Sentinel-2's own scene
  classification, gets a 60 m margin, and is reported as a percentage. The old "very bright in
  blue = cloud" rule is only used for hand-exported files without that classification, because
  fresh debris is bright in blue too.
- **Alert** when the flagged area is 0.05 km² or more.

Every alert is written as **CAP 1.2 XML**, the standard format that warning systems accept.

## Setup (Windows, once)

**1. Python environment**
```
cd %USERPROFILE%\Downloads\nepal-flood-detector
conda create -n flood python=3.11 -y
conda activate flood
pip install -r requirements.txt
```

**2. Copernicus key (free)**
1. Log in at https://shapps.dataspace.copernicus.eu/dashboard/ with your Copernicus Browser account.
2. Go to **User settings → OAuth clients → + Create**. Name it `flood-detector` and leave the expiry empty.
3. Copy the **client ID** and **client secret**. The secret is shown only once.
4. `copy .env.example .env`, then paste both values into `.env`.

**3. NASA Earthdata login, for NISAR (free, optional)**
1. Make an account at https://urs.earthdata.nasa.gov/users/new.
2. Add two lines to `.env`:
   ```
   EARTHDATA_USERNAME=your-username
   EARTHDATA_PASSWORD=your-password
   ```
3. If NISAR reads fail with "401" or "unauthorized": log in once at https://search.asf.alaska.edu
   with the same account and accept the data terms it shows.

Without this, everything still works; NISAR is just skipped.

**4. Test:** `python run.py check` should print `Login OK.`

## Use

| What | Command |
|---|---|
| Lake watch for a period (with flood date, to measure warning time) | `python run.py lakes --area thame-lakes --from 2024-05-15 --to 2024-08-15 --event 2024-08-16` |
| Same, without Sentinel-1 radar / without NISAR | add `--no-radar` / `--no-nisar` |
| New barrier lake after the 2026 Rasuwa flood | `python run.py lakes --area lhende --from 2026-07-27 --to 2026-10-15 --event 2026-08-26` |
| Debris damage of the 2026 Rasuwa flood | `python run.py detect --area lhende --before 2026-08-12 --after 2026-09-28` |
| Damage, auto-pick images around an event | `python run.py detect --area thame --event 2024-08-16` |
| Damage, exact dates | `python run.py detect --area trishuli --before 2026-08-12 --after 2026-08-27` |
| Run everything in `config\events.json` | `python run.py events` |
| Cloud % for every satellite pass | `python run.py scan --area thame --from 2024-07-01 --to 2024-09-30` |
| Hackathon files, offline | `python run.py local --area trishuli --before ..\edge-case-data\before --after ..\edge-case-data\after` (unzip first) |

## Output (`output\<event>\`)

**Lake watch**
- `lake_map.png`: every lake found, outlined and numbered.
- `chart.png`: water area over time for the alerting lake(s) and the biggest lakes. Optical is
  shown as blue circles, radar as purple squares, with baselines dotted, the alert in red and the
  flood date in black.
- `preview.png`: close-up of the first alert, baseline date | alert date.
- `timeseries.csv`: every lake, date and satellite, with water area, visibility, growth and alert.
- `lakes.json`: the lake list with coordinates and sizes.
- `result.json`: first alert, reason, all alerts, and days of warning before the flood (or days
  after the flood, for a new barrier lake).
- `alert_cap.xml`: written when an alert is raised.

**Damage**
- `preview.png`: before | after | detections (red = flagged, grey = couldn't see).
- `result.json`, `change_mask.tif` (opens in QGIS), `alert_cap.xml`.

Downloads are cached in `data\`, so re-running doesn't download again.

## Automatic runs (GitHub Actions)

`python run.py watch` checks every area in `config/watch.json` over the last 60 days:
- the lake watch (both radars and optical) on each area;
- for areas with `"damage": true`, a damage check built to avoid false alarms: a reference image at
  least 20 days earlier against the **two** latest clear images. A pixel counts only if it is bare
  in both, and only patches of **5 ha or more** are kept. One hazy or foggy image can't fake
  damage, and harvested fields are too scattered to count. (On the real 2026 flood this still finds
  4.7 km²; on quiet periods it finds 0.)

It writes `results/latest.md` and `results/latest.json`. Only items not reported on an earlier
run count as new; `state/seen.json` remembers what was already reported. Single-pass watches at
spots that keep repeating (terrain/debris) are left out.

`.github/workflows/watch.yml` runs this **every 3 days** on GitHub, commits the results, and opens
a GitHub issue when something new turns up, so you get an email from GitHub. To switch it on:

1. In the repo on GitHub: **Settings → Secrets and variables → Actions → New repository secret**,
   and add `CDSE_CLIENT_ID`, `CDSE_CLIENT_SECRET`, `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`
   (the same values as in your `.env`).
2. **Actions** tab → "Flood watch" → **Run workflow** to test it once by hand.

### Live map

Each run also builds a website (`python run.py site`) and publishes it on GitHub Pages:
a satellite map of the watched valleys coloured by level, every current alert and watch with its
images, a CAP 1.2 file per item (`cap/*.xml`, the format warning systems read) and an Atom feed
(`feed.xml`) that any feed reader or agency system can subscribe to.

To switch it on once: **Settings → Pages → Source: GitHub Actions**.

### Email alerts

When a run finds something new, `python run.py notify` emails everyone on the list (as Bcc).
Add these repository secrets to switch it on:

| Secret | Example |
|---|---|
| `ALERT_EMAILS` | `you@example.com, dhm-officer@example.org` (comma-separated) |
| `SMTP_HOST` | `smtp.gmail.com` |
| `SMTP_PORT` | `465` (SSL) or `587` (STARTTLS) |
| `SMTP_USER` | the sending address |
| `SMTP_PASSWORD` | for Gmail: an *app password* (Google account → Security → App passwords) |

Without them the run just skips email. GitHub issues still open for anything new.

### Adding a valley

On the live map, press **Add a valley**, click two opposite corners (each side 1–25 km), name it,
and press **Send request on GitHub**. That opens a pre-filled issue with the label `add-area`.
`.github/workflows/add-area.yml` checks the request (inside Nepal, sensible size, clean name),
adds the valley to `config/areas.json` and `config/watch.json`, closes the issue and starts a run.

Only people with write access to the repo can set labels, so a request from anyone else waits
until you add the `add-area` label yourself: that is your approval step.

You can still add a valley by hand in `config/areas.json` and `config/watch.json`.

## Areas and events

- `config\areas.json`: watch boxes (west, south, east, north).
  - Thame, Thame-lakes and Melamchi are **approximate**: check them in Copernicus Browser.
  - A lake box should hold the lakes, not a long stretch of river, because rivers change width with rain.
- `config\events.json`: past disasters used for validation (types: lakes or damage).
- At 10 m pixels a box can be at most about 25 km per side.

## Results so far (real data)

| Test | Result |
|---|---|
| Trishuli 2026, hackathon files | 2.24 km² flagged |
| **Trishuli 2026 vs the official Copernicus EMS map (EMSR927 AOI03, 27 Aug)** | **Precision 96.8%** (99.5% within 20 m), **recall 59.9%**, F1 0.74 along the mapped corridor. Of the official debris area that was green before the flood, **88.5% caught**. Most misses are riverbed that was already bare. Re-run: `python run.py validate ...` |
| Lhende Khola 2026, debris damage (12 Aug → 28 Sep) | **5.05 km²** of forest turned to debris, 18% of the box hidden |
| Lhende Khola 2026, barrier lake | **WATCH on 28 Aug, 2 days after the flood, seen by both radars the same day.** NISAR: 2.8 ha, long and narrow, about 25 m from the reported lake position (28.3329 N, 85.4825 E). Sentinel-1: 1.3 ha, about 200 m away. Not an ALERT: gone on the next passes (31 Aug, 9 Sep), so the lake drained or filled within days. Other watches on the debris field repeat every 12 days at the same spots, which points to terrain/debris. |
| Thame 2024, 11 upstream lakes, May–Aug | No false alarms through the monsoon. The 3.5 ha lake that burst was too small for free radar and never clear in optical in July: **not caught**. |

## Known limits

- **Small lakes in the monsoon:** the lake that burst at Thame in 2024 was about 3.5 ha. That is
  too small for free 10 m radar, and optical had no clear view of it in July. Watching lakes this
  small through the monsoon needs higher-resolution radar (commercial) or ground sensors.
- **Monsoon:** optical is blind under cloud, which is why radar is added. Radar has limits too:
  - Wind-ruffled or ice-covered lakes look brighter and can be under-counted.
  - Steep slopes create radar shadow, which is masked out.
  - Lakes under about 1 ha are noisy in radar.
- **Spring thaw:** lakes can look like they're growing as the ice melts off. Start the period
  after the thaw. The 25% / 0.5 ha thresholds also keep thaw from alarming. In the real 2024 Thame
  images, Dig Tsho went from 31 to 37 ha between April and June with no alert.
- **Sudden failures:** the tool sees the conditions that build up before a flood. It cannot see a
  dam fail on the day; for that you need river gauges and sirens.
- **Debris on ground that was already bare** (riverbed, gravel bars) is not seen as change: that is
  most of the 40% the detector missed against the official map.
- **Damage isn't classified:** landslides, construction and harvested fields can also be flagged as
  damage. That is why validation against official maps matters.

## Author and licence

Designed, built and validated by Guru Prasad Kandel. The code is **not** open source: you may read it
and run it to check the results, but operational use (including by government agencies), copying,
modifying or redistributing it needs written permission. See [LICENSE](LICENSE). To cite it, use
[CITATION.cff](CITATION.cff).
