"""Talks to the Copernicus Data Space Ecosystem (free account).

Uses three endpoints:
  - identity: gets an access token from your OAuth client id/secret
  - catalog:  lists which days a satellite passed over an area
  - process:  downloads the actual pixels for one day

Two satellites:
  - Sentinel-2 L2A (optical, 10 m): colours, but blind under cloud
  - Sentinel-1 GRD (radar, 10 m): sees through cloud; calm water is very dark
"""
import os
import time
import math

import requests

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

S2 = "sentinel-2-l2a"
S1 = "sentinel-1-grd"

MAX_PX = 2500  # Process API limit per side

# Optical, 6 bands float32: B02 B03 B04 B08 (reflectance 0-1), SCL (scene class), dataMask
EVALSCRIPT_FULL = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B02", "B03", "B04", "B08", "SCL", "dataMask"] }],
    output: { bands: 6, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.B02, s.B03, s.B04, s.B08, s.SCL, s.dataMask];
}
"""

# Optical, cheap version for cloud checks: SCL + dataMask only
EVALSCRIPT_SCL = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["SCL", "dataMask"] }],
    output: { bands: 2, sampleType: "UINT8" }
  };
}
function evaluatePixel(s) {
  return [s.SCL, s.dataMask];
}
"""

# Radar, 4 bands float32: VV, VH (linear gamma0), shadowMask (1 = radar shadow/layover), dataMask
EVALSCRIPT_S1 = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "shadowMask", "dataMask"] }],
    output: { bands: 4, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.VV, s.VH, s.shadowMask, s.dataMask];
}
"""

# Same without shadowMask, used only if the server refuses that band
EVALSCRIPT_S1_NOSHADOW = """//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "dataMask"] }],
    output: { bands: 4, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.VV, s.VH, 0, s.dataMask];
}
"""


class CopernicusError(RuntimeError):
    pass


class Client:
    def __init__(self, client_id=None, client_secret=None):
        self.client_id = (client_id or os.getenv("CDSE_CLIENT_ID") or "").strip().strip('"').strip("'")
        self.client_secret = (client_secret or os.getenv("CDSE_CLIENT_SECRET") or "").strip().strip('"').strip("'")
        if not self.client_id or not self.client_secret:
            raise CopernicusError(
                "Missing CDSE_CLIENT_ID / CDSE_CLIENT_SECRET. Copy .env.example to .env and fill them in."
            )
        self._token = None
        self._token_expires = 0.0

    # ---------- auth ----------
    def token(self):
        if self._token and time.time() < self._token_expires - 60:
            return self._token
        r = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
            timeout=30,
        )
        if r.status_code != 200:
            raise CopernicusError(f"Login failed ({r.status_code}): {r.text[:300]}")
        body = r.json()
        self._token = body["access_token"]
        self._token_expires = time.time() + body.get("expires_in", 600)
        return self._token

    def _post(self, url, json_body, accept="application/json"):
        for attempt in range(5):
            r = requests.post(
                url,
                json=json_body,
                headers={"Authorization": f"Bearer {self.token()}", "Accept": accept},
                timeout=180,
            )
            if r.status_code == 429:  # rate limited
                wait = int(r.headers.get("Retry-After", 5 * (attempt + 1)))
                time.sleep(wait)
                continue
            if r.status_code == 401 and attempt == 0:  # token expired early
                self._token = None
                continue
            if r.status_code != 200:
                raise CopernicusError(f"{url} -> {r.status_code}: {r.text[:500]}")
            return r
        raise CopernicusError(f"{url}: gave up after repeated rate limiting")

    # ---------- catalog ----------
    def list_dates(self, bbox, date_from, date_to, collection=S2):
        """Sorted unique dates (YYYY-MM-DD) with a pass of `collection` over bbox."""
        body = {
            "bbox": bbox,
            "datetime": f"{date_from}T00:00:00Z/{date_to}T23:59:59Z",
            "collections": [collection],
            "limit": 100,
        }
        dates = set()
        next_token = None
        while True:
            if next_token is not None:
                body["next"] = next_token
            data = self._post(CATALOG_URL, body, accept="application/geo+json").json()
            for f in data.get("features", []):
                dates.add(f["properties"]["datetime"][:10])
            next_token = data.get("context", {}).get("next")
            if next_token is None:
                break
        return sorted(dates)

    # ---------- process ----------
    def _process(self, bbox, data_block, evalscript, res_m):
        w, h = size_for(bbox, res_m)
        body = {
            "input": {
                "bounds": {
                    "bbox": bbox,
                    "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
                },
                "data": [data_block],
            },
            "output": {
                "width": w,
                "height": h,
                "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
            },
            "evalscript": evalscript,
        }
        return self._post(PROCESS_URL, body, accept="image/tiff").content

    def download(self, bbox, date, evalscript, res_m=10.0):
        """One day of Sentinel-2 for bbox, as GeoTIFF bytes."""
        block = {
            "type": S2,
            "dataFilter": {
                "timeRange": {"from": f"{date}T00:00:00Z", "to": f"{date}T23:59:59Z"},
                "mosaickingOrder": "leastCC",
            },
        }
        return self._process(bbox, block, evalscript, res_m)

    def download_s1(self, bbox, date, res_m=10.0):
        """One day of Sentinel-1 radar for bbox, terrain-corrected, as GeoTIFF bytes."""
        block = {
            "type": S1,
            "dataFilter": {
                "timeRange": {"from": f"{date}T00:00:00Z", "to": f"{date}T23:59:59Z"},
                "acquisitionMode": "IW",
                "polarization": "DV",
                "resolution": "HIGH",
                "mosaickingOrder": "mostRecent",
            },
            "processing": {
                "backCoeff": "GAMMA0_TERRAIN",
                "orthorectify": True,
                "demInstance": "COPERNICUS_30",
            },
        }
        try:
            return self._process(bbox, block, EVALSCRIPT_S1, res_m)
        except CopernicusError as e:
            if "shadowMask" not in str(e) and "400" not in str(e):
                raise
            return self._process(bbox, block, EVALSCRIPT_S1_NOSHADOW, res_m)


def size_for(bbox, res_m):
    """Pixel width/height for a lon/lat bbox at roughly res_m metres per pixel."""
    lon1, lat1, lon2, lat2 = bbox
    lat_c = math.radians((lat1 + lat2) / 2)
    w = round((lon2 - lon1) * 111320 * math.cos(lat_c) / res_m)
    h = round((lat2 - lat1) * 110574 / res_m)
    if w > MAX_PX or h > MAX_PX:
        raise CopernicusError(
            f"Area too big for {res_m} m pixels ({w}x{h}). Make the bbox smaller (max {MAX_PX} px per side)."
        )
    return max(w, 1), max(h, 1)
