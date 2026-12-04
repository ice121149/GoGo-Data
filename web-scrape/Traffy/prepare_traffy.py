"""Prepare Bangkok Traffy tickets and match them to nearby traffic cameras.

Usage:
    python prepare_traffy.py
    python prepare_traffy.py --input C:/data/bangkok_2026-08.csv --output-dir C:/data/output

Requires pandas, numpy, and pyarrow. The script treats timezone-naive source
timestamps as Asia/Bangkok local time and exports both CSV and Parquet files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


CAMERA_MAP_URL = "http://www.bmatraffic.com/"
DISTRICT_QUERY_URL = (
    "https://cpudgiportal.bangkok.go.th/arcgis/rest/services/"
    "Basemap/BMA_ADMIN/FeatureServer/0/query"
)
CAMERA_PATTERN = re.compile(
    r"\[\s*['\"](\d+)['\"]\s*,\s*['\"][^'\"]*['\"]\s*,\s*"
    r"['\"][^'\"]*['\"]\s*,\s*['\"][^'\"]*['\"]\s*,\s*"
    r"['\"][^'\"]*['\"]\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*['\"][^'\"]*['\"]\s*,\s*"
    r"['\"][^'\"]*['\"]\s*\]"
)


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def load_districts() -> tuple[dict, dict]:
    params = {
        "where": "1=1",
        "outFields": "DISTRICT_I,DISTRICT_N",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "json",
    }
    url = DISTRICT_QUERY_URL + "?" + urllib.parse.urlencode(params)
    data = fetch_json(url)
    if data.get("error") or not data.get("features"):
        raise RuntimeError("Could not load Bangkok district boundaries")

    def normalize(name: object) -> str:
        value = str(name or "").strip()
        return value[3:].strip() if value.startswith("เขต") else value

    rings_by_district = {}
    bounds_by_district = {}
    for feature in data["features"]:
        name = normalize(feature["attributes"].get("DISTRICT_N"))
        rings = feature["geometry"]["rings"]
        rings_by_district[name] = rings
        points = [point for ring in rings for point in ring]
        bounds_by_district[name] = (
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        )
    return rings_by_district, bounds_by_district


def point_in_rings(lon: float, lat: float, rings: list) -> bool:
    inside = False
    for ring in rings:
        ring_inside = False
        j = len(ring) - 1
        for i in range(len(ring)):
            x1, y1 = ring[j]
            x2, y2 = ring[i]
            cross = (lon - x1) * (y2 - y1) - (lat - y1) * (x2 - x1)
            if (
                abs(cross) < 1e-10
                and min(x1, x2) - 1e-10 <= lon <= max(x1, x2) + 1e-10
                and min(y1, y2) - 1e-10 <= lat <= max(y1, y2) + 1e-10
            ):
                return True
            if (y1 > lat) != (y2 > lat):
                intersection_lon = (x2 - x1) * (lat - y1) / (y2 - y1) + x1
                if lon < intersection_lon:
                    ring_inside = not ring_inside
            j = i
        if ring_inside:
            inside = not inside
    return inside


def normalize_district(name: object) -> str:
    value = str(name or "").strip()
    return value[3:].strip() if value.startswith("เขต") else value


def is_in_bangkok(
    lon: float,
    lat: float,
    district: object,
    rings_by_district: dict,
    bounds_by_district: dict,
) -> bool:
    stated_district = normalize_district(district)
    if stated_district in rings_by_district and point_in_rings(
        lon, lat, rings_by_district[stated_district]
    ):
        return True
    # Keep a point if it falls within any Bangkok district, even if the
    # source's district label is wrong or outdated.
    for name, rings in rings_by_district.items():
        xmin, ymin, xmax, ymax = bounds_by_district[name]
        if xmin <= lon <= xmax and ymin <= lat <= ymax:
            if point_in_rings(lon, lat, rings):
                return True
    return False


def load_cameras(cache_path: Path) -> dict[str, tuple[float, float]]:
    if cache_path.exists():
        html = cache_path.read_text(encoding="utf-8")
    else:
        request = urllib.request.Request(
            CAMERA_MAP_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            html = response.read().decode("utf-8", "replace")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(html, encoding="utf-8")

    cameras = {
        match.group(1): (float(match.group(2)), float(match.group(3)))
        for match in CAMERA_PATTERN.finditer(html)
    }
    if not cameras:
        raise RuntimeError("Could not read camera IDs and coordinates from BMATraffic")
    return cameras


def prepare(input_path: Path, output_dir: Path, cache_path: Path) -> dict:
    raw = pd.read_csv(
        input_path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
        low_memory=False,
    )
    if not {"ticket_id", "type", "comment", "coords", "province", "district", "timestamp"}.issubset(raw.columns):
        raise ValueError("The input CSV is missing one or more required columns")

    timestamps = pd.to_datetime(raw["timestamp"], errors="coerce")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("Asia/Bangkok")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Bangkok")
    raw["_ts"] = timestamps

    start = pd.Timestamp("2026-08-01", tz="Asia/Bangkok")
    end = pd.Timestamp("2026-09-01", tz="Asia/Bangkok")
    in_month = raw["_ts"].notna() & (raw["_ts"] >= start) & (raw["_ts"] < end)
    category_match = raw["type"].isin(["จราจร", "ถนน", "น้ำท่วม"])
    text_match = raw["comment"].str.contains("รถติด", regex=False, na=False)
    candidates = raw[in_month & (category_match | text_match)].copy()

    coords = candidates["coords"].str.extract(
        r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$"
    )
    candidates["_lon"] = pd.to_numeric(coords[0], errors="coerce")
    candidates["_lat"] = pd.to_numeric(coords[1], errors="coerce")
    valid_coords = (
        candidates["_lon"].notna()
        & candidates["_lat"].notna()
        & candidates["_lon"].between(-180, 180)
        & candidates["_lat"].between(-90, 90)
    )
    in_bangkok_province = candidates["province"].str.strip().eq("กรุงเทพมหานคร")
    geo_candidates = candidates[valid_coords & in_bangkok_province].copy()

    district_rings, district_bounds = load_districts()
    inside_bangkok = [
        is_in_bangkok(float(lon), float(lat), district, district_rings, district_bounds)
        for lon, lat, district in zip(
            geo_candidates["_lon"], geo_candidates["_lat"], geo_candidates["district"]
        )
    ]
    inside_bangkok_count = int(np.sum(inside_bangkok))
    clean = geo_candidates[np.asarray(inside_bangkok, dtype=bool)].copy()

    clean = clean.sort_values(["_ts", "ticket_id"], kind="mergesort")
    retained = []
    last_seen = {}
    for index, row in clean.iterrows():
        key = (float(row["_lon"]), float(row["_lat"]), row["type"])
        previous = last_seen.get(key)
        if previous is None or row["_ts"] - previous >= pd.Timedelta(hours=1):
            retained.append(index)
            last_seen[key] = row["_ts"]
    clean = clean.loc[retained].copy()

    cameras = load_cameras(cache_path)
    camera_ids = np.array(list(cameras), dtype=object)
    camera_lat = np.radians(np.array([cameras[c][0] for c in camera_ids], dtype=float))[None, :]
    camera_lon = np.radians(np.array([cameras[c][1] for c in camera_ids], dtype=float))[None, :]
    ticket_lat = np.radians(clean["_lat"].to_numpy(dtype=float))[:, None]
    ticket_lon = np.radians(clean["_lon"].to_numpy(dtype=float))[:, None]

    earth_radius_m = 6_371_008.8
    delta_lat = camera_lat - ticket_lat
    delta_lon = camera_lon - ticket_lon
    haversine_a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(ticket_lat) * np.cos(camera_lat) * np.sin(delta_lon / 2) ** 2
    )
    distances = 2 * earth_radius_m * np.arcsin(np.sqrt(np.clip(haversine_a, 0, 1)))
    nearest = distances.argmin(axis=1)
    nearest_distance = distances[np.arange(len(clean)), nearest]
    matched_mask = nearest_distance <= 500.0
    matched = clean.iloc[np.flatnonzero(matched_mask)].copy()
    matched["_camera_id"] = camera_ids[nearest[matched_mask]]

    result = pd.DataFrame(
        {
            "ticket_id": matched["ticket_id"].astype("string"),
            "ts": matched["_ts"],
            "type": matched["type"].astype("string"),
            "lat": matched["_lat"].astype("float64"),
            "lon": matched["_lon"].astype("float64"),
            "camera_id": matched["_camera_id"].astype("string"),
        },
        columns=["ticket_id", "ts", "type", "lat", "lon", "camera_id"],
    ).sort_values(["ts", "ticket_id"], kind="mergesort").reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "traffy.csv"
    parquet_path = output_dir / "traffy.parquet"
    csv_temp = csv_path.with_suffix(".csv.tmp")
    parquet_temp = parquet_path.with_suffix(".parquet.tmp")
    result.to_csv(csv_temp, index=False, encoding="utf-8-sig")
    result.to_parquet(parquet_temp, index=False, engine="pyarrow", compression="snappy")
    os.replace(csv_temp, csv_path)
    os.replace(parquet_temp, parquet_path)

    return {
        "input_rows": int(len(raw)),
        "month_candidates": int(len(candidates)),
        "inside_bangkok": inside_bangkok_count,
        "duplicates_removed": int(inside_bangkok_count - len(clean)),
        "camera_points": int(len(cameras)),
        "rows_with_camera_within_500m": int(len(result)),
        "matched_camera_ids": int(result["camera_id"].nunique()),
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "rows": int(len(result)),
    }


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path.home() / "Downloads" / "bangkok_2026-08.csv",
        help="Monthly Traffy CSV input",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir,
        help="Directory for traffy.csv and traffy.parquet",
    )
    parser.add_argument(
        "--camera-cache",
        type=Path,
        default=script_dir.parent / "work" / "bmatraffic.html",
        help="Cached BMATraffic page; fetched automatically if missing",
    )
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")
    print(json.dumps(prepare(args.input, args.output_dir, args.camera_cache), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
