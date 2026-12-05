"""ขั้น 1.7: รวม density 10 นาที + ฝน + OSM + Traffy เป็นตารางหลัก fact_traffic

1 แถว = camera_id x region x slot (10 นาที) เท่ากับ traffic_10min.parquet ทุกแถว
Input (อ่านอย่างเดียว):
    step1/output/06_density/traffic_10min.parquet
    web-scrape/Open-Meteo/output/weather_om.parquet
    web-scrape/BMA-Rain/output/bma_rain.parquet, camera_rain_map.parquet
    web-scrape/OpenStreetMap/output/osm_features.parquet
    web-scrape/Traffy/Traffy_data/traffy.parquet
Output:
    step1/output/07_fact/fact_traffic.parquet (+ .csv, summary.txt)

Usage:
    python step1/07_build_fact.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DENSITY = ROOT / "step1/output/06_density/traffic_10min.parquet"
WEATHER = ROOT / "web-scrape/Open-Meteo/output/weather_om.parquet"
BMA_RAIN = ROOT / "web-scrape/BMA-Rain/output/bma_rain.parquet"
BMA_MAP = ROOT / "web-scrape/BMA-Rain/output/camera_rain_map.parquet"
OSM = ROOT / "web-scrape/OpenStreetMap/output/osm_features.parquet"
TRAFFY = ROOT / "web-scrape/Traffy/Traffy_data/traffy.parquet"
OUT_DIR = ROOT / "step1/output/07_fact"

KEY = ["camera_id", "region", "slot"]
TRAFFY_RADIUS_M = 500.0

# ช่วงเวลา [เริ่ม, จบ) เป็นนาทีของวัน ตามหัวข้อ 2 ใน GoGo Data v2.md
TIME_BANDS = [
    ("early", 6 * 60, 6 * 60 + 30),
    ("am_peak", 6 * 60 + 30, 9 * 60),
    ("midday", 9 * 60, 15 * 60 + 30),
    ("pm_peak", 15 * 60 + 30, 19 * 60 + 30),
    ("evening", 19 * 60 + 30, 21 * 60),
]
SCHOOL_WINDOWS = [
    ("drop_off", 6 * 60 + 30, 8 * 60),
    ("pick_up", 15 * 60, 16 * 60 + 30),
]


def label_minutes(minutes: pd.Series, bands: list, default: object) -> pd.Series:
    out = pd.Series(default, index=minutes.index, dtype=object)
    for name, start, end in bands:
        out[(minutes >= start) & (minutes < end)] = name
    return out


def add_time(fact: pd.DataFrame) -> pd.DataFrame:
    minutes = fact["slot"].dt.hour * 60 + fact["slot"].dt.minute
    fact["time_band"] = label_minutes(minutes, TIME_BANDS, None)
    fact["school_window"] = label_minutes(minutes, SCHOOL_WINDOWS, "none")
    return fact


def add_open_meteo(fact: pd.DataFrame) -> pd.DataFrame:
    # แถว HH:00 ของ Open-Meteo = ฝนของชั่วโมงก่อนหน้า → slot 14:00 และ 14:10 ใช้แถว 15:00
    cols = ["rain_mm", "rain_level", "rain_phase", "hours_since_rain", "rain_prev_1h"]
    w = pd.read_parquet(WEATHER, columns=["camera_id", "hour_end"] + cols)
    w["camera_id"] = w["camera_id"].astype(str)
    w["hour_end"] = w["hour_end"].astype("datetime64[ns, Asia/Bangkok]")
    fact["hour_end"] = fact["slot"].dt.floor("h") + pd.Timedelta(hours=1)
    fact = fact.merge(w, on=["camera_id", "hour_end"], how="left", validate="m:1")
    return fact.rename(columns={"hour_end": "om_hour_end"})


def add_bma_rain(fact: pd.DataFrame) -> pd.DataFrame:
    # rain_5m ที่เวลา t = ฝนช่วง (t-5, t] → slot [s, s+10) ใช้ค่าที่ s+5 และ s+10
    m = pd.read_parquet(BMA_MAP, columns=["camera_id", "station_id", "distance_km"])
    m["camera_id"] = m["camera_id"].astype(str)
    r = pd.read_parquet(BMA_RAIN, columns=["station_id", "ts", "rain_5m", "rain_1h"])
    r["ts"] = r["ts"].astype("datetime64[ns, Asia/Bangkok]")
    r = r.drop_duplicates(["station_id", "ts"])

    fact = fact.merge(m, on="camera_id", how="left", validate="m:1")
    a = r.rename(columns={"ts": "_t5", "rain_5m": "_r5a"})[["station_id", "_t5", "_r5a"]]
    b = r.rename(columns={"ts": "_t10", "rain_5m": "_r5b", "rain_1h": "bma_rain_1h"})
    fact["_t5"] = fact["slot"] + pd.Timedelta(minutes=5)
    fact["_t10"] = fact["slot"] + pd.Timedelta(minutes=10)
    fact = fact.merge(a, on=["station_id", "_t5"], how="left", validate="m:1")
    fact = fact.merge(b, on=["station_id", "_t10"], how="left", validate="m:1")
    # ต้องมีอย่างน้อย 1 ค่า ถ้าไม่มีทั้งคู่ = NaN
    fact["bma_rain_10m"] = fact[["_r5a", "_r5b"]].sum(axis=1, min_count=1)
    fact["bma_raining"] = (fact["bma_rain_10m"] > 0).where(fact["bma_rain_10m"].notna())
    # ระดับฝนจาก BMA (ตัวหลักของ A2) เกณฑ์เดียวกับ rain_level: < 0.1 / 0.1–2.5 / > 2.5 มม./ชม.
    fact["bma_rain_level"] = pd.cut(
        fact["bma_rain_1h"], bins=[-np.inf, 0.1, 2.5, np.inf],
        labels=["dry", "light", "moderate_heavy"], right=False,
    ).astype(object)
    fact.loc[fact["bma_rain_1h"].isna(), "bma_rain_level"] = None
    fact = fact.rename(columns={"station_id": "bma_station_id", "distance_km": "bma_station_dist_km"})
    return fact.drop(columns=["_t5", "_t10", "_r5a", "_r5b"])


def load_osm() -> pd.DataFrame:
    cols = [
        "camera_id", "lat", "lon", "road_name", "road_name_en", "highway", "oneway",
        "n_school", "n_office", "n_mall", "n_retail", "n_transit", "n_hospital", "n_market",
        "lanes_per_dir_osm", "lanes_per_dir_audit",
    ]
    o = pd.read_parquet(OSM, columns=cols)
    o["camera_id"] = o["camera_id"].astype(str)
    # นับเลนจากภาพ (audit) ก่อน ถ้าไม่มีใช้ OSM
    o["lanes_per_dir"] = o["lanes_per_dir_audit"].fillna(o["lanes_per_dir_osm"])
    o["lanes_source"] = np.where(
        o["lanes_per_dir_audit"].notna(), "audit",
        np.where(o["lanes_per_dir_osm"].notna(), "osm", None),
    )
    return o.drop(columns=["lanes_per_dir_osm", "lanes_per_dir_audit"])


def add_road_class(fact: pd.DataFrame) -> pd.DataFrame:
    # OSM วาดถนนที่มีเกาะกลางเป็น 2 เส้น oneway → กล้องคู่ (มีกล้องคนละทิศบนถนนเดียวกัน)
    # คือถนนสองทิศแน่นอน จึงไม่ใช้ค่า oneway ของ OSM กับกล้องที่มี pair_id
    paired = set(fact.loc[fact["pair_id"].notna(), "camera_id"])
    has_pair = fact["camera_id"].isin(paired)
    two_way = has_pair | ~fact["oneway"].fillna(False).astype(bool)
    eligible = (fact["lanes_per_dir"].fillna(0) >= 3) & two_way
    fact["road_class"] = np.where(eligible, "eligible", "not_eligible")
    return fact


def traffy_features(osm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """นับเรื่องร้องเรียนในรัศมี 500 ม. ของกล้องเราทุกตัว (เรื่องเดียวนับได้หลายกล้อง)"""
    t = pd.read_parquet(TRAFFY)
    t["type"] = t["type"].astype(str)
    t["date"] = t["ts"].dt.strftime("%Y-%m-%d")
    cams = osm[["camera_id", "lat", "lon"]].dropna()

    r = 6_371_008.8
    lat1 = np.radians(cams["lat"].to_numpy())[:, None]
    lon1 = np.radians(cams["lon"].to_numpy())[:, None]
    lat2 = np.radians(t["lat"].to_numpy())[None, :]
    lon2 = np.radians(t["lon"].to_numpy())[None, :]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    dist = 2 * r * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    ci, ti = np.nonzero(dist <= TRAFFY_RADIUS_M)
    pairs = pd.DataFrame({
        "camera_id": cams["camera_id"].to_numpy()[ci],
        "type": t["type"].to_numpy()[ti],
        "date": t["date"].to_numpy()[ti],
    })
    pairs["is_traffic"] = pairs["type"].str.contains("จราจร", regex=False)
    pairs["is_road"] = pairs["type"].str.contains("ถนน", regex=False)
    pairs["is_flood"] = pairs["type"].str.contains("น้ำท่วม", regex=False)

    per_cam = pairs.groupby("camera_id").agg(
        traffy_count_500m=("type", "size"),
        traffy_traffic_500m=("is_traffic", "sum"),
        traffy_road_500m=("is_road", "sum"),
        traffy_flood_500m=("is_flood", "sum"),
    ).reset_index()
    per_cam = cams[["camera_id"]].merge(per_cam, on="camera_id", how="left").fillna(0)
    for c in per_cam.columns[1:]:
        per_cam[c] = per_cam[c].astype(int)

    flood_day = (
        pairs[pairs["is_flood"]].groupby(["camera_id", "date"]).size()
        .rename("traffy_flood_day").reset_index()
    )
    return per_cam, flood_day


def main() -> None:
    fact = pd.read_parquet(DENSITY)
    n0 = len(fact)
    fact["camera_id"] = fact["camera_id"].astype(str)
    fact["date"] = fact["date"].astype(str)

    fact = add_time(fact)
    fact = add_open_meteo(fact)
    fact = add_bma_rain(fact)

    osm = load_osm()
    fact = fact.merge(osm, on="camera_id", how="left", validate="m:1")
    fact = add_road_class(fact)

    per_cam, flood_day = traffy_features(osm)
    fact = fact.merge(per_cam, on="camera_id", how="left", validate="m:1")
    fact = fact.merge(flood_day, on=["camera_id", "date"], how="left", validate="m:1")
    fact["traffy_flood_day"] = fact["traffy_flood_day"].fillna(0).astype(int)

    fact["congestion_level"] = pd.cut(
        fact["density"], bins=[-np.inf, 0.4, 0.7, np.inf], labels=["low", "medium", "high"], right=False
    ).astype(object)
    fact.loc[fact["density"].isna(), "congestion_level"] = None

    fact = fact.sort_values(KEY).reset_index(drop=True)

    # ---- ตรวจ ----
    assert len(fact) == n0, f"row count changed {n0} -> {len(fact)}"
    assert not fact.duplicated(KEY).any(), "duplicate keys"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fact.to_parquet(OUT_DIR / "fact_traffic.parquet", index=False)
    fact.to_csv(OUT_DIR / "fact_traffic.csv", index=False, encoding="utf-8-sig")

    lines = [f"fact_traffic: {len(fact):,} rows x {fact.shape[1]} cols (= traffic_10min {n0:,})",
             f"cameras: {fact['camera_id'].nunique()}  keys unique: yes", "", "NaN % per column:"]
    for c in fact.columns:
        lines.append(f"  {c:24s} {fact[c].isna().mean() * 100:6.2f}")
    s = fact.loc[fact["slot"].dt.strftime("%H:%M").isin(["14:00", "14:10", "14:50"]),
                 ["slot", "om_hour_end"]].drop_duplicates().head(3)
    lines += ["", "check slot -> Open-Meteo hour_end:", s.to_string(index=False)]
    lines += ["", "time_band:", fact["time_band"].value_counts(dropna=False).to_string()]
    lines += ["", "school_window:", fact["school_window"].value_counts().to_string()]
    lines += ["", "rain_level:", fact["rain_level"].value_counts(dropna=False).to_string()]
    lines += ["", "bma_rain_level (primary for A2):", fact["bma_rain_level"].value_counts(dropna=False).to_string()]
    h = fact.drop_duplicates(["camera_id", "slot"])
    lines += ["", "Open-Meteo vs BMA, raining or not (camera x slot):",
              pd.crosstab(h["rain_mm"] >= 0.1, h["bma_raining"],
                          rownames=["om_raining"], colnames=["bma_raining"]).to_string()]
    lines += ["", "Open-Meteo rain_level vs bma_rain_level (camera x slot):",
              pd.crosstab(h["rain_level"], h["bma_rain_level"]).to_string()]
    lines += ["", "congestion_level:", fact["congestion_level"].value_counts(dropna=False).to_string()]
    cam = fact.drop_duplicates("camera_id")
    lines += ["", "road_class (cameras):", cam["road_class"].value_counts().to_string()]
    pc = fact[fact["pair_id"].notna()].drop_duplicates("camera_id")
    lines += ["road_class of paired cameras (A1):",
              pc.sort_values(["pair_id", "direction"])[
                  ["pair_id", "camera_id", "direction", "road_name", "lanes_per_dir", "oneway", "road_class"]
              ].to_string(index=False)]
    lines += ["", "lanes_source (cameras):", cam["lanes_source"].value_counts(dropna=False).to_string()]
    lines += ["", f"cameras with any Traffy within 500 m: {(cam['traffy_count_500m'] > 0).sum()}",
              f"total camera-ticket pairs: {cam['traffy_count_500m'].sum()}",
              "top 10 cameras by traffy_count_500m:",
              cam.nlargest(10, "traffy_count_500m")[
                  ["camera_id", "road_name", "traffy_count_500m", "traffy_traffic_500m",
                   "traffy_road_500m", "traffy_flood_500m"]].to_string(index=False)]
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
