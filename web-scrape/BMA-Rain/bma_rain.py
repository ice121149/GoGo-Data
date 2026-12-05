"""
แหล่งที่ 4: ฝนวัดจริงราย 5 นาที จากสถานีวัดฝน สำนักการระบายน้ำ กทม. (Playwright — interactive scraping)
เว็บ: https://weather.bangkok.go.th/rain/RainHistory

รัน (จากโฟลเดอร์ repo, ใช้ .venv):
    .venv/bin/python web-scrape/BMA-Rain/bma_rain.py --limit 1          # ทดสอบ 1 ช่วง 30 นาที
    .venv/bin/python web-scrape/BMA-Rain/bma_rain.py --date 2026-08-27  # วันเดียว
    .venv/bin/python web-scrape/BMA-Rain/bma_rain.py                    # ครบ 25-31 ส.ค. (210 ครั้ง, resume ได้)
    .venv/bin/python web-scrape/BMA-Rain/bma_rain.py --from-raw         # parse HTML ดิบใหม่ ไม่เปิดเว็บ

วิธีทำ (ขั้นที่ 1 scrape):
  * เปิดหน้า RainHistory ด้วย Chromium แล้วกรอกฟอร์มเหมือนคน: สถานี = ทั้งหมด, ไม่กรองค่าฝน,
    วันที่/เวลาเริ่ม-จบ (ช่องวันที่เป็น bootstrap-datepicker ต้องตั้งผ่าน datepicker('update') ไม่งั้นมันเขียนวันนี้ทับ)
  * กด "ค้นหาข้อมูล" (#btnSearch -> POST -> โหลดหน้าใหม่) แล้วเซฟ HTML ที่ server ตอบมาทั้งหน้า
    (ไม่ใช้ page.content() เพราะ DataTables ลบแถวของหน้าอื่นออกจาก DOM)
  * เว็บตอบได้ไม่เกิน 1000 แถวต่อการค้น -> ค้นทีละ 30 นาที (130 สถานี x 6 ช่อง = 780 แถว; ช่วงสุดท้าย 20:30-21:00 = 910)
  * มีไฟล์ดิบของช่วงนั้นแล้ว = ข้าม (resume) · ทีละ request หน่วง 1 วินาที · retry 3 ครั้งแบบ backoff · log ครั้งที่ล้ม
ขั้นที่ 2 parse (ไม่ต้องเปิดเว็บ): HTML ดิบ -> parquet 3 ไฟล์

ผลลัพธ์ (web-scrape/BMA-Rain/output/):
    raw/rain_YYYYMMDD_HHMM.html   HTML ดิบ (ไม่ commit — zip ใส่ Drive)
    bma_stations.parquet          station_id (= rain_code เช่น RF.MBR.01), rain_id, name, name_en, district, district_en, lat, lon
    bma_rain.parquet              1 แถว = สถานี x 5 นาที (ครบทุกช่อง 06:00-21:00 ไม่มีข้อมูล = NaN)
                                  station_id, ts (Asia/Bangkok), rain_5m, rain_15m, rain_30m, rain_1h (มม.)
    camera_rain_map.parquet       camera_id, station_id, station_name, distance_km (สถานีใกล้สุด, haversine)
    bma_rain_daily.csv            สรุปรายวัน (ไว้เทียบกับ Open-Meteo/output/rain_summary.csv)
    *.csv                         เหมือน parquet (เปิดใน Excel ได้)

ความหมายของค่า (ตรวจจาก สนข.มีนบุรี 27/08/2026: 15:50 = 0.5, 15:55 rain_5m = 0.0 แต่ 15m = 0.5)
  * rain_5m ที่เวลา T = ฝนช่วง (T-5, T] · 15m/30m/1h = ผลรวมย้อนหลังแบบ rolling
  * ช่องเวลาภาพของทีม (slot ปัดลง 10 นาที, S ครอบ S..S+10) -> ฝนของ slot S = rain_5m(S+5) + rain_5m(S+10)
  * '-' บนเว็บ = สถานีไม่รายงาน -> NaN (ห้ามเติม 0)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://weather.bangkok.go.th/rain/RainHistory"
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OSM_FEATURES = HERE.parent / "OpenStreetMap" / "output" / "osm_features.csv"   # camera_id, lat, lon ครบ 100 กล้อง
OM_SUMMARY = HERE.parent / "Open-Meteo" / "output" / "rain_summary.csv"
TZ = "Asia/Bangkok"
STUDY_START, STUDY_END = date(2026, 8, 25), date(2026, 8, 31)
DAY_START, DAY_END = "06:00", "21:00"
WINDOW_MIN = 30
DELAY_S = 1.0
RETRIES = 3
ENC = "utf-8-sig"
RAIN_COLS = ["rain_5m", "rain_15m", "rain_30m", "rain_1h"]   # เว็บมี 3h/6h/12h/24h ด้วย แต่ไม่ใช้


# ---------------------------------------------------------------- ช่วงเวลาที่จะค้น
def windows(d: date) -> list[tuple[str, str]]:
    """06:00-06:25, 06:30-06:55, ..., 20:30-21:00 (ช่วงสุดท้ายรวม 21:00) — เว็บนับรวมปลายทั้งสองข้าง"""
    t = datetime.combine(d, datetime.strptime(DAY_START, "%H:%M").time())
    end_day = datetime.combine(d, datetime.strptime(DAY_END, "%H:%M").time())
    out = []
    while t < end_day:
        e = t + timedelta(minutes=WINDOW_MIN - 5)
        if e + timedelta(minutes=5) >= end_day:
            e = end_day
        out.append((t.strftime("%H:%M"), e.strftime("%H:%M")))
        t += timedelta(minutes=WINDOW_MIN)
    return out


def raw_path(raw_dir: Path, d: date, start: str) -> Path:
    return raw_dir / f"rain_{d:%Y%m%d}_{start.replace(':', '')}.html"


def log(msg: str, logfile: Path | None = None):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- 1) scrape -> HTML ดิบ
def scrape(dates: list[date], raw_dir: Path, limit: int | None = None, headed: bool = False) -> int:
    from playwright.sync_api import sync_playwright

    raw_dir.mkdir(parents=True, exist_ok=True)
    logfile = raw_dir.parent / "scrape_log.txt"
    jobs = [(d, s, e) for d in dates for s, e in windows(d) if not raw_path(raw_dir, d, s).exists()]
    total = sum(len(windows(d)) for d in dates)
    log(f"[scrape] ต้องดึง {len(jobs)} จาก {total} ช่วง (ที่เหลือมีไฟล์ดิบแล้ว)", logfile)
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        return 0

    done = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not headed)
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
        for i, (d, s, e) in enumerate(jobs, 1):
            ddmmyyyy = d.strftime("%d/%m/%Y")   # ช่องวันที่ในฟอร์มเป็น ค.ศ. (ตารางผลเป็น พ.ศ.)
            for attempt in range(1, RETRIES + 1):
                t0 = time.time()
                try:
                    page.wait_for_selector("#btnSearch", timeout=60_000)
                    page.evaluate(
                        """([d, s, e]) => {
                            $('#datePick_start').closest('.input-group.date').datepicker('update', d);
                            $('#datePick_end').closest('.input-group.date').datepicker('update', d);
                            $('#StationTime_start').val(s);
                            $('#StationTime_end').val(e);
                            $('#rain_station').val('0').trigger('change');          // ทุกสถานี
                            $('#rain_field_selected').val('0').trigger('change');   // ไม่กรองค่าฝน
                        }""", [ddmmyyyy, s, e])
                    # server ตอบช้า (~25 วินาที) -> ดัก response ของ POST เอง ไม่ให้ click รอ navigation
                    with page.expect_response(lambda r: r.request.method == "POST" and r.url.startswith(URL),
                                              timeout=180_000) as resp:
                        page.click("#btnSearch", no_wait_after=True)
                    html = resp.value.text()
                    page.wait_for_load_state("domcontentloaded", timeout=180_000)
                    n = len(re.findall(r"<tr[^>]*>\s*<td[^>]*>\s*RF\.", html))
                    if "เกิน 1000" in html:
                        raise RuntimeError("เว็บแจ้งข้อมูลเกิน 1000 แถว")
                    if n == 0:
                        raise RuntimeError("ได้ 0 แถว (ฟอร์มอาจไม่รับวันที่)")
                    tmp = raw_path(raw_dir, d, s).with_suffix(".part")
                    tmp.write_text(html, encoding="utf-8")
                    tmp.rename(raw_path(raw_dir, d, s))
                    done += 1
                    log(f"[{i}/{len(jobs)}] {d} {s}-{e}: {n} แถว ({time.time() - t0:.1f} วินาที)", logfile)
                    break
                except Exception as ex:   # noqa: BLE001 — log แล้วลองใหม่
                    log(f"[{i}/{len(jobs)}] {d} {s}-{e} ครั้งที่ {attempt} ล้ม: {str(ex)[:150]}", logfile)
                    if attempt == RETRIES:
                        log(f"[FAILED] {d} {s}-{e} — รันใหม่จะดึงช่วงนี้ต่อ", logfile)
                    else:
                        time.sleep(2 ** attempt * 2)
                        try:
                            page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
                        except Exception:   # noqa: BLE001
                            pass
            time.sleep(DELAY_S)
        browser.close()
    return done


# ---------------------------------------------------------------- 2) parse HTML ดิบ -> ตาราง
def parse_stations(html: str) -> pd.DataFrame:
    """JSON array `datawater = [...]` ใน inline script มีพิกัดทุกสถานี"""
    m = re.search(r"datawater\s*=\s*(\[.*?\])\s*;", html, re.S)
    if not m:
        raise SystemExit("ไม่เจอ datawater ใน HTML ดิบ — หน้าเว็บอาจเปลี่ยน")
    st = pd.DataFrame(json.loads(m.group(1)))
    out = pd.DataFrame({
        "station_id": st["rain_code"].str.strip(),
        "rain_id": st["rain_id"],
        "name": st.get("rain_shortname", st["rain_name"]).fillna(st["rain_name"]),
        "name_en": st.get("rain_name_en"),
        "district": st["district_name"],
        "district_en": st.get("district_name_en"),
        "lat": pd.to_numeric(st["latitude"], errors="coerce"),
        "lon": pd.to_numeric(st["longitude"], errors="coerce"),
    })
    # พิกัด 0 หรืออยู่นอก กทม. = ใช้ไม่ได้
    bad = ~out["lat"].between(13.4, 14.1) | ~out["lon"].between(100.2, 101.0)
    out.loc[bad, ["lat", "lon"]] = np.nan
    return out.drop_duplicates("station_id").sort_values("station_id").reset_index(drop=True)


def parse_rain(html: str) -> pd.DataFrame:
    tables = pd.read_html(StringIO(html), attrs={"id": "example"}, flavor="lxml")
    t = tables[0]
    t = t.iloc[:, :8]
    t.columns = ["station_id", "district", "name", "datetime_be"] + RAIN_COLS
    t = t[t["station_id"].astype(str).str.startswith("RF.")]
    dt = pd.to_datetime(t["datetime_be"].str.replace(
        r"(\d{2}/\d{2}/)(\d{4})", lambda m: m.group(1) + str(int(m.group(2)) - 543), regex=True),
        format="%d/%m/%Y %H:%M")
    out = pd.DataFrame({"station_id": t["station_id"].str.strip(), "ts": dt.dt.tz_localize(TZ),
                        "name": t["name"], "district": t["district"]})
    for c in RAIN_COLS:
        out[c] = pd.to_numeric(t[c].replace("-", np.nan), errors="coerce")
    return out


def parse_all(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(raw_dir.glob("rain_*.html"))
    if not files:
        raise SystemExit(f"ไม่มี HTML ดิบใน {raw_dir} — รัน scrape ก่อน")
    stations = parse_stations(files[0].read_text(encoding="utf-8"))
    rain = pd.concat([parse_rain(f.read_text(encoding="utf-8")) for f in files], ignore_index=True)
    n_dup = rain.duplicated(["station_id", "ts"]).sum()
    rain = rain.drop_duplicates(["station_id", "ts"])
    # สถานีที่อยู่ในตารางแต่ไม่อยู่ใน datawater (ไม่มีพิกัด) -> ใส่ไว้ใน bma_stations ด้วย lat/lon = NaN
    extra = (rain[~rain["station_id"].isin(stations["station_id"])]
             .drop_duplicates("station_id")[["station_id", "name", "district"]])
    if len(extra):
        print(f"[parse] สถานีไม่มีพิกัดใน datawater: {', '.join(extra['station_id'])}")
        stations = pd.concat([stations, extra], ignore_index=True).sort_values("station_id").reset_index(drop=True)
    rain = rain.drop(columns=["name", "district"])
    print(f"[parse] {len(files)} ไฟล์ -> {len(rain):,} แถว (ตัดซ้ำ {n_dup}) · สถานีทั้งหมด {len(stations)}")

    # grid ครบ: ทุกสถานี x ทุก 5 นาที 06:00-21:00 ของวันที่มีไฟล์ดิบ
    days = sorted({re.search(r"rain_(\d{8})_", f.name).group(1) for f in files})
    ts = pd.DatetimeIndex(np.concatenate([
        pd.date_range(f"{d} {DAY_START}", f"{d} {DAY_END}", freq="5min").values for d in days]))
    ts = ts.tz_localize(TZ)
    ids = sorted(set(stations["station_id"]) | set(rain["station_id"]))
    grid = pd.MultiIndex.from_product([ids, ts], names=["station_id", "ts"])
    rain = rain.set_index(["station_id", "ts"]).reindex(grid).reset_index()
    return stations, rain


# ---------------------------------------------------------------- 3) กล้อง -> สถานีใกล้สุด
def norm_id(v) -> str:
    """'011', 'CAM11', 11.0 -> '11' (เหมือน open_meteo.py / osm.py)"""
    m = re.search(r"\d+", str(v).split(".")[0])
    return str(int(m.group())) if m else str(v).strip()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def camera_map(stations: pd.DataFrame, rain: pd.DataFrame, cameras_csv: Path) -> pd.DataFrame:
    cams = pd.read_csv(cameras_csv, encoding=ENC, dtype=str)
    cols = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cams.columns}
    cams = pd.DataFrame({
        "camera_id": cams[cols.get("cameraid", "camera_id")].map(norm_id),
        "lat": pd.to_numeric(cams[cols.get("lat", "latitude")], errors="coerce"),
        "lon": pd.to_numeric(cams[cols.get("lon") or cols.get("long") or cols["longitude"]], errors="coerce"),
    }).drop_duplicates("camera_id")
    # ใช้เฉพาะสถานีที่มีพิกัด และรายงานข้อมูลอย่างน้อย 50% ของช่องเวลา
    # คิด coverage เฉพาะช่วงเวลาที่ดึงมาแล้ว (ช่วงที่มีอย่างน้อย 1 สถานีรายงาน)
    seen = rain.loc[rain["rain_5m"].notna(), "ts"].unique()
    cover = rain[rain["ts"].isin(seen)].groupby("station_id")["rain_5m"].apply(lambda s: s.notna().mean())
    ok = stations[stations["lat"].notna() & stations["station_id"].map(cover).fillna(0).ge(0.5)]
    d = haversine_km(cams["lat"].values[:, None], cams["lon"].values[:, None],
                     ok["lat"].values[None, :], ok["lon"].values[None, :])
    j = np.nanargmin(d, axis=1)
    return pd.DataFrame({
        "camera_id": cams["camera_id"].values,
        "station_id": ok["station_id"].values[j],
        "station_name": ok["name"].values[j],
        "distance_km": d[np.arange(len(cams)), j].round(3),
    })


# ---------------------------------------------------------------- สรุป
def summarize(stations: pd.DataFrame, rain: pd.DataFrame, cmap: pd.DataFrame, out_dir: Path):
    print(f"\n[bma_stations] {len(stations)} สถานี · ไม่มีพิกัด {stations['lat'].isna().sum()}")
    print(f"[bma_rain] {len(rain):,} แถว · {rain['station_id'].nunique()} สถานี · "
          f"{rain['ts'].min()} → {rain['ts'].max()}")
    na = rain.groupby("station_id")["rain_5m"].apply(lambda s: s.isna().mean())
    print(f"  NaN rain_5m รวม {rain['rain_5m'].isna().mean():.1%} · สถานีที่ไม่มีข้อมูลเลย {int((na == 1).sum())} · "
          f"NaN > 20%: {int(((na > 0.2) & (na < 1)).sum())}")

    r = rain.assign(date=rain["ts"].dt.date)
    wet = r[r["rain_5m"] > 0]
    daily = pd.DataFrame({
        "n_station_reporting": r[r["rain_5m"].notna()].groupby("date")["station_id"].nunique(),
        "n_station_wet": wet.groupby("date")["station_id"].nunique(),
        "wet_records": wet.groupby("date").size(),
        "max_5m": r.groupby("date")["rain_5m"].max(),
    }).fillna({"n_station_wet": 0, "wet_records": 0}).astype({"n_station_wet": int, "wet_records": int})
    tot = r.groupby(["date", "station_id"])["rain_5m"].sum(min_count=1).groupby("date")
    daily["max_station_total_mm"] = tot.max()
    daily["mean_station_total_mm"] = tot.mean().round(2)
    daily.to_csv(out_dir / "bma_rain_daily.csv", encoding=ENC)
    print("\n[ฝนรายวัน 06:00-21:00]\n" + daily.to_string())
    if OM_SUMMARY.exists():
        om = pd.read_csv(OM_SUMMARY, encoding=ENC)
        print("\n[เทียบ Open-Meteo rain_summary.csv]\n" +
              om[["date", "rain_hours_0600_2100", "max_mm", "n_events"]].to_string(index=False))

    dk = cmap["distance_km"]
    print(f"\n[camera_rain_map] {len(cmap)} กล้อง · ระยะ min {dk.min():.2f} / median {dk.median():.2f} / "
          f"max {dk.max():.2f} กม. · > 3 กม.: {int((dk > 3).sum())} · > 5 กม.: {int((dk > 5).sum())}")
    far = cmap[dk > 3].sort_values("distance_km", ascending=False)
    if len(far):
        print(far.to_string(index=False))


# ---------------------------------------------------------------- run (Prefect เรียก)
def run(input_path: Path | None = None, output_path: Path | None = None, dates: list[date] | None = None,
        limit: int | None = None, from_raw: bool = False, headed: bool = False) -> pd.DataFrame:
    """input_path = csv พิกัดกล้อง (ค่าเริ่มต้น osm_features.csv) · output_path = โฟลเดอร์ผลลัพธ์"""
    out_dir = Path(output_path) if output_path else OUT
    raw_dir = out_dir / "raw"
    cameras_csv = Path(input_path) if input_path else OSM_FEATURES
    if dates is None:
        dates = [STUDY_START + timedelta(days=i) for i in range((STUDY_END - STUDY_START).days + 1)]
    if not from_raw:
        scrape(dates, raw_dir, limit=limit, headed=headed)

    stations, rain = parse_all(raw_dir)
    cmap = camera_map(stations, rain, cameras_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in [("bma_stations", stations), ("bma_rain", rain), ("camera_rain_map", cmap)]:
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding=ENC)
    summarize(stations, rain, cmap, out_dir)
    return rain


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", action="append", help="YYYY-MM-DD (ใส่ซ้ำได้; ค่าเริ่มต้น 25-31 ส.ค. 2026)")
    ap.add_argument("--limit", type=int, default=None, help="ดึงแค่ N ช่วงแรกที่ยังไม่มี (โหมดทดสอบ)")
    ap.add_argument("--from-raw", action="store_true", help="ไม่เปิดเว็บ parse จาก HTML ดิบที่เซฟไว้")
    ap.add_argument("--headed", action="store_true", help="เปิดหน้าต่าง browser ให้เห็น")
    ap.add_argument("--cameras", type=Path, default=None, help="csv พิกัดกล้อง (ค่าเริ่มต้น osm_features.csv)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    dates = [date.fromisoformat(d) for d in a.date] if a.date else None
    run(a.cameras, a.out, dates, a.limit, a.from_raw, a.headed)


if __name__ == "__main__":
    main()
