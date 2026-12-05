"""Bangkok Pulse — Prefect flow รันทั้ง pipeline ได้ในคำสั่งเดียว

    python flows/pipeline.py                 # รันขั้นที่ยังไม่มีผล ข้ามขั้นที่มีผลแล้ว
    python flows/pipeline.py --from 07       # บังคับรันใหม่ตั้งแต่ขั้น 07 (07, 09–13)
    python flows/pipeline.py --force         # บังคับรันใหม่ทุกขั้น (รวม scrape + YOLO ใช้เวลานาน)
    python flows/pipeline.py --skip-scrape   # ไม่แตะ web-scrape/ ใช้ข้อมูลที่ดึงไว้แล้ว
    python flows/pipeline.py --serve         # เปิดค้างไว้ แล้วกด Run ใน Prefect UI (http://127.0.0.1:4200)

ห่อสคริปต์เดิมผ่าน subprocess โดยไม่แก้สคริปต์ ลำดับ:

    Scrape   : OSM → BMA-Rain (ใช้พิกัดกล้องจาก OSM) ‖ Open-Meteo ‖ Traffy
    Image    : 01 parse_qc → 02 camera_audit → 03 preprocess → 04 detect (YOLO)
               → 05 ROI [ขั้นมือ: ตรวจว่ามี roi.json] → 06 density
    Fact     : 07 build_fact (density + ฝน + OSM + Traffy)
    Validate : 08 sample [ขั้นมือ: ตรวจว่ามีไฟล์นับมือ] → 09 eval
    Analysis : 10 A1 ‖ 11 A2 ‖ 12 A3 ‖ 13 A4–A5  → app/ (Streamlit) อ่านผล

ขั้น 05 (วาด ROI) และ 08 (ทีมนับรถในภาพ) ต้องทำด้วยมือ flow จึงตรวจแค่ว่ามีไฟล์ผลอยู่
ถ้าไม่มีจะหยุดพร้อมบอกคำสั่งที่ต้องรันเอง
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "step1"
OUT = S1 / "output"
WS = ROOT / "web-scrape"


class Step:
    def __init__(self, key: str, label: str, script: Path, outputs: list[Path], args: list[str] | None = None):
        self.key, self.label, self.script = key, label, script
        self.outputs, self.args = outputs, args or []


STEPS = {
    "osm": Step("osm", "Scrape OSM", WS / "OpenStreetMap/osm.py",
                [WS / "OpenStreetMap/output/osm_features.parquet", WS / "OpenStreetMap/output/osm_features.csv"]),
    "bma": Step("bma", "Scrape BMA-Rain (Playwright)", WS / "BMA-Rain/bma_rain.py",
                [WS / "BMA-Rain/output/bma_rain.parquet", WS / "BMA-Rain/output/camera_rain_map.parquet"]),
    "meteo": Step("meteo", "Scrape Open-Meteo", WS / "Open-Meteo/open_meteo.py",
                  [WS / "Open-Meteo/output/weather_om.parquet"]),
    "traffy": Step("traffy", "Prepare Traffy", WS / "Traffy/prepare_traffy.py",
                   [WS / "Traffy/Traffy_data/traffy.parquet"],
                   ["--output-dir", str(WS / "Traffy/Traffy_data")]),
    "01": Step("01", "01 parse + QC", S1 / "01_parse_qc.py",
               [OUT / "01_parse_qc/images.parquet", OUT / "01_parse_qc/coverage_by_camera.csv"]),
    "02": Step("02", "02 camera audit", S1 / "02_camera_audit.py", [OUT / "02_camera_audit/camera_audit.csv"]),
    "03": Step("03", "03 preprocess examples", S1 / "03_preprocess.py",
               [OUT / "03_preprocess/preprocess_examples.jpg"]),
    "04": Step("04", "04 detect (YOLO)", S1 / "04_detect.py",
               [OUT / "04_detect/detections.parquet", OUT / "04_detect/processed.parquet"]),
    "06": Step("06", "06 count density", S1 / "06_count_density.py",
               [OUT / "06_density/traffic_10min.parquet"]),
    "07": Step("07", "07 build fact", S1 / "07_build_fact.py", [OUT / "07_fact/fact_traffic.parquet"]),
    "09": Step("09", "09 validation eval", S1 / "09_validation_eval.py", [OUT / "09_validation/metrics.csv"]),
    "10": Step("10", "10 A1 direction", S1 / "10_a1_contraflow.py", [OUT / "10_a1/summary.txt"]),
    "11": Step("11", "11 A2 rain", S1 / "11_a2_rain.py", [OUT / "11_a2/summary.txt"]),
    "12": Step("12", "12 A3 cluster", S1 / "12_a3_cluster.py", [OUT / "12_a3/summary.txt"]),
    "13": Step("13", "13 A4–A5 school + Traffy", S1 / "13_a4_a5.py", [OUT / "13_a4_a5/summary.txt"]),
}

GATES = {  # ขั้นที่คนต้องทำเอง: ไฟล์ที่ต้องมี + คำสั่งที่ต้องรันถ้ายังไม่มี
    "05": ("05 ROI (วาดด้วยมือ)", [OUT / "05_roi/roi.json"], "python step1/05_draw_roi.py"),
    "08": ("08 validation (ทีมนับมือ)", [OUT / "08_validation/validation_labels_counted.xlsx"],
           "python step1/08_validation_sample.py แล้วนับรถใน validation_labels.xlsx "
           "เซฟเป็น validation_labels_counted.xlsx"),
}


def should_run(step: Step, force: bool, from_step: str | None) -> tuple[bool, str]:
    if force:
        return True, "--force"
    if from_step and step.key.isdigit() and step.key >= from_step:
        return True, f"--from {from_step}"
    missing = [p for p in step.outputs if not p.exists()]
    if missing:
        return True, f"ยังไม่มี {missing[0].relative_to(ROOT)}"
    return False, "มีผลอยู่แล้ว"


@task(task_run_name="{key}", retries=0)
def run_step(key: str, force: bool = False, from_step: str | None = None) -> str:
    log = get_run_logger()
    step = STEPS[key]
    go, why = should_run(step, force, from_step)
    if not go:
        log.info(f"ข้าม {step.label} ({why})")
        return "skipped"
    log.info(f"รัน {step.label} ({why})")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    proc = subprocess.run([sys.executable, str(step.script), *step.args], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = "\n".join((proc.stdout or "").strip().splitlines()[-15:])
    if tail:
        log.info(tail)
    if proc.returncode != 0:
        raise RuntimeError(f"{step.label} ล้มเหลว (exit {proc.returncode})\n{(proc.stderr or '')[-3000:]}")
    missing = [p for p in step.outputs if not p.exists()]
    if missing:
        raise RuntimeError(f"{step.label} รันจบแต่ไม่มีไฟล์ {missing[0].relative_to(ROOT)}")
    return "ran"


# scraper ใช้เน็ต จึงให้ลองใหม่ได้
run_scrape = run_step.with_options(retries=2, retry_delay_seconds=30)


@task(task_run_name="gate-{key}")
def check_gate(key: str) -> str:
    label, files, how = GATES[key]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise RuntimeError(f"{label}: ยังไม่มี {missing[0].relative_to(ROOT)} — ต้องทำเองก่อน: {how}")
    get_run_logger().info(f"{label}: มีไฟล์ผลแล้ว ใช้ต่อได้")
    return "ok"


@flow(name="bangkok-pulse", log_prints=True)
def pipeline(force: bool = False, from_step: str | None = None, skip_scrape: bool = False) -> dict:
    from_step = str(from_step).strip().zfill(2) if from_step else None  # กรอก "7" ใน UI ได้
    kw = dict(force=force, from_step=from_step)
    res: dict[str, object] = {}

    # Scrape: OSM ก่อน BMA (BMA ใช้พิกัดกล้องจาก osm_features.csv), อีกสองตัวขนานกัน
    scrape = []
    if not skip_scrape:
        osm = run_scrape.submit("osm", **kw)
        scrape = [run_scrape.submit("bma", wait_for=[osm], **kw), osm,
                  run_scrape.submit("meteo", **kw), run_scrape.submit("traffy", **kw)]

    # Image: 01 → 02 → 03 → 04 → [05] → 06
    s01 = run_step.submit("01", **kw)
    s02 = run_step.submit("02", wait_for=[s01], **kw)
    s03 = run_step.submit("03", wait_for=[s01], **kw)
    s04 = run_step.submit("04", wait_for=[s01], **kw)
    g05 = check_gate.submit("05", wait_for=[s02])
    s06 = run_step.submit("06", wait_for=[s04, g05], **kw)

    # Fact: density + ข้อมูลที่ scrape มา
    s07 = run_step.submit("07", wait_for=[s06, *scrape], **kw)

    # Validation: [08] → 09
    g08 = check_gate.submit("08", wait_for=[s07])
    s09 = run_step.submit("09", wait_for=[g08], **kw)

    # Analysis ขนานกัน
    analysis = [run_step.submit(k, wait_for=[s07], **kw) for k in ("10", "11", "12", "13")]

    for name, fut in [*zip(("bma", "osm", "meteo", "traffy"), scrape),
                      ("01", s01), ("02", s02), ("03", s03), ("04", s04), ("05", g05), ("06", s06),
                      ("07", s07), ("08", g08), ("09", s09),
                      *zip(("10", "11", "12", "13"), analysis)]:
        res[name] = fut.result()
    print("สรุป: " + " · ".join(f"{k}={v}" for k, v in sorted(res.items())))
    print("เปิด dashboard: python -m streamlit run app/streamlit_app.py")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bangkok Pulse end-to-end pipeline (Prefect)")
    ap.add_argument("--force", action="store_true", help="บังคับรันใหม่ทุกขั้น")
    ap.add_argument("--from", dest="from_step", metavar="NN", help="บังคับรันใหม่ตั้งแต่ขั้น NN เช่น 07")
    ap.add_argument("--skip-scrape", action="store_true", help="ไม่รัน web-scrape/")
    ap.add_argument("--serve", action="store_true",
                    help="เปิด deployment 'bangkok-pulse' ค้างไว้ให้กด Run จาก Prefect UI (ต้องเปิด prefect server start ก่อน)")
    a = ap.parse_args()
    if a.serve:
        os.chdir(ROOT)
        pipeline.serve(name="bangkok-pulse", description="รันทั้ง pipeline: scrape → 01–13 → ผลที่ dashboard อ่าน",
                       tags=["bangkok-pulse"])
        sys.exit(0)
    if a.from_step:
        a.from_step = a.from_step.zfill(2)
    pipeline(force=a.force, from_step=a.from_step, skip_scrape=a.skip_scrape)
