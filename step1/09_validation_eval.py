"""
09_validation_eval.py — ขั้น 6.2 ส่วน B: ประเมิน YOLO เทียบนับมือ 100 ภาพ

input  : step1/output/08_validation/validation_labels_counted.xlsx (แท็บ Batch1–4 · ดึงเฉพาะแถว batch = N)
         + ข้อมูลกรอบ YOLO ผ่าน load() ของ 08_validation_sample.py (ROI, static flag เหมือน 06)
output : step1/output/09_validation/
  metrics.csv              กลุ่ม × split × แบบ (all / no_unsure) : MAE, bias, k, recall, precision + 95% CI
  conf_sweep.csv           conf 0.10–0.40 : MAE, bias, k ต่อ split (และกลุ่ม)
  per_image.csv            ค่าต่อภาพ + residual
  scatter_by_stratum.png   YOLO เทียบ truth แยก 4 กลุ่ม
  summary.txt

นิยาม
  truth  = manual_two_wheel + manual_four_plus − n(parked_ids) − parked_no_box   (รถที่วิ่ง/รอไฟ ไม่รวมรถจอด)
  YOLO   = กรอบใน ROI, conf ≥ 0.25, ไม่ static (= yolo_two_wheel + yolo_four_plus)
  tp     = YOLO − กรอบใน false_ids ที่ถูกนับ − กรอบใน parked_ids ที่ถูกนับ
  k      = ΣYOLO / Σtruth · recall = Σtp / Σtruth · precision = Σtp / ΣYOLO
  bootstrap 2,000 รอบ สุ่มรายกล้อง (with replacement) ภายในแต่ละ cell
"""
import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INP = HERE / "output" / "08_validation" / "validation_labels_counted.xlsx"
OUT = HERE / "output" / "09_validation"

SEED = 42
N_BOOT = 2000
SWEEP = np.round(np.arange(0.10, 0.401, 0.05), 2)
STRATA = ["day", "night", "rain", "dense"]
C_TUNE, C_TEST = "#257de0", "#f47230"   # categorical slot 1–2 (validated pair)

spec = importlib.util.spec_from_file_location("s08", HERE / "08_validation_sample.py")
s08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s08)
CONF = s08.CONF


def parse_ids(v):
    if pd.isna(v):
        return []
    return [int(float(t)) for t in re.findall(r"\d+(?:\.\d+)?", str(v))]


def num(v):
    return 0.0 if pd.isna(v) else float(v)


def load_labels():
    x = pd.read_excel(INP, sheet_name=None)
    lab = pd.concat([x[f"Batch{n}"][x[f"Batch{n}"].batch == n] for n in range(1, 5)], ignore_index=True)
    assert len(lab) == 100 and lab.sample_id.is_unique, (len(lab), lab.sample_id.duplicated().sum())
    assert lab[["manual_two_wheel", "manual_four_plus"]].notna().all().all(), "manual_* ว่าง"
    lab["parked_list"] = lab.parked_ids.map(parse_ids)
    lab["false_list"] = lab.false_ids.map(parse_ids)
    for c in ["parked_no_box", "missed", "unsure"]:
        lab[c] = lab[c].map(num)
    lab["manual"] = lab.manual_two_wheel + lab.manual_four_plus
    lab["truth"] = lab.manual - lab.parked_list.map(len) - lab.parked_no_box
    lab["camera_id"] = lab.camera_id.astype(str)
    return lab


def box_table(lab, det):
    """กรอบของแต่ละภาพพร้อมเลขกำกับแบบเดียวกับ draw_sheet ของ 08 (เรียง conf มาก→น้อย เริ่ม 1)"""
    rows = []
    for r in lab.itertuples():
        d = det[det.path == r.path].sort_values(["conf"], ascending=False).copy()
        d["box_id"] = np.arange(1, len(d) + 1)
        d["sample_id"] = r.sample_id
        d["is_false"] = d.box_id.isin(r.false_list)
        d["is_parked"] = d.box_id.isin(r.parked_list)
        rows.append(d[["sample_id", "box_id", "conf", "static", "vehicle_group", "is_false", "is_parked"]])
    return pd.concat(rows, ignore_index=True)


def counts_at(boxes, lab, conf):
    b = boxes[(boxes.conf >= conf) & ~boxes.static]
    g = b.groupby("sample_id")
    out = pd.DataFrame({"yolo": g.size(),
                        "yolo_false": g.is_false.sum(),
                        "yolo_parked": g.is_parked.sum()})
    return out.reindex(lab.sample_id, fill_value=0).astype(int)


def stats(df):
    t, y = df.truth.to_numpy(float), df.yolo.to_numpy(float)
    st, sy = t.sum(), y.sum()
    tp = (df.yolo - df.yolo_false - df.yolo_parked).sum() if "yolo_false" in df else np.nan
    return dict(MAE=np.abs(y - t).mean(), bias=(y - t).mean(),
                k=sy / st if st else np.nan,
                recall=tp / st if st else np.nan,
                precision=tp / sy if sy else np.nan)


def boot(df, rng, keys=("MAE", "bias", "k", "recall", "precision")):
    cams = df.camera_id.unique()
    groups = {c: df[df.camera_id == c] for c in cams}
    res = {k: [] for k in keys}
    for _ in range(N_BOOT):
        pick = rng.choice(cams, size=len(cams), replace=True)
        s = stats(pd.concat([groups[c] for c in pick]))
        for k in keys:
            res[k].append(s[k])
    return {f"{k}_lo": np.nanpercentile(v, 2.5) for k, v in res.items()} | \
           {f"{k}_hi": np.nanpercentile(v, 97.5) for k, v in res.items()}


def metrics_table(per, rng):
    rows = []
    for variant, d0 in [("all", per), ("no_unsure", per[per.unsure != 1])]:
        for split in ["tune", "test", "all"]:
            d1 = d0 if split == "all" else d0[d0.split == split]
            for stratum in STRATA + ["all"]:
                d = d1 if stratum == "all" else d1[d1.stratum == stratum]
                if d.empty:
                    continue
                rows.append(dict(variant=variant, split=split, stratum=stratum,
                                 n_img=len(d), n_cam=d.camera_id.nunique(),
                                 sum_truth=int(d.truth.sum()), sum_yolo=int(d.yolo.sum()),
                                 **stats(d), **boot(d, rng)))
    return pd.DataFrame(rows)


def sweep_table(boxes, lab):
    rows = []
    for c in SWEEP:
        cnt = counts_at(boxes, lab, c)
        per = lab[["sample_id", "split", "stratum", "camera_id", "truth"]].merge(cnt, left_on="sample_id", right_index=True)
        for split in ["tune", "test"]:
            for stratum in STRATA + ["all"]:
                d = per[per.split == split]
                d = d if stratum == "all" else d[d.stratum == stratum]
                s = stats(d)
                if c < CONF:   # กรอบ conf < 0.25 ไม่มีเลข ทีมจึงไม่ได้ตรวจว่าผิด/จอด
                    s["recall"] = s["precision"] = np.nan
                rows.append(dict(conf=c, split=split, stratum=stratum, n_img=len(d), **s))
    return pd.DataFrame(rows)


def scatter(per, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5), sharex=False)
    lim = max(per.truth.max(), per.yolo.max()) + 2
    for ax, s in zip(axes.flat, STRATA):
        d = per[per.stratum == s]
        ax.plot([0, lim], [0, lim], color="#999999", lw=1, ls="--", zorder=1)
        ax.text(lim * 0.97, lim * 0.93, "y = x", ha="right", color="#666666", fontsize=8)
        for split, col, mk in [("tune", C_TUNE, "o"), ("test", C_TEST, "^")]:
            e = d[d.split == split]
            ax.scatter(e.truth, e.yolo, s=46, c=col, marker=mk, edgecolors="white", linewidths=1.5,
                       label=f"{split} (n={len(e)})", zorder=3)
        k = d.yolo.sum() / d.truth.sum()
        ax.set_title(f"{s}  ·  k = {k:.2f}  ·  MAE = {np.abs(d.yolo - d.truth).mean():.1f}",
                     fontsize=10, color="#191919", loc="left")
        ax.set_xlim(-1, lim); ax.set_ylim(-1, lim)
        ax.set_xlabel("truth (manual − parked)", fontsize=9, color="#666666")
        ax.set_ylabel("YOLO (conf ≥ 0.25)", fontsize=9, color="#666666")
        ax.grid(color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#cccccc")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("YOLO vs manual count per image (100 images, points below y=x = undercount)",
                 fontsize=11, color="#191919", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_row(r):
    return (f"{r.stratum:6s} n={r.n_img:3d} cam={r.n_cam:2d} │ MAE {r.MAE:5.2f} [{r.MAE_lo:5.2f},{r.MAE_hi:5.2f}]"
            f" │ bias {r.bias:+6.2f} [{r.bias_lo:+6.2f},{r.bias_hi:+6.2f}]"
            f" │ k {r.k:.2f} [{r.k_lo:.2f},{r.k_hi:.2f}]"
            f" │ recall {r.recall:.2f} │ precision {r.precision:.2f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    lab = load_labels()
    _, _, det = s08.load()
    boxes = box_table(lab, det)

    cnt = counts_at(boxes, lab, CONF)
    per = lab.merge(cnt, left_on="sample_id", right_index=True)
    # ตรวจว่านับ YOLO ใหม่ได้ตรงกับคอลัมน์ใน xlsx
    mism = per[per.yolo != per.yolo_two_wheel + per.yolo_four_plus]
    assert mism.empty, f"YOLO นับใหม่ไม่ตรง xlsx: {mism.sample_id.tolist()}"
    # ตรวจว่าเลขใน false/parked มีกรอบจริง
    n_box = boxes.groupby("sample_id").box_id.max().reindex(lab.sample_id, fill_value=0)
    bad_ids = [(r.sample_id, i) for r in lab.itertuples() for i in r.false_list + r.parked_list
               if i > n_box[r.sample_id]]
    per["residual"] = per.yolo - per.truth
    per["eq_gap"] = per.manual - (per.yolo - per.yolo_false + per.missed + per.parked_no_box)

    met = metrics_table(per, rng)
    sw = sweep_table(boxes, lab)
    tune_all = sw[(sw.split == "tune") & (sw.stratum == "all")]
    best = float(tune_all.loc[tune_all.MAE.idxmin(), "conf"])
    test_all = sw[(sw.split == "test") & (sw.stratum == "all")].set_index("conf")

    keep = ["sample_id", "batch", "stratum", "split", "camera_id", "slot", "light", "bma_rain_level", "unsure",
            "manual", "parked_ids", "parked_no_box", "truth", "yolo", "yolo_false", "yolo_parked",
            "missed", "residual", "eq_gap", "note"]
    per[keep].sort_values("residual").to_csv(OUT / "per_image.csv", index=False, encoding="utf-8-sig")
    met.round(4).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    sw.round(4).to_csv(OUT / "conf_sweep.csv", index=False, encoding="utf-8-sig")
    scatter(per, OUT / "scatter_by_stratum.png")

    L = [f"09 validation eval · {len(per)} ภาพ / {per.camera_id.nunique()} กล้อง · conf {CONF} · bootstrap {N_BOOT} รอบรายกล้อง · seed {SEED}",
         f"Σtruth {int(per.truth.sum())} (manual {int(per.manual.sum())} − รถจอด {int(per.manual.sum() - per.truth.sum())}) · ΣYOLO {int(per.yolo.sum())}",
         f"กรอบ YOLO ที่นับแต่ทีมระบุว่าตีผิด {int(per.yolo_false.sum())} / เป็นรถจอด {int(per.yolo_parked.sum())}",
         f"เลข id ที่ไม่มีกรอบจริง: {bad_ids or 'ไม่มี'}",
         f"สมการ manual = yolo − false + missed + parked_no_box ลงตัว {int((per.eq_gap == 0).sum())}/100", ""]
    for variant in ["all", "no_unsure"]:
        for split in ["test", "tune", "all"]:
            L.append(f"── {variant} · {split} " + "─" * 40)
            m = met[(met.variant == variant) & (met.split == split)]
            L += [fmt_row(r) for r in m.itertuples()]
            L.append("")
    L += ["── conf sweep (ทุกกลุ่มรวม) " + "─" * 30,
          "conf │ tune MAE  bias   k    │ test MAE  bias   k"]
    for c in SWEEP:
        a = tune_all.set_index("conf").loc[c]; b = test_all.loc[c]
        L.append(f"{c:.2f} │ {a.MAE:6.2f} {a.bias:+6.2f} {a.k:5.2f} │ {b.MAE:6.2f} {b.bias:+6.2f} {b.k:5.2f}")
    L += [f"conf ที่ MAE ต่ำสุดบน tune = {best:.2f} → test MAE {test_all.loc[best].MAE:.2f} (เทียบ 0.25 = {test_all.loc[CONF].MAE:.2f})",
          "ข้อจำกัด: กรอบ conf < 0.25 ไม่มีเลขบนภาพ ทีมจึงไม่ได้ตรวจว่าตีผิด/เป็นรถจอดหรือไม่",
          "  → ที่ conf < 0.25 MAE อาจดีขึ้นเพราะกรอบผิดไปหักลบกับรถที่หลุด ไม่ได้แปลว่าแม่นขึ้นจริง · pipeline (06/07) ยังใช้ 0.25", ""]
    kk = met[(met.variant == "all") & (met.split == "all")].set_index("stratum")
    L += ["── ผลกระทบต่อ A2 (ฝน → density) " + "─" * 25,
          f"k: day {kk.loc['day'].k:.2f} · night {kk.loc['night'].k:.2f} · rain {kk.loc['rain'].k:.2f} · dense {kk.loc['dense'].k:.2f}",
          f"ช่วงฝน YOLO นับได้ {kk.loc['rain'].k / kk.loc['day'].k:.0%} ของช่วงกลางวันแห้ง (เทียบสัดส่วนต่อความจริง)",
          "แยกตามแสง (กลุ่ม rain มีภาพกลางคืน/twilight ปน → เทียบเฉพาะกลางวันจะได้ผลของฝนล้วน):"]
    kl = per.groupby(["stratum", "light"]).agg(n=("yolo", "size"), y=("yolo", "sum"), t=("truth", "sum"))
    L += [f"  {s:6s} {l:8s} n={int(r.n):3d}  k {r.y / r.t:.2f}" for (s, l), r in kl.iterrows()]
    rd = kl.loc[("rain", "day")]; dd = kl.loc[("day", "day")]
    L += [f"  ฝน·กลางวัน เทียบ แห้ง·กลางวัน = {(rd.y / rd.t) / (dd.y / dd.t):.0%}",
          "→ ถ้า k ฝน < k แห้ง density ช่วงฝนจะต่ำกว่าความจริงมากกว่าช่วงแห้ง ผลของฝนต่อ density ที่ประเมินได้จึงอาจเพี้ยน",
          "  (ถ้าพบว่าฝนทำให้ density ลด ส่วนหนึ่งอาจมาจาก YOLO มองไม่เห็น) → ควรรายงานผล A2 พร้อมปรับด้วย k หรือใส่เป็นข้อจำกัด"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
