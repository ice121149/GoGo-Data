"""A4 วันธรรมดาเทียบวันหยุด (ช่วงรับส่งนักเรียน) + A5 ตรวจสอบกับ Traffy (GoGo Data v2.md หัวข้อ 3.3)

A4: Δ = density เฉลี่ยวันธรรมดา − วันหยุด ใน school_window (drop_off / pick_up) ต่อกล้อง
    → Spearman กับ n_school (500 ม.) · ทำคู่กับ Δ ช่วงอื่น (none) เป็นตัวเทียบ
    → ใช้เฉพาะช่องแห้ง (bma_rain_level = dry) เพราะวันหยุดทั้ง 2 วันมีฝน · วันหยุดมีแค่ 2 วัน = ข้อสังเกต ไม่ใช่ข้อสรุป
A5: density เฉลี่ยช่วง am_peak + pm_peak วันธรรมดาต่อกล้อง → Spearman กับเรื่องร้องเรียน Traffy 500 ม.

output: step1/output/13_a4_a5/  a4_by_camera.csv, a4_spearman.csv, a4_scatter.png,
                                a5_by_camera.csv, a5_spearman.csv, a5_scatter.png, summary.txt
รัน: PYTHONIOENCODING=utf-8 python step1/13_a4_a5.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent
FACT = ROOT / "output/07_fact/fact_traffic.parquet"
OUT = ROOT / "output/13_a4_a5"
SEED = 42
TRAFFY = ["traffy_traffic_500m", "traffy_road_500m", "traffy_count_500m"]


def cam_mean(d, by):
    """เฉลี่ยต่อ cam×region ก่อน แล้วเฉลี่ยเป็นต่อกล้อง (กล้อง 2 ทิศไม่ได้น้ำหนักเพิ่ม)"""
    return d.groupby(["camera_id", "region"] + by).density.mean().groupby(["camera_id"] + by).mean()


def spearman_ci(x, y, n=2000, seed=SEED):
    r = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    rs = []
    for _ in range(n):
        i = r.integers(0, len(x), len(x))
        if np.unique(x[i]).size > 1 and np.unique(y[i]).size > 1:
            rs.append(stats.spearmanr(x[i], y[i]).statistic)
    return tuple(np.percentile(rs, [2.5, 97.5]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(FACT)
    f["camera_id"] = f.camera_id.astype(int)
    f = f[f.density.notna()]
    meta = f.groupby("camera_id").agg(road=("road_name_en", "first"), n_school=("n_school", "first"),
                                      **{t: (t, "first") for t in TRAFFY})
    L = []

    # ── A4 ──
    rows = []
    for subset, d in (("dry_only", f[f.bma_rain_level == "dry"]), ("all", f)):
        m = cam_mean(d, ["school_window", "day_type"]).unstack("day_type")
        delta = (m.weekday - m.weekend).unstack("school_window")
        delta.columns = [f"delta_{c}" for c in delta.columns]
        delta["delta_school"] = (delta.delta_drop_off + delta.delta_pick_up) / 2
        delta["school_minus_none"] = delta.delta_school - delta.delta_none   # ส่วนต่างเฉพาะช่วงโรงเรียน
        a4 = meta.join(delta, how="inner")
        if subset == "dry_only":
            a4.round(4).to_csv(OUT / "a4_by_camera.csv", encoding="utf-8-sig")
            a4_main = a4
        for col in ("delta_drop_off", "delta_pick_up", "delta_school", "delta_none", "school_minus_none"):
            x = a4[["n_school", col]].dropna()
            s = stats.spearmanr(x.n_school, x[col])
            lo, hi = spearman_ci(x.n_school.values, x[col].values)
            rows.append(dict(subset=subset, delta=col, n=len(x), mean_delta=x[col].mean(),
                             rho=s.statistic, ci_lo=lo, ci_hi=hi, p=s.pvalue))
    a4s = pd.DataFrame(rows)
    a4s.round(4).to_csv(OUT / "a4_spearman.csv", index=False)
    L += ["13 A4 · Δ = weekday − weekend (density เฉลี่ยต่อกล้อง) · Spearman กับ n_school (500 ม.) · bootstrap 2000 รอบ",
          "dry_only = ใช้เฉพาะช่องที่ BMA แห้ง (หลัก) · all = ทุกช่อง",
          a4s.round(3).to_string(index=False), "",
          f"กล้องที่ n_school = 0: {(a4_main.n_school == 0).sum()} · ค่ามัธยฐาน n_school {a4_main.n_school.median():.0f}"
          f" · max {a4_main.n_school.max():.0f}",
          "⚠️ วันหยุดมีแค่ 29–30 ส.ค. และฝนตกทั้ง 2 วัน → ข้อสังเกตเท่านั้น", ""]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a, col, t in ((ax[0], "delta_drop_off", "drop-off 06:30–08:00"), (ax[1], "delta_pick_up", "pick-up 15:00–16:30")):
        a.scatter(a4_main.n_school, a4_main[col], s=20, alpha=0.7)
        a.axhline(0, color="#999", lw=0.8)
        r = a4s[(a4s.subset == "dry_only") & (a4s.delta == col)].iloc[0]
        a.set_title(f"{t} · ρ {r.rho:+.2f} (p={r.p:.2g})", loc="left", fontsize=10)
        a.set_xlabel("schools within 500 m (OSM)")
    ax[0].set_ylabel("weekday − weekend density (dry slots)")
    fig.suptitle("A4 school-run effect (observation only: 2 weekend days)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "a4_scatter.png", dpi=130)
    plt.close(fig)

    # ── A5 ──
    wk = f[(f.day_type == "weekday") & f.time_band.isin(["am_peak", "pm_peak"])]
    a5 = meta.join(cam_mean(wk, []).rename("peak_density"), how="inner")
    a5.round(4).to_csv(OUT / "a5_by_camera.csv", encoding="utf-8-sig")
    rows = []
    for t in TRAFFY:
        s = stats.spearmanr(a5.peak_density, a5[t])
        lo, hi = spearman_ci(a5.peak_density.values, a5[t].values)
        rows.append(dict(traffy=t, n=len(a5), rho=s.statistic, ci_lo=lo, ci_hi=hi, p=s.pvalue,
                         cams_with_any=int((a5[t] > 0).sum())))
    a5s = pd.DataFrame(rows)
    a5s.round(4).to_csv(OUT / "a5_spearman.csv", index=False)
    L += ["13 A5 · density เฉลี่ย am_peak + pm_peak วันธรรมดา ต่อกล้อง · Spearman กับ Traffy (รัศมี 500 ม., ส.ค.)",
          a5s.round(3).to_string(index=False), "",
          "หมายเหตุ: กล้องที่อยู่ใกล้กันใช้เรื่องร้องเรียนชุดเดียวกัน (เช่น 224/225 = 35 เรื่อง) → จุดข้อมูลไม่อิสระกันเต็มที่",
          "Traffy มี bias ว่าใครร้องเรียน → ใช้เป็น sanity check ไม่ใช่ ground truth"]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(a5.traffy_traffic_500m, a5.peak_density, s=20, alpha=0.7, label="traffic tickets")
    ax.scatter(a5.traffy_road_500m, a5.peak_density, s=20, alpha=0.5, marker="x", label="road tickets")
    r = a5s.set_index("traffy")
    ax.set_title(f"A5 peak density vs Traffy 500 m · ρ traffic {r.rho['traffy_traffic_500m']:+.2f} · "
                 f"road {r.rho['traffy_road_500m']:+.2f}", loc="left", fontsize=10)
    ax.set_xlabel("Traffy tickets within 500 m (Aug)")
    ax.set_ylabel("weekday peak density")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "a5_scatter.png", dpi=130)
    plt.close(fig)

    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
