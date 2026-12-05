"""A2 ผลของฝนต่อ density (GoGo Data v2.md หัวข้อ 3.3)

input : step1/output/07_fact/fact_traffic.parquet
output: step1/output/11_a2/
  a2_delta_by_camera.csv   Δ เฉลี่ยต่อ กล้อง×region (raw / k-adjusted / day-only) + Traffy น้ำท่วม
  a2_tests.csv             Wilcoxon / dose-response / regression / Mann-Whitney ทุกแบบ
  a2_lag.csv               Δ รอบเวลาฝนหยุด −1 ถึง +3 ชม.
  a2_rank_top10.png, a2_dose.png, a2_lag.png
  summary.txt

นิยาม
  ฝน     = bma_rain_level (สถานี BMA ใกล้สุด) · robustness ใช้ rain_level ของ Open-Meteo
  baseline = median density ของช่อง "แห้งสะอาด" (ไม่มีฝนใน 3 ชม. ก่อนหน้า ที่สถานีเดียวกัน)
             ต่อ camera × region × hour × day_type (ต้องมี ≥ 3 ช่อง)
  Δ      = density − baseline (เทียบแบบจับคู่ กล้องและชั่วโมงเดียวกัน)
  k-adjusted: density / k ตามแสง×ฝน จาก 09_validation (ชดเชยที่ YOLO มองเห็นน้อยลงตอนฝน/กลางคืน)

รัน: PYTHONIOENCODING=utf-8 python step1/11_a2_rain.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent
FACT = ROOT / "output/07_fact/fact_traffic.parquet"
OUT = ROOT / "output/11_a2"

CLEAN_H = 3            # ช่องแห้งที่ใช้เป็น baseline ต้องไม่มีฝนใน 3 ชม. ก่อนหน้า
MIN_BASE = 3           # baseline ต้องมีอย่างน้อย 3 ช่อง
MIN_RAIN_SLOTS = 18    # จัดอันดับเฉพาะ กล้อง×region ที่มีฝน ≥ 3 ชม. (18 ช่อง)
SEED = 42
# k จาก 09_validation/summary.txt (all 100 ภาพ) · twilight ไม่มีตัวอย่างพอ → ใช้ค่ากลาง day/night
K = {("day", False): 0.59, ("day", True): 0.54,
     ("night", False): 0.37, ("night", True): 0.36,
     ("twilight", False): 0.48, ("twilight", True): 0.45}


def since_rain(f, rain_col, station_col):
    """ชั่วโมงนับจากช่องล่าสุดที่ฝนตก (ต่อสถานี) · ใช้คัด baseline และหาจุดฝนหยุด"""
    st = (f.groupby([station_col, "slot"])[rain_col].max().reset_index().sort_values([station_col, "slot"]))
    out = []
    for sid, g in st.groupby(station_col):
        g = g.copy()
        last = g.slot.where(g[rain_col]).ffill()
        g["h_since"] = (g.slot - last).dt.total_seconds() / 3600
        # ช่องแรกของวันยังไม่รู้ประวัติฝนเมื่อคืน → นับเฉพาะภายในวันเดียวกัน
        g.loc[last.dt.date != g.slot.dt.date, "h_since"] = np.inf
        g.loc[last.isna(), "h_since"] = np.inf
        # จุดฝนหยุด = ช่องสุดท้ายที่ฝนตกก่อนจะแห้ง
        g["stop"] = g[rain_col] & ~g[rain_col].shift(-1, fill_value=False)
        out.append(g)
    return pd.concat(out)[[station_col, "slot", "h_since", "stop"]]


def add_delta(f, val, rain_flag, h_since):
    """คืน Series Δ = val − baseline(ช่องแห้งสะอาด) ต่อ cam×region×hour×day_type"""
    clean = (~f[rain_flag]) & (f[h_since] > CLEAN_H)
    key = ["cam_region", "hour", "day_type"]
    b = f[clean].groupby(key)[val].agg(["median", "count"])
    b = b[b["count"] >= MIN_BASE]["median"].rename("base")
    base = f[key].merge(b, left_on=key, right_index=True, how="left")["base"]
    return f[val] - base.values, clean


def boot_ci(x, n=2000, seed=SEED):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(FACT)
    f["camera_id"] = f.camera_id.astype(int)
    f["cam_region"] = f.camera_id.astype(str) + "/" + f.region
    f = f[f.density.notna()].copy()
    f["light"] = f.light.fillna("day")

    # ── ประวัติฝนต่อสถานี (BMA) และ Open-Meteo (กริดเดียวทั้งเมือง → ใช้ทั้งเมืองเป็นสถานีเดียว) ──
    f["om_raining"] = f.rain_level.ne("dry")
    f["bma_wet"] = f.bma_rain_level.ne("dry")        # ระดับชั่วโมง (risk 6: ใช้ฝนรายชั่วโมง ไม่ใช่ 10 นาที)
    f["om_station"] = "om"
    sb = since_rain(f, "bma_wet", "bma_station_id")
    f = f.merge(sb, on=["bma_station_id", "slot"], how="left")
    so = since_rain(f, "om_raining", "om_station").rename(columns={"h_since": "om_h_since", "stop": "om_stop"})
    f = f.merge(so, on=["om_station", "slot"], how="left")

    # ── ค่า density 3 แบบ ──
    f["k"] = [K[(l, r)] for l, r in zip(f.light, f.bma_wet)]
    f["density_adj"] = f.density / f.k
    f["d_raw"], clean = add_delta(f, "density", "bma_wet", "h_since")
    f["d_adj"], _ = add_delta(f, "density_adj", "bma_wet", "h_since")
    day = f.light.eq("day")
    fd = f[day].copy()
    f.loc[day, "d_day"], _ = add_delta(fd, "density", "bma_wet", "h_since")
    f["k_om"] = [K[(l, r)] for l, r in zip(f.light, f.om_raining)]
    f["d_om"], _ = add_delta(f, "density", "om_raining", "om_h_since")

    rain = f[f.bma_wet]
    tests = []
    L = ["11 A2 rain · ฝนหลัก = bma_rain_level ≠ dry (สถานีใกล้สุด, รายชั่วโมง) · baseline = ช่องแห้งสะอาด (ไม่มีฝน 3 ชม. ก่อนหน้า) "
         "median ต่อ cam×region×hour×day_type (≥ 3 ช่อง)",
         f"ช่องที่มีฝน BMA {len(rain):,} ช่อง · {rain.cam_region.nunique()} cam×region · "
         f"วัน {sorted(rain.date.astype(str).unique())}",
         f"ช่องฝนที่หา baseline ได้: raw {rain.d_raw.notna().sum():,} · day-only {rain.d_day.notna().sum():,}", ""]

    # ── 1) ภาพรวม: Δ ต่อ cam×region แล้ว Wilcoxon (หน่วย = กล้อง ไม่ใช่ช่อง กันนับซ้ำ) ──
    L.append("── 1) Δ ตอนฝนตก (เฉลี่ยต่อ cam×region แล้วทดสอบ Wilcoxon signed-rank ว่า ≠ 0) ──")
    variants = {"raw": ("d_raw", "bma_wet"), "k_adjusted": ("d_adj", "bma_wet"),
                "day_only": ("d_day", "bma_wet"), "open_meteo": ("d_om", "om_raining")}
    for name, (col, flag) in variants.items():
        cm = f[f[flag]].groupby("cam_region")[col].mean().dropna()
        w = stats.wilcoxon(cm)
        lo, hi = boot_ci(cm)
        tests.append(dict(test="wilcoxon_delta", variant=name, n=len(cm), mean=cm.mean(), median=cm.median(),
                          ci_lo=lo, ci_hi=hi, stat=w.statistic, p=w.pvalue, share_pos=(cm > 0).mean()))
        L.append(f"  {name:11s} n={len(cm):3d} │ mean Δ {cm.mean():+.3f} [{lo:+.3f},{hi:+.3f}] │ median {cm.median():+.3f}"
                 f" │ Δ>0 {100 * (cm > 0).mean():.0f}% │ p={w.pvalue:.2g}")
    L.append("")

    # ── 2) dose-response ──
    L.append("── 2) dose-response (light vs moderate_heavy · paired ต่อ cam×region) ──")
    dose = {}
    for name, col in (("raw", "d_raw"), ("k_adjusted", "d_adj"), ("day_only", "d_day")):
        p = rain.pivot_table(index="cam_region", columns="bma_rain_level", values=col, aggfunc="mean")
        p = p.dropna(subset=["light", "moderate_heavy"])
        w = stats.wilcoxon(p.moderate_heavy - p.light)
        dose[name] = p
        tests.append(dict(test="dose_paired", variant=name, n=len(p), mean=(p.moderate_heavy - p.light).mean(),
                          median=(p.moderate_heavy - p.light).median(), stat=w.statistic, p=w.pvalue))
        L.append(f"  {name:11s} n={len(p):3d} │ light {p.light.mean():+.3f} │ mod-heavy {p.moderate_heavy.mean():+.3f}"
                 f" │ diff {(p.moderate_heavy - p.light).mean():+.3f} p={w.pvalue:.2g}")
    L.append("")

    # ── 3) regression fixed effects ──
    L.append("── 3) OLS density ~ C(bma_rain_level) + C(cam_region) + C(hour) + C(day_type) + C(light) · SE cluster ตามกล้อง ──")
    for name, y, d in (("raw", "density", f), ("k_adjusted", "density_adj", f), ("day_only", "density", f[day])):
        d = d[["camera_id", "cam_region", "hour", "day_type", "light", "bma_rain_level", y]].dropna()
        form = f"{y} ~ C(bma_rain_level, Treatment('dry')) + C(cam_region) + C(hour) + C(day_type)"
        if name != "day_only":
            form += " + C(light)"
        m = smf.ols(form, d).fit(cov_type="cluster", cov_kwds={"groups": d.camera_id})
        for lvl in ("light", "moderate_heavy"):
            k = f"C(bma_rain_level, Treatment('dry'))[T.{lvl}]"
            ci = m.conf_int().loc[k]
            tests.append(dict(test=f"ols_{lvl}", variant=name, n=int(m.nobs), mean=m.params[k],
                              ci_lo=ci[0], ci_hi=ci[1], p=m.pvalues[k]))
            L.append(f"  {name:11s} {lvl:15s} β {m.params[k]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={m.pvalues[k]:.2g}")
    L.append("")

    # ── 4) จัดอันดับจุด ──
    g = rain.groupby("cam_region").agg(n_rain=("d_raw", "count"), delta_raw=("d_raw", "mean"),
                                       delta_adj=("d_adj", "mean"), delta_day=("d_day", "mean"))
    meta = f.groupby("cam_region").agg(camera_id=("camera_id", "first"), road=("road_name_en", "first"),
                                       lat=("lat", "first"), lon=("lon", "first"),
                                       traffy_flood_500m=("traffy_flood_500m", "first"),
                                       traffy_flood_day=("traffy_flood_day", "max"))
    cam = meta.join(g, how="left")
    cam["rankable"] = cam.n_rain >= MIN_RAIN_SLOTS
    cam["rank"] = cam.delta_raw.where(cam.rankable).rank(ascending=False)
    cam["same_sign_all"] = (np.sign(cam.delta_raw) == np.sign(cam.delta_adj)) & \
                           (np.sign(cam.delta_raw) == np.sign(cam.delta_day))
    cam = cam.sort_values("rank")
    cam.round(4).to_csv(OUT / "a2_delta_by_camera.csv", encoding="utf-8-sig")
    top = cam[cam.rankable].head(10)
    L.append(f"── 4) 10 จุดที่ Δ สูงสุด (ต้องมีฝน ≥ {MIN_RAIN_SLOTS} ช่อง = 3 ชม. · {int(cam.rankable.sum())} จุดเข้าเกณฑ์) ──")
    L.append(top[["road", "n_rain", "delta_raw", "delta_adj", "delta_day", "same_sign_all",
                  "traffy_flood_500m"]].round(3).to_string())
    L.append("")

    # ── 5) Traffy น้ำท่วม ──
    ck = cam[cam.rankable]
    a, b = ck[ck.traffy_flood_500m > 0].delta_raw, ck[ck.traffy_flood_500m == 0].delta_raw
    mw = stats.mannwhitneyu(a, b) if len(a) and len(b) else None
    tests.append(dict(test="mannwhitney_flood", variant="raw", n=len(ck), mean=a.mean() - b.mean(),
                      stat=mw.statistic if mw else np.nan, p=mw.pvalue if mw else np.nan))
    L.append(f"── 5) Traffy น้ำท่วม 500 ม.: มี ({len(a)} จุด) Δ {a.mean():+.3f} vs ไม่มี ({len(b)} จุด) Δ {b.mean():+.3f}"
             f" · Mann-Whitney p={mw.pvalue:.2g}" if mw else "── 5) Traffy: ข้อมูลไม่พอ")
    L.append("")

    # ── 6) lag รอบฝนหยุด ──
    stops = f[f.stop & f.bma_wet][["bma_station_id", "slot"]].drop_duplicates()
    rows = []
    for _, s in stops.iterrows():
        sub = f[(f.bma_station_id == s.bma_station_id) &
                (f.slot >= s.slot - pd.Timedelta("1h")) & (f.slot <= s.slot + pd.Timedelta("3h"))]
        rel = ((sub.slot - s.slot).dt.total_seconds() / 3600).round(2)
        rows.append(pd.DataFrame({"event": f"{s.bma_station_id}_{s.slot:%m%d%H%M}", "rel_h": rel,
                                  "cam_region": sub.cam_region, "d_raw": sub.d_raw, "d_adj": sub.d_adj,
                                  "bma_wet": sub.bma_wet}))
    lag = pd.concat(rows)
    # เฉลี่ยต่อเหตุการณ์ก่อน แล้วเฉลี่ยข้ามเหตุการณ์ (แต่ละครั้งที่ฝนหยุดมีน้ำหนักเท่ากัน)
    ev = lag.groupby(["event", "rel_h"])[["d_raw", "d_adj"]].mean().reset_index()
    lg = ev.groupby("rel_h").agg(n_events=("d_raw", "count"), d_raw=("d_raw", "mean"), d_adj=("d_adj", "mean"))
    ci = ev.groupby("rel_h").d_raw.apply(lambda x: pd.Series(boot_ci(x, n=1000), index=["lo", "hi"])).unstack()
    lg = lg.join(ci)
    lg.round(4).to_csv(OUT / "a2_lag.csv", encoding="utf-8-sig")
    hrs = lg.groupby(np.floor(lg.index)).d_raw.mean()
    L.append(f"── 6) lag: {lag.event.nunique()} เหตุการณ์ฝนหยุด (สถานี×เวลา) · Δ เฉลี่ยรายชั่วโมงนับจากฝนหยุด ──")
    L.append("  " + " · ".join(f"{int(h):+d}h {v:+.3f}" for h, v in hrs.items()))
    after = lg[(lg.index > 0)]
    back = after[(after.lo <= 0) & (after.hi >= 0)]
    L.append(f"  Δ กลับมาไม่ต่างจาก 0 (CI ครอบ 0) ครั้งแรกที่ +{back.index.min():.2f} ชม." if len(back)
             else "  Δ ยังไม่กลับมาที่ 0 ภายใน 3 ชม.")
    L.append("")

    pd.DataFrame(tests).round(5).to_csv(OUT / "a2_tests.csv", index=False, encoding="utf-8-sig")

    L += ["── ข้อจำกัด ──",
          "• ฝนตกเฉพาะ 25, 28–31 ส.ค. และตกเกือบทุกกล้องวันที่ 29–30 (วันหยุด) → baseline วันหยุดมาจากช่องแห้งของ 2 วันนี้เท่านั้น",
          "• YOLO ตอนฝน k 0.54 เทียบแห้ง 0.59 (กลางวัน) → raw Δ อาจต่ำกว่าจริง ~9% · k_adjusted ชดเชยแล้ว · ถ้าทุกแบบทิศเดียวกันถือว่าผลเชื่อได้",
          "• density จากภาพนิ่ง = ความหนาแน่น ไม่ใช่ความเร็ว · ฝนอาจทำให้รถน้อยลง (คนไม่ออกจากบ้าน) หรือแน่นขึ้น (วิ่งช้า) ปนกันได้",
          "• Open-Meteo บอกฝน ~66% ของช่อง (เกินจริง) → ใช้เป็น robustness เท่านั้น"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ── กราฟ ──
    fig, ax = plt.subplots(figsize=(9, 5))
    t = top.iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y - 0.2, t.delta_raw, 0.4, color="#1f77b4", label="raw")
    ax.barh(y + 0.2, t.delta_adj, 0.4, color="#ff7f0e", label="k-adjusted")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i} · {r}" for i, r in zip(t.index, t.road)], fontsize=8)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("mean Δ density during rain vs same camera/hour dry baseline")
    ax.set_title("A2 top 10 rain-sensitive locations (≥ 3 h of rain)", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "a2_rank_top10.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (name, p) in enumerate(dose.items()):
        m = [0, p.light.mean(), p.moderate_heavy.mean()]
        ax.plot([0, 1, 2], m, marker="o", label=f"{name} (n={len(p)})")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["dry baseline", "light", "moderate–heavy"])
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("mean Δ density")
    ax.set_title("A2 dose-response (cameras with both levels)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "a2_dose.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(lg.index, lg.lo, lg.hi, color="#1f77b4", alpha=0.2, label="95% CI (raw)")
    ax.plot(lg.index, lg.d_raw, color="#1f77b4", label="raw")
    ax.plot(lg.index, lg.d_adj, color="#ff7f0e", label="k-adjusted")
    ax.axvline(0, color="#333", ls="--", lw=0.8)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("hours from rain stop (BMA station)")
    ax.set_ylabel("mean Δ density")
    ax.set_title(f"A2 event study · {lag.event.nunique()} rain-stop events", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "a2_lag.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
