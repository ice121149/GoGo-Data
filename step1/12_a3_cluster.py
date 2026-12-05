"""A3 จัดกลุ่มบุคลิกจราจร (GoGo Data v2.md หัวข้อ 3.3)

feature: profile รายชั่วโมง 06–20 (15 ค่า) ของ density เฉลี่ยวันธรรมดา ต่อกล้อง (เฉลี่ยทุก region ของกล้อง)
         normalize ให้ค่าสูงสุดของแต่ละกล้อง = 1 (ดู "รูปทรง" ของวัน ไม่ใช่ปริมาณ)
วิธี   : K-means k = 3–6 เลือกด้วย silhouette (+ inertia ไว้ดู elbow) · seed 42 · n_init 50
อธิบาย : POI จาก OSM (500 ม.) + สัดส่วนมอเตอร์ไซค์ · Kruskal-Wallis ว่า POI ต่างกันระหว่างกลุ่มไหม

output: step1/output/12_a3/
  a3_clusters.csv       camera_id → area_cluster (+ peak, POI, lat/lon) ใช้ใน dashboard / อธิบาย A1
  a3_k_selection.csv    silhouette / inertia ต่อ k
  a3_cluster_profile.csv, a3_poi_by_cluster.csv, a3_kruskal.csv
  a3_profiles.png, a3_map.png, a3_k_selection.png, summary.txt

รัน: PYTHONIOENCODING=utf-8 python step1/12_a3_cluster.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent
FACT = ROOT / "output/07_fact/fact_traffic.parquet"
OUT = ROOT / "output/12_a3"
HOURS = list(range(6, 21))
POI = ["n_school", "n_office", "n_mall", "n_retail", "n_transit", "n_hospital", "n_market"]
SEED = 42
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def shape_label(p):
    """ตั้งชื่อตามรูปทรง profile เฉลี่ยของกลุ่ม (ชื่อไทยใส่ใน summary หลังดู POI)"""
    am, mid, pm, eve = p[[7, 8]].mean(), p[list(range(10, 15))].mean(), p[[16, 17, 18]].mean(), p[[19, 20]].mean()
    if am - pm > 0.1 and am - mid > 0.1:
        return "AM-peak"
    if pm - am > 0.1 and pm - mid > 0.1:
        return "PM-build" if mid >= 0.55 else "PM-sharp"   # ไต่ขึ้นทั้งบ่าย vs พุ่งเฉพาะช่วงเย็น
    if am > mid + 0.05 and pm > mid + 0.05:
        return "double-peak"
    if mid >= max(am, pm):
        return "midday-plateau"
    if eve > 0.6:
        return "late-evening"
    return "flat"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(FACT)
    f["camera_id"] = f.camera_id.astype(int)
    wk = f[(f.day_type == "weekday") & f.density.notna()]

    # profile ต่อ cam×region แล้วเฉลี่ยเป็นต่อกล้อง
    prof = (wk.groupby(["camera_id", "region", "hour"]).density.mean()
              .groupby(["camera_id", "hour"]).mean().unstack().reindex(columns=HOURS))
    n_before = len(prof)
    prof = prof.dropna()
    X = prof.div(prof.max(axis=1), axis=0).fillna(0)

    sel = []
    for k in range(3, 7):
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        sel.append(dict(k=k, silhouette=silhouette_score(X, km.labels_), inertia=km.inertia_,
                        min_size=np.bincount(km.labels_).min()))
    sel = pd.DataFrame(sel)
    sel.round(4).to_csv(OUT / "a3_k_selection.csv", index=False)
    best_k = int(sel.loc[sel.silhouette.idxmax(), "k"])
    km = KMeans(best_k, n_init=50, random_state=SEED).fit(X)

    # เรียงเลขกลุ่มตามขนาด (0 = ใหญ่สุด) ให้ผลคงที่
    order = pd.Series(km.labels_).value_counts().index
    remap = {old: new for new, old in enumerate(order)}
    lab = pd.Series([remap[l] for l in km.labels_], index=X.index, name="cluster")
    cprof = X.groupby(lab).mean()
    names = {c: shape_label(cprof.loc[c]) for c in cprof.index}
    # ชื่อซ้ำ → เติมเลขกลุ่ม
    dup = pd.Series(names).duplicated(keep=False)
    names = {c: (f"{n}-{c}" if dup[c] else n) for c, n in names.items()}

    meta = f.groupby("camera_id").agg(road=("road_name_en", "first"), lat=("lat", "first"), lon=("lon", "first"),
                                      **{p: (p, "first") for p in POI})
    mc = wk.groupby("camera_id")[["n_two_wheel", "n_four_plus"]].sum()
    meta["moto_share"] = mc.n_two_wheel / (mc.n_two_wheel + mc.n_four_plus)
    meta["mean_density"] = wk.groupby("camera_id").density.mean()
    out = meta.join(lab, how="inner")
    out["area_cluster"] = out.cluster.map(names)
    out["peak_hour"] = X.idxmax(axis=1)
    out = out.join(X.add_prefix("h"))
    out.round(4).to_csv(OUT / "a3_clusters.csv", encoding="utf-8-sig")
    cprof.assign(area_cluster=cprof.index.map(names)).round(4).to_csv(OUT / "a3_cluster_profile.csv")

    poi = out.groupby("area_cluster")[POI + ["moto_share", "mean_density"]].mean()
    poi.insert(0, "n_cameras", out.groupby("area_cluster").size())
    poi.round(3).to_csv(OUT / "a3_poi_by_cluster.csv")
    kw = []
    for p in POI + ["moto_share", "mean_density"]:
        groups = [g[p].dropna().values for _, g in out.groupby("cluster")]
        h = stats.kruskal(*groups)
        kw.append(dict(variable=p, H=h.statistic, p=h.pvalue))
    kw = pd.DataFrame(kw)
    kw.round(4).to_csv(OUT / "a3_kruskal.csv", index=False)

    # ── กราฟ ──
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(sel.k, sel.silhouette, marker="o")
    ax[0].set_title("silhouette (higher = better)", loc="left")
    ax[1].plot(sel.k, sel.inertia, marker="o", color="#d62728")
    ax[1].set_title("inertia (elbow)", loc="left")
    for a in ax:
        a.set_xlabel("k")
        a.axvline(best_k, color="#999", ls="--")
    fig.tight_layout()
    fig.savefig(OUT / "a3_k_selection.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, best_k, figsize=(4 * best_k, 3.6), sharey=True)
    for c, ax in zip(cprof.index, np.atleast_1d(axes)):
        mem = X[lab == c]
        for _, r in mem.iterrows():
            ax.plot(HOURS, r.values, color=COLORS[c], alpha=0.15, lw=0.8)
        ax.plot(HOURS, cprof.loc[c].values, color=COLORS[c], lw=2.5)
        ax.set_title(f"{names[c]} (n={len(mem)})", loc="left", fontsize=10)
        ax.set_xticks(HOURS[::2])
        ax.set_xlabel("hour")
    np.atleast_1d(axes)[0].set_ylabel("density / camera max (weekday)")
    fig.suptitle("A3 traffic personality · K-means on normalised hourly profile", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "a3_profiles.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    for c in cprof.index:
        m = out[out.cluster == c]
        ax.scatter(m.lon, m.lat, s=40, color=COLORS[c], label=f"{names[c]} ({len(m)})", edgecolor="white", lw=0.5)
    ax.set_aspect(1 / np.cos(np.radians(13.75)))
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("A3 clusters by camera location", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "a3_map.png", dpi=130)
    plt.close(fig)

    L = [f"12 A3 cluster · {len(X)} กล้อง (ตัด {n_before - len(X)} กล้องที่ profile ไม่ครบ) · weekday · hourly 06–20 · max-normalised",
         "── เลือก k ──", sel.round(3).to_string(index=False), f"→ k = {best_k} (silhouette สูงสุด)", "",
         "── profile เฉลี่ยของกลุ่ม (ค่า/ค่าสูงสุดของกล้อง) ──",
         cprof.set_index(cprof.index.map(names)).round(2).to_string(), "",
         "── POI เฉลี่ย (500 ม.) และสัดส่วนมอเตอร์ไซค์ ──", poi.round(2).to_string(), "",
         "── Kruskal-Wallis (POI ต่างกันระหว่างกลุ่มไหม) ──", kw.round(4).to_string(index=False), "",
         "── สมาชิก ──"]
    for n, g in out.groupby("area_cluster"):
        L.append(f"{n}: " + ", ".join(f"{i}" for i in g.index))
    L += ["", "ข้อจำกัด: ใช้ density เฉลี่ยของทุก region ในกล้อง · ช่วงหลัง ~18:30 เป็นกลางคืน (YOLO k 0.37) "
          "รูปทรงช่วงค่ำจึงต่ำกว่าจริง แต่กระทบทุกกล้องเท่ากัน การจัดกลุ่มตามรูปทรงจึงยังเทียบกันได้"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
