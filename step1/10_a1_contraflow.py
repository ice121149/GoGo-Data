"""A1 ขาเข้าเทียบขาออก → หาจุดที่ควรผันช่อง (GoGo Data v2.md หัวข้อ 3.3)

input : step1/output/07_fact/fact_traffic.parquet (density_smooth = normalize ด้วย P95 ของกล้อง×ทิศแล้ว)
output: step1/output/10_a1/
  a1_windows.csv         หน้าต่างเวลา 3 เกณฑ์ (เต็ม / ผ่อน / ไม่สมดุล 2 เท่า) + action_level
  a1_profile.csv         median ต่อ slot ของแต่ละคู่ (weekday / weekend) + imbalance
  a1_sanity.csv          imbalance เฉลี่ยช่วง am_peak / pm_peak (ขาเข้าควรแน่นเช้า ขาออกแน่นเย็น)
  a1_twoway.csv          กล้อง 2 ทิศที่ยังไม่รู้ in/out (toward/away) — ใช้ดูเท่านั้น ไม่ทำข้อเสนอ
  a1_pairs_lines.png     กราฟเส้นขาเข้า/ขาออก + แถบหน้าต่างที่ผ่านเกณฑ์
  a1_imbalance_heatmap.png
  summary.txt

รัน: PYTHONIOENCODING=utf-8 python step1/10_a1_contraflow.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FACT = ROOT / "output/07_fact/fact_traffic.parquet"
OUT = ROOT / "output/10_a1"

# คู่ (in_cam, in_region, out_cam, out_region) · P8 ใช้กล้อง 233 สองทิศ (ซูมเดียวกัน) · P8b = ตรวจซ้ำกับ 1063
PAIRS = {
    "P1": (137, "road", 136, "road"),
    "P2": (176, "road", 177, "road"),
    "P3": (178, "road", 179, "road"),
    "P4": (224, "road", 225, "road"),
    "P5": (126, "road", 127, "road"),
    "P6": (1132, "road", 1078, "road"),
    "P7": (70, "road", 1361, "road"),
    "P8": (233, "toward", 233, "away"),
    "P8b": (233, "toward", 1063, "road"),
}
EPS = 0.05
ACTIVE = 0.3                     # คิด imbalance เมื่อฝั่งใดฝั่งหนึ่ง ≥ 0.3
CRIT = {"full": dict(hi=0.7, lo=0.4, run=3, days=4),
        "relaxed": dict(hi=0.6, lo=0.45, run=3, days=3),
        # ทิศไม่สมดุล: ฝั่งหนึ่งแน่นกว่าอีกฝั่ง ≥ 2 เท่า (imbalance ≥ 1) · ทนกับจำนวนรถน้อยกว่าเกณฑ์ค่าสัมบูรณ์
        # ประเมินเป็นบล็อก 30 นาที (เฉลี่ย 3 ช่อง) ต่อวัน เพราะช่อง 10 นาทีเดี่ยวแกว่งมาก (รถต่อภาพ 1–7 คัน)
        # และนับวันจาก "วันที่มีข้อมูล" (≥ 80% และอย่างน้อย 3 วัน) แทน 4/5 ตายตัว เพราะกล้องบางตัวหายบางเช้า
        "imbalance": dict(ratio=1.0, block=3, min_days=3)}
# ระดับมาตรการ: full + eligible = ผันช่อง · relaxed (หรือ full แต่ not_eligible) = ปรับไฟ/ตำรวจ · imbalance อย่างเดียว = เฝ้าดู
ACTION = {"high": "high: consider contraflow", "medium": "medium: signal timing / traffic police",
          "low": "low: monitor"}
AM = ("06:30", "09:00")
PM = ("15:30", "19:30")


def imbalance(a, b):
    v = np.log2((a + EPS) / (b + EPS))
    return v.where(np.maximum(a, b) >= ACTIVE)


def runs(mask):
    """คืน list ของ (start_idx, end_idx) ช่วงที่ mask เป็น True ติดกัน"""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def keep_runs(mask, min_len):
    m = np.zeros(len(mask), bool)
    for s, e in runs(mask):
        if e - s + 1 >= min_len:
            m[s:e + 1] = True
    return m


def series(f, cam, region):
    s = f[(f.camera_id == cam) & (f.region == region)]
    return s.set_index(["date", "tod"])["density_smooth"]


def find_imb_windows(wide, tods, c, label_a="in", label_b="out"):
    """เกณฑ์ไม่สมดุล 2 เท่า บนบล็อก 30 นาทีต่อวัน → หน้าต่าง (บล็อกติดกันรวมเป็นหน้าต่างเดียว)"""
    blk = np.arange(len(tods)) // c["block"]
    starts = [tods[i] for i in range(0, len(tods), c["block"])]
    res = []
    for side, other, lab in (("a", "b", label_a), ("b", "a", label_b)):
        passed, has = [], []
        for d, g in wide.groupby(level="date"):
            g = g.droplevel("date").reindex(tods)
            bm = g.groupby(blk).mean()                      # ต้องมีทั้งสองฝั่งในบล็อก
            ok_data = g.groupby(blk)[["a", "b"]].count().min(axis=1) > 0
            r = np.log2((bm[side] + EPS) / (bm[other] + EPS))
            passed.append(((r >= c["ratio"]) & (np.maximum(bm.a, bm.b) >= ACTIVE) & ok_data).to_numpy())
            has.append(ok_data.to_numpy())
        npass, nhas = np.sum(passed, axis=0), np.sum(has, axis=0)
        # หน้าต่างหาจาก profile median (วันปกติ) · จำนวนวันที่เกิดซ้ำใช้เป็นความมั่นใจ ไม่ใช้กรอง
        med = wide.groupby(level="tod")[["a", "b"]].median().reindex(tods).groupby(blk).mean()
        rm = np.log2((med[side] + EPS) / (med[other] + EPS))
        ok = ((rm >= c["ratio"]) & (np.maximum(med.a, med.b) >= ACTIVE) & (nhas >= c["min_days"])).to_numpy()
        for s_, e_ in runs(ok):
            end = (pd.Timestamp("2000-01-01 " + starts[e_]) + pd.Timedelta(f"{10 * c['block']}min")).strftime("%H:%M")
            res.append(dict(lane_to=lab, start=starts[s_], end=end,
                            n_slots=(e_ - s_ + 1) * c["block"], days_min=int(npass[s_:e_ + 1].min()),
                            days_max=int(npass[s_:e_ + 1].max()), n_days=int(nhas[s_:e_ + 1].min())))
    return res


def find_windows(wide, tods, c, label_a="in", label_b="out"):
    """wide: index (date, tod), cols a, b (เฉพาะวันธรรมดา) → หน้าต่างที่ผ่านเกณฑ์ c"""
    if "ratio" in c:
        return find_imb_windows(wide, tods, c, label_a, label_b)
    res = []
    for side, other, lab in (("a", "b", label_a), ("b", "a", label_b)):
        day_pass = {}
        for d, g in wide.groupby(level="date"):
            g = g.droplevel("date").reindex(tods)
            m = ((g[side] >= c["hi"]) & (g[other] <= c["lo"])).fillna(False).to_numpy()
            day_pass[d] = keep_runs(m, c["run"])
        cnt = np.sum(list(day_pass.values()), axis=0)
        ok = cnt >= c["days"]
        for s, e in runs(ok):
            if e - s + 1 < c["run"]:
                continue
            res.append(dict(lane_to=lab, start=tods[s],
                            end=(pd.Timestamp("2000-01-01 " + tods[e]) + pd.Timedelta("10min")).strftime("%H:%M"),
                            n_slots=e - s + 1, days_min=int(cnt[s:e + 1].min()),
                            days_max=int(cnt[s:e + 1].max()), n_days=len(day_pass)))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(FACT)
    f["camera_id"] = f.camera_id.astype(int)
    f["tod"] = f.slot.dt.strftime("%H:%M")
    f["date"] = f["date"].astype(str)
    tods = sorted(f.tod.unique())
    rc = f.groupby("camera_id").road_class.first()
    road_en = f.groupby("camera_id").road_name_en.first()
    night_share = (f.assign(n=f.light.eq("night")).groupby("tod").n.mean())

    wins, prof_rows, sanity, lines = [], [], [], []
    for pid, (ci, ri, co, ro) in PAIRS.items():
        wide = pd.concat({"a": series(f, ci, ri), "b": series(f, co, ro)}, axis=1)
        dtype = f.drop_duplicates("date").set_index("date").day_type
        wide["day_type"] = wide.index.get_level_values("date").map(dtype)
        eligible = rc[ci] == "eligible" and rc[co] == "eligible"
        for dt, g in wide.groupby("day_type"):
            med = g.groupby(level="tod")[["a", "b"]].median().reindex(tods)
            imb = imbalance(med.a, med.b)
            prof_rows.append(pd.DataFrame({"pair_id": pid, "day_type": dt, "tod": tods,
                                           "density_in": med.a.values, "density_out": med.b.values,
                                           "imbalance": imb.values}))
            if dt == "weekday":
                am = imb[(imb.index >= AM[0]) & (imb.index < AM[1])].mean()
                pm = imb[(imb.index >= PM[0]) & (imb.index < PM[1])].mean()
                sanity.append(dict(pair_id=pid, in_cam=f"{ci}/{ri}", out_cam=f"{co}/{ro}",
                                   road=road_en[ci], road_class="eligible" if eligible else "not_eligible",
                                   imb_am=round(am, 3), imb_pm=round(pm, 3),
                                   expected=bool(am > 0 and pm < 0) if pd.notna(am) and pd.notna(pm) else None))
                wk = g[["a", "b"]]
                for cname, c in CRIT.items():
                    for w in find_windows(wk, tods, c):
                        sl = [t for t in tods if w["start"] <= t < w["end"]]
                        w.update(pair_id=pid, criteria=cname, road=road_en[ci],
                                 road_class="eligible" if eligible else "not_eligible",
                                 recommend=bool(eligible),
                                 med_dense=round(float(med.loc[sl, "b" if w["lane_to"] == "out" else "a"].mean()), 3),
                                 med_free=round(float(med.loc[sl, "a" if w["lane_to"] == "out" else "b"].mean()), 3),
                                 imb_mean=round(float(imb.loc[sl].mean()), 3),
                                 night_share=round(float(night_share.loc[sl].mean()), 2))
                        # ทิศที่ควรได้เลนเพิ่ม = ฝั่งที่แน่น
                        w["confidence"] = ("high" if cname == "full" and w["days_min"] == 5 else
                                           "medium" if cname == "full" else "low (relaxed)")
                        if cname == "imbalance":
                            share = w["days_min"] / w["n_days"]
                            w["confidence"] = "high" if share >= 0.8 else "medium" if share >= 0.6 else "low"
                        lvl = ("high" if cname == "full" and eligible else
                               "medium" if cname in ("full", "relaxed") else "low")
                        w["action_level"] = ACTION[lvl]
                        wins.append(w)
                lines.append((pid, med, road_en[ci]))

    win = pd.DataFrame(wins)
    cols = ["pair_id", "road", "road_class", "criteria", "lane_to", "start", "end", "n_slots",
            "days_min", "days_max", "n_days", "med_dense", "med_free", "imb_mean", "night_share",
            "confidence", "action_level", "recommend"]
    win = win[cols] if len(win) else pd.DataFrame(columns=cols)
    win.to_csv(OUT / "a1_windows.csv", index=False, encoding="utf-8-sig")
    prof = pd.concat(prof_rows)
    prof.to_csv(OUT / "a1_profile.csv", index=False, encoding="utf-8-sig")
    san = pd.DataFrame(sanity)
    san.to_csv(OUT / "a1_sanity.csv", index=False, encoding="utf-8-sig")

    # ── กล้อง 2 ทิศ toward/away ที่ยังไม่รู้ in/out (ยกเว้น 233) ──
    tw = []
    two = sorted(set(f[f.region == "toward"].camera_id) - {233})
    for cam in two:
        wide = pd.concat({"a": series(f, cam, "toward"), "b": series(f, cam, "away")}, axis=1)
        wd = f[(f.camera_id == cam) & (f.day_type == "weekday")].date.unique()
        wk = wide[wide.index.get_level_values("date").isin(wd)]
        med = wk.groupby(level="tod").median().reindex(tods)
        imb = imbalance(med.a, med.b)
        ws = find_windows(wk, tods, CRIT["full"], "toward", "away")
        wi = find_windows(wk, tods, CRIT["imbalance"], "toward", "away")
        tw.append(dict(camera_id=cam, road=road_en[cam], road_class=rc[cam],
                       imb_am=round(imb[(imb.index >= AM[0]) & (imb.index < AM[1])].mean(), 3),
                       imb_pm=round(imb[(imb.index >= PM[0]) & (imb.index < PM[1])].mean(), 3),
                       n_windows_full=len(ws),
                       windows="; ".join(f"{w['lane_to']} {w['start']}-{w['end']} ({w['days_min']}/5)" for w in ws),
                       n_windows_imbalance=len(wi),
                       windows_imbalance="; ".join(f"{w['lane_to']} {w['start']}-{w['end']} ({w['days_min']}/5)"
                                                   for w in wi)))
    twd = pd.DataFrame(tw)
    twd.to_csv(OUT / "a1_twoway.csv", index=False, encoding="utf-8-sig")

    # ── กราฟเส้น ──
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True)
    xt = [i for i, t in enumerate(tods) if t.endswith(":00")]
    for ax, (pid, med, road) in zip(axes.flat, lines):
        x = np.arange(len(tods))
        ax.plot(x, med.a, color="#1f77b4", lw=1.6, label="in (to city)")
        ax.plot(x, med.b, color="#d62728", lw=1.6, label="out")
        ax.axhline(0.7, color="#999", ls="--", lw=0.8)
        ax.axhline(0.4, color="#999", ls=":", lw=0.8)
        for _, w in win[(win.pair_id == pid)].iterrows():
            s, e = tods.index(w.start), tods.index(w.start) + w.n_slots
            col = "#1f77b4" if w.lane_to == "in" else "#d62728"
            alpha = {"full": 0.35, "relaxed": 0.2, "imbalance": 0.08}[w.criteria]
            ax.axvspan(s, e, color=col, alpha=alpha)
        ax.set_title(f"{pid} · {road}", fontsize=10, loc="left")
        ax.set_xticks(xt)
        ax.set_xticklabels([tods[i][:2] for i in xt], fontsize=8)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("A1 weekday median density_smooth (P95-normalised) · dashed 0.7 / dotted 0.4 · "
                 "shade = window (dark = full, mid = relaxed, light = 2x imbalance)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "a1_pairs_lines.png", dpi=130)
    plt.close(fig)

    # ── heatmap ──
    hm = prof[prof.day_type == "weekday"].pivot(index="pair_id", columns="tod", values="imbalance")
    hm = hm.reindex(list(PAIRS))
    fig, ax = plt.subplots(figsize=(15, 4))
    im = ax.imshow(hm.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_yticks(range(len(hm)))
    ax.set_yticklabels(hm.index)
    ax.set_xticks(xt)
    ax.set_xticklabels([tods[i] for i in xt], fontsize=8)
    fig.colorbar(im, ax=ax, label="log2((in+0.05)/(out+0.05))  red = in denser")
    ax.set_title("A1 imbalance · weekday median · blank = both sides < 0.3", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "a1_imbalance_heatmap.png", dpi=130)
    plt.close(fig)

    # ── summary ──
    L = ["10 A1 contraflow · density_smooth · weekday 5 วัน · EPS 0.05 · active ≥ 0.3",
         f"เกณฑ์เต็ม: แน่น ≥ {CRIT['full']['hi']} · ว่าง ≤ {CRIT['full']['lo']} · ต่อเนื่อง ≥ 3 ช่องในวันนั้น · "
         f"≥ {CRIT['full']['days']}/5 วัน · road_class eligible",
         f"เกณฑ์ผ่อน (ใช้ดูแนวโน้ม): แน่น ≥ {CRIT['relaxed']['hi']} · ว่าง ≤ {CRIT['relaxed']['lo']} · ≥ {CRIT['relaxed']['days']}/5 วัน",
         f"เกณฑ์ไม่สมดุล: บล็อก 30 นาที (เฉลี่ย 3 ช่อง) ฝั่งหนึ่งแน่นกว่า ≥ 2 เท่า (imbalance ≥ 1, ฝั่งใดฝั่งหนึ่ง ≥ {ACTIVE}) · "
         "หาจาก profile median วันธรรมดา · days_min/n_days = จำนวนวันที่บล็อกนั้นผ่านเองรายวัน → confidence "
         "high ≥ 80% · medium ≥ 60% · low < 60%",
         "action_level: high = เกณฑ์เต็ม+eligible (พิจารณาผันช่อง) · medium = เกณฑ์ผ่อน (ปรับไฟ/ตำรวจ) · low = ไม่สมดุลอย่างเดียว (เฝ้าดู)",
         "P8 = กล้อง 233 toward(in) เทียบ away(out) · P8b = 233 toward เทียบ 1063 (ตรวจซ้ำ)", "",
         "── sanity: ขาเข้าควรแน่นเช้า (imb_am > 0) ขาออกแน่นเย็น (imb_pm < 0) ──",
         san.to_string(index=False), "",
         "── หน้าต่างที่ผ่านเกณฑ์ ──",
         win.to_string(index=False) if len(win) else "(ไม่มี)", "",
         "── กล้อง 2 ทิศอื่น (ไม่รู้ in/out · เกณฑ์เต็มยกเว้น eligible) ──",
         twd.to_string(index=False), "",
         "ข้อจำกัด: validation k dense 0.64 → ฝั่งแน่นถูกนับขาด ความต่างที่เห็นเป็นค่าต่ำสุด (conservative)",
         "          ช่องหลัง ~18:30 เป็นกลางคืน (k 0.37) ทั้งสองฝั่ง — ดูคอลัมน์ night_share",
         "          ภาพนิ่งบอกความเร็วไม่ได้ → 'ความหนาแน่น' ไม่ใช่ 'รถติด' · เรียกผลว่า 'จุดที่ควรพิจารณา'"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
