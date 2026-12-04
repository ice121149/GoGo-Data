"""
ขั้นที่ 3: Preprocess ก่อนส่งภาพเข้า YOLO

- ภาพมืด (ความสว่างเฉลี่ย < DARK_THRESHOLD): เพิ่มความสว่างด้วย CLAHE (หรือ gamma)
- แถบตัวหนังสือด้านล่างภาพ: ปิดทับ (mask) ได้ แต่ค่าเริ่มต้น "ปิดไว้" เพราะแถบนี้ทับถนนช่วงที่ใกล้กล้องที่สุด
  ถ้า mask จะตัดรถคันที่ชัดที่สุดทิ้ง -> ให้ ROI (step 5) หยุดเหนือแถบตัวหนังสือแทน

ไม่ต้องเซฟภาพใหม่ทั้ง 61k ภาพ: ใน step 4 ให้ import แล้วเรียกก่อนส่งเข้า YOLO เช่น
    from preprocess import load_image, preprocess     (ไฟล์นี้)
    img = preprocess(load_image(path))
    results = model(img)

รันไฟล์นี้ตรง ๆ = ทำภาพตัวอย่าง before/after -> step1/output/03_preprocess/preprocess_examples.jpg
(อ่านรายชื่อภาพจาก step1/output/01_parse_qc/images.parquet)
"""
import cv2
import numpy as np
import pandas as pd

from utils import IMG_DIR, OUT_01, OUT_03

DARK_THRESHOLD = 70   # ความสว่างเฉลี่ย (0–255) ต่ำกว่านี้ถือว่ามืด ต้องเพิ่มความสว่าง
OVERLAY_FRAC = 0.12   # สัดส่วนแถบล่างที่ไม่เอามาคิดความสว่าง
MASK_FRAC = 0.08      # ความสูงแถบที่ปิดทับ ถ้าเปิดใช้ mask


def load_image(path):
    """อ่านภาพแบบรองรับชื่อไฟล์ภาษาไทยบนทุก OS (cv2.imread อ่านชื่อไทยบน Windows ไม่ได้)"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def brightness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(g[: int(g.shape[0] * (1 - OVERLAY_FRAC))].mean())


def enhance_clahe(img, clip=2.0, grid=8):
    """เพิ่ม contrast เฉพาะช่องความสว่าง (L) แบบแยกส่วน ไม่ทำให้สีเพี้ยน"""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def enhance_gamma(img, g=1.8):
    lut = ((np.arange(256) / 255.0) ** (1 / g) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def mask_overlay(img, frac=MASK_FRAC):
    out = img.copy()
    out[int(out.shape[0] * (1 - frac)):] = 0
    return out


def preprocess(img, method="clahe", use_mask=False):
    out = img
    if brightness(img) < DARK_THRESHOLD:
        out = enhance_clahe(out) if method == "clahe" else enhance_gamma(out)
    if use_mask:
        out = mask_overlay(out)
    return out


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    return out


def demo():
    df = pd.read_parquet(OUT_01 / "images.parquet")
    ok = df[df.quality_flag == "ok"]
    night = ok[ok.light == "night"].sort_values("mean")
    day = ok[ok.light == "day"]
    examples = [("night: dark", night.iloc[len(night) // 10]),
                ("night: typical", night.iloc[len(night) // 2]),
                ("day", day.sample(1, random_state=3).iloc[0])]
    rows = []
    for name, r in examples:
        img = cv2.resize(load_image(IMG_DIR / r.path), (352, 288))
        cells = [label(img, f"{name} | cam {r.camera_id} | mean {r['mean']:.0f}"),
                 label(enhance_clahe(img), "CLAHE"),
                 label(enhance_gamma(img), "gamma 1.8"),
                 label(mask_overlay(img), "mask overlay (cuts near road!)")]
        rows.append(np.hstack(cells))
    OUT_03.mkdir(parents=True, exist_ok=True)
    out = OUT_03 / "preprocess_examples.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    print("saved", out)


if __name__ == "__main__":
    demo()
