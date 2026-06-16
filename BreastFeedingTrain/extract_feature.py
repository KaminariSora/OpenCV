import os
import math
import csv
import glob
import numpy as np
from ultralytics import YOLO

POSE_MODEL_PATH = "BreastFeedingTrain/model/best80.pt"   # path ตามโครงสร้างจริง
CONF_THRESH = 0.5
KP_THRESH = 0.3

# โครงสร้างจริง:
# dataset/correct/train/images, dataset/correct/valid/images
# dataset/incorrect/train/images, dataset/incorrect/valid/images
DATASET_ROOT = "BreastFeedingTrain/dataset"
OUTPUT_CSV   = "features.csv"

LABELS = ["correct", "incorrect"]   # ชื่อโฟลเดอร์ class
SPLITS = ["train", "valid"]         # ชื่อโฟลเดอร์ split


def dist(A, B):
    return math.hypot(A[0]-B[0], A[1]-B[1])


def angle(A, B, C):
    BA = (A[0]-B[0], A[1]-B[1])
    BC = (C[0]-B[0], C[1]-B[1])
    dot = BA[0]*BC[0] + BA[1]*BC[1]
    mag = dist(A, B) * dist(B, C)
    if mag < 1e-6:
        return None
    return math.degrees(math.acos(max(-1, min(1, dot/mag))))


FEATURE_NAMES = [
    "r_latch", "r_arm", "theta_elbow", "theta_latch", "theta_baby_tilt"
]


def extract_features(mom_kps, baby_kps):
    """
    mom_kps : np array [7,3]  0=nipple 1=m-shld 2=s-shld
                               3=m-elbow 4=s-elbow 5=m-wrist 6=s-wrist
    baby_kps: np array [7,3]  0=mouth 1=ear 2=shoulder 3=elbow 4=hip
    """
    def kp(arr, i):
        x, y, c = arr[i]
        return (x, y) if c > KP_THRESH else None

    nipple  = kp(mom_kps, 0)
    m_shld  = kp(mom_kps, 1)
    s_shld  = kp(mom_kps, 2)
    m_elbow = kp(mom_kps, 3)
    m_wrist = kp(mom_kps, 5)

    b_mouth = kp(baby_kps, 0)
    b_ear   = kp(baby_kps, 1)
    b_shld  = kp(baby_kps, 2)

    f = {}

    if m_shld and s_shld:
        d_ref = dist(m_shld, s_shld)
        if d_ref > 1e-3:
            if nipple and b_mouth:
                f["r_latch"] = dist(nipple, b_mouth) / d_ref
            if m_shld and m_elbow and m_wrist:
                f["r_arm"] = dist(m_elbow, m_wrist) / dist(m_shld, m_elbow)

    if m_shld and m_elbow and m_wrist:
        f["theta_elbow"] = angle(m_shld, m_elbow, m_wrist)

    if nipple and b_mouth and b_shld:
        f["theta_latch"] = angle(nipple, b_mouth, b_shld)

    if b_ear and b_mouth:
        dx = b_ear[0] - b_mouth[0]
        dy = b_ear[1] - b_mouth[1]
        f["theta_baby_tilt"] = abs(math.degrees(math.atan2(abs(dy), abs(dx)+1e-6)))

    return f


def pick_mom_baby(result):
    """แยก keypoints ของแม่ (class=1) และทารก (class=0) จาก result เดียว
    ถ้ามีหลายตัว เลือกอันที่ conf สูงสุดของแต่ละ class"""
    if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
        return None, None

    kps_all = result.keypoints.data.cpu().numpy()
    boxes = result.boxes

    best_mom, best_mom_conf = None, -1
    best_baby, best_baby_conf = None, -1

    for i in range(len(boxes)):
        cls = int(boxes.cls[i])
        conf = float(boxes.conf[i])
        if cls == 1 and conf > best_mom_conf:       # BreastFeeder
            best_mom, best_mom_conf = kps_all[i], conf
        elif cls == 0 and conf > best_baby_conf:    # Baby
            best_baby, best_baby_conf = kps_all[i], conf

    return best_mom, best_baby


def main():
    model = YOLO(POSE_MODEL_PATH)

    rows = []
    skipped = 0

    for label_name in LABELS:
        label_val = 1 if label_name == "correct" else 0

        for split in SPLITS:
            img_dir = os.path.join(DATASET_ROOT, label_name, split, "images")
            if not os.path.isdir(img_dir):
                print(f"ไม่พบโฟลเดอร์: {img_dir} (ข้าม)")
                continue

            img_paths = sorted(
                glob.glob(os.path.join(img_dir, "*.jpg")) +
                glob.glob(os.path.join(img_dir, "*.jpeg")) +
                glob.glob(os.path.join(img_dir, "*.png"))
            )
            print(f"[{label_name}/{split}] พบ {len(img_paths)} ภาพ")

            for path in img_paths:
                results = model(path, conf=CONF_THRESH, verbose=False)
                r = results[0]
                mom_kps, baby_kps = pick_mom_baby(r)

                if mom_kps is None or baby_kps is None:
                    skipped += 1
                    continue

                feats = extract_features(mom_kps, baby_kps)

                row = {
                    "image": os.path.basename(path),
                    "label": label_val,
                    "split": split,   # เก็บไว้เผื่อใช้ split เดิมตอนเทรน classifier
                }
                for name in FEATURE_NAMES:
                    row[name] = feats.get(name, np.nan)
                rows.append(row)

    if not rows:
        print("ไม่มีข้อมูลที่สกัดได้เลย — ตรวจสอบ DATASET_ROOT และโมเดล")
        return

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "label", "split"] + FEATURE_NAMES
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"\nบันทึก {len(rows)} แถวลง {OUTPUT_CSV}")
    print(f"ข้ามไป {skipped} ภาพ (ตรวจไม่พบทั้งแม่และทารก)")


if __name__ == "__main__":
    main()