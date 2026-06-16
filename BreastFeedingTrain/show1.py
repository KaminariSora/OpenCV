import cv2
from ultralytics import YOLO

# 1. โหลดโมเดล
model = YOLO("./BreastFeedingTrain/model/best80.pt")

# 2. รันพยากรณ์ภาพ
image_path = "./TestTrain/Myphotos/LINE_ALBUM_ท่าที่ถูกต้อง_260612_139.jpg"
results = model(image_path, conf=0.3, iou=0.45)

# 3. โหลดภาพต้นฉบับด้วย OpenCV มาเพื่อเตรียมวาด
img = cv2.imread(image_path)

# --- 4. ตั้งค่าดิกชันนารีเก็บข้อมูลชื่อจุดและเส้นเชื่อม (แยกตามคลาส) ---

# ข้อมูลฝั่งคุณแม่ (Class 1 หรือ 'Mom')
mom_config = {
    "names": {
        0: "Nipple",
        1: "Main-Shoulder",
        2: "Support-Shoulder",
        3: "Main-Elbow",
        4: "Support-Elbow",
        5: "Main-Wrist",
        6: "Support-Wrist"
    },
    "skeleton": [[1, 3], [3, 5], [2, 4], [4, 6], [0, 1]],
    "line_color": (255, 0, 255),  # เส้นเชื่อมสีชมพูอมม่วง (BGR: Pink)
    "kpt_color": (0, 0, 255)      # จุดสีแดง (BGR: Red)
}

# ข้อมูลฝั่งลูก (Class 0 หรือ 'Kid')
# (สมมติอ้างอิงตาม Index 0-4 ที่คุณแจ้งไว้ตอนแรกสุด หาก Roboflow สลับ index สามารถปรับตัวเลขตรงนี้ได้ครับ)
kid_config = {
    "names": {
        0: "Baby-Mouth",
        1: "Baby-Ear",
        2: "Baby-Shoulder",
        3: "Baby-Elbow",
        4: "Baby-Hip"
    },
    "skeleton": [[0, 1], [1, 2], [2, 3], [2, 4]],
    "line_color": (255, 255, 0),  # เส้นเชื่อมสีฟ้าสว่าง (BGR: Cyan)
    "kpt_color": (0, 255, 0)      # จุดสีเขียว (BGR: Green)
}


# 5. เริ่มกระบวนการดึงค่าและวาดลงบนภาพ
result = results[0]

if result.keypoints is not None:
    # ดึงค่าพิกัดพิกเซล (xy), คลาส (cls), และกรอบ (boxes) ออกมา
    kpts_all = result.keypoints.xy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    # วนลูปตรวจจับวัตถุ/คนที่เจอในภาพทีละกรอบ
    for idx, kpts in enumerate(kpts_all):
        class_id = int(classes[idx])
        
        # เลือกระบบสีและชื่อจุดตามคลาสที่โมเดลทายได้
        if class_id == 1:    # ทายว่าเป็น แม่ (Mom)
            cfg = mom_config
        else:                # ทายว่าเป็น ลูก (Kid / Baby)
            cfg = kid_config

        # --- พาร์ทที่ 1: ลากเส้นเชื่อม (Skeleton) แยกสีคลาส ---
        for pair in cfg["skeleton"]:
            pt1_idx, pt2_idx = pair[0], pair[1]
            
            if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                x1, y1 = int(kpts[pt1_idx][0]), int(kpts[pt1_idx][1])
                x2, y2 = int(kpts[pt2_idx][0]), int(kpts[pt2_idx][1])
                
                # ลากเส้นเชื่อมเฉพาะจุดที่ไม่ใช่พิกัดผี (0,0)
                if (x1 != 0 and y1 != 0) and (x2 != 0 and y2 != 0):
                    cv2.line(img, (x1, y1), (x2, y2), color=cfg["line_color"], thickness=2)

        # --- พาร์ทที่ 2: วาดจุดวงกลม และเขียนคำอธิบายชื่อจุดอวัยวะ ---
        for i, kpt in enumerate(kpts):
            x, y = int(kpt[0]), int(kpt[1])
            
            if x != 0 and y != 0:  # ข้ามพิกัดผี (0,0)
                # 1. วาดวงกลมคีย์พอยต์แยกสีตามคลาส
                cv2.circle(img, (x, y), radius=5, color=cfg["kpt_color"], thickness=-1)
                
                # 2. ดึงชื่ออวัยวะจากดิกชันนารี (ถ้าไม่มีให้แสดงเป็นหมายเลข Index แทน)
                kpt_name = cfg["names"].get(i, f"Point {i}")
                
                # 3. วาดข้อความชื่อจุดแบบมีเส้นขอบสีดำ (Outline) เพื่อให้อ่านง่ายขึ้น
                # วาดพื้นหลังสีดำตัวหนา (ความหนา 4)
                cv2.putText(img, kpt_name, (x + 8, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 4)
                # วาดตัวอักษรจริงสีขาวทับด้านบน (ความหนา 1 เพื่อให้คมชัด)
                cv2.putText(img, kpt_name, (x + 8, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

# 6. แสดงผลลัพธ์ภาพที่เขียนคำอธิบายและแยกสีแล้ว
cv2.imshow("Custom Name & Separated Color Skeleton", img)
cv2.waitKey(0)
cv2.destroyAllWindows()