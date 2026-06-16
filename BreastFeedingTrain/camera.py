import cv2
from ultralytics import YOLO

# ---------- ตั้งค่า ----------
MODEL_PATH   = "./BreastFeedingTrain/model/best.pt"   # path ไปยังโมเดลที่เทรนแล้ว
CAMERA_INDEX = 0           # 0 = กล้องหลัก, 1 = กล้องสำรอง ฯลฯ
CONF_THRESH  = 0.5
KP_VIS_THRESH = 0.3

BABY_KPS  = {0: 'Mouth', 1: 'Ear', 2: 'Shoulder', 3: 'Elbow', 4: 'Hip'}
MOM_KPS   = {0: 'Nipple', 1: 'M-Shld', 2: 'S-Shld', 3: 'M-Elbow',
              4: 'S-Elbow', 5: 'M-Wrist', 6: 'S-Wrist'}

BABY_SKEL = [(0, 1), (1, 2), (2, 3), (2, 4)]
MOM_SKEL  = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def hex2bgr(h):
    r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
    return (b, g, r)


MOM_COLORS  = [hex2bgr(c) for c in
    ['#7F77DD', '#534AB7', '#534AB7', '#AFA9EC', '#AFA9EC', '#CECBF6', '#CECBF6']]
MOM_SK_COL  = [hex2bgr(c) for c in
    ['#AFA9EC', '#AFA9EC', '#7F77DD', '#7F77DD', '#7F77DD', '#534AB7', '#534AB7']]
BABY_COLORS = [hex2bgr(c) for c in
    ['#378ADD', '#185FA5', '#85B7EB', '#B5D4F4', '#B5D4F4', '#888888', '#888888']]
BABY_SK_COL = [hex2bgr(c) for c in
    ['#378ADD', '#378ADD', '#85B7EB', '#85B7EB']]

BOX_COLOR = {
    0: hex2bgr('#378ADD'),   # Baby — ฟ้า
    1: hex2bgr('#7F77DD'),   # BreastFeeder — ม่วง
}
BOX_LABEL_BG = {
    0: hex2bgr('#185FA5'),
    1: hex2bgr('#534AB7'),
}


def draw_box(frame, x1, y1, x2, y2, cls, conf, name):
    """วาดกรอบมุม + label พื้นหลังทึบ"""
    color  = BOX_COLOR.get(cls, (200, 200, 200))
    bg_col = BOX_LABEL_BG.get(cls, (100, 100, 100))
    thick  = 2
    corner = 18

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    for (sx, ex, sy, ey) in [
        (x1, x1+corner, y1, y1), (x2-corner, x2, y1, y1),
        (x1, x1+corner, y2, y2), (x2-corner, x2, y2, y2),
    ]:
        cv2.line(frame, (sx, sy), (ex, ey), color, thick+2, cv2.LINE_AA)
    for (sx, ex, sy, ey) in [
        (x1, x1, y1, y1+corner), (x2, x2, y1, y1+corner),
        (x1, x1, y2-corner, y2), (x2, x2, y2-corner, y2),
    ]:
        cv2.line(frame, (sx, sy), (ex, ey), color, thick+2, cv2.LINE_AA)

    label = f"{name} {conf:.2f}"
    font, fscale, fthick = cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
    (tw, th), baseline = cv2.getTextSize(label, font, fscale, fthick)
    pad = 4
    lx1, ly1 = x1, y1 - th - pad*2 - baseline
    lx2, ly2 = x1 + tw + pad*2, y1
    if ly1 < 0:
        ly1, ly2 = y1, y1 + th + pad*2 + baseline
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), bg_col, -1)
    cv2.putText(frame, label, (lx1+pad, ly2 - baseline - 1),
                font, fscale, (255, 255, 255), fthick, cv2.LINE_AA)


def draw_pose(frame, result):
    """วาด keypoints + skeleton + เส้น nipple-mouth (latch line)"""
    if result.keypoints is None or result.boxes is None:
        return frame

    kps_all = result.keypoints.data.cpu().numpy()  # [N, 7, 3]
    boxes   = result.boxes

    nipple_pts, mouth_pts = [], []

    for i in range(len(boxes)):
        cls = int(boxes.cls[i])
        kps = kps_all[i]
        is_baby = (cls == 0)  # Baby=0, BreastFeeder=1

        colors  = BABY_COLORS if is_baby else MOM_COLORS
        sk_cols = BABY_SK_COL if is_baby else MOM_SK_COL
        skel    = BABY_SKEL   if is_baby else MOM_SKEL
        labels  = BABY_KPS    if is_baby else MOM_KPS

        for si, (a, b) in enumerate(skel):
            xa, ya, ca = kps[a]
            xb, yb, cb = kps[b]
            if ca > KP_VIS_THRESH and cb > KP_VIS_THRESH:
                cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)),
                         sk_cols[si], 2, cv2.LINE_AA)

        for k, (x, y, c) in enumerate(kps):
            if k not in labels:
                continue
            if c > KP_VIS_THRESH:
                col = colors[k]
                cv2.circle(frame, (int(x), int(y)), 7, col, -1)
                cv2.circle(frame, (int(x), int(y)), 7, (255, 255, 255), 1)
                cv2.putText(frame, labels[k], (int(x)+9, int(y)-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        if not is_baby:
            nx, ny, nc = kps[0]
            if nc > KP_VIS_THRESH:
                nipple_pts.append((int(nx), int(ny)))
        else:
            mx, my, mc = kps[0]
            if mc > KP_VIS_THRESH:
                mouth_pts.append((int(mx), int(my)))

    for np_pt in nipple_pts:
        if not mouth_pts:
            break
        closest = min(mouth_pts,
                       key=lambda m: (m[0]-np_pt[0])**2 + (m[1]-np_pt[1])**2)
        dist = ((closest[0]-np_pt[0])**2 + (closest[1]-np_pt[1])**2) ** 0.5
        if dist < 300:
            cv2.line(frame, np_pt, closest, (50, 80, 226), 2, cv2.LINE_AA)
            mid = ((np_pt[0]+closest[0])//2, (np_pt[1]+closest[1])//2)
            cv2.putText(frame, 'latch', (mid[0]+4, mid[1]-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 80, 226), 1,
                        cv2.LINE_AA)

    return frame


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"ไม่สามารถเปิดกล้อง index {CAMERA_INDEX}")

    print("เปิดกล้องสำเร็จ — กด 'q' หรือ Esc เพื่อออก, 's' เพื่อบันทึกภาพ")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("อ่าน frame จากกล้องไม่ได้")
            break

        results = model(frame, conf=CONF_THRESH, verbose=False)

        for r in results:
            if r.boxes is not None:
                for box, cls, conf_val in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    x1, y1, x2, y2 = map(int, box)
                    c = int(cls)
                    draw_box(frame, x1, y1, x2, y2, c, float(conf_val), model.names[c])
            frame = draw_pose(frame, r)

        cv2.imshow("Breastfeeding Pose - Camera [Q/Esc=ออก, S=บันทึก]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('s'):
            fname = f"capture_{cv2.getTickCount()}.jpg"
            cv2.imwrite(fname, frame)
            print(f"บันทึกแล้ว: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()