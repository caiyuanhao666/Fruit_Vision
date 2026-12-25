import cv2
import numpy as np
from ultralytics import YOLO

CAM_ID = 0
SEG_MODEL = "yolo11n-seg.pt"
CONF = 0.35
TARGET_CLASS = "mouse"

model = YOLO(SEG_MODEL)
cap = cv2.VideoCapture(CAM_ID)
if not cap.isOpened():
    raise RuntimeError("无法打开摄像头，请检查是否被占用")

cv2.namedWindow("Mouse Contour Lock", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Mouse Contour Lock", 960, 720)

kernel = np.ones((5, 5), np.uint8)

def clean_mask(mask_tensor, shape):
    mask = mask_tensor.cpu().numpy()
    mask = cv2.resize(mask, (shape[1], shape[0]))
    mask = (mask > 0.5).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def draw_contour(frame, mask, track_id, conf):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 250:
        return

    # ===== 形状过滤：排除圆形耳机盒/圆盒 =====
    rect = cv2.minAreaRect(cnt)
    w, h = rect[1]
    if min(w, h) < 1:
        return
    aspect = max(w, h) / min(w, h)

    peri = cv2.arcLength(cnt, True)
    circularity = (4 * np.pi * area / (peri * peri)) if peri > 0 else 0

    # 太接近正圆 + 长宽比接近 1，判定为耳机盒/圆盒，跳过
    if aspect < 1.22 and circularity > 0.86:
        return

    # 轮廓平滑
    approx = cv2.approxPolyDP(cnt, 0.004 * peri, True)

    # 半透明填充 + 轮廓线
    overlay = frame.copy()
    cv2.drawContours(overlay, [approx], -1, (60, 220, 255), -1)
    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
    cv2.drawContours(frame, [approx], -1, (0, 255, 120), 2, cv2.LINE_AA)

    # 质心与标签
    M = cv2.moments(approx)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

        text = f"MOUSE #{track_id} {conf:.2f}"
        cv2.putText(frame, text, (cx - 65, max(20, cy - 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(frame, text, (cx - 65, max(20, cy - 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

print("只识别 COCO 的 mouse 轮廓，按 q 退出。")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        conf=CONF,
        iou=0.45,
        retina_masks=True,
        verbose=False
    )

    boxes = results[0].boxes
    masks = results[0].masks

    if boxes is not None:
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            name = model.names[cls_id]

            if name != TARGET_CLASS:
                continue

            conf = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else i

            if masks is not None and i < len(masks.data):
                m = clean_mask(masks.data[i], frame.shape)
                draw_contour(frame, m, track_id, conf)

    cv2.imshow("Mouse Contour Lock", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()