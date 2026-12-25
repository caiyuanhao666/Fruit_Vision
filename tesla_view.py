import time
import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO

CAM_ID = 0
MODEL_PATH = "yolo11n.pt"
CONF = 0.45
W_CAM, H_CAM = 640, 480
W_RENDER, H_RENDER = 640, 480

CLASS_MAP = {
"person": "PERSON",
"laptop": "LAPTOP",
"tv": "MONITOR",
"mouse": "MOUSE",
"keyboard": "KEYBOARD",
"chair": "CHAIR",
"dining table": "DESK",
"cell phone": "PHONE",
"bottle": "BOTTLE",
"cup": "CUP",
"book": "BOOK",
"backpack": "BAG",
}

COLOR_MAP = {
"PERSON": (230, 180, 120),
"LAPTOP": (190, 190, 190),
"MONITOR": (180, 220, 255),
"MOUSE": (120, 230, 220),
"KEYBOARD": (150, 150, 150),
"CHAIR": (140, 160, 230),
"DESK": (110, 160, 220),
"PHONE": (170, 170, 250),
"BOTTLE": (200, 230, 200),
"CUP": (200, 200, 240),
"BOOK": (160, 200, 160),
"BAG": (150, 130, 200),
}

BOX_DIM = {
"PERSON": (0.45, 1.55, 0.35),
"LAPTOP": (0.55, 0.35, 0.40),
"MONITOR": (0.65, 0.50, 0.15),
"MOUSE": (0.15, 0.07, 0.22),
"KEYBOARD": (0.45, 0.08, 0.18),
"CHAIR": (0.50, 0.90, 0.50),
"DESK": (1.20, 0.75, 0.70),
"PHONE": (0.14, 0.24, 0.04),
"BOTTLE": (0.14, 0.32, 0.14),
"CUP": (0.14, 0.18, 0.14),
"BOOK": (0.30, 0.08, 0.22),
"BAG": (0.45, 0.55, 0.30),
}

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAM_ID)
if not cap.isOpened():
    raise RuntimeError("无法打开摄像头，请检查 CAM_ID")

cv2.namedWindow("Tesla-like Lab Twin v2", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Tesla-like Lab Twin v2", 1280, 480)

track_states = {}
frame_idx = 0
fps = 0.0
last_time = time.time()


def estimate_depth(x1, y1, x2, y2):
    horizon_y = H_CAM * 0.28
    bottom_ratio = (y2 - horizon_y) / max(1.0, H_CAM - horizon_y)
    bottom_ratio = np.clip(bottom_ratio, 0.05, 1.0)
    box_area = max(1.0, (x2 - x1) * (y2 - y1))
    size_ratio = np.clip(box_area / (W_CAM * H_CAM) * 6.0, 0.05, 1.0)
    return float(np.clip(0.7 * bottom_ratio + 0.3 * size_ratio, 0.08, 1.0))


def world_to_screen(cx_world, depth):
    horizon_y = H_RENDER * 0.28
    px = W_RENDER / 2 + cx_world * (W_RENDER * 0.42) * (0.35 + 0.85 * depth)
    py = horizon_y + depth * (H_RENDER - horizon_y - 35)
    scale = 0.45 + depth * 1.25
    return int(px), int(py), scale


def draw_box3d(canvas, label, cx_world, depth, color, track_id, conf, trail):
    w, h, d = BOX_DIM.get(label, (0.35, 0.30, 0.30))
    px, ground_y, scale = world_to_screen(cx_world, depth)

    box_w = max(8, int(w * 55 * scale))
    box_h = max(6, int(h * 95 * scale))
    box_d = max(4, int(d * 28 * scale))

    if trail:
        pts = list(trail)
        for i in range(1, len(pts)):
            c = tuple(int(v * (0.4 + 0.6 * i / len(pts))) for v in color)
            cv2.line(canvas, pts[i - 1], pts[i], c, max(1, int(1.5 * scale)))

    shadow = canvas.copy()
    cv2.ellipse(shadow, (px, ground_y), (int(box_w * 0.85), int(box_d * 0.55)),
    0, 0, 360, (35, 35, 35), -1)
    cv2.addWeighted(shadow, 0.28, canvas, 0.72, 0, canvas)

    bx1, bx2, by = px - box_w // 2, px + box_w // 2, ground_y
    tx1, tx2, ty = px - int(box_w * 0.42), px + int(box_w * 0.42), ground_y - box_h
    dx, dy = int(box_d * 0.8), int(box_d * 0.45)

    bottom = [(bx1, by), (bx2, by), (bx2 + dx, by - dy), (bx1 + dx, by - dy)]
    top = [(tx1, ty), (tx2, ty), (tx2 + dx, ty - dy), (tx1 + dx, ty - dy)]

    overlay = canvas.copy()
    side_color = tuple(int(c * 0.72) for c in color)
    front_color = tuple(int(c * 0.88) for c in color)
    top_color = tuple(min(255, int(c * 1.08)) for c in color)

    cv2.fillConvexPoly(overlay, np.array([top[0], top[1], bottom[1], bottom[0]], np.int32), front_color)
    cv2.fillConvexPoly(overlay, np.array([top[1], top[2], bottom[2], bottom[1]], np.int32), side_color)
    cv2.fillConvexPoly(overlay, np.array(top, np.int32), top_color)
    cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0, canvas)

    edge = (max(0, color[0] - 60), max(0, color[1] - 60), max(0, color[2] - 60))
    cv2.polylines(canvas, [np.array(bottom, np.int32)], True, edge, 1, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(top, np.int32)], True, edge, 1, cv2.LINE_AA)
    for i in range(4):
        cv2.line(canvas, top[i], bottom[i], edge, 1, cv2.LINE_AA)

    tag = f"{label} #{track_id} {conf:.2f}"
    cv2.putText(canvas, tag, (px - box_w // 2, ty - dy - 8),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.34, 0.42 * scale),
                (35, 35, 35), 1, cv2.LINE_AA)


def render_scene(detections):
    canvas = np.full((H_RENDER, W_RENDER, 3), (245, 246, 248), dtype=np.uint8)
    horizon_y = int(H_RENDER * 0.28)

    for y in range(horizon_y):
        c = int(235 + (y / max(1, horizon_y)) * 18)
        canvas[y, :] = (c, c, min(255, c + 2))

    cv2.line(canvas, (0, horizon_y), (W_RENDER, horizon_y), (215, 218, 222), 1)

    cx0 = W_RENDER // 2
    for i in range(-10, 11):
        cv2.line(canvas, (cx0 + i * 18, horizon_y), (cx0 + i * 82, H_RENDER), (228, 230, 234), 1)
    for i in range(1, 15):
        y = int(horizon_y + (i / 14.0) ** 1.7 * (H_RENDER - horizon_y))
        cv2.line(canvas, (0, y), (W_RENDER, y), (230, 232, 236), 1)

    cam_pos = (W_RENDER // 2, H_RENDER - 28)
    cv2.line(canvas, cam_pos, (int(W_RENDER * 0.08), horizon_y), (205, 215, 225), 1)
    cv2.line(canvas, cam_pos, (int(W_RENDER * 0.92), horizon_y), (205, 215, 225), 1)

    cv2.putText(canvas, "LAB VISION READY", (20, 32),
    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 170, 95), 2, cv2.LINE_AA)
    cv2.putText(canvas, "TRACKING ON", (20, 56),
    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 95, 105), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"TARGETS: {len(detections)}", (W_RENDER - 180, 32),
    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 65, 75), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (W_RENDER - 125, 56),
    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 95, 105), 1, cv2.LINE_AA)

    for d in sorted(detections, key=lambda x: x["depth"]):
        draw_box3d(canvas, d["label"], d["cx_world"], d["depth"],
                   COLOR_MAP.get(d["label"], (170, 170, 170)),
                   d["track_id"], d["conf"], d["trail"])

    cv2.ellipse(canvas, cam_pos, (28, 10), 0, 0, 360, (55, 58, 65), -1)
    cv2.ellipse(canvas, cam_pos, (28, 10), 0, 0, 360, (255, 255, 255), 1)
    cv2.putText(canvas, "CAMERA / SELF", (cam_pos[0] - 58, H_RENDER - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (75, 78, 85), 1, cv2.LINE_AA)

    cv2.putText(canvas, "NEAR", (W_RENDER - 55, H_RENDER - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 125, 135), 1, cv2.LINE_AA)
    cv2.putText(canvas, "FAR", (W_RENDER - 48, horizon_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 125, 135), 1, cv2.LINE_AA)
    return canvas


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    frame = cv2.resize(frame, (W_CAM, H_CAM))

    results = model.track(frame, persist=True, conf=CONF, verbose=False)
    annotated = results[0].plot()
    detections = []

    if results[0].boxes is not None:
       for box in results[0].boxes:
           cls_id = int(box.cls[0])
           name = model.names[cls_id]
           if name not in CLASS_MAP:
            continue

           conf = float(box.conf[0])
           x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
           area = (x2 - x1) * (y2 - y1)

           if name == "person" and (area < 1800 or conf < 0.55):
               continue

           label = CLASS_MAP[name]
           track_id = int(box.id[0]) if box.id is not None else -1
           cx = (x1 + x2) / 2.0
           cx_world = (cx - W_CAM / 2.0) / (W_CAM / 2.0)
           depth = estimate_depth(x1, y1, x2, y2)

           key = track_id if track_id != -1 else f"tmp_{label}_{int(cx)}"
           if key not in track_states:
               track_states[key] = {
                   "cx_world": cx_world,
                   "depth": depth,
                   "trail": deque(maxlen=24),
                   "last_seen": frame_idx
               }

           st = track_states[key]
           alpha = 0.32
           st["cx_world"] = st["cx_world"] * (1 - alpha) + cx_world * alpha
           st["depth"] = st["depth"] * (1 - alpha) + depth * alpha
           st["last_seen"] = frame_idx

           tx, ty_ground, _ = world_to_screen(st["cx_world"], st["depth"])
           st["trail"].append((tx, ty_ground))

           detections.append({
               "label": label,
               "cx_world": st["cx_world"],
               "depth": st["depth"],
               "conf": conf,
               "track_id": track_id,
               "trail": st["trail"]
           })

    for k in list(track_states.keys()):
        if frame_idx - track_states[k]["last_seen"] > 30:
            del track_states[k]

    render_img = render_scene(detections)
    annotated = cv2.resize(annotated, (W_CAM, H_RENDER))
    combined = np.hstack([annotated, render_img])
    cv2.imshow("Tesla-like Lab Twin v2", combined)

    now = time.time()
    if now - last_time >= 0.5:
        fps = 1.0 / max(1e-5, (now - last_time) / 0.5)
        last_time = now

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

