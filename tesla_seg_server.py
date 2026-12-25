import asyncio
import json
import threading
import time
import cv2
import numpy as np
import websockets
from ultralytics import YOLO

CAM_ID = 0
MODEL_PATH = "yolo11n-seg.pt"
CONF = 0.42
WS_PORT = 8765
W_CAM, H_CAM = 640, 480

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

clients = set()
latest_payload = {"fps": 0.0, "targets": []}
payload_lock = threading.Lock()


def start_ws_server():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def handler(websocket, *args):
        clients.add(websocket)
        try:
            await websocket.wait_closed()
        except Exception:
            pass
        finally:
            clients.discard(websocket)

    async def broadcaster():
        while True:
            if clients:
                with payload_lock:
                    msg = json.dumps(latest_payload, ensure_ascii=False)
                dead = []
                for ws in list(clients):
                    try:
                        await ws.send(msg)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    clients.discard(ws)
            await asyncio.sleep(0.03)

    async def runner():
        async with websockets.serve(handler, "127.0.0.1", WS_PORT):
            print(f"WebSocket 已启动: ws://127.0.0.1:{WS_PORT}")
            await broadcaster()

    loop.run_until_complete(runner())


def estimate_depth(x1, y1, x2, y2):
    horizon_y = H_CAM * 0.25
    bottom_ratio = (y2 - horizon_y) / max(1.0, H_CAM - horizon_y)
    bottom_ratio = float(np.clip(bottom_ratio, 0.05, 1.0))
    area_ratio = ((x2 - x1) * (y2 - y1)) / (W_CAM * H_CAM)
    size_ratio = float(np.clip(area_ratio * 14.0, 0.05, 1.0))
    depth = 0.55 * bottom_ratio + 0.45 * size_ratio
    return float(np.clip(depth, 0.08, 1.0))


def normalize_polygon(poly, x1, y1, x2, y2):
    """归一化轮廓：底部为 y=0，最大宽高为 1"""
    cx = (x1 + x2) / 2.0
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    norm_size = max(w, h)

    cnt = poly.astype(np.float32).reshape(-1, 1, 2)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, max(1.2, 0.012 * peri), True).reshape(-1, 2)

    if len(approx) < 3:
        return None
    if len(approx) > 40:
        step = max(1, len(approx) // 40)
        approx = approx[::step]

    pts = []
    for px, py in approx:
        u = (px - cx) / norm_size
        v = (y2 - py) / norm_size
        pts.append([round(float(u), 4), round(float(v), 4)])
    return pts


def main():
    threading.Thread(target=start_ws_server, daemon=True).start()

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAM_ID)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查 CAM_ID")

    cv2.namedWindow("YOLO Seg Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Seg Camera", W_CAM, H_CAM)

    smooth = {}
    frame_idx = 0
    fps = 0.0
    last_t = time.time()
    fps_count = 0

    print("分割追踪已启动。保持运行，然后打开 tesla_seg_view.html。按 q 退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        fps_count += 1
        frame = cv2.resize(frame, (W_CAM, H_CAM))

        results = model.track(
            frame,
            persist=True,
            conf=CONF,
            retina_masks=True,
            verbose=False
        )

        annotated = results[0].plot()
        targets = []

        boxes = results[0].boxes
        masks = results[0].masks

        if boxes is not None:
            for i, box in enumerate(boxes):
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

                # 轮廓：优先用分割 mask，否则用矩形兜底
                if masks is not None and i < len(masks.xy) and len(masks.xy[i]) >= 3:
                    raw_poly = masks.xy[i]
                else:
                    raw_poly = np.array(
                        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        dtype=np.float32
                    )

                poly = normalize_polygon(raw_poly, x1, y1, x2, y2)
                if poly is None:
                    continue

                track_id = int(box.id[0]) if box.id is not None else -1
                cx = (x1 + x2) / 2.0
                norm_x = (cx - W_CAM / 2.0) / (W_CAM / 2.0)
                depth = estimate_depth(x1, y1, x2, y2)

                key = track_id if track_id != -1 else f"tmp_{label}_{int(cx)}"
                if key not in smooth:
                    smooth[key] = {
                        "nx": norm_x,
                        "depth": depth,
                        "last_seen": frame_idx
                    }

                st = smooth[key]
                alpha = 0.35
                st["nx"] = st["nx"] * (1 - alpha) + norm_x * alpha
                st["depth"] = st["depth"] * (1 - alpha) + depth * alpha
                st["last_seen"] = frame_idx

                desk_items = {
                    "LAPTOP", "MONITOR", "MOUSE", "PHONE",
                    "KEYBOARD", "CUP", "BOOK", "BOTTLE"
                }
                wy = 0.72 if label in desk_items else 0.0

                wx = st["nx"] * (1.8 + 2.6 * st["depth"])
                wz = -0.6 - st["depth"] * 9.5
                scale = 0.75 + st["depth"] * 1.75

                targets.append({
                    "id": track_id,
                    "label": label,
                    "x": round(float(wx), 3),
                    "y": round(float(wy), 3),
                    "z": round(float(wz), 3),
                    "scale": round(float(scale), 3),
                    "depth": round(float(st["depth"]), 3),
                    "conf": round(conf, 2),
                    "poly": poly
                })

        for k in list(smooth.keys()):
            if frame_idx - smooth[k]["last_seen"] > 30:
                del smooth[k]

        now = time.time()
        if now - last_t >= 0.5:
            fps = fps_count / max(1e-5, now - last_t)
            fps_count = 0
            last_t = now

        with payload_lock:
            latest_payload["fps"] = round(fps, 1)
            latest_payload["targets"] = targets

        cv2.imshow("YOLO Seg Camera", annotated)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()