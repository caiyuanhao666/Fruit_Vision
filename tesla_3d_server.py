import asyncio
import json
import threading
import time
import cv2
import numpy as np
import websockets
from ultralytics import YOLO

CAM_ID = 0
MODEL_PATH = "yolo11n.pt"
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


def main():
    threading.Thread(target=start_ws_server, daemon=True).start()

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAM_ID)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查 CAM_ID")

    cv2.namedWindow("YOLO Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO Camera", W_CAM, H_CAM)

    smooth = {}
    frame_idx = 0
    fps = 0.0
    last_t = time.time()

    print("摄像头已启动。保持本程序运行，然后打开 tesla_3d_view.html。按 q 退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame = cv2.resize(frame, (W_CAM, H_CAM))
        results = model.track(frame, persist=True, conf=CONF, verbose=False)
        annotated = results[0].plot()

        targets = []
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

                # 桌面类物体放在桌面高度，其余放地面
                desk_items = {"LAPTOP", "MONITOR", "MOUSE", "PHONE", "KEYBOARD", "CUP", "BOOK", "BOTTLE"}
                wy = 0.72 if label in desk_items else 0.0

                # 映射到 Three.js 世界坐标：拉开前后距离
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
                    "conf": round(conf, 2)
})

        for k in list(smooth.keys()):
            if frame_idx - smooth[k]["last_seen"] > 30:
                del smooth[k]

        now = time.time()
        if now - last_t >= 0.5:
            fps = 1.0 / max(1e-5, (now - last_t))
            last_t = now

        with payload_lock:
            latest_payload["fps"] = round(fps, 1)
            latest_payload["targets"] = targets

        cv2.imshow("YOLO Camera", annotated)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()