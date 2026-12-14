import os
import time
import torch
from ultralytics import YOLO

models = ["yolo11n.pt", "yolo11s.pt", "yolo11l.pt", "yolo11x.pt"]
image_path = "bus.jpg"   # 确保文件夹里有这张图
runs = 10                # 每模型推理10次取平均

print(f"{'模型':<12} {'权重大小(MB)':<14} {'参数量(M)':<12} {'推理耗时(ms)':<14} {'FPS':<8}")
print("-" * 70)

for name in models:
    if not os.path.exists(name):
        print(f"{name} 不存在，请先下载放到当前文件夹！")
        continue

    model = YOLO(name)

    # 权重大小
    size_mb = os.path.getsize(name) / (1024 * 1024)

    # 参数量
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6

    # 预热一次
    model(image_path, device=0, verbose=False)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(image_path, device=0, verbose=False)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    avg_ms = sum(times) / len(times)
    fps = 1000.0 / avg_ms

    print(f"{name:<12} {size_mb:<14.2f} {n_params:<12.2f} {avg_ms:<14.2f} {fps:<8.1f}")