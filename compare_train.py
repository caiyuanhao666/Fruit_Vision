import time
import torch
from ultralytics import YOLO

def main():
    models = ["yolo11n.pt", "yolo11s.pt", "yolo11l.pt", "yolo11x.pt"]
    data_yaml = "my_data.yaml"

    print(f"{'模型':<12} {'训练耗时(s)':<14} {'mAP50':<10} {'mAP50-95':<12} {'最大显存(MB)':<14}")
    print("-" * 78)

    for name in models:
        print(f"\n>>> 开始训练 {name} ...")
        torch.cuda.reset_peak_memory_stats()

        model = YOLO(name)
        t0 = time.time()

        results = model.train(
            data=data_yaml,
            epochs=20,
            imgsz=640,
            batch=4,
            device=0,
            workers=0,          # 关键：关闭多进程数据加载
            plots=False,
            verbose=False
        )

        t1 = time.time()
        train_time = t1 - t0
        max_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)

        mAP50 = results.results_dict.get("metrics/mAP50(B)", 0)
        mAP5095 = results.results_dict.get("metrics/mAP50-95(B)", 0)

        print(f"{name:<12} {train_time:<14.2f} {mAP50:<10.4f} {mAP5095:<12.4f} {max_mem:<14.1f}")

if __name__ == '__main__':
    main()