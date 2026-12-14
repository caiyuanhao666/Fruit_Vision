from ultralytics import YOLO
import time

# 我们要对比的模型列表（不跑 x 了，因为你的 5070 跑 x 可能要很久且显存吃紧，n/s/l 足够交差）
models_to_test = ["yolo11n.pt", "yolo11s.pt", "yolo11l.pt"]

# 用官方迷你数据集测试
data_yaml = "coco8.yaml"

for model_name in models_to_test:
    print(f"\n==================================================")
    print(f"开始测试模型: {model_name}")
    print(f"==================================================")
    
    # 加载模型
    model = YOLO(model_name)
    
    # 记录开始时间
    start_time = time.time()
    
    # 开始训练，device=0 强制使用显卡，epochs=5 跑5轮
    # 训练结果会自动保存在 runs/detect/train/ 目录下
    results = model.train(data=data_yaml, epochs=5, imgsz=640, device=0, verbose=False)
    
    # 记录结束时间
    end_time = time.time()
    total_time = end_time - start_time
    
    # 提取验证集上的 mAP50 指标
    # 这是模型在验证集上的最高精度
    mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
    
    print(f"\n✅ {model_name} 测试完成！")
    print(f"⏱️ 总耗时: {total_time:.2f} 秒")
    print(f"🎯 精度 (mAP50): {mAP50:.4f}")