# Fruit_Vision

RC 机器人视觉组学习与考核仓库。

## 已完成内容
1. OpenCV + HSV 通用颜色标定工具（滑动条 + 终端输出参数）
2. YOLOv8 / YOLOv11 本地摄像头实时目标检测与逻辑判断
3. YOLOv11 OBB 定向旋转框检测（船只航拍图，识别 171 个倾斜目标）
4. RTX 5070 (CUDA 12.8) PyTorch GPU 环境配置与验证
5. 自定义鼠标数据集制作、标注与 YOLO11n 微调训练
6. 专属模型 `best.pt` 摄像头实时推理（mouse 识别）

## 运行环境
- Windows + VSCode
- Python 3.12 + venv
- PyTorch 2.12 + CUDA 12.8
- Ultralytics YOLO
- Ubuntu 22.04 + ROS2 Humble（小海龟通信验证）
