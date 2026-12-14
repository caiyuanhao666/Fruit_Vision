from ultralytics import YOLO

# 1. 加载最新的 YOLOv11 模型 (nano版)
print("正在下载并加载 YOLO11n 模型...")
model = YOLO("yolo11n.pt")

# 2. 继续用那张公交车图片测试
print("正在识别图片...")
results = model("https://ultralytics.com/images/bus.jpg")

# 3. 显示结果
print("识别完成！")
for r in results:
    r.show()