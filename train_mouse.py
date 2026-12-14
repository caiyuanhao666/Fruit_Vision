from ultralytics import YOLO

# 加载基础模型
model = YOLO("yolo11n.pt")

print("🔥 开始用 RTX 5070 训练专属鼠标模型！")
# epochs=20，用显卡 0
results = model.train(
    data="my_data.yaml",
    epochs=20,
    imgsz=640,
    device=0
)