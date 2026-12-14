from ultralytics import YOLO

model = YOLO("yolo11n.pt")
print("开始用 RTX 5070 狂飙！")
# 加上 device=0 就是用显卡
results = model.train(data="coco8.yaml", epochs=5, imgsz=640, device=0)