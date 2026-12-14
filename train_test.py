from ultralytics import YOLO

model = YOLO("yolo11n.pt")

print("开始用 RTX 5070 狂飙！")
# 注意：把 device="cpu" 删掉，换成 device=0
results = model.train(data="coco8.yaml", epochs=5, imgsz=640, device=0)