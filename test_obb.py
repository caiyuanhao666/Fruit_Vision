from ultralytics import YOLO

# 1. 加载 YOLOv11 的 OBB 模型 (注意这里的名字是 yolo11n-obb.pt)
print("正在下载并加载 YOLO11 OBB 模型...")
model = YOLO("yolo11n-obb.pt")

# 2. 官方提供了一张航拍图，里面有很多倾斜停放的飞机和车辆
print("正在识别倾斜目标...")
results = model("boats.jpg")
print("识别完成！")
for r in results:
    r.show()