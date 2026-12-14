import cv2
from ultralytics import YOLO

# 1. 加载 YOLOv8 模型
model = YOLO("yolov8n.pt")

# 2. 打开摄像头
cap = cv2.VideoCapture(0)
print("摄像头已启动！YOLO 正在实时识别，请看终端输出。按 'q' 键退出。\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. 让 YOLO 识别当前画面
    results = model(frame, verbose=False)

    # 4. 提取识别到的物体名字
    detected_objects = []
    for box in results[0].boxes:
        # 获取物体类别的 ID
        class_id = int(box.cls[0])
        # 通过 ID 查出物体的英文名字
        class_name = model.names[class_id]
        # 获取识别的置信度（准确率）
        confidence = float(box.conf[0])
        
        # 将物体名字和准确率拼起来，例如 "person (0.89)"
        detected_objects.append(f"{class_name} ({confidence:.2f})")

    # 5. 在终端打印：如果认出了东西，就打印出来；如果没认出，就提示。
    # 使用 \r 可以让文字在同一行刷新，不会疯狂刷屏
    if detected_objects:
        # 去重并提取名字，比如把两个 person 变成一个 person
        unique_objects = list(set([obj.split(' ')[0] for obj in detected_objects]))
        print(f"\r当前画面包含: {', '.join(unique_objects)}          ", end="")
    else:
        print(f"\r当前画面什么都没有...                              ", end="")

    # 6. 在画面上画框并显示
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Realtime", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
