import cv2
from ultralytics import YOLO

# 加载你刚刚亲手训练出来的模型
model = YOLO("runs/detect/train/weights/best.pt")

cap = cv2.VideoCapture(0)
print("专属鼠标检测已启动！按 'q' 退出。")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5, verbose=False)
    annotated_frame = results[0].plot()

    cv2.imshow("My Mouse Detector", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()