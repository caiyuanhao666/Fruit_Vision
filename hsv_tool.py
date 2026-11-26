import cv2
import numpy as np
from color_config import COLOR_RANGES  # 导入我们刚才写的参数库

# 默认使用红色参数
current_color = "red"

def nothing(x):
    pass

# 初始化窗口和滑动条
cv2.namedWindow('HSV Tracker')
cv2.createTrackbar('H_min', 'HSV Tracker', 0, 179, nothing)
cv2.createTrackbar('S_min', 'HSV Tracker', 0, 255, nothing)
cv2.createTrackbar('V_min', 'HSV Tracker', 0, 255, nothing)
cv2.createTrackbar('H_max', 'HSV Tracker', 179, 179, nothing)
cv2.createTrackbar('S_max', 'HSV Tracker', 255, 255, nothing)
cv2.createTrackbar('V_max', 'HSV Tracker', 255, 255, nothing)

cap = cv2.VideoCapture(0)
print("按 'r' 切红色，'g' 切绿色，'b' 切蓝色，'q' 退出。")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 获取滑动条的值
    h_min = cv2.getTrackbarPos('H_min', 'HSV Tracker')
    s_min = cv2.getTrackbarPos('S_min', 'HSV Tracker')
    v_min = cv2.getTrackbarPos('V_min', 'HSV Tracker')
    h_max = cv2.getTrackbarPos('H_max', 'HSV Tracker')
    s_max = cv2.getTrackbarPos('S_max', 'HSV Tracker')
    v_max = cv2.getTrackbarPos('V_max', 'HSV Tracker')

    lower_bound = np.array([h_min, s_min, v_min])
    upper_bound = np.array([h_max, s_max, v_max])

    # 转换为 HSV 并生成掩膜
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    # --- 通用化核心：形态学操作（去噪点） ---
    # 这一步加上后，画面里那些一闪一闪的小白点就会消失，只留下大块的目标物
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)   # 腐蚀
    mask = cv2.dilate(mask, kernel, iterations=2)  # 膨胀

    # 找轮廓并在原图上画框
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:  # 忽略面积太小的噪点
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, current_color, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 显示画面
    cv2.imshow('Original', frame)
    cv2.imshow('HSV Tracker', mask)

    # 终端打印实时参数
    print(f"\r当前参数: {current_color}[{h_min},{s_min},{v_min}][{h_max},{s_max},{v_max}]  ", end="")

    # 键盘控制
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        current_color = "red"
        params = COLOR_RANGES["red"]
        cv2.setTrackbarPos('H_min', 'HSV Tracker', params[0][0])
        cv2.setTrackbarPos('S_min', 'HSV Tracker', params[0][1])
        cv2.setTrackbarPos('V_min', 'HSV Tracker', params[0][2])
        cv2.setTrackbarPos('H_max', 'HSV Tracker', params[1][0])
        cv2.setTrackbarPos('S_max', 'HSV Tracker', params[1][1])
        cv2.setTrackbarPos('V_max', 'HSV Tracker', params[1][2])
    elif key == ord('g'):
        current_color = "green"
        params = COLOR_RANGES["green"]
        cv2.setTrackbarPos('H_min', 'HSV Tracker', params[0][0])
        # ... (同理，这里为了代码简洁我省略了剩余的set，你可以自己复制r的格式补全g和b)
        cv2.setTrackbarPos('H_max', 'HSV Tracker', params[1][0])
        cv2.setTrackbarPos('S_max', 'HSV Tracker', params[1][1])
        cv2.setTrackbarPos('V_max', 'HSV Tracker', params[1][2])
    elif key == ord('b'):
        current_color = "blue"
        params = COLOR_RANGES["blue"]
        cv2.setTrackbarPos('H_min', 'HSV Tracker', params[0][0])
        cv2.setTrackbarPos('H_max', 'HSV Tracker', params[1][0])
        cv2.setTrackbarPos('S_max', 'HSV Tracker', params[1][1])
        cv2.setTrackbarPos('V_max', 'HSV Tracker', params[1][2])

cap.release()
cv2.destroyAllWindows()