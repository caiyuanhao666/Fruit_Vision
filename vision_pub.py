#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
import cv2
import numpy as np


class VisionPublisher(Node):
    def __init__(self):
        super().__init__('vision_publisher')
        self.pub = self.create_publisher(Point, '/target_position', 10)
        self.timer = self.create_timer(0.05, self.timer_callback)
        self.t = 0
        self.count = 0

    def timer_callback(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 模拟一个左右移动的绿色目标
        cx_true = int(320 + 200 * np.sin(self.t * 0.05))
        cy_true = 240
        cv2.circle(frame, (cx_true, cy_true), 30, (0, 255, 0), -1)
        self.t += 1

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([40, 50, 50])
        upper = np.array([80, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2

            msg = Point()
            msg.x = float(cx)
            msg.y = float(cy)
            msg.z = 1.0
            self.pub.publish(msg)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, f'({cx},{cy})', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            self.count += 1
            if self.count % 10 == 0:
                self.get_logger().info(f'发布目标坐标: x={cx}, y={cy}')

        cv2.imshow('Vision Simulation', frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = VisionPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
