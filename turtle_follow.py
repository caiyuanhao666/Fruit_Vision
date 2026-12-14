#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Twist


class TurtleFollower(Node):
    def __init__(self):
        super().__init__('turtle_follower')
        self.sub = self.create_subscription(Point, '/target_position', self.target_callback, 10)
        self.pub = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)

        self.target_x = 320.0
        self.target_y = 240.0

        self.timer = self.create_timer(0.1, self.control_loop)

    def target_callback(self, msg):
        self.target_x = msg.x
        self.target_y = msg.y

    def control_loop(self):
        twist = Twist()
        center_x = 320.0
        err_x = self.target_x - center_x

        if abs(err_x) > 50:
            twist.angular.z = -1.5 if err_x > 0 else 1.5
            twist.linear.x = 0.0
        else:
            twist.linear.x = 1.5
            twist.angular.z = 0.0

        self.pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = TurtleFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
