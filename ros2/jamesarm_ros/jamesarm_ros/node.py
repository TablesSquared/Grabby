import json
import os
import sys
import threading

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

# [cheesecake] Folder that holds the jamesarm package and config.yaml
sys.path.insert(0, os.environ.get("JAMESARM_HOME", os.getcwd()))
from jamesarm import config
from jamesarm.server import create_app
from jamesarm.session import Session


class JamesArmNode(Node):
    """/jamesarm/command (text) in, /jamesarm/status (JSON) and /jamesarm/target out."""

    def __init__(self):
        super().__init__("jamesarm_brain")
        path = self.declare_parameter("config", "").value
        backend = self.declare_parameter("arm_backend", "ros").value
        self.cfg = config.load(path or None, {"arm": {"backend": backend}})
        self.core = Session(self.cfg)
        self.status_pub = self.create_publisher(String, "/jamesarm/status", 10)
        self.target_pub = self.create_publisher(PoseStamped, "/jamesarm/target", 10)
        jobs, stop = MutuallyExclusiveCallbackGroup(), ReentrantCallbackGroup()
        self.create_subscription(String, "/jamesarm/command", self.on_command, 10, callback_group=jobs)
        for name in ("confirm", "cancel", "enable", "disable", "home"):
            self.create_service(Trigger, f"/jamesarm/{name}", self.trigger(getattr(self.core, name)), callback_group=jobs)
        # [cheesecake] Own group, so a running command cannot delay it
        self.create_service(Trigger, "/jamesarm/stop", self.trigger(self.core.stop), callback_group=stop)
        self.create_timer(0.2, self.publish, callback_group=MutuallyExclusiveCallbackGroup())

    def trigger(self, action):
        def run(_, res):
            try:
                res.message, res.success = str(action() or "OK"), True
            except Exception as e:
                res.message, res.success = str(e), False
            return res

        return run

    def on_command(self, msg):
        try:
            self.core.command(msg.data)
        except Exception as e:
            self.core._say(str(e))

    def publish(self):
        s = self.core.status()
        self.status_pub.publish(String(data=json.dumps(s)))
        t = s["target"]
        if t:
            m = PoseStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "mg400_origin_link"
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (t[k] / 1000 for k in "xyz")
            m.pose.orientation.w = 1.0
            self.target_pub.publish(m)


def main():
    import uvicorn

    rclpy.init()
    node = JamesArmNode()
    ex = MultiThreadedExecutor(4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    p = node.cfg["panel"]
    try:
        uvicorn.run(create_app(node.core), host=p["host"], port=p["port"], log_level="warning")
    finally:
        node.core.close()
        ex.shutdown()
        rclpy.try_shutdown()
