# [cheesecake] MG400 through the HarvestX MG400_ROS2 driver (ROS 2 Humble)
import threading
import time
from math import atan2, cos, degrees, radians, sin

import rclpy
from geometry_msgs.msg import PoseStamped
from mg400_msgs.action import MovJ, MovL
from mg400_msgs.msg import RobotMode
from mg400_msgs.srv import ClearError, DisableRobot, EmergencyStop, EnableRobot, PayLoad, ResetRobot, SpeedFactor
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

from .arm import Arm, ArmError, ArmState, Stopped

STALE = 1.0


class RosArm(Arm):
    def __init__(self, cfg):
        super().__init__(cfg)
        if not rclpy.ok():
            rclpy.init()
        ns = self.cfg.get("ros_namespace", "/mg400")
        self.node = rclpy.create_node("jamesarm")
        make = lambda t, name: self.node.create_client(t, f"{ns}/{name}")
        self.srv = {
            ClearError: make(ClearError, "clear_error"),
            ResetRobot: make(ResetRobot, "reset_robot"),
            EnableRobot: make(EnableRobot, "enable_robot"),
            DisableRobot: make(DisableRobot, "disable_robot"),
            SpeedFactor: make(SpeedFactor, "speed_factor"),
            PayLoad: make(PayLoad, "pay_load"),
            EmergencyStop: make(EmergencyStop, "emergency_stop"),
        }
        self.acts = {
            "MovJ": ActionClient(self.node, MovJ, f"{ns}/mov_j"),
            "MovL": ActionClient(self.node, MovL, f"{ns}/mov_l"),
        }
        self.types = {"MovJ": MovJ, "MovL": MovL}
        self.mode, self.mode_t = 0, 0.0
        self.pose, self.pose_t = (0.0,) * 4, 0.0
        self.estopped = False
        self.node.create_subscription(RobotMode, f"{ns}/robot_mode", self._on_mode, qos_profile_sensor_data)
        self.node.create_subscription(PoseStamped, f"{ns}/end_pose", self._on_pose, qos_profile_sensor_data)
        self.exec = MultiThreadedExecutor(2)
        self.exec.add_node(self.node)
        threading.Thread(target=self.exec.spin, daemon=True).start()

    def _on_mode(self, m):
        self.mode, self.mode_t = m.robot_mode, time.monotonic()

    def _on_pose(self, m):
        p, q = m.pose.position, m.pose.orientation
        r = degrees(atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2)))
        self.pose, self.pose_t = (p.x * 1000, p.y * 1000, p.z * 1000, r), time.monotonic()

    def _wait(self, future, seconds, what, stoppable=False):
        end = time.monotonic() + seconds
        while not future.done():
            if stoppable:
                self._abort_if_stopped()
            if time.monotonic() > end:
                raise ArmError(f"{what}: no answer from the MG400 driver")
            time.sleep(0.01)
        return future.result()

    def _call(self, kind, **fields):
        name = kind.__name__
        if not self.srv[kind].service_is_ready():
            raise ArmError(f"{name}: the MG400 driver is not running")
        r = self._wait(self.srv[kind].call_async(kind.Request(**fields)), 3, name)
        if not r.result:
            raise ArmError(f"{name} failed with code {r.error_id}")

    def _connect(self):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if time.monotonic() - self.pose_t < STALE and all(a.server_is_ready() for a in self.acts.values()):
                return
            time.sleep(0.1)
        raise ArmError("No position from the MG400 driver. Is it running with publish_end_pose:=true?")

    def _clear(self):
        self._call(ClearError)
        if self.estopped:
            self._call(ResetRobot)
            self.estopped = False

    def _enable(self):
        self._call(EnableRobot, num_of_params=EnableRobot.Request.ONE_PARAM, load=float(self.cfg["load_kg"]))
        t0 = time.monotonic()
        while self.mode != RobotMode.ENABLE or self.mode_t < t0:
            waited = time.monotonic() - t0
            # [cheesecake] The mode topic lags, an old error still shows at first
            if waited > 10 or (waited > 2 and self.mode == RobotMode.ERROR):
                raise ArmError(f"Enable failed, robot mode {self.mode}")
            time.sleep(0.05)

    def _disable(self):
        self._call(DisableRobot)

    def _set_speed(self, percent):
        self._call(SpeedFactor, ratio=int(percent))

    def _halt(self):
        # [cheesecake] Cancelling a HarvestX action does not stop the arm, only this does
        self.estopped = True
        try:
            self._call(EmergencyStop)
        except ArmError as e:
            try:
                self._call(DisableRobot)
            except ArmError:
                raise ArmError(f"STOP FAILED, use the hardware stop: {e}") from e

    def _read(self):
        now = time.monotonic()
        if now - self.mode_t > STALE or now - self.pose_t > STALE:
            return ArmState(error="No data from the MG400 driver", pose=self.pose)
        m = self.mode
        err = "Robot error, see the driver log" if m == RobotMode.ERROR else ""
        return ArmState(True, m in (5, 7, 11), m in (7, 11), False, err, self.pose)

    def _move(self, kind, pose):
        g = self.types[kind].Goal()
        g.pose.header.frame_id = "mg400_origin_link"
        g.pose.pose.position.x, g.pose.pose.position.y, g.pose.pose.position.z = (v / 1000 for v in pose[:3])
        g.pose.pose.orientation.z = sin(radians(pose[3]) / 2)
        g.pose.pose.orientation.w = cos(radians(pose[3]) / 2)
        try:
            handle = self._wait(self.acts[kind].send_goal_async(g), 3, kind, True)
            if not handle.accepted:
                raise ArmError(f"{kind} was refused by the MG400 driver")
            result = self._wait(handle.get_result_async(), 30, kind, True).result
        except Stopped:
            raise
        except ArmError:
            self.stop()
            raise
        if not result.result:
            self._abort_if_stopped()
            # [cheesecake] The driver gave up waiting, the arm may still be moving
            self.stop()
            raise ArmError(f"{kind} failed in the MG400 driver")

    def close(self):
        self.exec.shutdown()
        self.node.destroy_node()
