# [cheesecake] Run by hand against ros2 launch jamesarm_ros + tests/fake_mg400.py, never a real arm
import json
import sys
import time

import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger

rclpy.init()
n = rclpy.create_node("e2e")
last = {}
n.create_subscription(String, "/jamesarm/status", lambda m: last.update(json.loads(m.data)), 10)
pub = n.create_publisher(String, "/jamesarm/command", 10)


def until(test, what, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.05)
        if last and test(last):
            print("ok  ", what, "|", last["message"], flush=True)
            return
    sys.exit(f"FAIL {what} | {last.get('state')} | {last.get('message')}")


def call(name):
    c = n.create_client(Trigger, f"/jamesarm/{name}")
    assert c.wait_for_service(20), name
    t = time.time()
    f = c.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(n, f, timeout_sec=20)
    print("call", name, f.result().success, f.result().message, f"{time.time() - t:.2f} s", flush=True)
    return f.result().success


until(lambda s: s["arm"]["connected"], "connected through the HarvestX driver")
assert last["arm_backend"] == "ros"
assert call("enable")
until(lambda s: s["arm"]["enabled"], "enabled")
pub.publish(String(data="pick up the red block"))
until(lambda s: s["state"] in ("confirm", "failed"), "found")
assert last["state"] == "confirm"
assert call("confirm")
until(lambda s: s["state"] in ("idle", "failed", "stopped"), "pick finished", 120)
assert last["state"] == "idle"
pub.publish(String(data="pick up the green block"))
until(lambda s: s["state"] in ("confirm", "failed"), "found")
assert call("confirm")
until(lambda s: s["arm"]["moving"], "moving")
assert call("stop")
until(lambda s: s["state"] == "stopped" and not s["arm"]["moving"], "stopped mid-pick", 3)
p = last["arm"]["pose"]
time.sleep(1)
until(lambda s: True, "after stop")
assert max(abs(a - b) for a, b in zip(p, last["arm"]["pose"])) < 0.5
assert not call("home")
assert call("enable") and call("home")
print("ALL OK")
