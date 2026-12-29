# [cheesecake] Puts the MG400 in TCP/IP mode after a power cycle. Never enables or moves the arm
import json
import socket
import subprocess
import sys
import time
import urllib.request

IP = "192.168.1.6"
DASH, SETTINGS = 29999, 22000


def is_open(port):
    try:
        socket.create_connection((IP, port), 1.5).close()
        return True
    except OSError:
        return False


def ask(cmd):
    try:
        with socket.create_connection((IP, DASH), 2) as s:
            s.settimeout(2)
            s.sendall(cmd.encode())
            return s.recv(1000).decode(errors="replace").strip()
    except OSError as e:
        return f"no answer ({e})"


def set_mode(mode):
    url = f"http://{IP}:{SETTINGS}/settings/function/remoteControl"
    req = urllib.request.Request(url, json.dumps({"mode": mode}).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.read().decode(errors="replace")
    except OSError as e:
        return f"failed ({e})"


def works(seconds):
    end = time.monotonic() + seconds
    while True:
        if ask("GetPose()").startswith("0,"):
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(2)


def wait_for(up, seconds):
    end = time.monotonic() + seconds
    while (is_open(SETTINGS) and is_open(DASH)) != up:
        if time.monotonic() > end:
            return False
        time.sleep(1)
    return True


def in_the_way():
    found = []
    # [cheesecake] The arm's command port takes one program at a time
    try:
        socket.create_connection(("127.0.0.1", 8420), 0.5).close()
        found.append("JamesArm (Ctrl+C in its terminal)")
    except OSError:
        pass
    if "dobotstudio" in subprocess.run(["tasklist"], capture_output=True, text=True, errors="replace").stdout.lower():
        found.append("DobotStudio")
    return found


def done():
    print("FIXED. The arm answers. Leave it switched on and start JamesArm.")
    sys.exit(0)


def main():
    if found := in_the_way():
        sys.exit("Close first: " + ", ".join(found))
    if is_open(DASH) and works(0):
        done()

    if "--now" not in sys.argv:
        print("1. Release the emergency stop if it is pressed in.")
        print("2. Switch the arm OFF at its power button.")
        if not wait_for(False, 180):
            sys.exit("The arm never went off. Run this again.")
        print("   Off. Wait 10 seconds.")
        time.sleep(10)
        print("3. Switch the arm ON. This can take a minute or two.")
    if not wait_for(True, 300):
        sys.exit("The arm did not come back. Check its power and the network cable.")
    if "--now" not in sys.argv:
        print("   Back. Waiting 30 seconds more until it has settled.")
        time.sleep(30)

    for modes in (["tcp"], ["tp", "tcp"]):
        for mode in modes:
            print(f"Mode {mode}: {set_mode(mode)}")
            time.sleep(4)
        if works(15):
            done()
    print("NOT FIXED. Send this to Claude:")
    for cmd in ("RobotMode()", "GetPose()", "GetErrorID()"):
        print("  ", " ".join(ask(cmd).split()))
    sys.exit(1)


if __name__ == "__main__":
    main()
