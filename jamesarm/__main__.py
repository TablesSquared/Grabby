import argparse
import json
import sys
import urllib.error
import urllib.request

from . import config


def send(cfg, text):
    url = f"http://127.0.0.1:{cfg['panel']['port']}/api/command"
    req = urllib.request.Request(url, json.dumps({"text": text}).encode(), {"Content-Type": "application/json", "X-JamesArm": "1"})
    try:
        print(json.load(urllib.request.urlopen(req, timeout=60)))
    except urllib.error.HTTPError as e:
        sys.exit(json.load(e).get("error", str(e)))
    except urllib.error.URLError:
        sys.exit("The panel is not running. Start it with: python -m jamesarm run")


def boards(cfg):
    import cv2
    from pathlib import Path

    from .calib import _dict, charuco_board

    out = Path(cfg["data_dir"]) / "print"
    out.mkdir(exist_ok=True)
    px = 300 / 25.4  # [cheesecake] 300 dpi
    c = cfg["charuco"]
    size = [round(n * c["square"] * px) for n in c["squares"]]
    pages = {"lens_board": charuco_board(cfg).generateImage(size)}
    s = cfg["table"]["marker_size"]
    for i in cfg["table"]["markers"]:
        m = cv2.aruco.generateImageMarker(_dict(cfg["table"]["dictionary"]), int(i), round(s * px))
        b = round(10 * px)
        pages[f"marker_{i}"] = cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    from PIL import Image

    for name, img in pages.items():
        Image.fromarray(img).save(out / f"{name}.png", dpi=(300, 300))
    plan(cfg).save(out / "setup_plan.png", dpi=(200, 200))
    print(f"Saved in {out}. Print at 100% scale, then measure: marker {s} mm, lens board square {c['square']} mm")


def plan(cfg):
    """Top view of the fixed setup with every distance, on one A4 page."""
    from PIL import Image, ImageDraw, ImageFont

    s, t, k = cfg["setup"], cfg["table"], 1.7
    img = Image.new("RGB", (1654, 2339), "white")
    d = ImageDraw.Draw(img)
    big, small = ImageFont.load_default(44), ImageFont.load_default(28)
    # [cheesecake] Robot forward is up the page, its left is the page's left
    at = lambda x, y: (827 - y * k, 1500 - x * k)

    def box(x, y, w, h, text, fill="white"):
        (a, b), (c, e) = at(x + h / 2, y + w / 2), at(x - h / 2, y - w / 2)
        d.rectangle((a, b, c, e), outline="black", width=3, fill=fill)
        d.text(((a + c) / 2, (b + e) / 2), text, "black", small, anchor="mm", align="center")

    ox, oy = s["origin"]
    spots = {i: (ox + p[1], oy - p[0]) for i, p in t["markers"].items()}
    xs, ys = zip(*spots.values())
    box(sum(xs) / len(xs), sum(ys) / len(ys), max(ys) - min(ys), max(xs) - min(xs), "ITEMS GO HERE", "#e4eefb")
    box(0, 0, 190, 190, "ROBOT BASE\nX 0, Y 0\nfront up")
    box(*s["bin"], 150, 150, f"BIN\nX {s['bin'][0]}\nY {s['bin'][1]}")
    for i, (x, y) in spots.items():
        box(x, y, t["marker_size"] + 20, t["marker_size"] + 20, str(i))
        px, py = at(x + (60 if x > s["camera"][0] else -60), y)
        d.text((px, py), f"X {x:g}, Y {y:g}", "black", small, anchor="mm")
    cx, cy, cz = s["camera"]
    px, py = at(cx, cy)
    d.line((px - 14, py + 45, px + 14, py + 45), "black", 3)
    d.line((px, py + 31, px, py + 59), "black", 3)
    d.text((827, 110), "JamesArm setup, seen from above", "black", big, anchor="mm")
    notes = [
        "All distances in mm from the centre of the robot base. X = forward, Y = to the robot's left.",
        "This drawing is not to scale. Measure with a ruler.",
        f"1. Fix the robot base to the table, front facing the item area.",
        f"2. Tape the markers flat at their positions, centre on the point.",
        f"3. Fix the camera at X {cx}, Y {cy}, {cz} mm above the table, looking straight down,",
        "    long side of the picture left to right. Its stand must stay out of the arm's reach.",
        f"4. Keep the table empty except for the items, the markers and the bin.",
    ]
    for n, line in enumerate(notes):
        d.text((110, 1800 + n * 56), line, "black", small)
    return img


def running(cfg):
    import socket

    try:
        socket.create_connection((cfg["panel"]["host"], cfg["panel"]["port"]), 0.5).close()
        return True
    except OSError:
        return False


def main():
    p = argparse.ArgumentParser(prog="jamesarm")
    p.add_argument("--config", help="settings file that overrides config.yaml")
    p.add_argument("--open", action="store_true", help="open the page in the browser")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="start the control panel")
    sub.add_parser("experimental", help="same panel, but picks look once, map, plan, then move")
    sub.add_parser("test", help="start the test page for the real hand and arm")
    sub.add_parser("send", help='send a command, for example: send "pick up the red cup"').add_argument("text")
    sub.add_parser("boards", help="make the calibration boards to print")
    sub.add_parser("probe", help="read the arm's state, never moves it")
    sub.add_parser("usb", help="list serial devices, to identify the hand")
    a = p.parse_args()
    cfg = config.load(a.config)
    if a.cmd == "send":
        send(cfg, a.text)
    elif a.cmd == "boards":
        boards(cfg)
    elif a.cmd == "probe":
        from .arm import ArmError
        from .arm_tcp import probe

        try:
            print(json.dumps(probe(cfg["arm"]["ip"]), indent=2))
        except (ArmError, OSError) as e:
            sys.exit(f"No MG400 at {cfg['arm']['ip']}: {e}")
    elif a.cmd == "usb":
        from serial.tools import list_ports

        for d in list_ports.comports():
            print(d.device, d.description, d.hwid)
    elif a.cmd == "test":
        import uvicorn

        from .bench import Bench, create_bench

        port = cfg["panel"]["port"] + 1
        print(f"Test page: http://127.0.0.1:{port}  (Ctrl+C to quit)")
        uvicorn.run(create_bench(Bench(cfg)), host="127.0.0.1", port=port, log_level="warning")
    else:
        import threading
        import webbrowser

        import uvicorn

        url = f"http://{cfg['panel']['host']}:{cfg['panel']['port']}"
        # [cheesecake] Checked before the arm, hand and camera are touched, they serve one program at a time
        if running(cfg):
            if a.open:
                webbrowser.open(url)
            sys.exit(f"JamesArm is already running: {url}")

        from .server import create_app
        from .session import Session

        if a.cmd == "experimental":
            from .experimental import Experimental as Session

        core = Session(cfg)
        try:
            print(f"Open: {url}  (Ctrl+C to quit)", flush=True)
            if a.open:
                threading.Timer(2, webbrowser.open, (url,)).start()
            uvicorn.run(create_app(core), host=cfg["panel"]["host"], port=cfg["panel"]["port"], log_level="warning")
        finally:
            core.close()


if __name__ == "__main__":
    main()
