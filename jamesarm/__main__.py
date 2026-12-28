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
    print(f"Saved in {out}. Print at 100% scale, then measure: marker {s} mm, lens board square {c['square']} mm")


def main():
    p = argparse.ArgumentParser(prog="jamesarm")
    p.add_argument("--config", help="settings file that overrides config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="start the control panel")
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
    else:
        import uvicorn

        from .server import create_app
        from .session import Session

        core = Session(cfg)
        try:
            uvicorn.run(create_app(core), host=cfg["panel"]["host"], port=cfg["panel"]["port"], log_level="warning")
        finally:
            core.close()


if __name__ == "__main__":
    main()
