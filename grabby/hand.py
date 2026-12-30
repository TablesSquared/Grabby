import asyncio
import threading
import time

JOINTS = ["Thumb bend", "Thumb turn", "Index", "Middle", "Ring", "Little"]
# [cheesecake] BrainCo: ignore the sensors for ten seconds after zeroing
ZERO_S = 10


class HandError(Exception):
    pass


class SimHand:
    def __init__(self, cfg, world=None):
        self.closed = 0.0
        self.turn = cfg["hand"]["thumb_turn"]
        self.targets = [0, self.turn, 0, 0, 0, 0]
        self.settle = cfg["hand"]["settle_s"]
        self.world = world

    def positions(self):
        # [cheesecake] A held item keeps the fingers from closing
        held = bool(self.world and self.world.held)
        stop = {0: 250, 2: 300, 3: 300} if held else {}
        return [min(v, stop.get(j, 1000)) for j, v in enumerate(self.targets)]

    def motors(self):
        return {"positions": self.positions(), "currents": [0] * 6, "states": ["Idle"] * 6}

    def touch(self):
        # [cheesecake] A held item presses harder the further the finger goes
        held = bool(self.world and self.world.held)
        force = lambda j, start: max(0.0, (self.targets[j] - start) * 0.02) if held else 0.0
        return [{"force": f, "side": 0.0, "near": 0, "ok": True, "status": 0} for f in (force(0, 200), force(2, 300), force(3, 300), 0.0, 0.0)]

    def zero_touch(self):
        pass

    def _go(self, positions, speed=None):
        before, self.targets = max(self.targets[2:4]) >= 300, list(positions)
        now = max(self.targets[2:4]) >= 300
        if self.world and now != before:
            self.world.hand_moved(float(now))

    def _wait_still(self):
        time.sleep(self.settle)

    def set(self, closed):
        self.closed = max(0.0, min(1.0, float(closed)))
        v = round(1000 * self.closed)
        self.targets = [v, self.turn, v, v, v, v]
        time.sleep(self.settle)
        if self.world:
            self.world.hand_moved(self.closed)

    def stop(self):
        pass

    def holding(self):
        return bool(self.world.held) if self.world else None


class BrainCoHand:
    """BrainCo Revo 2 over USB, through the maker's SDK.

    Finger order: thumb bend, thumb turn, index, middle, ring, little.
    0 = open, 1000 = closed.
    """

    def __init__(self, cfg, client=None):
        self.cfg = cfg["hand"]
        self.closed, self.targets = 0.0, None
        # [cheesecake] One question at a time on the USB line, the page reads while a grip runs
        self._one = threading.Lock()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.sdk = None
        if client is None:
            from bc_stark_sdk import main_mod as sdk

            self.sdk = sdk
            baud = getattr(sdk.Baudrate, f"Baud{self.cfg['baud']}")
            client = self._run(lambda: sdk.modbus_open(self.cfg["port"], baud))
        self.client = client
        try:
            self._check_type()
        except HandError:
            self.close()
            raise

    def _check_type(self):
        # [cheesecake] The SDK scales positions 10x wrong until it has read the device type
        info = self._run(lambda: self.client.get_device_info(self.cfg["id"]))
        if "Revo2" not in str(info.hardware_type):
            raise HandError(f"Expected a Revo 2 hand, found {info.hardware_type}")
        self.positions()

    def close(self):
        # [cheesecake] Frees the USB port, so the hand can be connected again
        if self.sdk:
            self._run(self._close)

    async def _close(self):
        self.sdk.modbus_close(self.client)

    def _run(self, call, wait=3):
        async def go():
            return await call()

        try:
            with self._one:
                return asyncio.run_coroutine_threadsafe(go(), self.loop).result(wait)
        except Exception as e:
            raise HandError(f"The hand did not answer. Check its power and cable. {e}") from e

    def positions(self):
        p = list(self._run(lambda: self.client.get_finger_positions(self.cfg["id"])))
        if not all(0 <= v <= 1000 for v in p):
            raise HandError(f"The hand sent impossible positions: {p}")
        return p

    def motors(self):
        m = self._run(lambda: self.client.get_motor_status(self.cfg["id"]))
        if not all(0 <= v <= 1000 for v in m.positions):
            raise HandError(f"The hand sent impossible positions: {list(m.positions)}")
        return {
            "positions": list(m.positions),
            "currents": list(m.currents),
            "states": [str(x).rpartition(".")[2] for x in m.states],
        }

    def touch(self):
        items = self._run(lambda: self.client.get_touch_sensor_status(self.cfg["id"]))
        if len(items) != 5:
            raise HandError(f"Expected 5 touch sensors, found {len(items)}")
        # [cheesecake] Raw unit is 0.01 N. Status: low byte is the state, high byte only counts up
        return [
            {"force": t.normal_force1 / 100, "side": t.tangential_force1 / 100, "near": t.self_proximity1, "ok": t.status & 0xFF == 0, "status": t.status & 0xFF}
            for t in items
        ]

    def zero_touch(self):
        # [cheesecake] BrainCo's fix for status 4, a sensor that reads as touched for over 10 s
        self._run(lambda: self.client.touch_sensor_calibrate(self.cfg["id"], 0x1F), 6)

    def _go(self, positions, speed=None):
        speeds = [speed or self.cfg["speed"]] * 6
        self._run(lambda: self.client.set_finger_positions_and_speeds(self.cfg["id"], positions, speeds))
        self.targets = list(positions)

    def set(self, closed):
        c = max(0.0, min(1.0, float(closed)))
        v = round(1000 * c)
        self._go([v, self.cfg["thumb_turn"], v, v, v, v])
        self.closed = c
        self._wait_still()

    def _wait_still(self):
        time.sleep(self.cfg["settle_s"])
        end, last = time.monotonic() + 6, self.positions()
        while time.monotonic() < end:
            time.sleep(0.15)
            now = self.positions()
            if max(abs(a - b) for a, b in zip(now, last)) <= 5:
                return
            last = now
        raise HandError("The fingers did not settle")

    def stop(self):
        # [cheesecake] Hold where the fingers are now, so a gripped object is not dropped
        self._go(self.positions())

    def holding(self):
        # [cheesecake] Fingers blocked before fully closed = something is in the hand
        return self.closed < 0.9 or min(self.positions()[2:]) < 940


def make_hand(cfg, world=None):
    kind = cfg["hand"]["backend"]
    if kind == "sim":
        return SimHand(cfg, world)
    if kind == "brainco":
        return BrainCoHand(cfg)
    raise ValueError(f"Unknown hand backend: {kind}")
