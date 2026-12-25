"""Joy-Con reader on the in-kernel hid_nintendo driver (evdev), no dkms driver needed.

The kernel exposes two input devices per Joy-Con: "Joy-Con (R)" (buttons + stick) and
"Joy-Con (R) (IMU)" (accel + gyro). A background thread keeps the latest state and reconnects
when the controller drops off Bluetooth (it does after idling; press any button to wake it).
"""
from __future__ import annotations

import logging
import select
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .imu import ImuIntegrator

logger = logging.getLogger(__name__)

STICK_MAX = 32767.0
ACC_RES = 4096.0      # counts per g      (hid_nintendo absinfo resolution)
GYRO_RES = 14247.0    # counts per deg/s
IMU_DT = 0.005        # Joy-Con IMU: 200 Hz (3 samples per 15 ms report)

# evdev key code -> Joy-Con (R) label. hid_nintendo maps the face buttons by position
# (east=A, south=B, north=X, west=Y). Checked on the real controller 2026-12-25 with joycon_probe:
# A B X Y R ZR HOME STICK correct; PLUS (315) not yet seen.
# Left Joy-Con, mirrored onto the same role labels so the teleop logic is shared:
#   D-pad up/down/left/right -> X/B/Y/A, L -> R, ZL -> ZR, Capture -> HOME (e-stop), Minus -> PLUS,
#   stick press -> STICK. Rail buttons (311/313) are not used.
LEFT_LABELS = {544: "X", 545: "B", 546: "Y", 547: "A", 310: "R", 312: "ZR",
               309: "HOME", 314: "PLUS", 317: "STICK", 311: "SR", 313: "SL"}
RIGHT_LABELS = {305: "A", 304: "B", 307: "X", 308: "Y", 311: "R", 313: "ZR",
                315: "PLUS", 316: "HOME", 318: "STICK", 310: "SL", 312: "SR"}


@dataclass
class JoyConState:
    connected: bool = False
    buttons: set[str] = field(default_factory=set)   # labels currently held, e.g. {"ZR"}
    pressed: set[str] = field(default_factory=set)   # pressed since the previous snapshot (edges)
    stick: tuple[float, float] = (0.0, 0.0)          # raw axes normalised to [-1, 1]
    acc_g: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_dps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_O: np.ndarray | None = None                  # integrated orientation (see imu.ImuIntegrator)
    imu_acc: np.ndarray | None = None                # low-passed accelerometer (g), body frame
    imu_ready: bool = False                          # gyro bias estimated


class JoyConReader:
    def __init__(self, side: str = "right", labels: dict[int, str] | None = None, gyro_sign=(1.0, 1.0, 1.0)):
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', not {side!r}")
        self.side = side
        self.name = "Joy-Con (R)" if side == "right" else "Joy-Con (L)"
        self.labels = dict(labels or (RIGHT_LABELS if side == "right" else LEFT_LABELS))
        self._state = JoyConState()
        self.imu = ImuIntegrator(gyro_sign)
        self._imu_host0 = None
        self._imu_sum = 0.0
        self._pressed: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="joycon-reader")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def snapshot(self) -> JoyConState:
        with self._lock:
            s = self._state
            out = JoyConState(s.connected, set(s.buttons), set(self._pressed), s.stick, s.acc_g, s.gyro_dps,
                              self.imu.O.copy(), self.imu.acc.copy(), self.imu.bias_ready)
            self._pressed.clear()
        return out

    def wait_connected(self, timeout: float) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self._state.connected:
                return True
            time.sleep(0.1)
        return False

    # ------------------------------------------------------------------ thread
    def _find(self):
        import evdev

        btn = imu = None
        for p in evdev.list_devices():
            try:
                d = evdev.InputDevice(p)
            except OSError:
                continue
            if d.name == self.name:
                btn = d
            elif d.name == self.name + " (IMU)":
                imu = d
            else:
                d.close()
        return btn, imu

    def _run(self):
        from evdev import ecodes as e

        stick_codes = (e.ABS_RX, e.ABS_RY) if "(R)" in self.name else (e.ABS_X, e.ABS_Y)
        while not self._stop.is_set():
            btn, imu = self._find()
            if btn is None:
                with self._lock:
                    self._state.connected = False
                    self._state.buttons.clear()
                    self._state.stick = (0.0, 0.0)
                time.sleep(0.5)
                continue
            logger.info("Joy-Con connected: %s %s", btn.path, imu.path if imu else "(no IMU)")
            devs = [d for d in (btn, imu) if d is not None]
            with self._lock:
                self._state.connected = True
                self._imu_host0 = None  # restart the IMU clock (no catch-up over the disconnect)
                self.imu.O = np.eye(3)
            try:
                while not self._stop.is_set():
                    r, _, _ = select.select(devs, [], [], 0.2)
                    for d in r:
                        for ev in d.read():
                            self._handle(d is btn, ev, e, stick_codes)
            except OSError:
                logger.warning("Joy-Con disconnected; press a button on it to reconnect")
            finally:
                for d in devs:
                    try:
                        d.close()
                    except Exception:
                        pass
                with self._lock:
                    self._state.connected = False
                    self._state.buttons.clear()
                    self._state.stick = (0.0, 0.0)

    def _handle(self, is_btn, ev, e, stick_codes):
        with self._lock:
            s = self._state
            if is_btn and ev.type == e.EV_KEY:
                name = self.labels.get(ev.code, f"code{ev.code}")
                if ev.value:
                    if name not in s.buttons:
                        self._pressed.add(name)
                    s.buttons.add(name)
                else:
                    s.buttons.discard(name)
            elif is_btn and ev.type == e.EV_ABS and ev.code in stick_codes:
                v = max(-1.0, min(1.0, ev.value / STICK_MAX))
                s.stick = (v, s.stick[1]) if ev.code == stick_codes[0] else (s.stick[0], v)
            elif not is_btn and ev.type == e.EV_SYN and ev.code == e.SYN_REPORT:
                # hid_nintendo's MSC_TIMESTAMP over-counts (15 s of samples sum to ~30 s), so count
                # samples at the IMU's fixed 200 Hz and add host-clock time only for dropped reports
                now = time.monotonic()
                if self._imu_host0 is None:
                    self._imu_host0, self._imu_sum = now, 0.0
                dt = IMU_DT
                lag = (now - self._imu_host0) - (self._imu_sum + dt)
                if lag > 0.05:
                    dt += lag
                self._imu_sum += dt
                self.imu.update(s.acc_g, s.gyro_dps, dt)
            elif not is_btn and ev.type == e.EV_ABS:
                if ev.code in (e.ABS_X, e.ABS_Y, e.ABS_Z):
                    a = list(s.acc_g)
                    a[ev.code - e.ABS_X] = ev.value / ACC_RES
                    s.acc_g = tuple(a)
                elif ev.code in (e.ABS_RX, e.ABS_RY, e.ABS_RZ):
                    g = list(s.gyro_dps)
                    g[ev.code - e.ABS_RX] = ev.value / GYRO_RES
                    s.gyro_dps = tuple(g)
