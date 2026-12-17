#!/usr/bin/env python3
"""
jetson_control_loop.py - BB-8 real-time policy runner for the NVIDIA Jetson Nano
=================================================================================

Pipeline (100 Hz by default):

    Arduino Nano 33 IoT (LSM6DS3 + Mahony)  --I2C 0x42-->  |
    3x AS5600 magnetic encoders: one I2C bus  -->          |  Jetson Nano
      each (0x36), or analog OUT -> MCP3208 --SPI-->      |
                                                            |  obs -> policy (ONNX Runtime or
                                                            |  exported C++ .so) -> wheel rad/s
    3x TMC2208 (UART VACTUAL velocity mode)  <--UART------  |
    JK42HS40-1704-83AF steppers + omniwheels

Backends
--------
* ``--policy best_policy.onnx``         ONNX Runtime (CPU or CUDA EP on JetPack)
* ``--cpp-lib libbb8_policy.so``         exported zero-dependency C++ (built with CMakeLists.txt)
* ``--sil``                              software-in-the-loop: the *same* loop drives the MuJoCo
                                         simulator from this repository instead of hardware
                                         (validates obs assembly, units, signs, odometry).
* ``--dry-run``                          hardware read-only: motors are never commanded.
* ``--controller classical``             built-in classical balance controller (first test / fallback)
* ``--stream``                           machine-readable live telemetry ("TEL {json}") and prompts
                                         ("PROMPT text", answered with a line on stdin) for jetson_agent.py
* ``--stop-motors``                      just command zero speed on every driver and exit (emergency stop)
* ``--head-board``                       physical test "head only" on a tilting board: inputs IMU gyro, accel,
                                         roll/pitch/yaw (+ position offset from the start by encoder odometry);
                                         chosen automatically for networks trained on the head-on-board task
* ``--test <name>``                      real-world verification tests: signs, imu-noise, encoder-turns,
                                         motor-step, ratio, spin, straight, fall-time (JSON results ->
                                         desktop app: Tools -> Real-world verification examples)

Dependencies on the Jetson:  pip3 install numpy smbus2 pyserial onnxruntime  (JetPack wheel for GPU)
                             + spidev for analog encoders (encoder_interface "analog")
Run (real-time priority recommended):  sudo chrt -f 80 python3 jetson_control_loop.py --policy best_policy.onnx
"""
import argparse
import collections
import csv
import ctypes
import json
import math
import os
import signal
import struct
import sys
import time
from typing import Dict, List, Optional

import numpy as np

# Full observation channel order - MUST match config_and_distributions.ALL_OBS_CHANNELS
ALL_OBS_CHANNELS = [
    "imu_roll_rad", "imu_pitch_rad", "imu_yaw_rad",
    "imu_gx_rads", "imu_gy_rads", "imu_gz_rads",
    "imu_ax_ms2", "imu_ay_ms2", "imu_az_ms2",
    "enc1_vel_rads", "enc2_vel_rads", "enc3_vel_rads",
    "enc1_pos_rad", "enc2_pos_rad", "enc3_pos_rad",
    "target_dx_m", "target_dy_m",
    "prev_motor1_cmd", "prev_motor2_cmd", "prev_motor3_cmd",
]


def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ============================================================================
# Geometry / odometry (identical maths to mjcf_generator.omniwheel_jacobian)
# ============================================================================
def omniwheel_jacobian(R: float, r: float, zenith_deg: float, azimuths_deg) -> np.ndarray:
    th = math.radians(zenith_deg)
    rows = []
    for az in azimuths_deg:
        a = math.radians(az)
        m = np.array([-math.cos(th) * math.cos(a), -math.cos(th) * math.sin(a), math.sin(th)])
        rows.append((R / r) * m)
    return np.stack(rows)


class Odometry:
    """Ball position from wheel encoders + IMU gyro/yaw (no-slip rolling assumption).
    wheel_speeds = J @ w_rel,  w_rel = head-relative-to-ball angular velocity (head frame)."""

    def __init__(self, cfg: dict):
        self.R = cfg["ball_radius_m"]
        self.Jinv = np.linalg.inv(omniwheel_jacobian(self.R, cfg["wheel_radius_m"], cfg["zenith_angle_deg"],
                                                     cfg["wheel_azimuths_deg"]))
        self.pos = np.zeros(2)

    def update(self, wheel_speeds: np.ndarray, gyro: np.ndarray, yaw: float, dt: float) -> np.ndarray:
        w_rel = self.Jinv @ wheel_speeds          # head relative to ball
        w_ball = gyro - w_rel                      # ball angular velocity in the head frame
        v_head = np.array([w_ball[1] * self.R, -w_ball[0] * self.R])
        c, s = math.cos(yaw), math.sin(yaw)
        self.pos += dt * np.array([c * v_head[0] - s * v_head[1], s * v_head[0] + c * v_head[1]])
        return self.pos


# ============================================================================
# Hardware drivers
# ============================================================================
class ArduinoIMU:
    """Arduino Nano 33 IoT I2C slave (see arduino_nano33iot_imu_i2c.ino)."""

    def __init__(self, bus, addr: int):
        self.bus, self.addr = bus, addr
        self.last_seq = None
        self.stale = 0

    def calibrate(self):
        self.bus.write_byte(self.addr, 0x01)
        time.sleep(1.3)
        self.bus.write_byte(self.addr, 0x02)

    def read(self) -> Dict[str, np.ndarray]:
        from smbus2 import i2c_msg
        msg = i2c_msg.read(self.addr, 24)
        self.bus.i2c_rdwr(msg)
        b = bytes(msg)
        c = 0
        for x in b[:23]:
            c ^= x
        if b[0] != 0xB8 or c != b[23]:
            raise IOError("IMU packet checksum/magic error")
        v = struct.unpack_from("<9h", b, 2)
        status = b[20] | (b[21] << 8)
        self.stale = self.stale + 1 if b[1] == self.last_seq else 0
        self.last_seq = b[1]
        return {"rpy": np.array(v[0:3]) / 1e4, "gyro": np.array(v[3:6]) / 1e3, "acc": np.array(v[6:9]) / 1e3,
                "ok": bool(status & 1), "age_ms": b[22]}


class AS5600Encoders:
    """3x AS5600 over I2C. The AS5600 address is fixed (0x36), so without a multiplexer every encoder needs its
    own bus: ``buses`` = one SMBus per wheel. With a TCA9548A (``mux_addr``) they share ``buses[0]``."""

    def __init__(self, buses, addr: int = 0x36, signs=(1, 1, 1), mux_addr=None, mux_channels=(0, 1, 2)):
        self.buses, self.addr, self.mux, self.mux_ch = list(buses), addr, mux_addr, list(mux_channels)
        self.signs = np.asarray(signs, float)

    def read_angles(self) -> np.ndarray:
        out = np.zeros(3)
        for i in range(3):
            bus = self.buses[0] if self.mux is not None else self.buses[i]
            if self.mux is not None:
                bus.write_byte(self.mux, 1 << int(self.mux_ch[i]))
            hi, lo = bus.read_i2c_block_data(self.addr, 0x0C, 2)        # RAW ANGLE (12 bit)
            out[i] = ((hi & 0x0F) << 8 | lo) * (2 * math.pi / 4096.0)
        return out * self.signs


def adc_frame(chip: str, ch: int) -> List[int]:
    """SPI bytes for one single-ended conversion (MCP3208 12 bit / MCP3008 10 bit)."""
    if chip == "mcp3008":
        return [0x01, (0x08 | ch) << 4, 0x00]
    return [0x06 | ((ch >> 2) & 1), (ch & 3) << 6, 0x00]


def adc_decode(chip: str, r) -> int:
    if chip == "mcp3008":
        return ((r[1] & 0x03) << 8) | r[2]
    return ((r[1] & 0x0F) << 8) | r[2]


def analog_to_angle(counts: int, bits: int, lo: float = 0.0, hi: float = 1.0) -> float:
    """AS5600 OUT voltage (ratiometric, ADC VREF = AS5600 VDD) -> angle [rad] in [0, 2 pi)."""
    frac = (counts / float((1 << bits) - 1) - lo) / max(hi - lo, 1e-6)
    return min(max(frac, 0.0), 1.0 - 1e-9) * 2 * math.pi


class AnalogEncoders:
    """3x AS5600 analog OUT pin -> MCP3208 / MCP3008 on SPI (the Jetson has no analog inputs). Each angle is the
    median of 3 conversions: a sample caught while the output jumps 3.3 V -> 0 V at the 360/0 deg wrap is thrown
    away instead of becoming a huge speed spike."""

    def __init__(self, spi_dev: str = "/dev/spidev0.0", chip: str = "mcp3208", channels=(0, 1, 2),
                 rng=(0.0, 1.0), signs=(1, 1, 1), speed_hz: int = 1000000):
        import spidev                                     # pip3 install spidev
        bus, cs = (int(x) for x in spi_dev.replace("/dev/spidev", "").split("."))
        self.spi = spidev.SpiDev()
        self.spi.open(bus, cs)
        self.spi.max_speed_hz, self.spi.mode = int(speed_hz), 0
        self.chip, self.ch, self.rng = chip, [int(c) for c in channels], (float(rng[0]), float(rng[1]))
        self.bits = 10 if chip == "mcp3008" else 12
        self.signs = np.asarray(signs, float)

    def read_counts(self, ch: int) -> int:
        vals = sorted(adc_decode(self.chip, self.spi.xfer2(adc_frame(self.chip, ch))) for _ in range(3))
        return vals[1]

    def read_angles(self) -> np.ndarray:
        out = np.array([analog_to_angle(self.read_counts(c), self.bits, *self.rng) for c in self.ch])
        return out * self.signs


def make_encoders(cfg: dict, imu_bus, open_bus):
    """Encoders as configured in robot_hw_config.json; ``open_bus(n)`` opens an I2C bus."""
    signs = cfg.get("encoder_direction_sign", [1, 1, 1])
    if cfg.get("encoder_interface", "i2c") == "analog":
        return AnalogEncoders(cfg.get("encoder_adc_spi", "/dev/spidev0.0"), cfg.get("encoder_adc_chip", "mcp3208"),
                              cfg.get("encoder_adc_channels", [0, 1, 2]), cfg.get("encoder_analog_range", [0.0, 1.0]),
                              signs, int(cfg.get("encoder_adc_speed_hz", 1000000)))
    addr = int(cfg.get("encoder_i2c_addr", 0x36))
    if cfg.get("encoder_mux_addr") is not None:
        return AS5600Encoders([imu_bus], addr, signs, int(cfg["encoder_mux_addr"]), cfg.get("encoder_mux_channels"))
    nums = [int(b) for b in cfg.get("encoder_i2c_buses", [0, 1, 2])]
    if len(set(nums)) != 3:
        raise SystemExit("encoder_i2c_buses must name 3 different I2C buses: every AS5600 has the same address "
                         "(0x36), so two on one bus cannot be told apart. Use encoder_interface 'analog' if "
                         "you have no free buses.")
    opened = {int(cfg.get("i2c_bus", 1)): imu_bus}
    buses = []
    for n in nums:
        if n not in opened:
            opened[n] = open_bus(n)
        buses.append(opened[n])
    return AS5600Encoders(buses, addr, signs)


class EncoderEstimator:
    """Unwraps absolute single-turn angles and differentiates with a first-order low-pass."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.prev = None
        self.unwrapped = np.zeros(3)
        self.vel = np.zeros(3)

    def update(self, angles: np.ndarray, dt: float):
        if self.prev is None:
            self.prev = angles.copy()
            self.unwrapped = angles.copy()
            return self.vel, wrap_pi(self.unwrapped)
        d = wrap_pi(angles - self.prev)
        self.prev = angles.copy()
        self.unwrapped += d
        self.vel = self.alpha * (d / dt) + (1 - self.alpha) * self.vel
        return self.vel.copy(), wrap_pi(self.unwrapped)


def tmc_crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        for _ in range(8):
            if (crc >> 7) ^ (byte & 0x01):
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
            byte >>= 1
    return crc


class TMC2208UART:
    """TMC2208 single-wire UART (PDN_UART) driven in VACTUAL velocity mode: the driver's
    internal step generator produces the micro-steps - no jittery Linux GPIO pulses."""
    GCONF, IHOLD_IRUN, VACTUAL, CHOPCONF = 0x00, 0x10, 0x22, 0x6C
    MRES = {256: 0, 128: 1, 64: 2, 32: 3, 16: 4, 8: 5, 4: 6, 2: 7, 1: 8}

    def __init__(self, port: str, baud: int, fclk: float, microsteps: int, irun: int, ihold: int):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.01)
        self.fclk = fclk
        # GCONF: en_spreadcycle (torque at speed) | pdn_disable (UART on PDN) | mstep_reg_select | multistep_filt
        self.write(self.GCONF, (1 << 2) | (1 << 6) | (1 << 7) | (1 << 8))
        self.write(self.CHOPCONF, (0x10000053 & ~(0xF << 24)) | (self.MRES[microsteps] << 24))
        self.write(self.IHOLD_IRUN, (ihold & 31) | ((irun & 31) << 8) | (4 << 16))
        self.write(self.VACTUAL, 0)

    def write(self, reg: int, value: int):
        d = bytes([0x05, 0x00, reg | 0x80]) + (value & 0xFFFFFFFF).to_bytes(4, "big")
        self.ser.write(d + bytes([tmc_crc8(d)]))
        self.ser.reset_input_buffer()   # single-wire: discard our own echo

    def set_velocity(self, usteps_per_s: float):
        v = int(round(usteps_per_s * (1 << 24) / self.fclk))
        v = max(-(1 << 23) + 1, min((1 << 23) - 1, v))
        self.write(self.VACTUAL, v & 0xFFFFFF)

    def close(self):
        try:
            self.set_velocity(0)
            self.ser.close()
        except Exception:
            pass


class RealHardware:
    def __init__(self, cfg: dict, dry_run: bool):
        from smbus2 import SMBus
        self.cfg = cfg
        self.bus = SMBus(cfg["i2c_bus"])
        self.imu = ArduinoIMU(self.bus, cfg["imu_i2c_addr"])
        self.enc = make_encoders(cfg, self.bus, SMBus)
        self.dry = dry_run
        self.drivers = []
        if not dry_run:
            if cfg["motor_driver_mode"] != "uart":
                raise SystemExit("Python runner supports UART/VACTUAL only; use the C++ runner for STEP/DIR")
            self.drivers = [TMC2208UART(p, cfg["tmc_uart_baud"], cfg["tmc_fclk_hz"], cfg["microsteps"],
                                        cfg["tmc_irun"], cfg["tmc_ihold"]) for p in cfg["tmc_uart_ports"]]
        self.steps_per_rad = cfg["full_steps_per_rev"] * cfg["microsteps"] / (2 * math.pi)
        self.signs = np.asarray(cfg["motor_direction_sign"], float)

    def startup(self):
        print("Calibrating IMU gyro bias - keep the robot still...")
        self.imu.calibrate()

    def read(self):
        imu = self.imu.read()
        return imu, self.enc.read_angles()

    def command(self, wheel_rads: np.ndarray):
        if self.dry:
            return
        for drv, w, s in zip(self.drivers, wheel_rads, self.signs):
            drv.set_velocity(s * w * self.steps_per_rad)

    def stop(self):
        for d in self.drivers:
            d.close()


class SILHardware:
    """Software-in-the-loop: the MuJoCo BB-8 env plays the role of the robot."""

    def __init__(self, cfg: dict, repo_root: str, sim_config: Optional[str]):
        sys.path.insert(0, repo_root)
        from bb8_gym_env import BB8BalanceEnv
        from config_and_distributions import AppConfig, default_config
        c = AppConfig.load(sim_config) if sim_config else default_config()
        c.network.obs_mask = {k: True for k in c.network.obs_mask}
        c.robot.ball_radius_m = cfg["ball_radius_m"]
        c.robot.wheel_diameter_m = 2 * cfg["wheel_radius_m"]
        c.robot.zenith_angle_deg = cfg["zenith_angle_deg"]
        c.robot.wheel_azimuths_deg = list(cfg["wheel_azimuths_deg"])
        c.robot.control_hz = cfg["control_hz"]
        c.episode.target_enabled = bool(cfg.get("target_enabled", False))
        self.env = BB8BalanceEnv(c, training=False)
        self.env.reset(seed=0, options={"target": (cfg["target_x_m"], cfg["target_y_m"])})
        self.max_speed = c.robot.stepper_max_speed_rads

    def startup(self):
        pass

    def read(self):
        r = self.env.last_raw
        return {"rpy": r["rpy"], "gyro": r["gyro"], "acc": r["acc"], "ok": True, "age_ms": 0}, \
            wrap_pi(self.env.enc_pos) % (2 * math.pi)

    def command(self, wheel_rads: np.ndarray):
        _, _, term, trunc, info = self.env.step(np.clip(wheel_rads / self.max_speed, -1, 1))
        self.fallen = bool(info["fallen"])

    def stop(self):
        self.env.close()


# ============================================================================
# Policies
# ============================================================================
class OnnxPolicy:
    def __init__(self, path: str):
        import onnx
        import onnxruntime as ort
        md = {p.key: p.value for p in onnx.load(path).metadata_props}
        self.obs_names = json.loads(md["obs_names"])
        self.action_names = json.loads(md["action_names"])
        self.action_mode = md.get("action_mode", "velocity")
        try:
            self.meta = json.loads(md.get("meta", "{}")) or {}
        except ValueError:
            self.meta = {}
        self.task = str(self.meta.get("task", ""))
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=prov)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.sess.run(["action"], {"obs_raw": obs[None, :].astype(np.float32)})[0][0]


class CppPolicy:
    """Exported C++ compiled as a shared library (bb8_policy_forward_c)."""

    def __init__(self, lib: str, meta_path: str):
        self.lib = ctypes.CDLL(lib)
        self.lib.bb8_policy_forward_c.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
        if meta_path.endswith(".json"):
            meta = json.load(open(meta_path))
            self.obs_names, self.action_names = meta["obs_names"], meta["action_names"]
        else:
            import onnx
            md = {p.key: p.value for p in onnx.load(meta_path).metadata_props}
            self.obs_names, self.action_names = json.loads(md["obs_names"]), json.loads(md["action_names"])
        self.action_mode = "velocity"
        self.out = (ctypes.c_float * len(self.action_names))()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (ctypes.c_float * len(obs))(*obs.astype(np.float32))
        self.lib.bb8_policy_forward_c(x, self.out)
        return np.array(self.out[:], dtype=np.float32)


class ClassicalPolicy:
    """Classical balance controller (classical_controller.py + classical_params.json next to this file).
    Same interface as the RL policies: full 20-channel observation in, 3 normalised commands out."""

    def __init__(self, here: str, cfg: dict):
        sys.path.insert(0, here)                      # deployment package layout
        sys.path.insert(1, os.path.dirname(here))     # repository layout
        from classical_controller import ClassicalBalanceController
        p = os.path.join(here, "classical_params.json")
        if os.path.isfile(p):
            self.ctrl = ClassicalBalanceController.load_json(p)
        else:
            self.ctrl = ClassicalBalanceController(cfg["ball_radius_m"], cfg["wheel_radius_m"], cfg["zenith_angle_deg"],
                                                   cfg["wheel_azimuths_deg"], cfg["max_wheel_speed_rads"],
                                                   1.0 / cfg["control_hz"])
        self.obs_names = list(ALL_OBS_CHANNELS)
        self.action_names = ["motor1", "motor2", "motor3"]
        self.action_mode = "velocity"

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.ctrl(obs)


# ============================================================================
# Real-world verification tests (python3 jetson_control_loop.py --test <name>)
# Results are written to verification_results/<test>_<time>.json -> import them in the desktop app
# (Tools -> Real-world verification examples) to compare with the simulator's prediction.
# ============================================================================
TESTS = ("signs", "imu-noise", "encoder-turns", "motor-step", "ratio", "spin", "straight", "fall-time", "bench")


def profile_value(name, t, amp, dur, freq=1.0, revs=5.0):
    """Bench test profiles - identical to stepper_bench.profile_value() and arduino_stepper_bench.ino."""
    if name == "step":
        seg = max(0.1, (dur - 1.5) / 2.0)
        if t < 0.5:
            return 0.0
        if t < 0.5 + seg:
            return amp
        if t < 1.0 + seg:
            return 0.0
        return -amp if t < 1.0 + 2 * seg else 0.0
    if name == "staircase":
        k = int(t / (dur / 6.0))
        return 0.0 if k <= 0 or k >= 6 else amp * k / 5.0
    if name == "ramp":
        half = dur / 2.0
        return amp * (t / half if t < half else max(0.0, (dur - t) / half))
    if name == "sine":
        return amp * math.sin(2 * math.pi * freq * t)
    if name == "move":
        return amp if t < revs * 2 * math.pi / max(abs(amp), 1e-3) else 0.0
    return 0.0


STREAM = {"on": False, "hz": 25.0, "last": -1e9, "realtime": False}


def stream_tel(t, rpy, gyro, enc_v, cmd, extra=None):
    """Live telemetry for the desktop app (via jetson_agent.py), rate-limited to STREAM['hz']."""
    if not STREAM["on"]:
        return
    now = time.perf_counter()
    if now - STREAM["last"] < 1.0 / STREAM["hz"]:
        return
    STREAM["last"] = now
    d = {"t": round(float(t), 3), "rpy_deg": [round(math.degrees(float(v)), 3) for v in rpy],
         "gyro": [round(float(v), 4) for v in gyro], "enc_v": [round(float(v), 3) for v in enc_v],
         "cmd": [round(float(v), 3) for v in cmd]}
    if extra:
        d.update(extra)
    print("TEL " + json.dumps(d), flush=True)


def make_ask(sil):
    """Operator prompts: stdin on a terminal, 'PROMPT ...' lines when driven by the desktop app."""
    if STREAM["on"]:
        def ask(msg):
            print("PROMPT " + msg, flush=True)
            return sys.stdin.readline()
        return ask
    if sil:
        return lambda msg: print(msg + " [SIL: auto]")
    return lambda msg: input(msg)


def _test_loop(hw, cfg, seconds, cmd_fn, sil, alpha=0.5):
    """Fixed-rate loop: read sensors, estimate encoder velocity, command wheels; returns arrays."""
    dt = 1.0 / cfg["control_hz"]
    est = EncoderEstimator(alpha)
    rows = []
    t0 = time.perf_counter()
    nxt = t0
    k = 0
    while k * dt < seconds:
        imu, ang = hw.read()
        v, p = est.update(ang, dt)
        t = k * dt
        cmd = np.asarray(cmd_fn(t, imu, v), dtype=float)
        hw.command(cmd)
        rows.append(np.concatenate([[t], imu["rpy"], imu["gyro"], imu["acc"], v, est.unwrapped, cmd]))
        stream_tel(t, imu["rpy"], imu["gyro"], v, cmd)
        k += 1
        if not sil or STREAM["realtime"]:
            nxt += dt
            time.sleep(max(0.0, nxt - time.perf_counter()))
    hw.command(np.zeros(3))
    a = np.array(rows)
    return {"t": a[:, 0], "rpy": a[:, 1:4], "gyro": a[:, 4:7], "acc": a[:, 7:10], "enc_v": a[:, 10:13],
            "enc_p": a[:, 13:16], "cmd": a[:, 16:19]}


def _save_result(here, name, measured, predicted=None, notes=""):
    d = os.path.join(here, "verification_results")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump({"test": name, "measured": measured, "predicted": predicted or {}, "notes": notes,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"\nResult saved: {path}")
    for k, v in measured.items():
        print(f"  measured  {k:28s} {v}")
    for k, v in (predicted or {}).items():
        print(f"  predicted {k:28s} {v}")
    return path


def run_test(name, hw, cfg, args, here):
    sil = args.sil
    R, r = cfg["ball_radius_m"], cfg["wheel_radius_m"]
    J = omniwheel_jacobian(R, r, cfg["zenith_angle_deg"], cfg["wheel_azimuths_deg"])
    Jinv = np.linalg.inv(J)
    speed = args.test_speed
    secs = args.seconds or {"imu-noise": 60.0, "spin": 5.0, "straight": 3.0, "fall-time": 6.0,
                            "encoder-turns": 20.0}.get(name, 5.0)
    ask = make_ask(sil)
    if name == "signs":
        res = {}
        ask("Hold the robot level and still, then press Enter...")
        base = _test_loop(hw, cfg, 1.0, lambda t, i, v: np.zeros(3), sil)
        ask("Tilt the head NOSE-DOWN (eye towards the floor) by ~10 deg and hold, then press Enter...")
        d = _test_loop(hw, cfg, 1.0, lambda t, i, v: np.zeros(3), sil)
        res["pitch_positive_when_nose_down"] = bool(d["rpy"][:, 1].mean() - base["rpy"][:, 1].mean() > 0.05)
        ask("Tilt the head RIGHT side down by ~10 deg and hold, then press Enter...")
        d = _test_loop(hw, cfg, 1.0, lambda t, i, v: np.zeros(3), sil)
        res["roll_positive_when_right_down"] = bool(d["rpy"][:, 0].mean() - base["rpy"][:, 0].mean() > 0.05)
        ask("Press Enter, then rotate the head COUNTER-CLOCKWISE (seen from above) during 2 s...")
        d = _test_loop(hw, cfg, 2.0, lambda t, i, v: np.zeros(3), sil)
        res["gz_positive_when_ccw"] = bool(d["gyro"][:, 2].mean() > 0.1)
        for i in range(3):
            ask(f"Press Enter, then turn WHEEL {i + 1} by hand in its positive direction (right-hand rule about the "
                f"axle pointing into the head) during 2 s...")
            d = _test_loop(hw, cfg, 2.0, lambda t, im, v: np.zeros(3), sil)
            res[f"encoder{i + 1}_positive"] = bool(d["enc_v"][:, i].mean() > 0.3)
        print("\nAll True = wiring/signs OK. A False means: fix kAxisMap/kAxisSign in the Arduino sketch (IMU) or "
              "flip encoder_direction_sign in robot_hw_config.json.")
        return _save_result(here, name, res)
    if name == "imu-noise":
        print(f"Keep the robot completely still for {secs:.0f} s (motors off)...")
        d = _test_loop(hw, cfg, secs, lambda t, i, v: np.zeros(3), sil)
        dur = d["t"][-1] - d["t"][0] + 1e-9
        res = {"roll_std_deg": float(np.degrees(d["rpy"][:, 0].std())),
               "pitch_std_deg": float(np.degrees(d["rpy"][:, 1].std())),
               "yaw_drift_deg_per_min": float(np.degrees(d["rpy"][-1, 2] - d["rpy"][0, 2]) / dur * 60),
               "gyro_std_rads": float(d["gyro"].std(axis=0).mean()),
               "gyro_bias_rads": float(np.abs(d["gyro"].mean(axis=0)).max()),
               "accel_std_ms2": float(d["acc"].std(axis=0).mean()),
               "accel_norm_ms2": float(np.linalg.norm(d["acc"].mean(axis=0)))}
        return _save_result(here, name, res, {"accel_norm_ms2": 9.81})
    if name == "encoder-turns":
        n = args.revs
        print(f"Turn each wheel by hand exactly {n} full turns within {secs:.0f} s (one after another)...")
        d = _test_loop(hw, cfg, secs, lambda t, i, v: np.zeros(3), sil)
        turns = (d["enc_p"][-1] - d["enc_p"][0]) / (2 * math.pi)
        return _save_result(here, name, {f"wheel{i + 1}_turns": float(turns[i]) for i in range(3)},
                            {f"wheel{i + 1}_turns": float(n) for i in range(3)})
    if name == "motor-step":
        print(f"Each motor in turn: +{speed} rad/s for 1 s, stop, -{speed} rad/s for 1 s. Wheels must spin FREELY "
              f"(robot on a stand / ball removed).")
        res = {}
        for i in range(3):
            def cmd(t, imu, v, i=i):
                c = np.zeros(3)
                c[i] = speed if t < 1.0 else (0.0 if t < 1.5 else (-speed if t < 2.5 else 0.0))
                return c
            d = _test_loop(hw, cfg, 3.0, cmd, sil)
            v = d["enc_v"][:, i]
            t = d["t"]
            on = np.where(v > 0.63 * speed)[0]
            res[f"motor{i + 1}_time_to_63pct_s"] = float(t[on[0]]) if len(on) else None
            res[f"motor{i + 1}_speed_ratio"] = float(v[(t > 0.6) & (t < 1.0)].mean() / speed)
            res[f"motor{i + 1}_reverse_ratio"] = float(-v[(t > 2.1) & (t < 2.5)].mean() / speed)
        return _save_result(here, name, res, {f"motor{i + 1}_speed_ratio": 1.0 for i in range(3)},
                            "speed_ratio far from 1.0 -> wrong microsteps / missed steps; negative -> flip a sign")
    if name == "ratio":
        n = args.revs
        T = n * 2 * math.pi / speed
        print(f"Validation rig: motor 1 turns the wheel {n} revolutions ({T:.1f} s). Count the BALL revolutions "
              f"about the wheel axle (tape mark on the ball).")
        d = _test_loop(hw, cfg, T, lambda t, i, v: np.array([speed, 0.0, 0.0]), sil)
        wheel_revs = float((d["enc_p"][-1, 0] - d["enc_p"][0, 0]) / (2 * math.pi))
        return _save_result(here, name, {"wheel_revs_encoder": wheel_revs},
                            {"ball_revs_expected": float(n * r / R), "wheel_revs_commanded": float(n)},
                            "Enter your counted ball revolutions in the desktop app to compare.")
    if name == "spin":
        print(f"Hold the HEAD upright and level with your hands (ball on the floor). All wheels +{speed} rad/s for "
              f"{secs:.0f} s: the head must rotate about the vertical axis relative to the ball.")
        ask("Press Enter to start...")
        d = _test_loop(hw, cfg, secs, lambda t, i, v: np.full(3, speed), sil)
        pred = float((Jinv @ np.full(3, speed))[2])
        sel = d["t"] > 0.5
        return _save_result(here, name, {"head_yaw_rate_rads": float(d["gyro"][sel, 2].mean())},
                            {"head_yaw_rate_rads": pred},
                            "Opposite sign -> motor_direction_sign; magnitude off -> zenith angle / wheel diameter.")
    if name == "straight":
        v_ms = args.test_speed_ms
        w_ball = np.array([0.0, v_ms / R, 0.0])
        wheels = J @ (-w_ball)
        print(f"Hold the HEAD upright (let it roll with the ball). The ball should roll FORWARD (eye direction) at "
              f"{v_ms:.2f} m/s for {secs:.1f} s -> {v_ms * secs:.2f} m. Measure the distance with a tape.")
        ask("Press Enter to start...")
        d = _test_loop(hw, cfg, secs, lambda t, i, v: wheels, sil)
        odo = Odometry(cfg)
        dt = 1.0 / cfg["control_hz"]
        for k in range(len(d["t"])):
            odo.update(d["enc_v"][k], d["gyro"][k], d["rpy"][k, 2], dt)
        return _save_result(here, name, {"odometry_distance_m": float(np.linalg.norm(odo.pos)),
                                         "odometry_heading_deg": float(math.degrees(math.atan2(odo.pos[1], odo.pos[0])))},
                            {"distance_m": float(v_ms * secs), "heading_deg": 0.0, "wheel_cmd_rads": wheels.tolist()})
    if name == "bench":
        m = args.motor - 1
        prof, amp, dur = args.profile, args.test_speed, (args.seconds or 6.0)
        if prof == "move":
            dur = args.revs * 2 * math.pi / max(abs(amp), 1e-3) + 1.0
        spr = cfg["full_steps_per_rev"] * cfg["microsteps"] / (2 * math.pi)
        print(f"Bench test on motor {args.motor}: profile '{prof}', amplitude {amp} rad/s, {dur:.1f} s. "
              f"The wheel must spin freely.")
        rows = []

        def cmd_fn(t, imu, v):
            c = np.zeros(3)
            c[m] = profile_value(prof, t, amp, dur, args.freq, args.revs)
            return c
        d = _test_loop(hw, cfg, dur, cmd_fn, sil)
        raw_ang = np.mod(d["enc_p"][:, m], 2 * math.pi)
        d_dir = os.path.join(here, "verification_results")
        os.makedirs(d_dir, exist_ok=True)
        path = os.path.join(d_dir, f"bench_motor{args.motor}_{prof}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "cmd_rads", "step_hz", "enc_raw", "magnet"])
            for k in range(len(d["t"])):
                cmd = d["cmd"][k, m]
                w.writerow([f"{d['t'][k]:.4f}", f"{cmd:.5f}", f"{round(cmd * spr):.1f}",
                            int(raw_ang[k] / (2 * math.pi) * 4096) % 4096, 1])
        turns = float((d["enc_p"][-1, m] - d["enc_p"][0, m]) / (2 * math.pi))
        print(f"Bench log: {path}\n -> desktop app: model 'Stepper Bench' -> Import real log, then Compare.")
        return _save_result(here, name, {"turns_measured": turns},
                            {"turns_commanded": float(np.sum(d["cmd"][:, m]) / cfg["control_hz"] / (2 * math.pi))})
    if name == "fall-time":
        print("Motors HOLD position (powered, zero speed). Balance the robot by hand, tilt it ~3 deg and let go. "
              "Catch it before it hits the floor! Recording...")
        ask("Press Enter, then release within 2 s...")
        d = _test_loop(hw, cfg, secs, lambda t, i, v: np.zeros(3), sil)
        tilt = np.degrees(np.arccos(np.clip(np.cos(d["rpy"][:, 0]) * np.cos(d["rpy"][:, 1]), -1, 1)))
        def cross(th):
            i = np.where(tilt > th)[0]
            return float(d["t"][i[0]]) if len(i) else None
        t5, t25 = cross(5.0), cross(25.0)
        return _save_result(here, name, {"time_5_to_25deg_s": (t25 - t5) if (t5 is not None and t25 is not None) else None,
                                         "max_tilt_deg": float(tilt.max())})
    raise SystemExit(f"unknown test {name}; choose from {TESTS}")


# ============================================================================
# Main loop
# ============================================================================
def head_board_odometry_matrix(cfg: dict) -> np.ndarray:
    """Head standing on its wheels on a flat surface: wheel surface speeds = A @ (vx, vy, wz) (head frame).
    Each omniwheel spins about its axis m and so drives tangentially at radius L = R_ball * sin(zenith) - a
    three-wheel holonomic drive (same model as head_board_env.py in the desktop app)."""
    th = math.radians(cfg["zenith_angle_deg"])
    L = cfg["ball_radius_m"] * math.sin(th)
    return np.array([[-math.sin(math.radians(a)), math.cos(math.radians(a)), L] for a in cfg["wheel_azimuths_deg"]])


def run_head_board(policy, cfg: dict, args, here: str) -> None:
    """Physical test 'head only': the head on its wheels on a board people tilt by hand. Inputs by name, as the
    network lists them: imu_gx_rads.. (gyro), imu_ax_ms2.. (accel), imu_roll_rad.. (angles), pos_dx_m/pos_dy_m
    (head - target, start frame, from the wheel encoders; blind to wheels that slip). The target is --target X Y
    (metres from the start, start frame; default the start itself)."""
    if args.sil:
        raise SystemExit("--head-board has no software-in-the-loop mode: test the network in the desktop app "
                         "(model 'Head only on tilting board')")
    A_inv = np.linalg.inv(head_board_odometry_matrix(cfg))
    rw = float(cfg["wheel_radius_m"])
    # the wheel speed at |action| = 1 the network was trained with (head task: its own, lower scale)
    max_w = float((getattr(policy, "meta", None) or {}).get("max_cmd_rads", cfg["max_wheel_speed_rads"]))
    max_acc = float(cfg.get("max_wheel_accel_rads2", 0.0) or 0.0)
    deadband = float((getattr(policy, "meta", None) or {}).get("cmd_deadband", 0.0))   # as in training
    target = np.asarray(args.target if args.target else (0.0, 0.0), float)
    cutoff = math.radians(max(40.0, float(cfg.get("tilt_cutoff_deg", 35.0))))    # the board itself tilts ~30 deg
    print(f"Head on tilting board. Policy inputs: {policy.obs_names}\nPolicy outputs: {policy.action_names}")
    hw = RealHardware(cfg, args.dry_run)
    hw.startup()
    dt = 1.0 / cfg["control_hz"]
    enc_est = EncoderEstimator(cfg["encoder_velocity_lpf_alpha"])
    odo, yaw0, prev_cmd = np.zeros(2), None, np.zeros(3)
    running = True

    def _sig(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    log_p = cfg.get("log_csv", "jetson_run_log.csv")
    log_f = open(log_p if os.path.isabs(log_p) else os.path.join(here, log_p), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["t", "loop_ms"] + list(policy.obs_names) + ["cmd1_rads", "cmd2_rads", "cmd3_rads"])
    t0 = time.perf_counter()
    next_t, k = t0, 0
    try:
        while running:
            t_loop = time.perf_counter()
            imu, angles = hw.read()
            enc_v, _enc_p = enc_est.update(angles, dt)
            rpy, gyro, acc = imu["rpy"], imu["gyro"], imu["acc"]
            if yaw0 is None:
                yaw0 = float(rpy[2])
            else:
                v = A_inv @ (np.asarray(enc_v, float) * rw)
                a_ = float(rpy[2]) - yaw0
                odo += dt * np.array([math.cos(a_) * v[0] - math.sin(a_) * v[1],
                                      math.sin(a_) * v[0] + math.cos(a_) * v[1]])
            val = {"imu_gx_rads": gyro[0], "imu_gy_rads": gyro[1], "imu_gz_rads": gyro[2],
                   "imu_ax_ms2": acc[0], "imu_ay_ms2": acc[1], "imu_az_ms2": acc[2],
                   "imu_roll_rad": rpy[0], "imu_pitch_rad": rpy[1], "imu_yaw_rad": rpy[2],
                   "pos_dx_m": odo[0] - target[0], "pos_dy_m": odo[1] - target[1]}
            x = np.array([val[n] for n in policy.obs_names], np.float32)
            act = np.clip(np.asarray(policy(x), float)[:3], -1.0, 1.0)
            act = np.where(np.abs(act) < deadband, 0.0, act)
            if max_acc > 0:
                act = prev_cmd + np.clip(act - prev_cmd, -max_acc * dt / max_w, max_acc * dt / max_w)
            wheel_cmd = act * max_w
            tilt = math.acos(max(-1.0, min(1.0, math.cos(rpy[0]) * math.cos(rpy[1]))))
            if tilt > cutoff or not imu["ok"]:
                hw.command(np.zeros(3))
                print(f"SAFETY STOP: tilt {math.degrees(tilt):.1f} deg (tipped over?) / imu_ok={imu['ok']}")
                break
            hw.command(wheel_cmd)
            prev_cmd = act
            loop_ms = (time.perf_counter() - t_loop) * 1e3
            stream_tel(t_loop - t0, rpy, gyro, enc_v, wheel_cmd, {"odo": [round(float(odo[0]), 4),
                                                                         round(float(odo[1]), 4)]})
            log.writerow([f"{t_loop - t0:.4f}", f"{loop_ms:.3f}"] + [f"{float(x_):.5g}" for x_ in x]
                         + [f"{w_:.4f}" for w_ in wheel_cmd])
            k += 1
            if k % int(cfg["control_hz"]) == 0:
                print(f"t={t_loop - t0:6.1f}s roll={math.degrees(rpy[0]):+5.1f} pitch={math.degrees(rpy[1]):+5.1f} "
                      f"odo=({odo[0]:+.3f},{odo[1]:+.3f}) m loop={loop_ms:5.2f}ms")
            if args.seconds and t_loop - t0 > args.seconds:
                break
            next_t += dt
            time.sleep(max(0.0, next_t - time.perf_counter()))
    finally:
        hw.command(np.zeros(3))
        hw.stop()
        log_f.close()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="BB-8 Jetson Nano policy runner")
    ap.add_argument("--config", default=os.path.join(here, "robot_hw_config.json"))
    ap.add_argument("--policy", help="ONNX policy (default from config)")
    ap.add_argument("--cpp-lib", help="shared library built from bb8_policy_inference.cpp")
    ap.add_argument("--policy-meta", help="ONNX or JSON snapshot giving the input order for --cpp-lib")
    ap.add_argument("--sil", action="store_true", help="software-in-the-loop with the MuJoCo simulator")
    ap.add_argument("--sim-config", help="AppConfig JSON for --sil (e.g. config_snapshot.json from a bundle)")
    ap.add_argument("--repo", default=os.path.dirname(here), help="BB-8 RL Suite folder (needed for --sil)")
    ap.add_argument("--dry-run", action="store_true", help="never command the motors")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = run forever)")
    ap.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"), help="waypoint in metres")
    ap.add_argument("--controller", choices=["policy", "classical"], default="policy",
                    help="'classical' = built-in balance controller (first hardware test / fallback)")
    ap.add_argument("--test", choices=TESTS, help="run a real-world verification test instead of balancing")
    ap.add_argument("--test-speed", type=float, default=10.0, help="wheel speed for tests [rad/s]")
    ap.add_argument("--test-speed-ms", type=float, default=0.2, help="ball speed for --test straight [m/s]")
    ap.add_argument("--revs", type=int, default=10, help="revolutions for --test ratio / encoder-turns / bench move")
    ap.add_argument("--profile", choices=["step", "staircase", "ramp", "sine", "move"], default="staircase",
                    help="profile for --test bench (amplitude = --test-speed, duration = --seconds)")
    ap.add_argument("--freq", type=float, default=1.0, help="sine frequency for --test bench [Hz]")
    ap.add_argument("--motor", type=int, default=1, choices=[1, 2, 3], help="motor for --test bench")
    ap.add_argument("--stream", action="store_true", help="TEL/PROMPT lines for the desktop app (jetson_agent.py)")
    ap.add_argument("--stream-hz", type=float, default=25.0, help="telemetry rate for --stream")
    ap.add_argument("--realtime", action="store_true", help="--sil: run at wall-clock speed instead of max speed")
    ap.add_argument("--stop-motors", action="store_true", help="command zero speed on all drivers and exit")
    ap.add_argument("--head-board", action="store_true",
                    help="head only on a tilting board (automatic for networks trained on that task)")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    STREAM.update(on=args.stream, hz=max(1.0, args.stream_hz), realtime=args.realtime)
    if args.stop_motors:
        stop_all_motors(cfg)
        return
    if args.target:
        cfg["target_enabled"], cfg["target_x_m"], cfg["target_y_m"] = True, args.target[0], args.target[1]
    if args.test:
        hw = SILHardware(cfg, args.repo, args.sim_config) if args.sil else RealHardware(cfg, args.dry_run)
        if args.test not in ("signs", "imu-noise", "encoder-turns", "fall-time"):
            hw.startup()
        try:
            run_test(args.test, hw, cfg, args, here)
        finally:
            hw.command(np.zeros(3))
            hw.stop()
        return
    if args.controller == "classical":
        policy = ClassicalPolicy(here, cfg)
    elif args.cpp_lib:
        policy = CppPolicy(args.cpp_lib, args.policy_meta or os.path.join(here, cfg["policy_onnx"]))
    else:
        p = args.policy or cfg["policy_onnx"]
        policy = OnnxPolicy(p if os.path.isabs(p) or os.path.exists(p) else os.path.join(here, p))
    if args.head_board or str(getattr(policy, "task", "")).startswith("head_board"):
        run_head_board(policy, cfg, args, here)
        return
    # policies with memory list older readings as name@t-1, name@t-2 ...: build them from a history here
    frame = [n for n in policy.obs_names if "@t-" not in n]
    hist_k = max(1, len(policy.obs_names) // max(1, len(frame)))
    hist = collections.deque(maxlen=hist_k)
    idx = np.array([ALL_OBS_CHANNELS.index(n) for n in frame])
    act_idx = [int(n[-1]) - 1 for n in policy.action_names]
    print(f"Policy inputs ({len(idx)}): {policy.obs_names}\nPolicy outputs: {policy.action_names}")

    hw = SILHardware(cfg, args.repo, args.sim_config) if args.sil else RealHardware(cfg, args.dry_run)
    hw.startup()
    dt = 1.0 / cfg["control_hz"]
    enc_est = EncoderEstimator(cfg["encoder_velocity_lpf_alpha"])
    odo = Odometry(cfg)
    target = np.array([cfg["target_x_m"], cfg["target_y_m"]])
    max_w = cfg["max_wheel_speed_rads"]
    max_acc = float(cfg.get("max_wheel_accel_rads2", 0.0) or 0.0)    # rad/s^2, 0 = no limit
    prev_cmd = np.zeros(3)
    cutoff = math.radians(cfg["tilt_cutoff_deg"])
    running = True

    def _sig(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    log_f = open(os.path.join(here, cfg["log_csv"]) if not os.path.isabs(cfg["log_csv"]) else cfg["log_csv"], "w",
                 newline="")
    log = csv.writer(log_f)
    log.writerow(["t", "loop_ms"] + ALL_OBS_CHANNELS + ["cmd1_rads", "cmd2_rads", "cmd3_rads", "odo_x", "odo_y"])
    t0 = time.perf_counter()
    next_t = t0
    k, overruns = 0, 0
    try:
        while running:
            t_loop = time.perf_counter()
            imu, angles = hw.read()
            enc_v, enc_p = enc_est.update(angles, dt)
            rpy, gyro, acc = imu["rpy"], imu["gyro"], imu["acc"]
            pos = odo.update(enc_v, gyro, rpy[2], dt)
            t_now = k * dt if args.sil else t_loop - t0
            if cfg.get("target_enabled") or cfg.get("hold_start_position", True):
                # waypoint, or (no waypoint) the start point = odometry origin -> same as the simulator
                e = (target if cfg.get("target_enabled") else np.zeros(2)) - pos
                n = np.linalg.norm(e)
                if n > 2.0:
                    e *= 2.0 / n
                c, s = math.cos(rpy[2]), math.sin(rpy[2])
                tgt = np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1]])
            else:
                tgt = np.zeros(2)
            obs_full = np.concatenate([rpy, gyro, acc, enc_v, enc_p, tgt, prev_cmd]).astype(np.float32)
            x = obs_full[idx]
            if hist_k > 1:                       # newest first; the first reading is repeated
                if not hist:
                    hist.extend([x] * hist_k)
                else:
                    hist.appendleft(x)
                x = np.concatenate(list(hist))
            a = np.clip(policy(x), -1.0, 1.0)
            act = np.zeros(3)
            for j, i in enumerate(act_idx):
                act[i] = a[j]
            if max_acc > 0:                      # acceleration limit (as in the simulator it was trained in)
                act = prev_cmd + np.clip(act - prev_cmd, -max_acc * dt / max_w, max_acc * dt / max_w)
            tilt = math.acos(max(-1.0, min(1.0, math.cos(rpy[0]) * math.cos(rpy[1]))))
            wheel_cmd = act * max_w
            wheel_cmd[np.abs(wheel_cmd) < cfg["deadband_rads"]] = 0.0
            if tilt > cutoff or not imu["ok"]:
                wheel_cmd[:] = 0.0
                print(f"SAFETY STOP: tilt {math.degrees(tilt):.1f} deg / imu_ok={imu['ok']}")
                hw.command(wheel_cmd)
                break
            hw.command(wheel_cmd)
            prev_cmd = act
            loop_ms = (time.perf_counter() - t_loop) * 1e3
            extra = {"odo": [round(float(pos[0]), 4), round(float(pos[1]), 4)], "loop_ms": round(loop_ms, 3),
                     "tilt_deg": round(math.degrees(tilt), 3)}
            if args.sil:
                bp = hw.env.ball_pos()
                extra["truth"] = [round(float(bp[0]), 4), round(float(bp[1]), 4)]
            stream_tel(t_now, rpy, gyro, enc_v, wheel_cmd, extra)
            log.writerow([f"{t_loop - t0:.4f}", f"{loop_ms:.3f}"] + [f"{v:.5g}" for v in obs_full] +
                         [f"{v:.4f}" for v in wheel_cmd] + [f"{pos[0]:.4f}", f"{pos[1]:.4f}"])
            k += 1
            t_run = k * dt if args.sil else t_loop - t0
            if k % int(cfg["control_hz"]) == 0:
                truth = ""
                if args.sil:
                    bp = hw.env.ball_pos()
                    truth = f" true=({bp[0]:+.2f},{bp[1]:+.2f})"
                print(f"t={t_run:6.1f}s tilt={math.degrees(tilt):5.2f}deg loop={loop_ms:5.2f}ms "
                      f"odo=({pos[0]:+.2f},{pos[1]:+.2f}){truth} overruns={overruns}")
            if args.seconds and t_run > args.seconds:
                break
            if getattr(hw, "fallen", False):
                print("SIL: robot fell")
                break
            next_t += dt
            sleep = next_t - time.perf_counter()
            if args.sil and not STREAM["realtime"]:
                continue                          # SIL runs as fast as possible
            if sleep > 0:
                time.sleep(sleep)
            else:
                overruns += 1
                next_t = time.perf_counter()
    finally:
        hw.command(np.zeros(3))
        hw.stop()
        log_f.close()
        print(f"Stopped after {k} cycles, {overruns} overruns. Log: {log_f.name}")


def stop_all_motors(cfg):
    """Emergency stop used by jetson_agent.py after killing a runner: VACTUAL = 0 on every driver."""
    if cfg.get("motor_driver_mode", "uart") != "uart":
        print("STEP/DIR mode: motors stop when the runner process ends (no step pulses)")
        return
    for p in cfg.get("tmc_uart_ports", []):
        try:
            d = TMC2208UART(p, cfg["tmc_uart_baud"], cfg["tmc_fclk_hz"], cfg["microsteps"], cfg["tmc_irun"],
                            cfg["tmc_ihold"])
            d.set_velocity(0)
            d.close()
            print(f"motor on {p}: stopped", flush=True)
        except Exception as e:
            print(f"motor on {p}: could not stop ({e})", flush=True)


if __name__ == "__main__":
    main()
